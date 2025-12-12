#!/usr/bin/env python3
"""
简化测试：直接使用数据测试 Geodesic Voronoi Segmentation

如果 segment_vessels 流程有问题，这个脚本会：
1. 加载 mask
2. 使用简化的方法生成一些测试分支
3. 测试 geodesic_voronoi_segmentation 算法
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Tuple
import numpy as np

try:
    import nibabel as nib
except ImportError:
    nib = None

sys.path.insert(0, str(Path(__file__).parent))

from geodesic_voronoi_segmentation import (
    Branch,
    geodesic_voronoi_segmentation_with_postprocessing,
)


def load_nifti_data(path: Path):
    """加载 NIfTI 文件"""
    if nib is None:
        raise ImportError("nibabel is required")
    
    img = nib.load(str(path))
    data = img.get_fdata()
    spacing = tuple(float(v) for v in img.header.get_zooms()[:3])
    return data, spacing


def create_simple_branches_from_mask(
    mask: np.ndarray,
    spacing: Tuple[float, float, float],
    num_branches: int = 10,
) -> List[Branch]:
    """
    从 mask 创建简单的测试分支。
    
    使用骨架化和连通域分析来创建分支。
    """
    from scipy import ndimage
    from skimage.morphology import skeletonize_3d
    
    print("创建测试分支...")
    
    # 骨架化
    print("  骨架化...")
    skeleton = skeletonize_3d(mask.astype(bool))
    skeleton_coords = np.argwhere(skeleton)
    
    if len(skeleton_coords) == 0:
        print("  警告: 骨架为空，无法创建分支")
        return []
    
    print(f"  骨架点数: {len(skeleton_coords)}")
    
    # 使用连通域分析创建分支
    # 简化：将骨架分成几个区域作为分支
    from scipy.ndimage import label
    
    # 使用 26 邻接标记连通域
    structure = np.ones((3, 3, 3), dtype=np.uint8)
    labeled, num_components = label(skeleton, structure=structure)
    
    print(f"  找到 {num_components} 个连通分量")
    
    branches: List[Branch] = []
    branch_id = 1
    
    # 为每个连通分量创建一个分支
    for comp_id in range(1, min(num_components + 1, num_branches + 1)):
        comp_mask = (labeled == comp_id)
        comp_coords = np.argwhere(comp_mask)
        
        if len(comp_coords) < 10:  # 跳过太小的分支
            continue
        
        # 按顺序排列点（简化：使用主成分分析或简单排序）
        # 这里使用简单的排序：按 z, y, x 排序
        comp_coords_sorted = comp_coords[np.lexsort((comp_coords[:, 2], comp_coords[:, 1], comp_coords[:, 0]))]
        
        # 计算每个点的半径（使用距离变换）
        distance_map = ndimage.distance_transform_edt(mask, sampling=spacing)
        radii = np.array([distance_map[tuple(coord)] for coord in comp_coords_sorted])
        
        # 确保半径至少为 0.1 mm
        radii = np.maximum(radii, 0.1)
        
        branch = Branch(
            id=branch_id,
            centerline=comp_coords_sorted.astype(float),
            radius=radii,
            parent_id=None,
        )
        branches.append(branch)
        branch_id += 1
    
    print(f"  创建了 {len(branches)} 个分支")
    return branches


def test_simple():
    """简单测试"""
    input_path = Path("/home/lh/chaoyang/opendataset/all/labels/PA000005.nii.gz")
    
    if not input_path.exists():
        print(f"错误: 文件不存在: {input_path}")
        return
    
    print("=" * 60)
    print("简化测试: Geodesic Voronoi Segmentation")
    print("=" * 60)
    
    # 加载数据
    print(f"\n1. 加载数据: {input_path}")
    data, spacing = load_nifti_data(input_path)
    print(f"   形状: {data.shape}, spacing: {spacing}")
    
    # 转换为 mask
    if len(np.unique(data)) <= 2:
        vessel_mask = (data > 0.5).astype(bool)
    else:
        vessel_mask = (data > 0).astype(bool)
    
    print(f"   Mask 体素数: {np.sum(vessel_mask)}")
    
    # 如果 mask 太大，可以裁剪一部分来加速测试
    if np.sum(vessel_mask) > 500000:
        print("   Mask 较大，裁剪中心区域进行测试...")
        z_center = vessel_mask.shape[0] // 2
        y_center = vessel_mask.shape[1] // 2
        x_center = vessel_mask.shape[2] // 2
        
        crop_size = 100
        z_start = max(0, z_center - crop_size)
        z_end = min(vessel_mask.shape[0], z_center + crop_size)
        y_start = max(0, y_center - crop_size)
        y_end = min(vessel_mask.shape[1], y_center + crop_size)
        x_start = max(0, x_center - crop_size)
        x_end = min(vessel_mask.shape[2], x_center + crop_size)
        
        vessel_mask = vessel_mask[z_start:z_end, y_start:y_end, x_start:x_end]
        print(f"   裁剪后形状: {vessel_mask.shape}, 体素数: {np.sum(vessel_mask)}")
    
    # 创建分支
    print("\n2. 创建测试分支...")
    branches = create_simple_branches_from_mask(vessel_mask, spacing, num_branches=20)
    
    if len(branches) == 0:
        print("  错误: 无法创建分支")
        return
    
    print(f"   分支数量: {len(branches)}")
    for i, branch in enumerate(branches[:3]):
        print(f"   分支 {branch.id}: {len(branch.centerline)} 点, 半径: {branch.radius.min():.2f}-{branch.radius.max():.2f} mm")
    
    # 运行算法
    print("\n3. 运行 Geodesic Voronoi 分割...")
    print("   这可能需要一些时间...")
    
    try:
        label_volume = geodesic_voronoi_segmentation_with_postprocessing(
            vessel_mask=vessel_mask,
            branches=branches,
            spacing=spacing,
            beta=0.85,
            eps=0.1,
            connectivity=26,
            ensure_connectivity_flag=True,
            min_component_size=10,
        )
        
        print("   分割完成！")
        
        # 统计结果
        print("\n4. 结果统计:")
        unique_labels = np.unique(label_volume[vessel_mask])
        print(f"   标签数量: {len(unique_labels)} (排除背景)")
        if len(unique_labels) > 0:
            print(f"   标签范围: {unique_labels.min()} - {unique_labels.max()}")
            
            label_counts = np.bincount(label_volume[vessel_mask].flatten())
            non_zero = label_counts[label_counts > 0]
            if len(non_zero) > 0:
                print(f"   最大标签体素数: {non_zero.max()}")
                print(f"   最小标签体素数: {non_zero.min()}")
        
        # 保存结果
        output_dir = input_path.parent / "geodesic_voronoi_output"
        output_dir.mkdir(parents=True, exist_ok=True)
        
        output_path = output_dir / "geodesic_voronoi_labels_simple.nii.gz"
        
        # 保存
        img = nib.Nifti1Image(label_volume.astype(np.int32), affine=np.eye(4))
        nib.save(img, str(output_path))
        
        print(f"\n   结果已保存到: {output_path}")
        print("\n✅ 测试成功完成！")
        
    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    test_simple()




