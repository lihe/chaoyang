#!/usr/bin/env python3
"""
使用 PA000005.nii.gz 数据测试 Geodesic Voronoi Segmentation 算法

流程：
1. 加载数据文件（mask 或标签）
2. 如果输入是 mask，先用 segment_vessels.py 生成分支
3. 使用 geodesic_voronoi_segmentation 进行分割
4. 保存结果并可视化
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Tuple
import numpy as np

# 添加路径以便导入模块
sys.path.insert(0, str(Path(__file__).parent))

try:
    import nibabel as nib
except ImportError:
    nib = None

try:
    import SimpleITK as sitk
except ImportError:
    sitk = None

from geodesic_voronoi_segmentation import (
    Branch,
    geodesic_voronoi_segmentation_with_postprocessing,
)

# 导入 segment_vessels 的函数
from segment_vessels import (
    load_volume,
    ensure_spacing,
    keep_topk_cc,
    morph_smooth,
    skeletonize_mask,
    build_voxel_graph,
    find_endpoints_and_junctions,
    cluster_junctions,
    merge_close_clusters,
    compress_graph,
    SegmentGraph,
    ndimage,
)


def load_nifti_data(path: Path):
    """加载 NIfTI 文件，返回数据和 spacing"""
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    
    if nib is None:
        raise ImportError("nibabel is required to read NIfTI files.")
    
    img = nib.load(str(path))
    data = img.get_fdata()
    spacing = tuple(float(v) for v in img.header.get_zooms()[:3])
    
    return data, spacing


def create_branches_from_segment_graph(
    segment_graph: SegmentGraph,
    spacing: Tuple[float, float, float],
) -> List[Branch]:
    """
    从 SegmentGraph 创建 Branch 对象列表。
    
    注意：SegmentMeta 只有 mean_radius_mm，我们用它作为所有点的半径。
    如果需要更精确的半径，需要从 distance_map 中获取。
    """
    branches: list[Branch] = []
    
    for seg_id, segment in segment_graph.segments.items():
        if len(segment.centerline_voxels) == 0:
            continue
        
        # 转换为 numpy 数组 (N, 3)
        centerline = np.array(segment.centerline_voxels, dtype=float)
        
        # 使用平均半径（因为 SegmentMeta 只有 mean_radius_mm）
        mean_radius = segment.mean_radius_mm
        radius = np.full(len(centerline), mean_radius)
        
        # 获取父分支 ID（需要从 graph 中推断）
        parent_id = None
        # 简单推断：如果 node_u 或 node_v 的度数为 1，可能是子分支
        # 这里简化处理，不推断父分支
        
        branch = Branch(
            id=seg_id,
            centerline=centerline,
            radius=radius,
            parent_id=parent_id,
        )
        branches.append(branch)
    
    return branches


def run_segment_vessels_pipeline(
    mask_path: Path,
    spacing_override: Tuple[float, float, float] = None,
) -> Tuple[np.ndarray, SegmentGraph, Tuple[float, float, float]]:
    """
    运行 segment_vessels.py 的完整流程，生成分支数据。
    
    返回：
        (vessel_mask, segment_graph, spacing)
    """
    print(f"加载数据: {mask_path}")
    mask, spacing_raw = load_volume(mask_path)
    spacing = ensure_spacing(spacing_raw, spacing_override)
    
    print(f"数据形状: {mask.shape}, spacing: {spacing}")
    print(f"Mask 体素数: {np.sum(mask)}")
    
    # 预处理
    print("预处理 mask...")
    mask = keep_topk_cc(mask, topk=1)
    mask = morph_smooth(mask, radius=1, sigma=0.5)
    
    # 计算距离图
    print("计算距离图...")
    distance_map = ndimage.distance_transform_edt(mask, sampling=spacing)
    
    # 骨架化
    print("骨架化...")
    from skimage.morphology import skeletonize_3d
    skeleton = skeletonize_3d(mask.astype(bool))
    
    # 构建图
    print("构建中心线图...")
    voxel_graph = build_voxel_graph(skeleton)
    
    # 找到端点和分叉点
    print("查找端点和分叉点...")
    endpoints, junction_voxels = find_endpoints_and_junctions(voxel_graph)
    print(f"找到 {len(endpoints)} 个端点, {len(junction_voxels)} 个分叉点")
    
    # 聚类分叉点
    print("聚类分叉点...")
    junction_clusters = cluster_junctions(voxel_graph, junction_voxels, distance_map)
    junction_clusters = merge_close_clusters(
        junction_clusters,
        spacing,
        min_distance_mm=5.0,
    )
    print(f"聚类后得到 {len(junction_clusters)} 个分叉节点")
    
    # 压缩图
    print("压缩图结构...")
    segment_graph = compress_graph(
        voxel_graph,
        endpoints,
        junction_clusters,
        distance_map,
        spacing,
        angle_threshold_deg=45.0,
        angle_threshold_large_deg=50.0,
        radius_adapt_thresh_mm=3.0,
    )
    
    print(f"生成 {len(segment_graph.segments)} 个分支")
    
    return mask, segment_graph, spacing


def test_geodesic_voronoi(
    input_path: Path,
    output_dir: Path = None,
    use_existing_segments: bool = False,
    segment_json_path: Path = None,
):
    """
    测试 Geodesic Voronoi Segmentation 算法。
    
    Args:
        input_path: 输入 NIfTI 文件路径（mask 或标签）
        output_dir: 输出目录
        use_existing_segments: 是否使用已有的分段结果
        segment_json_path: 已有分段 JSON 文件路径
    """
    print("=" * 60)
    print("Geodesic Voronoi Segmentation 测试")
    print("=" * 60)
    
    # 设置输出目录
    if output_dir is None:
        output_dir = input_path.parent / "geodesic_voronoi_output"
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"输出目录: {output_dir}")
    
    # 加载数据
    print(f"\n1. 加载数据: {input_path}")
    data, spacing = load_nifti_data(input_path)
    
    # 判断是 mask 还是标签
    unique_values = np.unique(data)
    print(f"数据值范围: {unique_values.min()} - {unique_values.max()}")
    print(f"唯一值数量: {len(unique_values)}")
    
    if len(unique_values) <= 2 and np.all(np.isin(unique_values, [0, 1])):
        # 这是 mask
        print("检测到输入是 mask，需要先生成分支...")
        vessel_mask = (data > 0.5).astype(bool)
        
        # 运行 segment_vessels 流程生成分支
        print("\n2. 运行 segment_vessels 流程生成分支...")
        vessel_mask, segment_graph, spacing = run_segment_vessels_pipeline(
            input_path,
            spacing_override=None,
        )
        
    elif use_existing_segments and segment_json_path and segment_json_path.exists():
        # 使用已有的分段结果
        print(f"使用已有分段结果: {segment_json_path}")
        import json
        with open(segment_json_path, 'r') as f:
            seg_data = json.load(f)
        
        # 这里需要实现从 JSON 加载 SegmentGraph 的逻辑
        # 简化处理：直接使用 segment_vessels 流程
        vessel_mask = (data > 0.5).astype(bool)
        vessel_mask, segment_graph, spacing = run_segment_vessels_pipeline(
            input_path,
            spacing_override=None,
        )
    else:
        # 假设是标签，转换为 mask
        print("检测到输入是标签，转换为 mask...")
        vessel_mask = (data > 0).astype(bool)
        
        # 仍然需要生成分支
        print("\n2. 运行 segment_vessels 流程生成分支...")
        # 创建一个临时 mask 文件用于 segment_vessels
        temp_mask_path = output_dir / "temp_mask.nii.gz"
        save_nifti(vessel_mask.astype(np.uint8), spacing, temp_mask_path, input_path)
        
        vessel_mask, segment_graph, spacing = run_segment_vessels_pipeline(
            temp_mask_path,
            spacing_override=None,
        )
    
    # 创建 Branch 对象
    print("\n3. 创建 Branch 对象...")
    branches = create_branches_from_segment_graph(segment_graph, spacing)
    print(f"创建了 {len(branches)} 个分支")
    
    # 显示分支信息
    for branch in branches[:5]:  # 只显示前5个
        print(f"  分支 {branch.id}: {len(branch.centerline)} 个点, 半径范围: {branch.radius.min():.2f} - {branch.radius.max():.2f} mm")
    
    # 运行 Geodesic Voronoi 分割
    print("\n4. 运行 Geodesic Voronoi 分割...")
    print("   这可能需要一些时间，请耐心等待...")
    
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
    
    print("分割完成！")
    
    # 统计结果
    print("\n5. 结果统计:")
    unique_labels = np.unique(label_volume[vessel_mask])
    print(f"   标签数量: {len(unique_labels)} (排除背景)")
    print(f"   标签范围: {unique_labels.min()} - {unique_labels.max()}")
    
    label_counts = np.bincount(label_volume[vessel_mask].flatten())
    print(f"   最大标签体素数: {label_counts.max()}")
    print(f"   最小标签体素数: {label_counts[label_counts > 0].min()}")
    
    # 保存结果
    print("\n6. 保存结果...")
    output_path = output_dir / "geodesic_voronoi_labels.nii.gz"
    save_nifti(label_volume.astype(np.int32), spacing, output_path, input_path)
    print(f"   保存到: {output_path}")
    
    print("\n测试完成！")
    return label_volume, branches, spacing


def save_nifti(volume: np.ndarray, spacing: tuple, path: Path, reference_path: Path = None):
    """保存 NIfTI 文件"""
    if nib is None:
        raise ImportError("nibabel is required to save NIfTI files.")
    
    # 尝试从参考文件复制 affine
    affine = None
    if reference_path and reference_path.exists():
        try:
            ref_img = nib.load(str(reference_path))
            ref_affine = ref_img.affine.copy()
            ref_spacing = tuple(float(v) for v in ref_img.header.get_zooms()[:3])
            
            if len(ref_spacing) == 3 and all(abs(ref_spacing[i] - spacing[i]) < 1e-6 for i in range(3)):
                affine = ref_affine
            else:
                # 更新 spacing
                rotation = ref_affine[:3, :3]
                for i in range(3):
                    direction_vec = rotation[:, i]
                    norm = np.linalg.norm(direction_vec)
                    if norm > 1e-6:
                        rotation[:, i] = direction_vec / norm * spacing[i]
                affine = np.eye(4)
                affine[:3, :3] = rotation
                affine[:3, 3] = ref_affine[:3, 3]
        except Exception as e:
            print(f"警告: 无法从参考文件复制 affine: {e}")
    
    if affine is None:
        affine = np.diag([spacing[0], spacing[1], spacing[2], 1.0])
    
    img = nib.Nifti1Image(volume.astype(np.int32), affine=affine)
    nib.save(img, str(path))


if __name__ == "__main__":
    # 测试数据路径
    input_path = Path("/home/lh/chaoyang/opendataset/all/labels/PA000005.nii.gz")
    
    if not input_path.exists():
        print(f"错误: 文件不存在: {input_path}")
        sys.exit(1)
    
    # 运行测试
    try:
        label_volume, branches, spacing = test_geodesic_voronoi(
            input_path=input_path,
            output_dir=None,  # 使用默认输出目录
            use_existing_segments=False,
        )
        print("\n✅ 测试成功完成！")
    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

