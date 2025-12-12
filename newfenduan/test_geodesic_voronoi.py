#!/usr/bin/env python3
"""
测试脚本：演示如何使用 Geodesic Voronoi Segmentation 算法

这个脚本展示了如何：
1. 从现有的 segment_vessels.py 输出构建 Branch 对象
2. 调用 geodesic_voronoi_segmentation 进行分割
3. 保存结果
"""

from pathlib import Path
import numpy as np
import json
from typing import List, Tuple

from geodesic_voronoi_segmentation import (
    Branch,
    geodesic_voronoi_segmentation_with_postprocessing,
)


def load_segment_graph_from_json(json_path: Path) -> Tuple[List[Branch], np.ndarray, Tuple[float, float, float]]:
    """
    从 segment_vessels.py 输出的 JSON 文件加载分段图，转换为 Branch 对象列表。
    
    Args:
        json_path: segments.json 文件路径
        
    Returns:
        (branches, shape, spacing)
    """
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    branches: List[Branch] = []
    
    # 从 segments 数据构建 Branch 对象
    for seg in data.get('segments', []):
        seg_id = seg['id']
        centerline_vox = seg.get('centerline_voxels', [])
        
        if len(centerline_vox) == 0:
            continue
        
        # 转换为 numpy 数组 (N, 3)
        centerline = np.array(centerline_vox, dtype=float)
        
        # 获取半径（如果有的话）
        # 注意：segments.json 可能不包含每个点的半径，这里使用平均半径
        mean_radius = seg.get('mean_radius_mm', 1.0)
        radius = np.full(len(centerline), mean_radius)
        
        # 获取父分支 ID（如果有的话）
        parent_id = seg.get('parent_id', None)
        
        branch = Branch(
            id=seg_id,
            centerline=centerline,
            radius=radius,
            parent_id=parent_id,
        )
        branches.append(branch)
    
    # 从 JSON 中获取 shape 和 spacing（如果存在）
    # 否则需要从其他地方获取
    shape = None  # 需要从 mask 文件获取
    spacing = (1.0, 1.0, 1.0)  # 默认值，需要从 mask 文件获取
    
    return branches, shape, spacing


def create_branches_from_segment_graph(
    segment_graph,
    spacing: Tuple[float, float, float],
) -> List[Branch]:
    """
    从 segment_vessels.py 的 SegmentGraph 对象创建 Branch 列表。
    
    Args:
        segment_graph: SegmentGraph 对象
        spacing: 体素间距 (sz, sy, sx) in mm
        
    Returns:
        Branch 对象列表
    """
    branches: List[Branch] = []
    
    for seg_id, segment in segment_graph.segments.items():
        if len(segment.centerline_voxels) == 0:
            continue
        
        # 转换为 numpy 数组 (N, 3)
        centerline = np.array(segment.centerline_voxels, dtype=float)
        
        # 使用平均半径（因为 SegmentMeta 只有 mean_radius_mm）
        # 如果需要更精确，可以从 distance_map 中获取每个点的半径
        mean_radius = segment.mean_radius_mm
        radius = np.full(len(centerline), mean_radius)
        
        # 获取父分支 ID（需要从 graph 中推断）
        parent_id = None
        # 这里可以根据需要实现父分支推断逻辑
        
        branch = Branch(
            id=seg_id,
            centerline=centerline,
            radius=radius,
            parent_id=parent_id,
        )
        branches.append(branch)
    
    return branches


def example_usage():
    """
    使用示例。
    """
    print("Geodesic Voronoi Segmentation 使用示例")
    print("=" * 50)
    
    # 示例 1: 手动创建 Branch 对象
    print("\n示例 1: 手动创建 Branch 对象")
    
    # 创建一个简单的分支
    branch1 = Branch(
        id=1,
        centerline=np.array([
            [10, 20, 30],
            [11, 21, 31],
            [12, 22, 32],
        ], dtype=float),
        radius=np.array([1.0, 1.1, 1.2]),
        parent_id=None,
    )
    
    branch2 = Branch(
        id=2,
        centerline=np.array([
            [12, 22, 32],
            [13, 23, 33],
            [14, 24, 34],
        ], dtype=float),
        radius=np.array([0.8, 0.9, 1.0]),
        parent_id=1,
    )
    
    branches = [branch1, branch2]
    
    # 创建一个简单的 vessel_mask
    vessel_mask = np.zeros((50, 50, 50), dtype=bool)
    # 在中心线周围创建一些体素
    for branch in branches:
        for point in branch.centerline:
            z, y, x = int(point[0]), int(point[1]), int(point[2])
            # 在点周围创建一个小球
            for dz in range(-2, 3):
                for dy in range(-2, 3):
                    for dx in range(-2, 3):
                        nz, ny, nx = z + dz, y + dy, x + dx
                        if 0 <= nz < 50 and 0 <= ny < 50 and 0 <= nx < 50:
                            if dz*dz + dy*dy + dx*dx <= 4:
                                vessel_mask[nz, ny, nx] = True
    
    spacing = (0.5, 0.5, 0.5)  # mm
    
    # 执行分割
    print("\n执行 Geodesic Voronoi 分割...")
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
    
    print(f"分割完成！标签范围: {np.min(label_volume)} - {np.max(label_volume)}")
    print(f"标签统计: {np.bincount(label_volume.flatten())}")
    
    # 示例 2: 从 segment_vessels.py 的输出加载
    print("\n示例 2: 从 segment_vessels.py 的输出加载")
    print("（需要先运行 segment_vessels.py 生成 segments.json）")
    
    # json_path = Path("path/to/seg_segments.json")
    # if json_path.exists():
    #     branches, shape, spacing = load_segment_graph_from_json(json_path)
    #     # 还需要加载 vessel_mask
    #     # vessel_mask = load_mask(...)
    #     # label_volume = geodesic_voronoi_segmentation_with_postprocessing(...)
    
    print("\n完成！")


if __name__ == "__main__":
    example_usage()




