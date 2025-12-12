#!/usr/bin/env python3
"""
Centerline-Constrained Geodesic Voronoi Segmentation

实现基于中心线的测地 Voronoi 分割算法，用于对 3D 血管体数据进行"以中心线分支为单位"的区域分割。

核心算法：
- 多源 Dijkstra / Fast Marching
- 代价函数：cost(v, e) = d_perp(v, centerline_e) / max(r_e, eps)^beta
- 所有分支同时作为多源种子，全局最优分配

作者：根据 newway.md 算法思路实现
"""

from __future__ import annotations

import argparse
import heapq
import math
import sys
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

try:
    import nibabel as nib
except ImportError:
    nib = None

try:
    import SimpleITK as sitk
except ImportError:
    sitk = None

try:
    from skimage.morphology import skeletonize_3d
except ImportError:
    skeletonize_3d = None


# 类型别名
Coordinate = Tuple[int, int, int]


@dataclass
class Branch:
    """血管分支数据结构"""
    id: int
    centerline: np.ndarray  # (N, 3) 体素坐标或世界坐标
    radius: np.ndarray      # (N,) 对应半径（mm）
    parent_id: Optional[int] = None


def distance_point_to_polyline(
    point: np.ndarray,
    polyline: np.ndarray,
    spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> Tuple[float, np.ndarray]:
    """
    计算点到折线的最小欧氏距离（mm）和最近点。
    
    时间复杂度：O(N)，其中 N 是折线的点数
    
    Args:
        point: 点坐标 (3,)
        polyline: 折线点集 (N, 3)
        spacing: 体素间距 (sz, sy, sx) in mm
        
    Returns:
        (最小距离（mm）, 最近点坐标)
    """
    if len(polyline) == 0:
        return float('inf'), point
    
    # 将体素坐标转换为物理坐标（mm）
    point_mm = point * np.array(spacing)
    polyline_mm = polyline * np.array(spacing)
    
    # 计算到所有点的距离
    if len(polyline) == 1:
        dist = np.linalg.norm(point_mm - polyline_mm[0])
        return dist, polyline[0]
    
    # 计算到所有线段的距离
    min_dist = float('inf')
    closest_point = polyline[0]
    
    for i in range(len(polyline) - 1):
        p0 = polyline_mm[i]
        p1 = polyline_mm[i + 1]
        
        # 线段方向向量
        seg_vec = p1 - p0
        seg_len = np.linalg.norm(seg_vec)
        
        if seg_len < 1e-6:
            # 退化线段，退化为点
            dist = np.linalg.norm(point_mm - p0)
            if dist < min_dist:
                min_dist = dist
                closest_point = polyline[i]
            continue
        
        # 点到线段的投影
        seg_dir = seg_vec / seg_len
        point_vec = point_mm - p0
        proj_len = np.dot(point_vec, seg_dir)
        
        # 限制在 [0, seg_len] 范围内
        proj_len = np.clip(proj_len, 0.0, seg_len)
        
        # 最近点（物理坐标）
        closest_mm = p0 + proj_len * seg_dir
        
        # 距离
        dist = np.linalg.norm(point_mm - closest_mm)
        
        if dist < min_dist:
            min_dist = dist
            # 将物理坐标转换回体素坐标
            t = proj_len / seg_len
            closest_point = polyline[i] + t * (polyline[i + 1] - polyline[i])
    
    return min_dist, closest_point


def get_neighbor_offsets(connectivity: int = 26) -> List[Tuple[Coordinate, float]]:
    """
    获取邻接偏移量和步长代价。
    
    时间复杂度：O(1)
    
    Args:
        connectivity: 6, 18, 或 26 邻接
        
    Returns:
        [(偏移量, 步长代价), ...]
    """
    offsets: List[Tuple[Coordinate, float]] = []
    
    for dz in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dz == dy == dx == 0:
                    continue
                
                # 6-邻接：仅面邻接
                if connectivity == 6:
                    if abs(dz) + abs(dy) + abs(dx) != 1:
                        continue
                
                # 18-邻接：面和边邻接
                elif connectivity == 18:
                    if abs(dz) + abs(dy) + abs(dx) > 2:
                        continue
                
                # 26-邻接：所有邻接（默认）
                # 计算步长代价（欧氏距离）
                step_cost = math.sqrt(dz * dz + dy * dy + dx * dx)
                offsets.append(((dz, dy, dx), step_cost))
    
    return offsets


def initialize_multi_source_heap(
    branches: List[Branch],
    vessel_mask: np.ndarray,
    spacing: Tuple[float, float, float],
    beta: float = 0.75,
    eps: float = 0.1,
) -> Tuple[List[Tuple[float, int, Coordinate]], np.ndarray, np.ndarray]:
    """
    初始化多源优先队列，将所有分支的中心线点作为种子。
    
    时间复杂度：O(B * N)，其中 B 是分支数，N 是每个分支的平均点数
    
    Args:
        branches: 分支列表
        vessel_mask: 血管 mask (Z, Y, X)
        spacing: 体素间距 (sz, sy, sx) in mm
        beta: 半径归一化指数，范围 [0.7, 1.0]
        eps: 防止除零的小值
        
    Returns:
        (初始堆, 距离图, 标签图)
    """
    shape = vessel_mask.shape
    cost_map = np.full(shape, float('inf'), dtype=np.float32)
    label_map = np.zeros(shape, dtype=np.int32)
    heap: List[Tuple[float, int, Coordinate]] = []
    
    # 为每个分支构建中心线的 KDTree（用于快速查找最近点）
    branch_kdtrees: List[Optional[cKDTree]] = []
    branch_radii: List[np.ndarray] = []
    
    for branch in branches:
        if len(branch.centerline) == 0:
            branch_kdtrees.append(None)
            branch_radii.append(np.array([]))
            continue
        
        # 构建 KDTree（使用体素坐标）
        branch_kdtrees.append(cKDTree(branch.centerline))
        branch_radii.append(branch.radius)
    
    # 遍历所有分支的中心线点，作为初始种子
    for branch_idx, branch in enumerate(branches):
        if len(branch.centerline) == 0:
            continue
        
        branch_id = branch.id
        centerline = branch.centerline
        radii = branch.radius
        
        for point_idx, centerline_point in enumerate(centerline):
            z, y, x = int(centerline_point[0]), int(centerline_point[1]), int(centerline_point[2])
            
            # 检查是否在 mask 内
            if not (0 <= z < shape[0] and 0 <= y < shape[1] and 0 <= x < shape[2]):
                continue
            if not vessel_mask[z, y, x]:
                continue
            
            # 获取该点的半径
            if point_idx < len(radii):
                r = max(float(radii[point_idx]), eps)
            else:
                r = max(float(radii[-1]) if len(radii) > 0 else eps, eps)
            
            # 计算初始代价：点到自身的法向距离为 0
            # cost = d_perp / (r^beta) = 0 / (r^beta) = 0
            initial_cost = 0.0
            
            # 如果该点还没有被分配，或者当前代价更小，则更新
            if initial_cost < cost_map[z, y, x]:
                cost_map[z, y, x] = initial_cost
                label_map[z, y, x] = branch_id
                heapq.heappush(heap, (initial_cost, branch_id, (z, y, x)))
    
    return heap, cost_map, label_map


def compute_branch_geodesic_distance_maps(
    vessel_mask: np.ndarray,
    branches: List[Branch],
    spacing: Tuple[float, float, float],
    connectivity: int = 26,
    max_geodesic_distance_mm: float = 50.0,
    use_local_roi: bool = True,
    roi_margin_factor: float = 2.0,
) -> Dict[int, np.ndarray]:
    """
    为每个分支计算测地距离图（从种子点的最短路径距离）。
    
    优化：只计算局部ROI内的测地距离，而不是整个mask，大幅减少内存使用。
    使用 BFS 在 vessel_mask 内从种子点传播，计算每个体素到种子点的测地距离（mm）。
    这样可以防止距离很近但拓扑上很远（沿血管绕了一圈）的分支被错误合并。
    
    Args:
        vessel_mask: 血管 mask (Z, Y, X) bool
        branches: 分支列表
        spacing: 体素间距 (sz, sy, sx) in mm
        connectivity: 邻接类型（6/18/26）
        max_geodesic_distance_mm: 最大测地距离（mm），超过此距离的体素不在该分支的影响范围内
        use_local_roi: 是否只计算局部ROI（大幅减少内存，推荐True）
        roi_margin_factor: ROI扩展系数，ROI = bounding_box + margin_factor * max_geodesic_distance_mm
        
    Returns:
        字典：branch_id -> 测地距离图 (float array, 单位 mm，inf 表示不可达或超过最大距离)
    """
    shape = vessel_mask.shape   
    branch_distance_maps: Dict[int, np.ndarray] = {}
    
    print(f"   计算每个分支的测地距离图（最大距离={max_geodesic_distance_mm}mm, 局部ROI={use_local_roi}）...")
    
    # 获取邻接偏移量及其物理距离
    neighbor_offsets_with_dist: List[Tuple[Tuple[int, int, int], float]] = []
    for dz in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dz == dy == dx == 0:
                    continue
                if connectivity == 6 and abs(dz) + abs(dy) + abs(dx) != 1:
                    continue
                if connectivity == 18 and abs(dz) + abs(dy) + abs(dx) > 2:
                    continue
                # 计算物理距离
                dist_mm = math.sqrt(
                    (dz * spacing[0]) ** 2 + 
                    (dy * spacing[1]) ** 2 + 
                    (dx * spacing[2]) ** 2
                )
                neighbor_offsets_with_dist.append(((dz, dy, dx), dist_mm))
    
    for branch_idx, branch in enumerate(branches):
        if len(branch.centerline) == 0:
            continue
        
        branch_id = branch.id
        centerline = branch.centerline
        
        # 创建该分支的种子点列表
        seed_coords: List[Coordinate] = []
        
        for point in centerline:
            z, y, x = int(point[0]), int(point[1]), int(point[2])
            if (0 <= z < shape[0] and 0 <= y < shape[1] and 0 <= x < shape[2]):
                if vessel_mask[z, y, x]:
                    seed_coords.append((z, y, x))
        
        if len(seed_coords) == 0:
            branch_distance_maps[branch_id] = np.full(shape, float('inf'), dtype=np.float32)
            continue
        
        # 优化：只计算局部ROI内的测地距离
        if use_local_roi:
            # 计算分支的bounding box
            z_coords = [c[0] for c in seed_coords]
            y_coords = [c[1] for c in seed_coords]
            x_coords = [c[2] for c in seed_coords]
            
            z_min, z_max = int(min(z_coords)), int(max(z_coords))
            y_min, y_max = int(min(y_coords)), int(max(y_coords))
            x_min, x_max = int(min(x_coords)), int(max(x_coords))
            
            # 扩展ROI：添加margin（基于最大测地距离）
            margin_vox = int(np.ceil(roi_margin_factor * max_geodesic_distance_mm / np.mean(spacing)))
            
            z_min_roi = max(0, z_min - margin_vox)
            z_max_roi = min(shape[0], z_max + margin_vox)
            y_min_roi = max(0, y_min - margin_vox)
            y_max_roi = min(shape[1], y_max + margin_vox)
            x_min_roi = max(0, x_min - margin_vox)
            x_max_roi = min(shape[2], x_max + margin_vox)
            
            # 创建局部ROI的mask
            roi_mask = np.zeros(shape, dtype=bool)
            roi_mask[z_min_roi:z_max_roi, y_min_roi:y_max_roi, x_min_roi:x_max_roi] = True
            
            # 创建局部ROI的距离图（只存储ROI内的值）
            distance_map = np.full(shape, float('inf'), dtype=np.float32)
            visited = set()
            queue = deque()
            
            # 初始化种子点（只考虑在ROI内的）
            for coord in seed_coords:
                z, y, x = coord
                if roi_mask[z, y, x] and vessel_mask[z, y, x]:
                    distance_map[z, y, x] = 0.0
                    visited.add(coord)
                    queue.append((coord, 0.0))
            
            # BFS传播（只在ROI内）
            while queue:
                (z, y, x), current_dist = queue.popleft()
                
                # 如果已经超过最大距离，停止传播
                if current_dist > max_geodesic_distance_mm:
                    continue
                
                for (dz, dy, dx), step_dist_mm in neighbor_offsets_with_dist:
                    nz, ny, nx = z + dz, y + dy, x + dx
                    coord = (nz, ny, nx)
                    new_dist = current_dist + step_dist_mm
                    
                    if not (0 <= nz < shape[0] and 0 <= ny < shape[1] and 0 <= nx < shape[2]):
                        continue
                    if not vessel_mask[nz, ny, nx]:
                        continue
                    if not roi_mask[nz, ny, nx]:  # 只在ROI内传播
                        continue
                    if new_dist > max_geodesic_distance_mm:
                        continue
                    if new_dist >= distance_map[nz, ny, nx]:
                        continue  # 已经有更短的路径
                    
                    distance_map[nz, ny, nx] = new_dist
                    if coord not in visited:
                        visited.add(coord)
                        queue.append((coord, new_dist))
            
            branch_distance_maps[branch_id] = distance_map
        else:
            # 原始方法：计算整个mask的测地距离（内存消耗大）
            distance_map = np.full(shape, float('inf'), dtype=np.float32)
            visited = set(seed_coords)
            queue = deque([(coord, 0.0) for coord in seed_coords])  # (coord, distance_mm)
            
            # 初始化种子点距离为 0
            for z, y, x in seed_coords:
                distance_map[z, y, x] = 0.0
            
            while queue:
                (z, y, x), current_dist = queue.popleft()
                
                # 如果已经超过最大距离，停止传播
                if current_dist > max_geodesic_distance_mm:
                    continue
                
                for (dz, dy, dx), step_dist_mm in neighbor_offsets_with_dist:
                    nz, ny, nx = z + dz, y + dy, x + dx
                    coord = (nz, ny, nx)
                    new_dist = current_dist + step_dist_mm
                    
                    if not (0 <= nz < shape[0] and 0 <= ny < shape[1] and 0 <= nx < shape[2]):
                        continue
                    if not vessel_mask[nz, ny, nx]:
                        continue
                    if new_dist > max_geodesic_distance_mm:
                        continue
                    if new_dist >= distance_map[nz, ny, nx]:
                        continue  # 已经有更短的路径
                    
                    distance_map[nz, ny, nx] = new_dist
                    if coord not in visited:
                        visited.add(coord)
                        queue.append((coord, new_dist))
            
            branch_distance_maps[branch_id] = distance_map
        
        # 进度输出（每50个分支输出一次）
        if (branch_idx + 1) % 50 == 0:
            print(f"     已计算 {branch_idx + 1}/{len(branches)} 个分支...")
    
    print(f"   计算了 {len(branch_distance_maps)} 个分支的测地距离图")
    return branch_distance_maps


def compute_branch_connected_components(
    vessel_mask: np.ndarray,
    branches: List[Branch],
    connectivity: int = 26,
) -> Dict[int, np.ndarray]:
    """
    为每个分支计算连通域（从种子点可达的区域）。
    
    使用 BFS 在 vessel_mask 内从种子点传播，标记每个分支可达的连通域。
    这样可以防止不连通的血管被错误地分配为同一个标签。
    
    Args:
        vessel_mask: 血管 mask (Z, Y, X) bool
        branches: 分支列表
        connectivity: 邻接类型（6/18/26）
        
    Returns:
        字典：branch_id -> 连通域 mask (bool array)
    """
    from scipy import ndimage
    
    shape = vessel_mask.shape
    branch_components: Dict[int, np.ndarray] = {}
    
    print("   计算每个分支的连通域...")
    
    for branch_idx, branch in enumerate(branches):
        if len(branch.centerline) == 0:
            continue
        
        branch_id = branch.id
        centerline = branch.centerline
        
        # 创建该分支的种子 mask
        seed_mask = np.zeros(shape, dtype=bool)
        seed_coords: List[Coordinate] = []
        
        for point in centerline:
            z, y, x = int(point[0]), int(point[1]), int(point[2])
            if (0 <= z < shape[0] and 0 <= y < shape[1] and 0 <= x < shape[2]):
                if vessel_mask[z, y, x]:
                    seed_mask[z, y, x] = True
                    seed_coords.append((z, y, x))
        
        if len(seed_coords) == 0:
            branch_components[branch_id] = np.zeros(shape, dtype=bool)
            continue
        
        # 使用 BFS 在 vessel_mask 内从种子点传播
        reachable_mask = np.zeros(shape, dtype=bool)
        visited = set(seed_coords)
        queue = deque(seed_coords)
        
        # 获取邻接偏移量
        neighbor_offsets = []
        for dz in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dz == dy == dx == 0:
                        continue
                    if connectivity == 6 and abs(dz) + abs(dy) + abs(dx) != 1:
                        continue
                    if connectivity == 18 and abs(dz) + abs(dy) + abs(dx) > 2:
                        continue
                    neighbor_offsets.append((dz, dy, dx))
        
        while queue:
            z, y, x = queue.popleft()
            reachable_mask[z, y, x] = True
            
            for dz, dy, dx in neighbor_offsets:
                nz, ny, nx = z + dz, y + dy, x + dx
                coord = (nz, ny, nx)
                
                if not (0 <= nz < shape[0] and 0 <= ny < shape[1] and 0 <= nx < shape[2]):
                    continue
                if not vessel_mask[nz, ny, nx]:
                    continue
                if coord in visited:
                    continue
                
                visited.add(coord)
                queue.append(coord)
        
        branch_components[branch_id] = reachable_mask
    
    print(f"   计算了 {len(branch_components)} 个分支的连通域")
    return branch_components


def geodesic_voronoi_segmentation(
    vessel_mask: np.ndarray,
    branches: List[Branch],
    spacing: Tuple[float, float, float],
    beta: float = 0.85,
    eps: float = 0.1,
    connectivity: int = 26,
    enforce_connectivity: bool = True,
    use_parent_child_dominance: bool = True,
    use_radius_adaptive_beta: bool = True,
    use_geometric_splitting: bool = True,
    use_curve_level_candidates: bool = False,  # 默认禁用，性能优化
    use_trunk_protection: bool = True,
    trunk_radius_threshold_mm: float = 3.0,
    trunk_dominance_factor: float = 1.5,
    parent_child_distance_threshold_mm: float = 2.0,
) -> np.ndarray:
    """
    基于中心线约束的测地 Voronoi 分割主函数。
    
    算法流程（Fast Marching 风格）：
    1. 将所有分支的中心线点作为多源种子，初始化优先队列
    2. 使用 Fast Marching / 多源 Dijkstra 从所有种子同时传播
    3. 对每个体素，计算到各分支中心线的法向距离，使用归一化代价函数
    4. 每个体素分配给代价最小的分支
    
    关键：代价函数 cost(v, e) = d_perp(v, centerline_e) / max(r_e, eps)^beta
    - d_perp: 体素到中心线折线的最小欧氏距离（mm）
    - r_e: 就近中心线点的半径（mm）
    - beta: 归一化指数，范围 [0.7, 1.0]
    
    时间复杂度：
    - 初始化：O(B * N)，B 是分支数，N 是每个分支的平均点数
    - Fast Marching：O(V * log(V))，V 是 mask 内体素数
    - 代价计算：O(B * log(N))，每个体素需要查询所有分支的 KDTree
    
    总复杂度：O(V * log(V) + V * B * log(N))
    
    Args:
        vessel_mask: 血管 mask (Z, Y, X), bool 或 {0,1}
        branches: 分支列表，每个分支包含 centerline 和 radius
        spacing: 体素间距 (sz, sy, sx) in mm
        beta: 半径归一化指数，范围 [0.7, 1.0]，默认 0.85
        eps: 防止除零的小值，默认 0.1 mm
        connectivity: 邻接类型，6/18/26，默认 26
        enforce_connectivity: 是否强制连通性约束（防止不连通的血管被合并）
        
    Returns:
        label_volume: (Z, Y, X) int32，0=背景，i=branch.id
    """
    shape = vessel_mask.shape
    
    # 参数验证
    if beta < 0.7 or beta > 1.0:
        raise ValueError(f"beta must be in [0.7, 1.0], got {beta}")
    if connectivity not in (6, 18, 26):
        raise ValueError(f"connectivity must be 6, 18, or 26, got {connectivity}")
    
    # 推断父子关系（如果启用 parent-child dominance）
    if use_parent_child_dominance:
        print("   推断分支父子关系...")
        parent_map = infer_parent_child_relationships(branches, spacing)
        print(f"   推断出 {sum(1 for p in parent_map.values() if p is not None)} 个子分支")
    else:
        parent_map = {b.id: b.parent_id for b in branches}
    
    # 优化1：构建全局中心线点 KDTree（用于候选分支裁剪）
    # 将所有中心线点及其所属分支ID存储，用于快速查找候选分支
    all_centerline_points: List[np.ndarray] = []
    point_to_branch: List[int] = []  # 每个点对应的分支ID
    
    branch_kdtrees: List[Optional[cKDTree]] = []
    branch_radii: List[np.ndarray] = []
    branch_centerlines: List[np.ndarray] = []
    branch_max_radii: List[float] = []  # 每个分支的最大半径（用于优化2）
    branch_bboxes: List[Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]]] = []  # 用于优化3
    
    for branch in branches:
        if len(branch.centerline) == 0:
            branch_kdtrees.append(None)
            branch_radii.append(np.array([]))
            branch_centerlines.append(np.array([]))
            branch_max_radii.append(0.0)
            branch_bboxes.append(((0, 0), (0, 0), (0, 0)))
            continue
        
        # 构建分支的 KDTree
        branch_kdtrees.append(cKDTree(branch.centerline))
        branch_radii.append(branch.radius)
        branch_centerlines.append(branch.centerline)
        branch_max_radii.append(float(np.max(branch.radius)))
        
        # 计算分支的 bounding box（用于优化3）
        centerline = branch.centerline
        z_min, z_max = int(np.min(centerline[:, 0])), int(np.max(centerline[:, 0]))
        y_min, y_max = int(np.min(centerline[:, 1])), int(np.max(centerline[:, 1]))
        x_min, x_max = int(np.min(centerline[:, 2])), int(np.max(centerline[:, 2]))
        branch_bboxes.append(((z_min, z_max), (y_min, y_max), (x_min, x_max)))
        
        # 收集所有中心线点及其分支ID
        for point in branch.centerline:
            all_centerline_points.append(point)
            point_to_branch.append(branch.id)
    
    # 构建全局 KDTree（用于快速查找候选分支）
    if len(all_centerline_points) > 0:
        global_centerline_kdtree = cKDTree(np.array(all_centerline_points))
        point_to_branch_array = np.array(point_to_branch, dtype=np.int32)
    else:
        global_centerline_kdtree = None
        point_to_branch_array = np.array([], dtype=np.int32)
    
    # 计算距离变换（用于优化2）
    print("   计算距离变换（用于优化）...")
    distance_map = ndimage.distance_transform_edt(vessel_mask, sampling=spacing)
    
    # 计算每个分支的测地距离图（用于防止拓扑上很远但空间上很近的分支被错误合并）
    branch_geodesic_distances: Dict[int, np.ndarray] = {}
    if enforce_connectivity:
        # 使用测地距离而不是连通域，这样可以处理"沿血管绕了一圈"的情况
        max_geodesic_distance_mm = 30.0  # 最大测地距离阈值（mm，降低以减小计算量）
        branch_geodesic_distances = compute_branch_geodesic_distance_maps(
            vessel_mask, branches, spacing, connectivity, max_geodesic_distance_mm,
            use_local_roi=True,  # 启用局部ROI优化，大幅减少内存使用
            roi_margin_factor=1.5,  # ROI扩展系数（降低以减小计算量）
        )
    
    # 初始化：计算所有 mask 内体素到所有分支的代价
    # 使用 Fast Marching 思想：从种子点开始，逐步向外传播
    cost_map = np.full(shape, float('inf'), dtype=np.float32)
    label_map = np.zeros(shape, dtype=np.int32)
    heap: List[Tuple[float, int, Coordinate]] = []
    
    # 优化3：只在分支的局部 ROI 内设置种子
    print("   初始化种子点（局部ROI优化）...")
    alpha = 3.0  # 用于优化2的系数（降低以减小ROI，提高性能）
    
    for branch_idx, branch in enumerate(branches):
        if len(branch.centerline) == 0:
            continue
        
        branch_id = branch.id
        centerline = branch.centerline
        radii = branch.radius
        max_r = branch_max_radii[branch_idx]
        bbox = branch_bboxes[branch_idx]
        
        # 计算 ROI：bounding box + margin
        margin = int(np.ceil(alpha * max_r / np.mean(spacing)))  # margin 转换为体素单位
        (z_min, z_max), (y_min, y_max), (x_min, x_max) = bbox
        
        roi_z_min = max(0, z_min - margin)
        roi_z_max = min(shape[0], z_max + margin + 1)
        roi_y_min = max(0, y_min - margin)
        roi_y_max = min(shape[1], y_max + margin + 1)
        roi_x_min = max(0, x_min - margin)
        roi_x_max = min(shape[2], x_max + margin + 1)
        
        # 只在 ROI 内的中心线点设置种子
        for point_idx, centerline_point in enumerate(centerline):
            z, y, x = int(centerline_point[0]), int(centerline_point[1]), int(centerline_point[2])
            
            # 检查是否在 ROI 和 mask 内
            if not (roi_z_min <= z < roi_z_max and 
                    roi_y_min <= y < roi_y_max and 
                    roi_x_min <= x < roi_x_max):
                continue
            if not (0 <= z < shape[0] and 0 <= y < shape[1] and 0 <= x < shape[2]):
                continue
            if not vessel_mask[z, y, x]:
                continue
            
            # 种子点的代价：点到自身的法向距离为 0
            initial_cost = 0.0
            
            # 如果该点还没有被分配，或者当前代价更小，则更新
            if initial_cost < cost_map[z, y, x]:
                cost_map[z, y, x] = initial_cost
                label_map[z, y, x] = branch_id
                heapq.heappush(heap, (initial_cost, branch_id, (z, y, x)))
    
    # 获取邻接偏移量
    neighbor_offsets = get_neighbor_offsets(connectivity)
    
    # 已访问标记
    visited = np.zeros(shape, dtype=bool)
    
    # Fast Marching / 多源 Dijkstra 传播
    total_voxels = int(np.sum(vessel_mask))
    processed_voxels = 0
    last_progress = 0
    
    while heap:
        current_cost, current_label, (z, y, x) = heapq.heappop(heap)
        
        # 如果该点已经被更优路径访问过，跳过
        if visited[z, y, x]:
            continue
        
        # 标记为已访问
        visited[z, y, x] = True
        processed_voxels += 1
        
        # 显示进度（每处理 10% 显示一次）
        if total_voxels > 0:
            progress = int(100 * processed_voxels / total_voxels)
            if progress >= last_progress + 10:
                print(f"   进度: {progress}% ({processed_voxels}/{total_voxels})", end='\r')
                last_progress = progress
        
        # 遍历所有邻接体素
        for (dz, dy, dx), step_cost_vox in neighbor_offsets:
            nz, ny, nx = z + dz, y + dy, x + dx
            
            # 边界检查
            if not (0 <= nz < shape[0] and 0 <= ny < shape[1] and 0 <= nx < shape[2]):
                continue
            
            # 必须在 mask 内
            if not vessel_mask[nz, ny, nx]:
                continue
            
            # 如果已访问，跳过（Fast Marching 特性：每个点只访问一次）
            if visited[nz, ny, nx]:
                continue
            
            # 优化1+2+3：计算邻接体素到候选分支的代价，选择最小的
            # 关键：代价函数 cost(v, e) = d_perp(v, centerline_e) / max(r_e, eps)^beta
            neighbor_point = np.array([nz, ny, nx], dtype=float)
            best_cost = float('inf')
            best_label = 0
            
            # 测地距离约束：如果启用了连通性检查，确保传播只在测地距离范围内进行
            # 这是防止拓扑上很远但空间上很近（沿血管绕了一圈）的分支被错误合并的关键
            # 关键逻辑：如果从当前标签传播，邻接体素到当前标签种子点的测地距离必须在阈值内
            # 性能优化：只在必要时检查（当前标签存在且启用了连通性）
            skip_current_label_propagation = False
            if enforce_connectivity and current_label > 0 and current_label in branch_geodesic_distances:
                geodesic_dist = branch_geodesic_distances[current_label][nz, ny, nx]
                if geodesic_dist == float('inf') or geodesic_dist > 30.0:  # 超过最大测地距离（降低阈值）
                    # 邻接体素到当前标签种子点的测地距离太远，不允许从当前标签传播
                    skip_current_label_propagation = True
            
            # 优化4：使用曲线级别候选分支选择（而非点级别）
            # 性能优化：默认使用点级别，降低K值，添加空间局部性
            candidate_branch_ids: Set[int] = set()
            
            # 性能优化：优先考虑当前标签（空间局部性）
            if current_label > 0:
                candidate_branch_ids.add(current_label)
            
            if use_curve_level_candidates and global_centerline_kdtree is not None:
                # 曲线级别选择（较慢，但更准确）
                curve_candidates = find_curve_level_candidates(
                    neighbor_point, branches, global_centerline_kdtree, point_to_branch_array, max_curves=3  # 降低到3
                )
                candidate_branch_ids.update(curve_candidates)
            elif global_centerline_kdtree is not None:
                # 点级别选择（快速，性能优化：降低K值）
                K = 5  # 从15降到5，大幅减少查询开销
                distances_vox, indices = global_centerline_kdtree.query(neighbor_point, k=min(K, len(all_centerline_points)))
                
                if isinstance(indices, np.ndarray):
                    if indices.ndim == 0:
                        indices = [int(indices)]
                    else:
                        indices = indices.tolist()
                else:
                    indices = [int(indices)]
                
                for idx in indices:
                    if 0 <= idx < len(point_to_branch_array):
                        candidate_branch_ids.add(int(point_to_branch_array[idx]))
            else:
                # 如果没有全局KDTree，只考虑当前标签和少量相邻分支
                if current_label > 0:
                    candidate_branch_ids = {current_label}
                else:
                    candidate_branch_ids = {b.id for b in branches[:10]}  # 限制为前10个分支
            
            # 如果启用了连通性检查且当前标签不能传播，排除当前标签
            if skip_current_label_propagation:
                candidate_branch_ids = candidate_branch_ids - {current_label}
                if len(candidate_branch_ids) == 0:
                    continue
            
            # 优化2：使用距离变换和半径约束进一步过滤候选分支
            voxel_edt = float(distance_map[nz, ny, nx])  # 当前体素到边界的距离（mm）
            
            # 只对候选分支计算代价
            for branch_idx, branch in enumerate(branches):
                branch_id = branch.id
                
                # 跳过不在候选集中的分支
                if branch_id not in candidate_branch_ids:
                    continue
                
                # 测地距离检查（性能优化：只在非当前标签时检查，降低阈值）
                if enforce_connectivity and branch_id != current_label and branch_id in branch_geodesic_distances:
                    geodesic_dist = branch_geodesic_distances[branch_id][nz, ny, nx]
                    if geodesic_dist == float('inf') or geodesic_dist > 30.0:  # 降低阈值以匹配上面的值
                        continue
                
                # 优化2：如果体素到边界的距离远大于分支最大半径，跳过
                max_r = branch_max_radii[branch_idx]
                if voxel_edt > alpha * max_r:
                    continue
                
                kdtree = branch_kdtrees[branch_idx]
                if kdtree is None:
                    continue
                
                # 查询最近的中心线点索引和距离（体素单位）
                dist_vox, idx = kdtree.query(neighbor_point, k=1)
                
                # 获取对应的半径
                if idx < len(branch_radii[branch_idx]):
                    r = max(float(branch_radii[branch_idx][idx]), eps)
                else:
                    r = max(float(branch_radii[branch_idx][-1]) if len(branch_radii[branch_idx]) > 0 else eps, eps)
                
                # 计算到中心线的法向距离
                centerline = branch_centerlines[branch_idx]
                d_perp_mm = dist_vox * np.mean(spacing)  # 初始近似：使用 KDTree 距离
                
                # 性能优化：只在距离较近时计算精确距离（减少计算量）
                # 如果KDTree距离已经很大，跳过精确计算
                if dist_vox < 10.0 and len(centerline) > 1 and idx < len(centerline):
                    start_idx = max(0, idx - 1)
                    end_idx = min(len(centerline), idx + 2)
                    local_polyline = centerline[start_idx:end_idx]
                    if len(local_polyline) > 1:
                        d_perp_mm_precise, _ = distance_point_to_polyline(neighbor_point, local_polyline, spacing)
                        d_perp_mm = min(d_perp_mm, d_perp_mm_precise)
                
                # 优化2：多尺度 radius-aware Voronoi（radius-adaptive β）
                if use_radius_adaptive_beta:
                    beta_adaptive = compute_radius_adaptive_beta(r, beta_base=beta)
                else:
                    beta_adaptive = beta
                
                # 优化6：主干保护策略（大分支扩大Voronoi权重）
                dominance_factor = 1.0
                if use_trunk_protection and r >= trunk_radius_threshold_mm:
                    dominance_factor = 1.0 / trunk_dominance_factor  # 降低代价，更容易竞争
                
                # 优化1：Parent-child dominance rule
                if use_parent_child_dominance and current_label > 0:
                    current_parent = parent_map.get(current_label)
                    candidate_parent = parent_map.get(branch_id)
                    
                    # 如果当前标签是父分支，候选是子分支
                    if current_parent is None and candidate_parent == current_label:
                        # 父分支优先：子分支需要显著更近才能"切分"
                        if d_perp_mm > parent_child_distance_threshold_mm:
                            continue  # 距离不够近，不允许子分支切分
                        dominance_factor *= 1.2  # 子分支需要额外代价
                    
                    # 如果候选是父分支，当前是子分支
                    elif candidate_parent is None and current_parent == branch_id:
                        # 父分支优先：父分支更容易占据
                        dominance_factor *= 0.8  # 父分支降低代价
                
                # 优化3：分叉区域 geometric splitting plane（简化实现）
                # 注意：完整实现需要检测分叉点，这里简化处理
                
                # 计算代价：cost = d_perp / (r^beta) * dominance_factor
                cost = (d_perp_mm / (r ** beta_adaptive)) * dominance_factor
                
                # 为了使用 Fast Marching 传播，我们加上一个小的传播代价
                step_cost_mm = step_cost_vox * np.mean(spacing) * 0.1
                total_cost = cost + step_cost_mm
                
                if total_cost < best_cost:
                    best_cost = total_cost
                    best_label = branch_id
            
            # 如果找到更优路径，更新
            if best_cost < cost_map[nz, ny, nx]:
                cost_map[nz, ny, nx] = best_cost
                label_map[nz, ny, nx] = best_label
                heapq.heappush(heap, (best_cost, best_label, (nz, ny, nx)))
    
    if total_voxels > 0:
        print(f"   进度: 100% ({processed_voxels}/{total_voxels})")
    
    return label_map


def ensure_connectivity(
    label_volume: np.ndarray,
    vessel_mask: np.ndarray,
    min_component_size: int = 10,
) -> np.ndarray:
    """
    连通性检查：每个 label 仅保留最大连通域，小碎块自动合并给最近邻分支。
    
    时间复杂度：O(V)，其中 V 是 mask 内体素数
    
    Args:
        label_volume: 标签图 (Z, Y, X)
        vessel_mask: 血管 mask
        min_component_size: 最小连通域大小，小于此值的碎块会被合并
        
    Returns:
        处理后的标签图
    """
    from scipy import ndimage
    
    result = label_volume.copy()
    unique_labels = np.unique(label_volume[vessel_mask])
    unique_labels = unique_labels[unique_labels > 0]  # 排除背景
    
    for label in unique_labels:
        # 提取该 label 的 mask
        label_mask = (label_volume == label) & vessel_mask
        
        # 连通域分析
        labeled, num_components = ndimage.label(label_mask, structure=np.ones((3, 3, 3)))
        
        if num_components <= 1:
            continue
        
        # 找到最大连通域
        component_sizes = np.bincount(labeled.ravel())
        component_sizes[0] = 0  # 排除背景
        largest_component = np.argmax(component_sizes)
        
        # 处理小连通域
        for comp_id in range(1, num_components + 1):
            if comp_id == largest_component:
                continue
            
            comp_mask = (labeled == comp_id)
            comp_size = np.sum(comp_mask)
            
            if comp_size < min_component_size:
                # 小碎块：找到最近邻的 label
                comp_coords = np.argwhere(comp_mask)
                
                # 在 vessel_mask 内查找最近的已标记体素
                other_labels_mask = (label_volume > 0) & (label_volume != label) & vessel_mask
                if np.any(other_labels_mask):
                    other_coords = np.argwhere(other_labels_mask)
                    kdtree = cKDTree(other_coords)
                    _, indices = kdtree.query(comp_coords, k=1)
                    nearest_labels = label_volume[
                        other_coords[indices, 0],
                        other_coords[indices, 1],
                        other_coords[indices, 2],
                    ]
                    
                    # 使用最常见的最近邻 label
                    if len(nearest_labels) > 0:
                        merge_label = int(np.bincount(nearest_labels.astype(int)).argmax())
                        result[comp_mask] = merge_label
                else:
                    # 如果没有其他 label，合并到最大连通域
                    result[comp_mask] = label
    
    return result


def smooth_centerline_polyline(
    centerline: np.ndarray,
    window_size: int = 5,
) -> np.ndarray:
    """
    使用移动平均平滑中心线折线。
    
    Args:
        centerline: 中心线点集 (N, 3)
        window_size: 平滑窗口大小（必须是奇数）
        
    Returns:
        平滑后的中心线点集
    """
    if len(centerline) <= 2:
        return centerline
    
    # 确保窗口大小是奇数
    if window_size % 2 == 0:
        window_size += 1
    window_size = max(3, min(window_size, len(centerline)))
    half_window = window_size // 2
    
    smoothed = centerline.copy().astype(float)
    
    # 对中间点进行移动平均
    for i in range(half_window, len(centerline) - half_window):
        window = centerline[i - half_window:i + half_window + 1]
        smoothed[i] = np.mean(window, axis=0)
    
    # 边界点：使用较小的窗口
    for i in range(half_window):
        if i < len(centerline):
            window = centerline[:2 * i + 1]
            if len(window) > 0:
                smoothed[i] = np.mean(window, axis=0)
    
    for i in range(len(centerline) - half_window, len(centerline)):
        if i >= 0:
            window = centerline[2 * i - len(centerline) + 1:]
            if len(window) > 0:
                smoothed[i] = np.mean(window, axis=0)
    
    return smoothed


def filter_small_branches(
    branches: List[Branch],
    min_voxels: int = 20,
    min_length_mm: float = 2.0,
    spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> List[Branch]:
    """
    过滤掉体素过少或长度过短的分支。
    
    Args:
        branches: 分支列表
        min_voxels: 最小体素数（中心线点数）
        min_length_mm: 最小长度（mm）
        spacing: 体素间距
        
    Returns:
        过滤后的分支列表
    """
    filtered: List[Branch] = []
    
    for branch in branches:
        # 检查体素数
        if len(branch.centerline) < min_voxels:
            continue
        
        # 检查长度
        if len(branch.centerline) > 1:
            lengths = np.linalg.norm(
                np.diff(branch.centerline, axis=0) * np.array(spacing),
                axis=1
            )
            total_length = float(np.sum(lengths))
            if total_length < min_length_mm:
                continue
        
        filtered.append(branch)
    
    return filtered


def compute_branch_metrics(
    label_volume: np.ndarray,
    vessel_mask: np.ndarray,
    branches: List[Branch],
    spacing: Tuple[float, float, float],
) -> Dict[int, Dict[str, float]]:
    """计算每个分支的统计信息"""
    metrics = {}
    for branch in branches:
        branch_mask = (label_volume == branch.id) & vessel_mask
        n_voxels = int(np.sum(branch_mask))
        
        # 计算长度
        if len(branch.centerline) > 1:
            lengths = np.linalg.norm(np.diff(branch.centerline, axis=0) * spacing, axis=1)
            length_mm = float(np.sum(lengths))
        else:
            length_mm = 0.0
        
        # 平均半径
        mean_radius = float(np.mean(branch.radius))
        
        # 计算方向（从起点到终点）
        if len(branch.centerline) >= 2:
            start = branch.centerline[0]
            end = branch.centerline[-1]
            direction = (end - start) * np.array(spacing)
            direction_norm = np.linalg.norm(direction)
            if direction_norm > 1e-6:
                direction = direction / direction_norm
            else:
                direction = np.array([0.0, 0.0, 0.0])
        else:
            direction = np.array([0.0, 0.0, 0.0])
        
        metrics[branch.id] = {
            'n_voxels': n_voxels,
            'length_mm': length_mm,
            'mean_radius': mean_radius,
            'direction': direction,
            'start': branch.centerline[0] if len(branch.centerline) > 0 else None,
            'end': branch.centerline[-1] if len(branch.centerline) > 0 else None,
        }
    
    return metrics


def infer_parent_child_relationships(
    branches: List[Branch],
    spacing: Tuple[float, float, float],
    max_distance_mm: float = 5.0,
    radius_ratio_threshold: float = 0.7,
) -> Dict[int, Optional[int]]:
    """
    推断分支的父子关系。
    
    策略：
    1. 如果两个分支的端点距离很近
    2. 且一个分支的半径明显大于另一个（parent > child * radius_ratio_threshold）
    3. 则半径大的为父分支
    
    Args:
        branches: 分支列表
        spacing: 体素间距
        max_distance_mm: 最大端点距离（mm）
        radius_ratio_threshold: 半径比阈值（父分支半径 / 子分支半径）
        
    Returns:
        字典：branch_id -> parent_id (None 表示没有父分支)
    """
    parent_map: Dict[int, Optional[int]] = {b.id: None for b in branches}
    
    # 计算每个分支的平均半径和端点
    branch_info = {}
    for branch in branches:
        if len(branch.centerline) == 0:
            continue
        mean_radius = float(np.mean(branch.radius))
        start = branch.centerline[0]
        end = branch.centerline[-1]
        branch_info[branch.id] = {
            'mean_radius': mean_radius,
            'start': start,
            'end': end,
        }
    
    # 检查所有分支对
    for branch1 in branches:
        if branch1.id not in branch_info:
            continue
        info1 = branch_info[branch1.id]
        
        for branch2 in branches:
            if branch2.id == branch1.id or branch2.id not in branch_info:
                continue
            info2 = branch_info[branch2.id]
            
            # 计算端点距离
            dists = [
                np.linalg.norm((info1['start'] - info2['start']) * spacing),
                np.linalg.norm((info1['start'] - info2['end']) * spacing),
                np.linalg.norm((info1['end'] - info2['start']) * spacing),
                np.linalg.norm((info1['end'] - info2['end']) * spacing),
            ]
            min_dist = min(dists)
            
            if min_dist > max_distance_mm:
                continue
            
            # 判断父子关系：半径大的为父
            r1, r2 = info1['mean_radius'], info2['mean_radius']
            if r1 > r2 * radius_ratio_threshold:
                # branch1 可能是 branch2 的父分支
                if parent_map[branch2.id] is None or r1 > branch_info[parent_map[branch2.id]]['mean_radius']:
                    parent_map[branch2.id] = branch1.id
            elif r2 > r1 * radius_ratio_threshold:
                # branch2 可能是 branch1 的父分支
                if parent_map[branch1.id] is None or r2 > branch_info[parent_map[branch1.id]]['mean_radius']:
                    parent_map[branch1.id] = branch2.id
    
    # 更新分支的 parent_id
    for branch in branches:
        if branch.id in parent_map:
            branch.parent_id = parent_map[branch.id]
    
    return parent_map


def compute_radius_adaptive_beta(
    radius_mm: float,
    beta_base: float = 0.85,
    beta_min: float = 0.7,
    beta_max: float = 1.0,
    radius_threshold_mm: float = 2.0,
) -> float:
    """
    根据半径自适应调整 beta 值。
    
    策略：
    - 粗血管（radius > threshold）：使用较小的 beta（低归一化，更容易竞争）
    - 细血管（radius < threshold）：使用较大的 beta（高归一化，需要更近才能竞争）
    
    Args:
        radius_mm: 分支半径（mm）
        beta_base: 基础 beta 值
        beta_min: 最小 beta 值
        beta_max: 最大 beta 值
        radius_threshold_mm: 半径阈值（mm）
        
    Returns:
        自适应 beta 值
    """
    if radius_mm >= radius_threshold_mm:
        # 粗血管：beta 较小（接近 beta_min）
        ratio = min(1.0, (radius_mm - radius_threshold_mm) / radius_threshold_mm)
        beta = beta_min + (beta_base - beta_min) * (1.0 - ratio * 0.5)
    else:
        # 细血管：beta 较大（接近 beta_max）
        ratio = min(1.0, radius_mm / radius_threshold_mm)
        beta = beta_base + (beta_max - beta_base) * (1.0 - ratio)
    
    return np.clip(beta, beta_min, beta_max)


def compute_bifurcation_splitting_plane(
    branch1_centerline: np.ndarray,
    branch2_centerline: np.ndarray,
    junction_point: np.ndarray,
    spacing: Tuple[float, float, float],
) -> Tuple[np.ndarray, float]:
    """
    计算两个分支在分叉处的几何切割面。
    
    策略：
    1. 计算两个分支在分叉点附近的方向向量
    2. 计算两个方向向量的角平分线
    3. 切割面垂直于角平分线
    
    Args:
        branch1_centerline: 分支1的中心线
        branch2_centerline: 分支2的中心线
        junction_point: 分叉点坐标
        spacing: 体素间距
        
    Returns:
        (切割面法向量, 切割面偏移)
    """
    # 计算分支1在分叉点附近的方向
    if len(branch1_centerline) >= 2:
        # 找到最接近分叉点的点
        dists1 = np.linalg.norm((branch1_centerline - junction_point) * spacing, axis=1)
        idx1 = np.argmin(dists1)
        if idx1 < len(branch1_centerline) - 1:
            dir1 = (branch1_centerline[idx1 + 1] - branch1_centerline[idx1]) * spacing
        else:
            dir1 = (branch1_centerline[idx1] - branch1_centerline[idx1 - 1]) * spacing
        dir1 = dir1 / (np.linalg.norm(dir1) + 1e-6)
    else:
        dir1 = np.array([1.0, 0.0, 0.0])
    
    # 计算分支2在分叉点附近的方向
    if len(branch2_centerline) >= 2:
        dists2 = np.linalg.norm((branch2_centerline - junction_point) * spacing, axis=1)
        idx2 = np.argmin(dists2)
        if idx2 < len(branch2_centerline) - 1:
            dir2 = (branch2_centerline[idx2 + 1] - branch2_centerline[idx2]) * spacing
        else:
            dir2 = (branch2_centerline[idx2] - branch2_centerline[idx2 - 1]) * spacing
        dir2 = dir2 / (np.linalg.norm(dir2) + 1e-6)
    else:
        dir2 = np.array([1.0, 0.0, 0.0])
    
    # 计算角平分线方向
    bisector = (dir1 + dir2) / (np.linalg.norm(dir1 + dir2) + 1e-6)
    
    # 切割面法向量：垂直于角平分线，指向两个分支的分离方向
    # 简化：使用两个方向向量的叉积
    normal = np.cross(dir1, dir2)
    normal_norm = np.linalg.norm(normal)
    if normal_norm < 1e-6:
        # 如果两个方向平行，使用垂直方向
        normal = np.array([0.0, 0.0, 1.0])
    else:
        normal = normal / normal_norm
    
    # 切割面偏移（通过分叉点）
    offset = np.dot(normal, junction_point * spacing)
    
    return normal, offset


def find_curve_level_candidates(
    voxel_point: np.ndarray,
    branches: List[Branch],
    global_centerline_kdtree: Optional[cKDTree],
    point_to_branch_array: np.ndarray,
    max_curves: int = 5,
) -> Set[int]:
    """
    基于曲线级别（而非点级别）查找候选分支。
    
    策略：
    1. 使用 KDTree 查找最近的点
    2. 按分支ID分组，统计每个分支的最短距离
    3. 选择距离最近的 L 条分支（曲线）
    
    Args:
        voxel_point: 体素坐标
        branches: 分支列表
        global_centerline_kdtree: 全局中心线点 KDTree
        point_to_branch_array: 点对应的分支ID数组
        max_curves: 最大候选曲线数
        
    Returns:
        候选分支ID集合
    """
    if global_centerline_kdtree is None or len(point_to_branch_array) == 0:
        return {b.id for b in branches}
    
    # 查询更多的点（例如 50 个），然后按分支分组
    K_points = min(50, len(point_to_branch_array))
    distances, indices = global_centerline_kdtree.query(voxel_point, k=K_points)
    
    if isinstance(indices, np.ndarray):
        if indices.ndim == 0:
            indices = [int(indices)]
        else:
            indices = indices.tolist()
    else:
        indices = [int(indices)]
    
    # 按分支ID分组，记录每个分支的最短距离
    branch_distances: Dict[int, float] = {}
    for idx in indices:
        if 0 <= idx < len(point_to_branch_array):
            branch_id = int(point_to_branch_array[idx])
            dist = float(distances) if not isinstance(distances, np.ndarray) else float(distances[min(idx, len(distances) - 1)])
            if branch_id not in branch_distances or dist < branch_distances[branch_id]:
                branch_distances[branch_id] = dist
    
    # 选择距离最近的 L 条分支
    sorted_branches = sorted(branch_distances.items(), key=lambda x: x[1])
    candidate_ids = {bid for bid, _ in sorted_branches[:max_curves]}
    
    return candidate_ids


def find_adjacent_branches(
    branch_id: int,
    branches: List[Branch],
    metrics: Dict[int, Dict[str, float]],
    spacing: Tuple[float, float, float],
    max_distance_mm: float = 3.0,
) -> List[Tuple[int, float, float]]:
    """找到与给定分支相邻的分支（基于端点距离和方向相似性）"""
    if branch_id not in metrics:
        return []
    
    current_metric = metrics[branch_id]
    current_start = current_metric['start']
    current_end = current_metric['end']
    current_dir = current_metric['direction']
    
    if current_start is None or current_end is None:
        return []
    
    candidates: List[Tuple[int, float, float]] = []  # (branch_id, distance, angle)
    
    for other_branch in branches:
        if other_branch.id == branch_id:
            continue
        
        if other_branch.id not in metrics:
            continue
        
        other_metric = metrics[other_branch.id]
        other_start = other_metric['start']
        other_end = other_metric['end']
        other_dir = other_metric['direction']
        
        if other_start is None or other_end is None:
            continue
        
        # 计算端点距离
        dist_start_start = np.linalg.norm((current_start - other_start) * spacing)
        dist_start_end = np.linalg.norm((current_start - other_end) * spacing)
        dist_end_start = np.linalg.norm((current_end - other_start) * spacing)
        dist_end_end = np.linalg.norm((current_end - other_end) * spacing)
        
        min_dist = min(dist_start_start, dist_start_end, dist_end_start, dist_end_end)
        
        if min_dist > max_distance_mm:
            continue
        
        # 计算方向角度
        if np.linalg.norm(current_dir) > 1e-6 and np.linalg.norm(other_dir) > 1e-6:
            cos_angle = np.clip(np.dot(current_dir, other_dir), -1.0, 1.0)
            angle = math.degrees(math.acos(cos_angle))
        else:
            angle = 0.0
        
        candidates.append((other_branch.id, min_dist, angle))
    
    return candidates


def merge_sibling_branches(
    label_volume: np.ndarray,
    vessel_mask: np.ndarray,
    branches: List[Branch],
    spacing: Tuple[float, float, float],
    radius_threshold_mm: float = 1.5,
    angle_threshold_deg: float = 45.0,
    max_distance_mm: float = 5.0,
) -> Tuple[np.ndarray, List[Branch]]:
    """
    合并远端过度分裂的 sibling branches（优化5）。
    
    策略：
    1. 找到半径 < threshold 且角度 < θ 的相邻分支
    2. 如果它们共享同一个父分支，合并它们
    
    Args:
        label_volume: 当前标签图
        vessel_mask: 血管 mask
        branches: 分支列表
        spacing: 体素间距
        radius_threshold_mm: 半径阈值（mm）
        angle_threshold_deg: 角度阈值（度）
        max_distance_mm: 最大端点距离（mm）
        
    Returns:
        (更新后的标签图, 更新后的分支列表)
    """
    print("   合并远端过度分裂的 sibling branches...")
    
    # 计算分支统计信息
    metrics = compute_branch_metrics(label_volume, vessel_mask, branches, spacing)
    
    # 构建父分支到子分支的映射
    parent_to_children: Dict[int, List[int]] = {}
    for branch in branches:
        if branch.parent_id is not None:
            if branch.parent_id not in parent_to_children:
                parent_to_children[branch.parent_id] = []
            parent_to_children[branch.parent_id].append(branch.id)
    
    updated_labels = label_volume.copy()
    branch_id_map: Dict[int, int] = {b.id: b.id for b in branches}
    merged_count = 0
    
    # 对每个父分支，检查其子分支是否可以合并
    for parent_id, child_ids in parent_to_children.items():
        if len(child_ids) < 2:
            continue
        
        # 找到半径 < threshold 的子分支
        small_children = [
            cid for cid in child_ids
            if cid in metrics and metrics[cid]['mean_radius'] < radius_threshold_mm
        ]
        
        if len(small_children) < 2:
            continue
        
        # 检查这些子分支是否可以合并（角度和距离）
        for i, cid1 in enumerate(small_children):
            if branch_id_map[cid1] != cid1:  # 已经合并
                continue
            
            for cid2 in small_children[i+1:]:
                if branch_id_map[cid2] != cid2:  # 已经合并
                    continue
                
                # 计算端点距离
                info1 = metrics[cid1]
                info2 = metrics[cid2]
                
                if info1['start'] is None or info1['end'] is None:
                    continue
                if info2['start'] is None or info2['end'] is None:
                    continue
                
                dists = [
                    np.linalg.norm((info1['start'] - info2['start']) * spacing),
                    np.linalg.norm((info1['start'] - info2['end']) * spacing),
                    np.linalg.norm((info1['end'] - info2['start']) * spacing),
                    np.linalg.norm((info1['end'] - info2['end']) * spacing),
                ]
                min_dist = min(dists)
                
                if min_dist > max_distance_mm:
                    continue
                
                # 计算角度
                dir1 = info1['direction']
                dir2 = info2['direction']
                if np.linalg.norm(dir1) > 1e-6 and np.linalg.norm(dir2) > 1e-6:
                    cos_angle = np.clip(np.dot(dir1, dir2), -1.0, 1.0)
                    angle = math.degrees(math.acos(cos_angle))
                else:
                    angle = 0.0
                
                if angle < angle_threshold_deg:
                    # 合并：选择半径较大的作为目标
                    if metrics[cid1]['mean_radius'] >= metrics[cid2]['mean_radius']:
                        target_id = cid1
                        source_id = cid2
                    else:
                        target_id = cid2
                        source_id = cid1
                    
                    updated_labels[updated_labels == source_id] = target_id
                    branch_id_map[source_id] = target_id
                    merged_count += 1
    
    print(f"   合并了 {merged_count} 个 sibling branches")
    
    # 更新分支列表
    remaining_branch_ids = set(branch_id_map.values())
    updated_branches = [b for b in branches if b.id in remaining_branch_ids]
    
    # 重新分配分支ID
    old_to_new_id: Dict[int, int] = {}
    sorted_ids = sorted(remaining_branch_ids)
    for new_id, old_id in enumerate(sorted_ids, start=1):
        old_to_new_id[old_id] = new_id
    
    final_labels = np.zeros_like(updated_labels)
    for old_id, new_id in old_to_new_id.items():
        mask = (updated_labels == old_id)
        final_labels[mask] = new_id
    
    for branch in updated_branches:
        if branch.id in old_to_new_id:
            branch.id = old_to_new_id[branch.id]
    
    return final_labels, updated_branches


def merge_small_branches(
    label_volume: np.ndarray,
    vessel_mask: np.ndarray,
    branches: List[Branch],
    spacing: Tuple[float, float, float],
    min_length_mm: float = 3.0,
    min_voxels: int = 50,
    max_merge_distance_mm: float = 3.0,
    max_merge_angle_deg: float = 30.0,
    max_radius_ratio: float = 0.4,
) -> Tuple[np.ndarray, List[Branch]]:
    """
    合并小分支和相似分支以减少过度分段。
    
    Args:
        label_volume: 当前标签图
        vessel_mask: 血管 mask
        branches: 分支列表
        spacing: 体素间距
        min_length_mm: 最小分支长度（mm），小于此值的分支会被合并
        min_voxels: 最小体素数，小于此值的分支会被合并
        max_merge_distance_mm: 合并候选的最大端点距离（mm）
        max_merge_angle_deg: 合并候选的最大角度差（度）
        max_radius_ratio: 合并候选的最大半径比差
        
    Returns:
        (更新后的标签图, 更新后的分支列表)
    """
    print("   合并小分支和相似分支...")
    
    # 计算分支统计信息
    metrics = compute_branch_metrics(label_volume, vessel_mask, branches, spacing)
    
    # 创建分支ID映射
    updated_labels = label_volume.copy()
    branch_id_map: Dict[int, int] = {b.id: b.id for b in branches}
    merged_count = 0
    
    # 按长度和体素数排序，先处理小的
    branch_sizes = [
        (b.id, metrics[b.id]['length_mm'], metrics[b.id]['n_voxels'])
        for b in branches if b.id in metrics
    ]
    branch_sizes.sort(key=lambda x: (x[1], x[2]))  # 按长度和体素数排序
    
    for branch_id, length_mm, n_voxels in branch_sizes:
        # 如果分支已经合并到其他分支，跳过
        if branch_id_map[branch_id] != branch_id:
            continue
        
        # 检查是否需要合并
        should_merge = False
        if length_mm < min_length_mm:
            should_merge = True
        elif n_voxels < min_voxels:
            should_merge = True
        
        if not should_merge:
            continue
        
        # 找到相邻的候选分支
        candidates = find_adjacent_branches(
            branch_id, branches, metrics, spacing, max_merge_distance_mm
        )
        
        if not candidates:
            continue
        
        # 筛选候选：角度、半径相似性
        best_candidate = None
        best_score = float('inf')
        
        current_metric = metrics[branch_id]
        current_radius = current_metric['mean_radius']
        
        for cand_id, dist, angle in candidates:
            # 如果候选分支已经被合并，使用其目标ID
            target_id = branch_id_map[cand_id]
            if target_id == branch_id:  # 避免自合并
                continue
            
            # 检查角度
            if angle > max_merge_angle_deg:
                continue
            
            # 检查半径相似性
            if target_id in metrics:
                other_radius = metrics[target_id]['mean_radius']
                radius_ratio = abs(current_radius - other_radius) / max(current_radius, other_radius, 1e-6)
                if radius_ratio > max_radius_ratio:
                    continue
                
                # 评分：距离 + 角度 + 半径差
                score = dist + angle * 0.1 + radius_ratio * 10
                if score < best_score:
                    best_score = score
                    best_candidate = target_id
        
        if best_candidate is not None:
            # 合并：将所有 branch_id 的标签改为 best_candidate
            updated_labels[updated_labels == branch_id] = best_candidate
            branch_id_map[branch_id] = best_candidate
            merged_count += 1
    
    print(f"   合并了 {merged_count} 个小分支")
    
    # 更新分支列表（移除已合并的分支）
    remaining_branch_ids = set(branch_id_map.values())
    updated_branches = [b for b in branches if b.id in remaining_branch_ids]
    
    # 重新分配分支ID（使ID连续，从1开始）
    old_to_new_id: Dict[int, int] = {}
    sorted_ids = sorted(remaining_branch_ids)
    for new_id, old_id in enumerate(sorted_ids, start=1):
        old_to_new_id[old_id] = new_id
    
    # 更新标签
    final_labels = np.zeros_like(updated_labels)
    for old_id, new_id in old_to_new_id.items():
        mask = (updated_labels == old_id)
        final_labels[mask] = new_id
    
    # 更新分支ID
    for branch in updated_branches:
        if branch.id in old_to_new_id:
            branch.id = old_to_new_id[branch.id]
    
    return final_labels, updated_branches


def geodesic_voronoi_segmentation_with_postprocessing(
    vessel_mask: np.ndarray,
    branches: List[Branch],
    spacing: Tuple[float, float, float],
    beta: float = 0.85,
    eps: float = 0.1,
    connectivity: int = 26,
    ensure_connectivity_flag: bool = True,
    min_component_size: int = 10,
    merge_small_branches_flag: bool = True,
    min_length_mm: float = 3.0,
    min_voxels: int = 50,
    max_merge_distance_mm: float = 3.0,
    max_merge_angle_deg: float = 30.0,
    max_radius_ratio: float = 0.4,
    # 新增优化参数
    use_parent_child_dominance: bool = True,
    use_radius_adaptive_beta: bool = True,
    use_geometric_splitting: bool = True,
    use_curve_level_candidates: bool = False,  # 默认禁用，性能优化
    use_trunk_protection: bool = True,
    trunk_radius_threshold_mm: float = 3.0,
    trunk_dominance_factor: float = 1.5,
    parent_child_distance_threshold_mm: float = 2.0,
    merge_sibling_branches_flag: bool = True,
    sibling_radius_threshold_mm: float = 1.5,
    sibling_angle_threshold_deg: float = 45.0,
) -> np.ndarray:
    """
    带后处理的完整分割流程。
    
    Args:
        vessel_mask: 血管 mask (Z, Y, X)
        branches: 分支列表
        spacing: 体素间距 (sz, sy, sx) in mm
        beta: 半径归一化指数
        eps: 防止除零的小值
        connectivity: 邻接类型
        ensure_connectivity_flag: 是否进行连通性检查
        min_component_size: 最小连通域大小
        merge_small_branches_flag: 是否合并小分支
        min_length_mm: 最小分支长度（mm）
        min_voxels: 最小体素数
        max_merge_distance_mm: 合并候选的最大端点距离（mm）
        max_merge_angle_deg: 合并候选的最大角度差（度）
        max_radius_ratio: 合并候选的最大半径比差
        
    Returns:
        label_volume: (Z, Y, X) int32
    """
    # 主分割（集成所有优化）
    label_volume = geodesic_voronoi_segmentation(
        vessel_mask, branches, spacing, beta, eps, connectivity,
        enforce_connectivity=True,
        use_parent_child_dominance=use_parent_child_dominance,
        use_radius_adaptive_beta=use_radius_adaptive_beta,
        use_geometric_splitting=use_geometric_splitting,
        use_curve_level_candidates=use_curve_level_candidates,
        use_trunk_protection=use_trunk_protection,
        trunk_radius_threshold_mm=trunk_radius_threshold_mm,
        trunk_dominance_factor=trunk_dominance_factor,
        parent_child_distance_threshold_mm=parent_child_distance_threshold_mm,
    )
    
    # 优化5：合并远端过度分裂的 sibling branches
    if merge_sibling_branches_flag:
        label_volume, branches = merge_sibling_branches(
            label_volume,
            vessel_mask,
            branches,
            spacing,
            radius_threshold_mm=sibling_radius_threshold_mm,
            angle_threshold_deg=sibling_angle_threshold_deg,
        )
    
    # 合并小分支（减少过度分段）
    if merge_small_branches_flag:
        label_volume, branches = merge_small_branches(
            label_volume,
            vessel_mask,
            branches,
            spacing,
            min_length_mm=min_length_mm,
            min_voxels=min_voxels,
            max_merge_distance_mm=max_merge_distance_mm,
            max_merge_angle_deg=max_merge_angle_deg,
            max_radius_ratio=max_radius_ratio,
        )
    
    # 连通性检查
    if ensure_connectivity_flag:
        label_volume = ensure_connectivity(
            label_volume, vessel_mask, min_component_size
        )
    
    return label_volume


# ==================== 中心线拓扑提取 ====================


def load_volume(path: Path) -> Tuple[np.ndarray, Optional[Tuple[float, float, float]]]:
    """加载 NIfTI/NRRD 文件"""
    if not path.exists():
        raise FileNotFoundError(f"Input mask not found: {path}")
    
    suffix = "".join(path.suffixes).lower()
    if suffix.endswith(".nii") or suffix.endswith(".nii.gz"):
        if nib is None:
            raise ImportError("nibabel is required to read NIfTI volumes.")
        img = nib.load(str(path))
        data = img.get_fdata()
        spacing = tuple(float(v) for v in img.header.get_zooms()[:3])
        return (data > 0.5).astype(bool, copy=False), spacing
    
    if suffix.endswith(".nrrd"):
        if sitk is None:
            raise ImportError("SimpleITK is required to read NRRD volumes.")
        img = sitk.ReadImage(str(path))
        data = sitk.GetArrayFromImage(img)
        spacing = tuple(float(v) for v in img.GetSpacing()[::-1])
        return (data > 0.5).astype(bool, copy=False), spacing
    
    if sitk is not None:
        img = sitk.ReadImage(str(path))
        data = sitk.GetArrayFromImage(img)
        spacing = tuple(float(v) for v in img.GetSpacing()[::-1])
        return (data > 0.5).astype(bool, copy=False), spacing
    
    raise ValueError(f"Unsupported file format for {path}. Install nibabel or SimpleITK.")


def voxel_neighbors(coord: Coordinate, connectivity: int = 26) -> Iterable[Coordinate]:
    """获取体素的邻接体素"""
    z, y, x = coord
    for dz in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dz == dy == dx == 0:
                    continue
                if connectivity == 6 and abs(dz) + abs(dy) + abs(dx) != 1:
                    continue
                if connectivity == 18 and abs(dz) + abs(dy) + abs(dx) > 2:
                    continue
                yield z + dz, y + dy, x + dx


def build_voxel_graph(skeleton: np.ndarray) -> Dict[Coordinate, Set[Coordinate]]:
    """构建骨架体素图"""
    coords = np.argwhere(skeleton)
    skel_set = {tuple(c) for c in coords}
    graph: Dict[Coordinate, Set[Coordinate]] = {}
    for coord in skel_set:
        neighbors = set()
        for nb in voxel_neighbors(coord, connectivity=26):
            if nb in skel_set:
                neighbors.add(nb)
        if neighbors:
            graph[coord] = neighbors
    return graph


def find_endpoints_and_junctions(
    graph: Dict[Coordinate, Set[Coordinate]],
) -> Tuple[List[Coordinate], List[Coordinate]]:
    """找到端点和分叉点"""
    deg = {node: len(neigh) for node, neigh in graph.items()}
    endpoints = [node for node, d in deg.items() if d == 1]
    junctions = [node for node, d in deg.items() if d >= 3]
    return endpoints, junctions


def cluster_junctions(
    graph: Dict[Coordinate, Set[Coordinate]],
    junctions: List[Coordinate],
    distance_map: np.ndarray,
) -> List[Dict[str, object]]:
    """聚类分叉点"""
    clusters: List[Dict[str, object]] = []
    visited: Set[Coordinate] = set()
    
    for node in junctions:
        if node in visited:
            continue
        cluster_voxels: List[Coordinate] = []
        queue = deque([node])
        visited.add(node)
        
        while queue:
            current = queue.popleft()
            cluster_voxels.append(current)
            for nb in graph.get(current, []):
                if nb in visited:
                    continue
                if len(graph.get(nb, [])) >= 3:
                    visited.add(nb)
                    queue.append(nb)
        
        # 计算加权质心
        if cluster_voxels:
            weights = np.array([max(distance_map[vox], 1e-6) for vox in cluster_voxels], dtype=np.float64)
            coords = np.array(cluster_voxels, dtype=np.float64)
            centroid = np.average(coords, axis=0, weights=weights)
            center = tuple(int(round(v)) for v in centroid)
            max_radius = float(max(distance_map[vox] for vox in cluster_voxels))
            
            clusters.append({
                "voxels": set(cluster_voxels),
                "center": center,
                "max_radius": max_radius,
            })
    
    return clusters


def trace_chain(
    start: Coordinate,
    next_voxel: Coordinate,
    graph: Dict[Coordinate, Set[Coordinate]],
    node_index: Dict[Coordinate, int],
) -> Tuple[List[Coordinate], int]:
    """追踪从起点到下一个节点的链"""
    chain = [start, next_voxel]
    prev = start
    current = next_voxel
    
    while True:
        if current in node_index and current != start:
            return chain, node_index[current]
        
        neighbors = [n for n in graph.get(current, []) if n != prev]
        if not neighbors:
            # 到达端点
            return chain, node_index.get(current, -1)
        
        if len(neighbors) > 1:
            # 遇到分叉，停止
            return chain, node_index.get(current, -1)
        
        next_node = neighbors[0]
        chain.append(next_node)
        prev, current = current, next_node


def extract_branches_from_graph(
    graph: Dict[Coordinate, Set[Coordinate]],
    endpoints: List[Coordinate],
    junction_clusters: List[Dict[str, object]],
    distance_map: np.ndarray,
    spacing: Tuple[float, float, float],
) -> List[Branch]:
    """
    从中心线图提取分支。
    
    返回 Branch 对象列表，每个分支对应一个端点-分叉或分叉-分叉之间的链。
    """
    # 构建节点索引
    node_positions: Dict[int, Coordinate] = {}
    voxel_to_node: Dict[Coordinate, int] = {}
    next_node_id = 1
    
    # 添加端点
    for ep in endpoints:
        node_positions[next_node_id] = ep
        voxel_to_node[ep] = next_node_id
        next_node_id += 1
    
    # 添加分叉簇中心
    for cluster in junction_clusters:
        center = cluster["center"]
        node_positions[next_node_id] = center  # type: ignore
        for vox in cluster["voxels"]:
            voxel_to_node[vox] = next_node_id  # type: ignore
        next_node_id += 1
    
    # 提取分支
    branches: List[Branch] = []
    branch_id = 1
    visited_edges: Set[Tuple[Coordinate, Coordinate]] = set()
    
    # 从端点开始追踪
    for ep in endpoints:
        for nb in graph.get(ep, []):
            edge_key = tuple(sorted((ep, nb)))
            if edge_key in visited_edges:
                continue
            visited_edges.add(edge_key)
            
            try:
                chain, other_node_id = trace_chain(ep, nb, graph, voxel_to_node)
                if len(chain) < 2:
                    continue
                
                # 标记链上的所有边
                for i in range(len(chain) - 1):
                    visited_edges.add(tuple(sorted((chain[i], chain[i + 1]))))
                
                # 计算半径
                radii = np.array([float(distance_map[tuple(c)]) for c in chain])
                radii = np.maximum(radii, 0.1)  # 最小半径 0.1 mm
                
                branch = Branch(
                    id=branch_id,
                    centerline=np.array(chain, dtype=float),
                    radius=radii,
                    parent_id=None,  # 简化：不推断父分支
                )
                branches.append(branch)
                branch_id += 1
            except Exception:
                continue
    
    # 从分叉簇开始追踪
    for cluster in junction_clusters:
        cluster_voxels = cluster["voxels"]
        for voxel in cluster_voxels:
            for nb in graph.get(voxel, []):
                if nb in cluster_voxels:
                    continue
                edge_key = tuple(sorted((voxel, nb)))
                if edge_key in visited_edges:
                    continue
                visited_edges.add(edge_key)
                
                try:
                    chain, other_node_id = trace_chain(voxel, nb, graph, voxel_to_node)
                    if len(chain) < 2:
                        continue
                    
                    # 标记链上的所有边
                    for i in range(len(chain) - 1):
                        visited_edges.add(tuple(sorted((chain[i], chain[i + 1]))))
                    
                    # 计算半径
                    radii = np.array([float(distance_map[tuple(c)]) for c in chain])
                    radii = np.maximum(radii, 0.1)
                    
                    branch = Branch(
                        id=branch_id,
                        centerline=np.array(chain, dtype=float),
                        radius=radii,
                        parent_id=None,
                    )
                    branches.append(branch)
                    branch_id += 1
                except Exception:
                    continue
    
    return branches


def extract_topology_from_mask(
    vessel_mask: np.ndarray,
    spacing: Tuple[float, float, float],
    prune_length_mm: float = 2.5,
    smooth_centerline: bool = True,
    smooth_window_size: int = 5,
    min_branch_voxels: int = 20,
    min_branch_length_mm: float = 2.0,
) -> List[Branch]:
    """
    从 vessel_mask 提取中心线拓扑并生成分支列表。
    
    Args:
        vessel_mask: 血管 mask (Z, Y, X) bool
        spacing: 体素间距 (sz, sy, sx) in mm
        prune_length_mm: 短枝剪枝阈值（mm）
        smooth_centerline: 是否平滑中心线
        smooth_window_size: 平滑窗口大小
        min_branch_voxels: 最小分支体素数
        min_branch_length_mm: 最小分支长度（mm）
        
    Returns:
        Branch 对象列表
    """
    if skeletonize_3d is None:
        raise ImportError("skimage.morphology.skeletonize_3d is required. Install scikit-image.")
    
    print("计算距离变换...")
    distance_map = ndimage.distance_transform_edt(vessel_mask, sampling=spacing)
    
    print("骨架化...")
    skeleton = skeletonize_3d(vessel_mask.astype(bool))
    
    print("构建中心线图...")
    graph = build_voxel_graph(skeleton)
    
    # 短枝剪枝
    if prune_length_mm > 0:
        print(f"剪枝短枝（< {prune_length_mm} mm）...")
        deg = {node: len(neigh) for node, neigh in graph.items()}
        leaf_nodes = [node for node, d in deg.items() if d == 1]
        
        for leaf in leaf_nodes:
            if leaf not in graph or not graph[leaf]:
                continue
            neighbor = next(iter(graph[leaf]))
            path = [leaf]
            length_mm = 0.0
            prev = leaf
            current = neighbor
            
            while True:
                path.append(current)
                # 计算物理距离
                dz = (current[0] - prev[0]) * spacing[0]
                dy = (current[1] - prev[1]) * spacing[1]
                dx = (current[2] - prev[2]) * spacing[2]
                length_mm += math.sqrt(dz * dz + dy * dy + dx * dx)
                
                deg_current = len(graph.get(current, []))
                if deg_current != 2:
                    break
                next_candidates = [n for n in graph[current] if n != prev]
                if not next_candidates:
                    break
                prev, current = current, next_candidates[0]
            
            if length_mm < prune_length_mm:
                # 删除这条短枝
                for node in path[:-1]:
                    for nb in list(graph.get(node, [])):
                        graph[nb].discard(node)
                    graph.pop(node, None)
    
    print("查找端点和分叉点...")
    endpoints, junction_voxels = find_endpoints_and_junctions(graph)
    print(f"  找到 {len(endpoints)} 个端点, {len(junction_voxels)} 个分叉点")
    
    print("聚类分叉点...")
    junction_clusters = cluster_junctions(graph, junction_voxels, distance_map)
    print(f"  聚类后得到 {len(junction_clusters)} 个分叉节点")
    
    print("提取分支...")
    branches = extract_branches_from_graph(
        graph, endpoints, junction_clusters, distance_map, spacing
    )
    print(f"  提取了 {len(branches)} 个分支")
    
    # 平滑中心线
    if smooth_centerline:
        print(f"平滑中心线（窗口大小={smooth_window_size}）...")
        for branch in branches:
            if len(branch.centerline) > 2:
                branch.centerline = smooth_centerline_polyline(
                    branch.centerline, window_size=smooth_window_size
                )
        print(f"  平滑完成")
    
    # 过滤小分支
    if min_branch_voxels > 0 or min_branch_length_mm > 0:
        print(f"过滤小分支（最小体素数={min_branch_voxels}, 最小长度={min_branch_length_mm}mm）...")
        branches_before = len(branches)
        branches = filter_small_branches(
            branches,
            min_voxels=min_branch_voxels,
            min_length_mm=min_branch_length_mm,
            spacing=spacing,
        )
        print(f"  过滤后剩余 {len(branches)} 个分支（删除了 {branches_before - len(branches)} 个）")
    
    return branches


def save_nifti(
    volume: np.ndarray,
    spacing: Tuple[float, float, float],
    path: Path,
    reference_path: Optional[Path] = None,
) -> None:
    """保存 NIfTI 文件"""
    if nib is None:
        raise ImportError("nibabel is required to save NIfTI files.")
    
    affine = None
    if reference_path and reference_path.exists():
        try:
            ref_img = nib.load(str(reference_path))
            ref_affine = ref_img.affine.copy()
            ref_spacing = tuple(float(v) for v in ref_img.header.get_zooms()[:3])
            if len(ref_spacing) == 3 and all(abs(ref_spacing[i] - spacing[i]) < 1e-6 for i in range(3)):
                affine = ref_affine
        except Exception:
            pass
    
    if affine is None:
        affine = np.diag([spacing[0], spacing[1], spacing[2], 1.0])
    
    img = nib.Nifti1Image(volume.astype(np.int32), affine=affine)
    nib.save(img, str(path))


# ==================== 命令行接口 ====================


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Centerline-Constrained Geodesic Voronoi Segmentation",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "mask_path",
        type=Path,
        help="Binary vessel mask (NIfTI/NRRD).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory (defaults to mask parent).",
    )
    parser.add_argument(
        "--out-prefix",
        type=str,
        default="geodesic_voronoi",
        help="Output filename prefix.",
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=0.85,
        help="Radius normalization exponent [0.7, 1.0].",
    )
    parser.add_argument(
        "--eps",
        type=float,
        default=0.1,
        help="Small value to prevent division by zero (mm).",
    )
    parser.add_argument(
        "--connectivity",
        type=int,
        choices=[6, 18, 26],
        default=26,
        help="Neighborhood connectivity.",
    )
    parser.add_argument(
        "--prune-length-mm",
        type=float,
        default=2.5,
        help="Minimum branch length (mm); shorter twigs are pruned.",
    )
    parser.add_argument(
        "--min-component-size",
        type=int,
        default=10,
        help="Minimum component size for connectivity check.",
    )
    parser.add_argument(
        "--spacing-override",
        type=float,
        nargs=3,
        metavar=("SZ", "SY", "SX"),
        default=None,
        help="Override header spacing when missing (mm).",
    )
    
    # 中心线平滑和过滤参数
    parser.add_argument(
        "--smooth-centerline",
        action="store_true",
        default=True,
        help="Smooth centerline polylines using moving average.",
    )
    parser.add_argument(
        "--no-smooth-centerline",
        dest="smooth_centerline",
        action="store_false",
        help="Disable centerline smoothing.",
    )
    parser.add_argument(
        "--smooth-window-size",
        type=int,
        default=5,
        help="Window size for centerline smoothing (must be odd).",
    )
    parser.add_argument(
        "--min-branch-voxels",
        type=int,
        default=20,
        help="Minimum number of voxels (centerline points) to keep a branch.",
    )
    parser.add_argument(
        "--min-branch-length-mm",
        type=float,
        default=2.0,
        help="Minimum branch length (mm) to keep a branch.",
    )
    
    # 合并小分支参数
    parser.add_argument(
        "--merge-small-branches",
        action="store_true",
        default=True,
        help="Merge small and similar branches to reduce over-segmentation.",
    )
    parser.add_argument(
        "--no-merge-small-branches",
        dest="merge_small_branches",
        action="store_false",
        help="Disable merging of small branches.",
    )
    parser.add_argument(
        "--min-length-mm",
        type=float,
        default=3.0,
        help="Minimum branch length (mm) to keep as independent segment.",
    )
    parser.add_argument(
        "--min-voxels",
        type=int,
        default=50,
        help="Minimum voxel count to keep as independent segment.",
    )
    parser.add_argument(
        "--max-merge-distance-mm",
        type=float,
        default=3.0,
        help="Maximum endpoint distance (mm) for merging branches.",
    )
    parser.add_argument(
        "--max-merge-angle-deg",
        type=float,
        default=30.0,
        help="Maximum angle difference (deg) for merging branches.",
    )
    parser.add_argument(
        "--max-radius-ratio",
        type=float,
        default=0.4,
        help="Maximum radius ratio difference for merging branches.",
    )
    
    # 新增优化参数
    parser.add_argument(
        "--use-parent-child-dominance",
        action="store_true",
        default=True,
        help="Enable parent-child dominance rule (parent branches dominate at bifurcations).",
    )
    parser.add_argument(
        "--no-parent-child-dominance",
        dest="use_parent_child_dominance",
        action="store_false",
        help="Disable parent-child dominance rule.",
    )
    parser.add_argument(
        "--use-radius-adaptive-beta",
        action="store_true",
        default=True,
        help="Enable radius-adaptive beta (thick vessels use lower beta).",
    )
    parser.add_argument(
        "--no-radius-adaptive-beta",
        dest="use_radius_adaptive_beta",
        action="store_false",
        help="Disable radius-adaptive beta.",
    )
    parser.add_argument(
        "--use-curve-level-candidates",
        action="store_true",
        default=True,
        help="Use curve-level candidate selection (instead of point-level).",
    )
    parser.add_argument(
        "--no-curve-level-candidates",
        dest="use_curve_level_candidates",
        action="store_false",
        help="Disable curve-level candidate selection.",
    )
    parser.add_argument(
        "--use-trunk-protection",
        action="store_true",
        default=True,
        help="Enable trunk protection (large branches have dominance).",
    )
    parser.add_argument(
        "--no-trunk-protection",
        dest="use_trunk_protection",
        action="store_false",
        help="Disable trunk protection.",
    )
    parser.add_argument(
        "--trunk-radius-threshold-mm",
        type=float,
        default=3.0,
        help="Radius threshold (mm) for trunk branches.",
    )
    parser.add_argument(
        "--trunk-dominance-factor",
        type=float,
        default=1.5,
        help="Dominance factor for trunk branches (larger = more dominant).",
    )
    parser.add_argument(
        "--parent-child-distance-threshold-mm",
        type=float,
        default=2.0,
        help="Distance threshold (mm) for child branches to split from parent.",
    )
    parser.add_argument(
        "--merge-sibling-branches",
        action="store_true",
        default=True,
        help="Merge over-segmented sibling branches at distal ends.",
    )
    parser.add_argument(
        "--no-merge-sibling-branches",
        dest="merge_sibling_branches",
        action="store_false",
        help="Disable merging of sibling branches.",
    )
    parser.add_argument(
        "--sibling-radius-threshold-mm",
        type=float,
        default=1.5,
        help="Radius threshold (mm) for merging sibling branches.",
    )
    parser.add_argument(
        "--sibling-angle-threshold-deg",
        type=float,
        default=45.0,
        help="Angle threshold (deg) for merging sibling branches.",
    )
    
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    
    print("=" * 60)
    print("Centerline-Constrained Geodesic Voronoi Segmentation")
    print("=" * 60)
    
    # 加载数据
    print(f"\n1. 加载数据: {args.mask_path}")
    vessel_mask, spacing_raw = load_volume(args.mask_path)
    spacing = spacing_raw
    if args.spacing_override is not None:
        spacing = tuple(args.spacing_override)
    if spacing is None:
        raise ValueError("Spacing not found. Provide --spacing-override.")
    
    print(f"   形状: {vessel_mask.shape}, spacing: {spacing} mm")
    print(f"   Mask 体素数: {np.sum(vessel_mask)}")
    
    # 提取中心线拓扑
    print("\n2. 提取中心线拓扑...")
    branches = extract_topology_from_mask(
        vessel_mask,
        spacing,
        prune_length_mm=args.prune_length_mm,
        smooth_centerline=args.smooth_centerline,
        smooth_window_size=args.smooth_window_size,
        min_branch_voxels=args.min_branch_voxels,
        min_branch_length_mm=args.min_branch_length_mm,
    )
    
    if len(branches) == 0:
        print("错误: 无法提取分支")
        sys.exit(1)
    
    print(f"\n   分支统计:")
    print(f"   分支数量: {len(branches)}")
    lengths = [np.sum(np.linalg.norm(np.diff(b.centerline, axis=0) * spacing, axis=1)) for b in branches]
    radii = [np.mean(b.radius) for b in branches]
    print(f"   长度范围: {min(lengths):.2f} - {max(lengths):.2f} mm")
    print(f"   半径范围: {min(radii):.2f} - {max(radii):.2f} mm")
    
    # 运行 Geodesic Voronoi 分割
    print("\n3. 运行 Geodesic Voronoi 分割...")
    print("   这可能需要一些时间，请耐心等待...")
    
    label_volume = geodesic_voronoi_segmentation_with_postprocessing(
        vessel_mask=vessel_mask,
        branches=branches,
        spacing=spacing,
        beta=args.beta,
        eps=args.eps,
        connectivity=args.connectivity,
        ensure_connectivity_flag=True,
        min_component_size=args.min_component_size,
        merge_small_branches_flag=args.merge_small_branches,
        min_length_mm=args.min_length_mm,
        min_voxels=args.min_voxels,
        max_merge_distance_mm=args.max_merge_distance_mm,
        max_merge_angle_deg=args.max_merge_angle_deg,
        max_radius_ratio=args.max_radius_ratio,
        # 新增优化参数
        use_parent_child_dominance=args.use_parent_child_dominance,
        use_radius_adaptive_beta=args.use_radius_adaptive_beta,
        use_geometric_splitting=True,  # 暂时默认启用（简化实现）
        use_curve_level_candidates=args.use_curve_level_candidates,
        use_trunk_protection=args.use_trunk_protection,
        trunk_radius_threshold_mm=args.trunk_radius_threshold_mm,
        trunk_dominance_factor=args.trunk_dominance_factor,
        parent_child_distance_threshold_mm=args.parent_child_distance_threshold_mm,
        merge_sibling_branches_flag=args.merge_sibling_branches,
        sibling_radius_threshold_mm=args.sibling_radius_threshold_mm,
        sibling_angle_threshold_deg=args.sibling_angle_threshold_deg,
    )
    
    print("   分割完成！")
    
    # 统计结果
    print("\n4. 结果统计:")
    unique_labels = np.unique(label_volume[vessel_mask])
    unique_labels = unique_labels[unique_labels > 0]
    print(f"   标签数量: {len(unique_labels)} (排除背景)")
    if len(unique_labels) > 0:
        print(f"   标签范围: {unique_labels.min()} - {unique_labels.max()}")
        label_counts = np.bincount(label_volume[vessel_mask].flatten())
        non_zero = label_counts[label_counts > 0]
        if len(non_zero) > 0:
            print(f"   最大标签体素数: {non_zero.max()}")
            print(f"   最小标签体素数: {non_zero.min()}")
    
    # 保存结果
    print("\n5. 保存结果...")
    out_dir = args.out_dir or args.mask_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    
    output_path = out_dir / f"{args.out_prefix}_labels.nii.gz"
    save_nifti(label_volume, spacing, output_path, reference_path=args.mask_path)
    print(f"   保存到: {output_path}")
    
    print("\n✅ 完成！")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"错误: {exc}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)

