#!/usr/bin/env python3
"""
Robust lung vessel segmentation-by-branch pipeline.

Implements the corrective steps summarised in `fenxi.md`:

1. 保留最大/前若干连通分量，桥接近邻端点，断环，保证中心线图连通且无环。
2. 对分叉体素做 26 邻域聚簇并方向聚类，压缩成端点+分叉节点的无向树。
3. KDTree 最近邻 → 分叉球 geodesic 精修，确保球内标签完整。
4. 短枝剪枝、短段合并，并输出完整的诊断报告。

Command line exposes所有关键阈值，默认值来自 `fenxi.md` 建议。
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import networkx as nx
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage.morphology import ball, binary_closing, binary_opening, skeletonize_3d

try:
    import nibabel as nib  # type: ignore
except ImportError:  # pragma: no cover - optional dependency
    nib = None

try:
    import SimpleITK as sitk  # type: ignore
except ImportError:  # pragma: no cover - optional dependency
    sitk = None


Coordinate = Tuple[int, int, int]


@dataclass
class SegmentMeta:
    segment_id: int
    node_u: int
    node_v: int
    length_mm: float
    mean_radius_mm: float
    n_centerline_voxels: int
    centerline_voxels: List[Coordinate]


@dataclass
class SegmentGraph:
    graph: nx.Graph
    segments: Dict[int, SegmentMeta]
    node_positions: Dict[int, Coordinate]
    node_radii: Dict[int, float]
    voxel_to_node: Dict[Coordinate, int]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Segment lung vessels into bifurcation-defined branches.",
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
    parser.add_argument("--out-prefix", type=str, default="seg", help="Output filename prefix.")

    # Pre-processing
    parser.add_argument("--mask-topk", type=int, default=1, help="Keep top-K mask connected components.")
    parser.add_argument("--sigma", type=float, default=0.5, help="Gaussian smoothing sigma (voxels).")
    parser.add_argument(
        "--morph-radius",
        type=int,
        default=1,
        help="Structuring element radius for closing+opening (0 disables).",
    )

    # Bridging + pruning
    parser.add_argument(
        "--bridge-radius-vox",
        type=int,
        default=2,
        help="Search radius (voxels) to locate candidate endpoints for bridging.",
    )
    parser.add_argument(
        "--bridge-max-length",
        type=int,
        default=2,
        help="Maximum geodesic length (voxels) allowed when bridging endpoints.",
    )
    parser.add_argument(
        "--bridge-cosine",
        type=float,
        default=0.8,
        help="Cosine threshold for endpoint direction alignment when bridging.",
    )
    parser.add_argument(
        "--prune-length-mm",
        type=float,
        default=2.5,
        help="Minimum branch length (mm); shorter twigs are removed.",
    )
    parser.add_argument(
        "--graph-topk",
        type=int,
        default=1,
        help="Keep top-K skeleton components after pruning/bridging.",
    )

    # Junction handling
    parser.add_argument(
        "--junction-cluster-angle",
        type=float,
        default=45.0,
        help="Base angle (deg) for grouping outgoing directions inside junction clusters.",
    )
    parser.add_argument(
        "--junction-cluster-angle-large",
        type=float,
        default=50.0,
        help="Directional threshold (deg) when local radius exceeds radius-adapt threshold.",
    )

    # Geodesic refinement
    parser.add_argument(
        "--junction-radius-scale",
        type=float,
        default=1.2,
        help="Scale applied to max EDT radius inside junction cluster when defining refinement balls.",
    )
    parser.add_argument(
        "--geodesic-prefix-length",
        type=int,
        default=4,
        help="Centerline voxels per incident edge used as geodesic seeds.",
    )
    parser.add_argument(
        "--geodesic-neighborhood",
        type=int,
        choices=[6, 18, 26],
        default=18,
        help="Connectivity for geodesic refinement.",
    )
    parser.add_argument(
        "--junction-zone-radius-scale",
        type=float,
        default=2.5,
        help="Radius multiplier for junction zone (relative to local radius).",
    )
    parser.add_argument(
        "--no-junction-zone-merge",
        dest="junction_zone_merge",
        action="store_false",
        default=True,
        help="Disable dominant label merging in junction zones (default: enabled).",
    )

    # Post processing
    parser.add_argument(
        "--merge-length-mm",
        type=float,
        default=2.5,
        help="Segments shorter than this are merged into a neighbour (<=0 disables).",
    )
    parser.add_argument(
        "--merge-angle-deg",
        type=float,
        default=25.0,
        help="Maximum direction angle difference when selecting merge target.",
    )
    parser.add_argument(
        "--merge-radius-ratio",
        type=float,
        default=0.3,
        help="Maximum relative radius difference when merging segments.",
    )

    # Validation
    parser.add_argument(
        "--max-components",
        type=int,
        default=2,
        help="Assert skeleton graph has at most this many components.",
    )
    parser.add_argument(
        "--max-short-segment-rate",
        type=float,
        default=0.05,
        help="Maximum allowed ratio of short segments (<2mm) before warning.",
    )
    parser.add_argument(
        "--branch-min-length-mm",
        type=float,
        default=2.5,
        help="Minimum length (mm) for a branch to be kept as independent segment.",
    )
    parser.add_argument(
        "--branch-min-large-mm",
        type=float,
        default=5.0,
        help="Minimum branch length (mm) applied when local radius exceeds radius-adapt threshold.",
    )
    parser.add_argument(
        "--radius-adapt-threshold-mm",
        type=float,
        default=3.0,
        help="Radius (mm) above which stricter thresholds are applied.",
    )
    parser.add_argument(
        "--junction-min-distance-mm",
        type=float,
        default=5.0,
        help="Minimum centreline distance (mm) between adjacent junctions; closer ones are merged.",
    )
    parser.add_argument(
        "--junction-merge-angle-deg",
        type=float,
        default=25.0,
        help="Maximum direction angle (deg) when fusing adjacent junctions.",
    )
    parser.add_argument(
        "--second-merge-angle-deg",
        type=float,
        default=18.0,
        help="Direction angle (deg) for second-pass segment merging.",
    )
    parser.add_argument(
        "--second-merge-radius-ratio",
        type=float,
        default=0.2,
        help="Relative radius difference threshold for second-pass merging.",
    )
    parser.add_argument(
        "--second-merge-max-length-mm",
        type=float,
        default=15.0,
        help="Maximum combined length (mm) after second-pass merge; longer pairs are left untouched.",
    )
    parser.add_argument(
        "--leaf-prune-length-mm",
        type=float,
        default=2.0,
        help="Leaf segments shorter than this (mm) are merged into their parent branch.",
    )
    parser.add_argument(
        "--component-min-voxels",
        type=int,
        default=1500,
        help="Minimum voxel count required to keep an additional connected component.",
    )
    parser.add_argument(
        "--curvature-angle-deg",
        type=float,
        default=20.0,
        help="Angle threshold (deg) for curvature-based branch merging.",
    )
    parser.add_argument(
        "--curvature-length-mm",
        type=float,
        default=3.5,
        help="Length threshold (mm) below which curvature-based merging is considered.",
    )
    parser.add_argument(
        "--curvature-radius-ratio",
        type=float,
        default=0.35,
        help="Relative radius difference threshold for curvature-based merging.",
    )

    parser.add_argument("--quick", action="store_true", help="Skip geodesic refinement (debug).")
    parser.add_argument("--report", action="store_true", help="Print detailed diagnostics.")
    parser.add_argument(
        "--vis",
        type=int,
        default=0,
        help="Visualise N random junction balls (requires matplotlib).",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed for visualisation sampling.")
    parser.add_argument("--save-centerlines", action="store_true", help="Dump centerlines JSON.")
    parser.add_argument(
        "--spacing-override",
        type=float,
        nargs=3,
        metavar=("SZ", "SY", "SX"),
        default=None,
        help="Override header spacing when missing (mm).",
    )

    return parser.parse_args()


def load_volume(path: Path) -> Tuple[np.ndarray, Optional[Tuple[float, float, float]]]:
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


def ensure_spacing(
    spacing: Optional[Sequence[float]],
    override: Optional[Sequence[float]],
) -> Tuple[float, float, float]:
    if override is not None:
        return float(override[0]), float(override[1]), float(override[2])
    if spacing is None:
        raise ValueError("Input spacing missing; provide --spacing-override.")
    if len(spacing) != 3:
        raise ValueError(f"Expected 3 spacing values, got {spacing}")
    return float(spacing[0]), float(spacing[1]), float(spacing[2])


def keep_topk_cc(mask: np.ndarray, topk: int) -> np.ndarray:
    if topk <= 0:
        raise ValueError("topk must be positive.")
    structure = np.ones((3, 3, 3), dtype=np.uint8)
    labeled, num = ndimage.label(mask, structure=structure)
    if num <= topk:
        return mask
    counts = np.bincount(labeled.ravel())
    ranked_labels = np.argsort(counts)[::-1]
    keep_labels = set(ranked_labels[:topk])
    keep_labels.discard(0)
    result = np.isin(labeled, list(keep_labels))
    return result


def morph_smooth(mask: np.ndarray, radius: int, sigma: float) -> np.ndarray:
    if radius > 0:
        selem = ball(radius)
        mask = binary_closing(mask, selem)
        mask = binary_opening(mask, selem)
    if sigma > 0:
        blurred = ndimage.gaussian_filter(mask.astype(np.float32), sigma=sigma)
        mask = blurred > 0.5
    return mask


def skeletonize_mask(mask: np.ndarray) -> np.ndarray:
    return skeletonize_3d(mask)


def voxel_neighbors(coord: Coordinate, connectivity: int = 26) -> Iterable[Coordinate]:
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


def build_voxel_graph(skeleton: np.ndarray) -> Dict[Coordinate, set[Coordinate]]:
    coords = np.argwhere(skeleton)
    skel_set = {tuple(c) for c in coords}
    graph: Dict[Coordinate, set[Coordinate]] = {}
    for coord in skel_set:
        neighbors = set()
        for nb in voxel_neighbors(coord, connectivity=26):
            if nb in skel_set:
                neighbors.add(nb)
        if neighbors:
            graph[coord] = neighbors
    return graph


def graph_to_skeleton(
    graph: Dict[Coordinate, set[Coordinate]],
    shape: Tuple[int, int, int],
) -> np.ndarray:
    skeleton = np.zeros(shape, dtype=bool)
    for node, neighbors in graph.items():
        skeleton[node] = True
        for nb in neighbors:
            skeleton[nb] = True
    return skeleton


def degree_map(graph: Dict[Coordinate, set[Coordinate]]) -> Dict[Coordinate, int]:
    return {node: len(neigh) for node, neigh in graph.items()}


def keep_topk_graph_components(
    graph: Dict[Coordinate, set[Coordinate]],
    topk: int,
) -> Dict[Coordinate, set[Coordinate]]:
    if not graph or topk <= 0:
        return graph
    nx_graph = nx.Graph()
    for node, neighbors in graph.items():
        for nb in neighbors:
            nx_graph.add_edge(node, nb)
    components = list(nx.connected_components(nx_graph))
    if len(components) <= topk:
        return graph
    components.sort(key=len, reverse=True)
    keep_nodes = set().union(*components[:topk])
    new_graph: Dict[Coordinate, set[Coordinate]] = {}
    for node in keep_nodes:
        neigh = graph.get(node, set())
        filtered = {nb for nb in neigh if nb in keep_nodes}
        if filtered:
            new_graph[node] = filtered
    return new_graph


def component_nodes(graph: Dict[Coordinate, set[Coordinate]], start: Coordinate) -> set[Coordinate]:
    visited = {start}
    queue = deque([start])
    while queue:
        current = queue.popleft()
        for nb in graph.get(current, []):
            if nb not in visited:
                visited.add(nb)
                queue.append(nb)
    return visited


def bridge_endpoints(
    mask: np.ndarray,
    skeleton: np.ndarray,
    spacing: Tuple[float, float, float],
    radius: int,
    max_length: int,
    cosine: float,
) -> np.ndarray:
    if radius <= 0 or max_length <= 0:
        return skeleton
    skeleton = skeleton.copy()
    graph = build_voxel_graph(skeleton)
    if not graph:
        return skeleton
    deg = degree_map(graph)
    endpoints = [node for node, d in deg.items() if d == 1]
    if not endpoints:
        return skeleton
    skeleton_set = {tuple(c) for c in np.argwhere(skeleton)}
    additions: List[Coordinate] = []

    for endpoint in endpoints:
        neighbors = list(graph.get(endpoint, []))
        if len(neighbors) != 1:
            continue
        prev = neighbors[0]
        direction_vec = np.array(
            [
                (endpoint[0] - prev[0]) * spacing[0],
                (endpoint[1] - prev[1]) * spacing[1],
                (endpoint[2] - prev[2]) * spacing[2],
            ],
            dtype=float,
        )
        norm = np.linalg.norm(direction_vec)
        if norm == 0:
            continue
        direction_vec /= norm
        best_candidate = None
        best_distance = None
        for dz in range(-radius, radius + 1):
            for dy in range(-radius, radius + 1):
                for dx in range(-radius, radius + 1):
                    if dz == dy == dx == 0:
                        continue
                    candidate = (endpoint[0] + dz, endpoint[1] + dy, endpoint[2] + dx)
                    if candidate not in skeleton_set:
                        continue
                    if candidate == prev:
                        continue
                    cand_neighbors = graph.get(candidate, set())
                    if not cand_neighbors:
                        continue
                    vec = np.array(
                        [
                            (candidate[0] - endpoint[0]) * spacing[0],
                            (candidate[1] - endpoint[1]) * spacing[1],
                            (candidate[2] - endpoint[2]) * spacing[2],
                        ],
                        dtype=float,
                    )
                    vec_norm = np.linalg.norm(vec)
                    if vec_norm == 0:
                        continue
                    vec /= vec_norm
                    if float(np.dot(direction_vec, vec)) < cosine:
                        continue
                    dist = abs(dz) + abs(dy) + abs(dx)
                    if best_distance is None or dist < best_distance:
                        best_distance = dist
                        best_candidate = candidate
        if best_candidate is None:
            continue
        path = mask_shortest_path(endpoint, best_candidate, mask, max_length)
        if path:
            additions.extend(path)

    if additions:
        for coord in additions:
            skeleton[coord] = True
    return skeleton


def mask_shortest_path(
    start: Coordinate,
    goal: Coordinate,
    mask: np.ndarray,
    max_length: int,
) -> List[Coordinate]:
    if start == goal:
        return []
    queue = deque([start])
    parents: Dict[Coordinate, Optional[Coordinate]] = {start: None}
    steps: Dict[Coordinate, int] = {start: 0}
    while queue:
        current = queue.popleft()
        if steps[current] >= max_length:
            continue
        for nb in voxel_neighbors(current, connectivity=26):
            if not in_bounds(mask.shape, nb):
                continue
            if not mask[nb]:
                continue
            if nb in parents:
                continue
            parents[nb] = current
            steps[nb] = steps[current] + 1
            if nb == goal:
                return reconstruct_path(parents, goal, start)
            queue.append(nb)
    return []


def reconstruct_path(
    parents: Dict[Coordinate, Optional[Coordinate]],
    goal: Coordinate,
    start: Coordinate,
) -> List[Coordinate]:
    path: List[Coordinate] = []
    current: Optional[Coordinate] = goal
    while current is not None and current != start:
        path.append(current)
        current = parents.get(current)
    return path


def in_bounds(shape: Tuple[int, int, int], coord: Coordinate) -> bool:
    z, y, x = coord
    return 0 <= z < shape[0] and 0 <= y < shape[1] and 0 <= x < shape[2]


def prune_short_twigs(
    graph: Dict[Coordinate, set[Coordinate]],
    spacing: Tuple[float, float, float],
    distance_map: np.ndarray,
    min_length_mm: float,
) -> Dict[Coordinate, set[Coordinate]]:
    if min_length_mm <= 0:
        return graph
    graph = {node: set(neigh) for node, neigh in graph.items()}
    changed = True
    while changed:
        changed = False
        deg = degree_map(graph)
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
                length_mm += physical_distance(prev, current, spacing)
                deg_current = len(graph.get(current, []))
                if deg_current != 2:
                    break
                next_candidates = [n for n in graph[current] if n != prev]
                if not next_candidates:
                    break
                prev, current = current, next_candidates[0]
            if length_mm >= min_length_mm:
                continue
            component = component_nodes(graph, leaf)
            if component.issubset(set(path)):
                continue  # avoid deleting entire component
            for node in path[:-1]:
                for nb in list(graph.get(node, [])):
                    graph[nb].discard(node)
                graph.pop(node, None)
            changed = True
    return {node: neigh for node, neigh in graph.items() if neigh}


def physical_distance(a: Coordinate, b: Coordinate, spacing: Tuple[float, float, float]) -> float:
    dz = (a[0] - b[0]) * spacing[0]
    dy = (a[1] - b[1]) * spacing[1]
    dx = (a[2] - b[2]) * spacing[2]
    return math.sqrt(dz * dz + dy * dy + dx * dx)


def enforce_tree(
    graph: Dict[Coordinate, set[Coordinate]],
    distance_map: np.ndarray,
) -> Dict[Coordinate, set[Coordinate]]:
    if not graph:
        return graph
    nx_graph = nx.Graph()
    for node, neighbors in graph.items():
        for nb in neighbors:
            if nx_graph.has_edge(node, nb):
                continue
            weight = float(distance_map[node]) + float(distance_map[nb])
            nx_graph.add_edge(node, nb, weight=weight)
    mst = nx.maximum_spanning_tree(nx_graph, weight="weight")
    tree_graph: Dict[Coordinate, set[Coordinate]] = {node: set() for node in mst.nodes}
    for u, v in mst.edges:
        tree_graph[u].add(v)
        tree_graph[v].add(u)
    return {node: neigh for node, neigh in tree_graph.items() if neigh}


def find_endpoints_and_junctions(
    graph: Dict[Coordinate, set[Coordinate]],
) -> Tuple[List[Coordinate], List[Coordinate]]:
    deg = degree_map(graph)
    endpoints = [node for node, d in deg.items() if d == 1]
    junctions = [node for node, d in deg.items() if d >= 3]
    return endpoints, junctions


def cluster_junctions(
    graph: Dict[Coordinate, set[Coordinate]],
    junctions: List[Coordinate],
    distance_map: np.ndarray,
) -> List[Dict[str, object]]:
    clusters: List[Dict[str, object]] = []
    visited: set[Coordinate] = set()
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
        center = weighted_centroid(cluster_voxels, distance_map)
        max_radius = float(max(distance_map[vox] for vox in cluster_voxels))
        clusters.append(
            {
                "voxels": set(cluster_voxels),
                "center": center,
                "max_radius": max_radius,
            }
        )
    return clusters


def merge_close_clusters(
    clusters: List[Dict[str, object]],
    spacing: Tuple[float, float, float],
    min_distance_mm: float,
) -> List[Dict[str, object]]:
    if len(clusters) <= 1 or min_distance_mm <= 0:
        return clusters
    parents = list(range(len(clusters)))

    def find(i: int) -> int:
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parents[rj] = ri

    centers_mm = []
    for cluster in clusters:
        cz, cy, cx = cluster["center"]
        centers_mm.append(
            np.array([cz * spacing[0], cy * spacing[1], cx * spacing[2]], dtype=float)
        )

    for i in range(len(clusters)):
        for j in range(i + 1, len(clusters)):
            if np.linalg.norm(centers_mm[i] - centers_mm[j]) < min_distance_mm:
                union(i, j)

    merged: Dict[int, Dict[str, object]] = {}
    for idx, cluster in enumerate(clusters):
        root = find(idx)
        if root not in merged:
            merged[root] = {
                "voxels": set(),
                "weights": [],
                "coords": [],
                "max_radius": 0.0,
            }
        merged[root]["voxels"].update(cluster["voxels"])
        merged[root]["coords"].append(np.array(cluster["center"], dtype=float))
        merged[root]["weights"].append(max(cluster["max_radius"], 1e-6))
        merged[root]["max_radius"] = max(
            merged[root]["max_radius"], float(cluster["max_radius"])
        )

    merged_clusters: List[Dict[str, object]] = []
    for payload in merged.values():
        coords = np.vstack(payload["coords"])
        weights = np.array(payload["weights"], dtype=float)
        centroid = np.average(coords, axis=0, weights=weights)
        center = tuple(int(round(v)) for v in centroid)
        merged_clusters.append(
            {
                "voxels": payload["voxels"],
                "center": center,
                "max_radius": payload["max_radius"],
            }
        )
    return merged_clusters


def weighted_centroid(cluster: Sequence[Coordinate], distance_map: np.ndarray) -> Coordinate:
    weights = np.array([max(distance_map[vox], 1e-6) for vox in cluster], dtype=np.float64)
    coords = np.array(cluster, dtype=np.float64)
    centroid = np.average(coords, axis=0, weights=weights)
    rounded = tuple(int(round(v)) for v in centroid)
    if rounded in cluster:
        return rounded
    distances = np.sum((coords - centroid) ** 2, axis=1)
    return cluster[int(np.argmin(distances))]


def chain_length(
    voxels: Sequence[Coordinate],
    spacing: Tuple[float, float, float],
) -> float:
    if len(voxels) < 2:
        return 0.0
    return sum(physical_distance(a, b, spacing) for a, b in zip(voxels, voxels[1:]))


def trace_chain(
    start: Coordinate,
    next_voxel: Coordinate,
    graph: Dict[Coordinate, set[Coordinate]],
    node_index: Dict[Coordinate, int],
) -> Tuple[List[Coordinate], int]:
    chain = [start, next_voxel]
    prev = start
    current = next_voxel
    while True:
        if current in node_index and current != start:
            return chain, node_index[current]
        neighbors = [n for n in graph.get(current, []) if n != prev]
        if not neighbors:
            raise RuntimeError(f"Broken chain encountered at {current}.")
        if len(neighbors) > 1:
            raise RuntimeError(
                f"Encountered branching voxel without clustering at {current} (deg={len(neighbors)})."
            )
        next_node = neighbors[0]
        chain.append(next_node)
        prev, current = current, next_node


def compress_graph(
    graph: Dict[Coordinate, set[Coordinate]],
    endpoints: List[Coordinate],
    junction_clusters: List[Dict[str, object]],
    distance_map: np.ndarray,
    spacing: Tuple[float, float, float],
    angle_threshold_deg: float,
    angle_threshold_large_deg: float,
    radius_adapt_thresh_mm: float,
) -> SegmentGraph:
    node_positions: Dict[int, Coordinate] = {}
    node_radii: Dict[int, float] = {}
    voxel_to_node: Dict[Coordinate, int] = {}
    next_node_id = 1

    for ep in endpoints:
        node_positions[next_node_id] = ep
        node_radii[next_node_id] = float(distance_map[ep])
        voxel_to_node[ep] = next_node_id
        next_node_id += 1

    for cluster in junction_clusters:
        center = cluster["center"]
        max_radius = cluster["max_radius"]
        node_positions[next_node_id] = center  # type: ignore[arg-type]
        node_radii[next_node_id] = float(max_radius)
        for vox in cluster["voxels"]:
            voxel_to_node[vox] = next_node_id  # type: ignore[index]
        next_node_id += 1

    segments: Dict[int, SegmentMeta] = {}
    G = nx.Graph()
    for node_id, coord in node_positions.items():
        G.add_node(node_id, coord=coord, radius=node_radii[node_id])

    def group_exits(
        cluster_voxels: set[Coordinate],
        cluster_center: Coordinate,
        local_radius: float,
    ) -> List[Tuple[Coordinate, Coordinate]]:
        threshold_deg = (
            angle_threshold_large_deg if local_radius > radius_adapt_thresh_mm else angle_threshold_deg
        )
        threshold_rad = math.radians(threshold_deg)
        groups: List[Tuple[np.ndarray, float, Coordinate, Coordinate]] = []
        for voxel in cluster_voxels:
            for nb in graph.get(voxel, []):
                if nb in cluster_voxels:
                    continue
                vec = np.array(
                    [
                        (nb[0] - cluster_center[0]) * spacing[0],
                        (nb[1] - cluster_center[1]) * spacing[1],
                        (nb[2] - cluster_center[2]) * spacing[2],
                    ],
                    dtype=float,
                )
                norm = np.linalg.norm(vec)
                if norm == 0:
                    continue
                vec /= norm
                matched = False
                for i, (gvec, score, gvox, gnb) in enumerate(groups):
                    angle = math.acos(np.clip(np.dot(gvec, vec), -1.0, 1.0))
                    if angle <= threshold_rad:
                        candidate_score = float(distance_map[nb])
                        if candidate_score > score:
                            groups[i] = (vec, candidate_score, voxel, nb)
                        matched = True
                        break
                if not matched:
                    groups.append((vec, float(distance_map[nb]), voxel, nb))
        return [(vox, nb) for (_, _, vox, nb) in groups]

    start_pairs: List[Tuple[Coordinate, Coordinate]] = []
    for ep in endpoints:
        for nb in graph.get(ep, []):
            start_pairs.append((ep, nb))

    for cluster in junction_clusters:
        cluster_voxels = cluster["voxels"]
        center = cluster["center"]
        local_radius = float(cluster["max_radius"])
        exit_pairs = group_exits(cluster_voxels, center, local_radius)  # type: ignore[arg-type]
        for vox, nb in exit_pairs:
            start_pairs.append((vox, nb))

    visited_edges: set[Tuple[Coordinate, Coordinate]] = set()
    visited_node_pairs: set[Tuple[int, int]] = set()
    segment_id = 1
    for start, neighbor in start_pairs:
        if start not in voxel_to_node:
            continue
        edge_key = tuple(sorted((start, neighbor)))
        if edge_key in visited_edges:
            continue
        visited_edges.add(edge_key)
        chain, other_node_id = trace_chain(start, neighbor, graph, voxel_to_node)
        visited_edges.update(
            tuple(sorted((chain[i], chain[i + 1]))) for i in range(len(chain) - 1)
        )
        node_u = voxel_to_node[start]
        node_v = other_node_id
        if node_v == node_u:
            continue
        node_pair = tuple(sorted((node_u, node_v)))
        if node_pair in visited_node_pairs:
            continue
        visited_node_pairs.add(node_pair)
        length_mm = chain_length(chain, spacing)
        mean_radius = float(np.mean([distance_map[vox] for vox in chain]))
        segments[segment_id] = SegmentMeta(
            segment_id=segment_id,
            node_u=node_u,
            node_v=node_v,
            length_mm=length_mm,
            mean_radius_mm=mean_radius,
            n_centerline_voxels=len(chain),
            centerline_voxels=list(chain),
        )
        G.add_edge(node_u, node_v, segment_id=segment_id)
        segment_id += 1

    refresh_segment_neighbors(G, segments)
    return SegmentGraph(graph=G, segments=segments, node_positions=node_positions, node_radii=node_radii, voxel_to_node=voxel_to_node)


def refresh_segment_neighbors(graph: nx.Graph, segments: Dict[int, SegmentMeta]) -> None:
    for seg in segments.values():
        seg_neighbors = set()
        for node in (seg.node_u, seg.node_v):
            for _, _, data in graph.edges(node, data=True):
                neighbor_id = data["segment_id"]
                if neighbor_id != seg.segment_id:
                    seg_neighbors.add(neighbor_id)
        seg.centerline_voxels  # keep for clarity (no change)
    # The neighbor information is implicit in graph; nothing to store separately.


def kd_assign_segments(
    mask: np.ndarray,
    skeleton: np.ndarray,
    segment_graph: SegmentGraph,
) -> Tuple[np.ndarray, np.ndarray]:
    cl_coords = np.argwhere(skeleton)
    if cl_coords.size == 0:
        raise ValueError("Skeleton is empty – cannot assign segments.")
    seg_id_map = np.zeros(skeleton.shape, dtype=np.int32)
    for seg in segment_graph.segments.values():
        coords = np.array(seg.centerline_voxels, dtype=int)
        seg_id_map[coords[:, 0], coords[:, 1], coords[:, 2]] = seg.segment_id

    zero_mask = skeleton & (seg_id_map == 0)
    if np.any(zero_mask):
        nonzero_coords = np.argwhere(seg_id_map > 0)
        if nonzero_coords.size == 0:
            raise RuntimeError("No labelled centerline voxels available for assignment.")
        kd_nonzero = cKDTree(nonzero_coords)
        zero_coords = np.argwhere(zero_mask)
        _, idx = kd_nonzero.query(zero_coords, k=1)
        nearest = nonzero_coords[idx]
        seg_ids = seg_id_map[
            nearest[:, 0],
            nearest[:, 1],
            nearest[:, 2],
        ]
        seg_id_map[
            zero_coords[:, 0],
            zero_coords[:, 1],
            zero_coords[:, 2],
        ] = seg_ids

    kd_tree = cKDTree(cl_coords)
    fg_coords = np.argwhere(mask)
    _, indices = kd_tree.query(fg_coords, k=1)
    nearest_coords = cl_coords[indices]
    seg_ids = seg_id_map[
        nearest_coords[:, 0],
        nearest_coords[:, 1],
        nearest_coords[:, 2],
    ]
    label_volume = np.zeros(mask.shape, dtype=np.int32)
    label_volume[fg_coords[:, 0], fg_coords[:, 1], fg_coords[:, 2]] = seg_ids
    return label_volume, seg_id_map


def neighbor_offsets(connectivity: int) -> List[Tuple[Coordinate, float]]:
    offsets: List[Tuple[Coordinate, float]] = []
    for dz in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dz == dy == dx == 0:
                    continue
                if connectivity == 6 and abs(dz) + abs(dy) + abs(dx) != 1:
                    continue
                if connectivity == 18 and abs(dz) + abs(dy) + abs(dx) > 2:
                    continue
                offsets.append(((dz, dy, dx), 0.0))
    return offsets


def precompute_step_costs(
    offsets: List[Tuple[Coordinate, float]],
    spacing: Tuple[float, float, float],
) -> List[Tuple[Coordinate, float]]:
    result: List[Tuple[Coordinate, float]] = []
    for (dz, dy, dx), _ in offsets:
        cost = math.sqrt(
            (dz * spacing[0]) ** 2 + (dy * spacing[1]) ** 2 + (dx * spacing[2]) ** 2
        )
        result.append(((dz, dy, dx), cost))
    return result


def extract_ball_indices(
    mask: np.ndarray,
    center: Coordinate,
    radius_mm: float,
    spacing: Tuple[float, float, float],
) -> List[Coordinate]:
    if radius_mm <= 0:
        return []
    zc, yc, xc = center
    shape = mask.shape
    radius_vox = (
        int(math.ceil(radius_mm / spacing[0])),
        int(math.ceil(radius_mm / spacing[1])),
        int(math.ceil(radius_mm / spacing[2])),
    )
    coords: List[Coordinate] = []
    for z in range(max(0, zc - radius_vox[0]), min(shape[0], zc + radius_vox[0] + 1)):
        dz_mm = (z - zc) * spacing[0]
        for y in range(max(0, yc - radius_vox[1]), min(shape[1], yc + radius_vox[1] + 1)):
            dy_mm = (y - yc) * spacing[1]
            for x in range(max(0, xc - radius_vox[2]), min(shape[2], xc + radius_vox[2] + 1)):
                dx_mm = (x - xc) * spacing[2]
                if dz_mm * dz_mm + dy_mm * dy_mm + dx_mm * dx_mm <= radius_mm * radius_mm:
                    if mask[z, y, x]:
                        coords.append((z, y, x))
    return coords


def segment_prefix(
    segment: SegmentMeta,
    node_id: int,
    prefix_length: int,
    node_positions: Dict[int, Coordinate],
) -> List[Coordinate]:
    coords = segment.centerline_voxels
    if prefix_length <= 0 or not coords:
        return []
    if segment.node_u == node_id:
        return coords[: min(prefix_length, len(coords))]
    if segment.node_v == node_id:
        return list(reversed(coords))[: min(prefix_length, len(coords))]
    node_coord = node_positions[node_id]
    distances = [abs(c[0] - node_coord[0]) + abs(c[1] - node_coord[1]) + abs(c[2] - node_coord[2]) for c in coords]
    idx = int(np.argmin(distances))
    start = max(0, idx - prefix_length // 2)
    end = min(len(coords), start + prefix_length)
    return coords[start:end]


def geodesic_refine(
    label_volume: np.ndarray,
    mask: np.ndarray,
    segment_graph: SegmentGraph,
    distance_map: np.ndarray,
    spacing: Tuple[float, float, float],
    radius_scale: float,
    connectivity: int,
    prefix_length: int,
) -> np.ndarray:
    offsets = precompute_step_costs(neighbor_offsets(connectivity), spacing)
    refined = label_volume.copy()
    node_infos: List[Dict[str, object]] = []
    for node_id in segment_graph.graph.nodes:
        degree = segment_graph.graph.degree(node_id)
        if degree < 3:
            continue
        center = segment_graph.node_positions[node_id]
        radius_mm = radius_scale * max(segment_graph.node_radii[node_id], 1e-3)
        ball_coords = extract_ball_indices(mask, center, radius_mm, spacing)
        if len(ball_coords) <= degree:
            continue
        node_infos.append(
            {
                "node_id": node_id,
                "center": center,
                "radius": radius_mm,
                "coords": ball_coords,
            }
        )
    if not node_infos:
        return refined

    parents = list(range(len(node_infos)))

    def find(i: int) -> int:
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parents[rj] = ri

    def center_distance_mm(a: Coordinate, b: Coordinate) -> float:
        dz = (a[0] - b[0]) * spacing[0]
        dy = (a[1] - b[1]) * spacing[1]
        dx = (a[2] - b[2]) * spacing[2]
        return math.sqrt(dz * dz + dy * dy + dx * dx)

    for i in range(len(node_infos)):
        for j in range(i + 1, len(node_infos)):
            if center_distance_mm(node_infos[i]["center"], node_infos[j]["center"]) <= node_infos[i]["radius"] + node_infos[j]["radius"]:
                union(i, j)

    clusters: Dict[int, List[Dict[str, object]]] = {}
    for idx, info in enumerate(node_infos):
        root = find(idx)
        clusters.setdefault(root, []).append(info)

    for members in clusters.values():
        ball_set: set[Coordinate] = set()
        for info in members:
            ball_set.update(info["coords"])  # type: ignore[arg-type]
        if not ball_set:
            continue
        seeds: Dict[int, List[Coordinate]] = {}
        for info in members:
            node_id = info["node_id"]  # type: ignore[index]
            center = segment_graph.node_positions[node_id]
            for _, neighbor, data in segment_graph.graph.edges(node_id, data=True):
                seg_id = data["segment_id"]
                if seg_id not in segment_graph.segments:
                    continue
                prefix = segment_prefix(
                    segment_graph.segments[seg_id],
                    node_id,
                    prefix_length,
                    segment_graph.node_positions,
                )
                prefix_in_ball = [coord for coord in prefix if coord in ball_set]
                if not prefix_in_ball:
                    prefix_in_ball = [center]
                seeds.setdefault(seg_id, []).extend(prefix_in_ball)
        if len(seeds) < 2:
            continue
        ball_coords = list(ball_set)
        assignments = multisource_geodesic(ball_coords, seeds, offsets)
        for coord, seg_id in assignments.items():
            refined[coord] = seg_id
    return refined


def multisource_geodesic(
    ball_coords: List[Coordinate],
    seeds: Dict[int, List[Coordinate]],
    offsets: List[Tuple[Coordinate, float]],
) -> Dict[Coordinate, int]:
    import heapq

    ball_set = set(ball_coords)
    dist_map: Dict[Coordinate, Tuple[float, int]] = {coord: (math.inf, -1) for coord in ball_coords}
    heap: List[Tuple[float, int, Coordinate]] = []
    for seg_id, coords in seeds.items():
        for coord in coords:
            if coord in ball_set:
                dist_map[coord] = (0.0, seg_id)
                heapq.heappush(heap, (0.0, seg_id, coord))
    while heap:
        dist, seg_id, coord = heapq.heappop(heap)
        if dist > dist_map[coord][0]:
            continue
        cz, cy, cx = coord
        for (dz, dy, dx), step_cost in offsets:
            nb = (cz + dz, cy + dy, cx + dx)
            if nb not in ball_set:
                continue
            new_dist = dist + step_cost
            if new_dist < dist_map[nb][0]:
                dist_map[nb] = (new_dist, seg_id)
                heapq.heappush(heap, (new_dist, seg_id, nb))
    return {coord: seg for coord, (_, seg) in dist_map.items() if seg > 0}


def merge_junction_zones(
    label_volume: np.ndarray,
    mask: np.ndarray,
    segment_graph: SegmentGraph,
    spacing: Tuple[float, float, float],
    radius_scale: float,
    enable_merge: bool = True,
) -> np.ndarray:
    """
    Merge fragmented labels in junction zones using dominant label strategy.
    
    For each junction node (degree >= 3):
    1. Define a junction zone as a ball around the node
    2. Count label occurrences in the zone
    3. Replace all labels in the zone with the dominant (most frequent) label
    
    This prevents label tearing at bifurcations caused by overlapping sphere cuts.
    
    Args:
        label_volume: Current label assignment
        mask: Binary vessel mask
        segment_graph: Segment graph with nodes and radii
        spacing: Voxel spacing (z, y, x) in mm
        radius_scale: Multiplier for junction zone radius (relative to node radius)
        enable_merge: If False, return label_volume unchanged
        
    Returns:
        Updated label_volume with merged junction zones
    """
    if not enable_merge:
        return label_volume
    
    refined = label_volume.copy()
    junction_nodes = [
        node_id for node_id in segment_graph.graph.nodes 
        if segment_graph.graph.degree(node_id) >= 3
    ]
    
    if not junction_nodes:
        return refined
    
    # Track which voxels have been processed to avoid double-processing
    processed_voxels: set[Coordinate] = set()
    
    # Collect all junction zones first, then merge overlapping ones
    junction_zones: List[Dict[str, object]] = []
    
    for node_id in junction_nodes:
        center = segment_graph.node_positions[node_id]
        node_radius_mm = max(segment_graph.node_radii[node_id], 1e-3)
        zone_radius_mm = radius_scale * node_radius_mm
        
        # Extract ball coordinates within mask
        ball_coords = extract_ball_indices(mask, center, zone_radius_mm, spacing)
        
        if len(ball_coords) == 0:
            continue
        
        junction_zones.append({
            "node_id": node_id,
            "center": center,
            "radius": zone_radius_mm,
            "coords": ball_coords,
        })
    
    if not junction_zones:
        return refined
    
    # Merge overlapping junction zones using union-find
    parents = list(range(len(junction_zones)))
    
    def find(i: int) -> int:
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i
    
    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parents[rj] = ri
    
    # Merge zones that overlap
    for i in range(len(junction_zones)):
        for j in range(i + 1, len(junction_zones)):
            center_i = junction_zones[i]["center"]
            center_j = junction_zones[j]["center"]
            radius_i = junction_zones[i]["radius"]
            radius_j = junction_zones[j]["radius"]
            
            # Calculate distance between centers
            dz = (center_i[0] - center_j[0]) * spacing[0]
            dy = (center_i[1] - center_j[1]) * spacing[1]
            dx = (center_i[2] - center_j[2]) * spacing[2]
            distance_mm = math.sqrt(dz * dz + dy * dy + dx * dx)
            
            # Merge if zones overlap
            if distance_mm <= radius_i + radius_j:
                union(i, j)
    
    # Group zones by their root
    zone_clusters: Dict[int, List[Dict[str, object]]] = {}
    for idx, zone in enumerate(junction_zones):
        root = find(idx)
        zone_clusters.setdefault(root, []).append(zone)
    
    # Process each cluster of merged zones
    for cluster in zone_clusters.values():
        # Combine all coordinates from zones in this cluster
        all_coords: set[Coordinate] = set()
        for zone in cluster:
            all_coords.update(zone["coords"])  # type: ignore[arg-type]
        
        # Filter to only unprocessed voxels within mask
        zone_voxels = [
            coord for coord in all_coords 
            if coord not in processed_voxels and mask[coord]
        ]
        
        if len(zone_voxels) == 0:
            continue
        
        # Count label occurrences in this junction zone
        label_counts: Dict[int, int] = {}
        for coord in zone_voxels:
            label = int(refined[coord])
            if label > 0:  # Only count non-zero labels
                label_counts[label] = label_counts.get(label, 0) + 1
        
        if not label_counts:
            continue
        
        # Find dominant label (most frequent)
        dominant_label = max(label_counts.items(), key=lambda x: x[1])[0]
        
        # Replace all labels in zone with dominant label
        for coord in zone_voxels:
            if refined[coord] != dominant_label:
                refined[coord] = dominant_label
            processed_voxels.add(coord)
    
    return refined


def fill_unlabeled(
    mask: np.ndarray,
    label_volume: np.ndarray,
    skeleton: np.ndarray,
    seg_id_map: np.ndarray,
) -> np.ndarray:
    unlabeled_mask = mask & (label_volume == 0)
    if not np.any(unlabeled_mask):
        return label_volume
    cl_coords = np.argwhere(skeleton)
    kd_tree = cKDTree(cl_coords)
    unlabeled_coords = np.argwhere(unlabeled_mask)
    _, indices = kd_tree.query(unlabeled_coords, k=1)
    nearest_coords = cl_coords[indices]
    seg_ids = seg_id_map[
        nearest_coords[:, 0],
        nearest_coords[:, 1],
        nearest_coords[:, 2],
    ]
    label_volume[unlabeled_coords[:, 0], unlabeled_coords[:, 1], unlabeled_coords[:, 2]] = seg_ids
    return label_volume


def segment_direction(
    segment: SegmentMeta,
    node_id: int,
    node_positions: Dict[int, Coordinate],
    spacing: Tuple[float, float, float],
) -> np.ndarray:
    if node_id == segment.node_u:
        other = segment.node_v
    elif node_id == segment.node_v:
        other = segment.node_u
    else:
        raise ValueError("Segment not incident to node.")
    a = node_positions[node_id]
    b = node_positions[other]
    vec = np.array(
        [
            (b[0] - a[0]) * spacing[0],
            (b[1] - a[1]) * spacing[1],
            (b[2] - a[2]) * spacing[2],
        ],
        dtype=float,
    )
    norm = np.linalg.norm(vec)
    if norm == 0:
        return vec
    return vec / norm


def select_merge_candidate(
    segment: SegmentMeta,
    segment_graph: SegmentGraph,
    spacing: Tuple[float, float, float],
    angle_thr_deg: float,
    radius_ratio_thr: float,
) -> Optional[int]:
    candidates: List[Tuple[float, int]] = []
    for node in (segment.node_u, segment.node_v):
        degree = segment_graph.graph.degree(node)
        if degree < 2:
            continue
        seg_dir = segment_direction(segment, node, segment_graph.node_positions, spacing)
        for _, _, data in segment_graph.graph.edges(node, data=True):
            neighbor_id = data["segment_id"]
            if neighbor_id == segment.segment_id:
                continue
            neighbor = segment_graph.segments.get(neighbor_id)
            if neighbor is None:
                continue
            neigh_dir = segment_direction(neighbor, node, segment_graph.node_positions, spacing)
            if np.linalg.norm(seg_dir) == 0 or np.linalg.norm(neigh_dir) == 0:
                continue
            angle = math.degrees(
                math.acos(np.clip(np.dot(seg_dir, neigh_dir), -1.0, 1.0))
            )
            if angle > angle_thr_deg:
                continue
            radius_ratio = abs(segment.mean_radius_mm - neighbor.mean_radius_mm) / max(
                segment.mean_radius_mm,
                neighbor.mean_radius_mm,
                1e-6,
            )
            if radius_ratio > radius_ratio_thr:
                continue
            candidates.append((angle, neighbor_id))
    if not candidates:
        return None
    candidates.sort()
    return candidates[0][1]


def merge_short_segments(
    label_volume: np.ndarray,
    segment_graph: SegmentGraph,
    spacing: Tuple[float, float, float],
    length_thr_mm: float,
    angle_thr_deg: float,
    radius_ratio_thr: float,
    branch_min_length_mm: float,
    branch_min_large_mm: float,
    radius_adapt_thresh_mm: float,
) -> Tuple[np.ndarray, SegmentGraph]:
    if length_thr_mm <= 0:
        return label_volume, segment_graph
    updated_labels = label_volume.copy()
    to_remove: List[int] = []
    for seg_id, segment in list(segment_graph.segments.items()):
        local_min = branch_min_length_mm
        if (
            segment_graph.node_radii.get(segment.node_u, 0.0) > radius_adapt_thresh_mm
            or segment_graph.node_radii.get(segment.node_v, 0.0) > radius_adapt_thresh_mm
        ):
            local_min = max(local_min, branch_min_large_mm)
        effective_thr = max(length_thr_mm, local_min)
        if segment.length_mm >= effective_thr:
            continue
        candidate_id = select_merge_candidate(
            segment,
            segment_graph,
            spacing,
            angle_thr_deg,
            radius_ratio_thr,
        )
        if candidate_id is None:
            continue
        updated_labels[updated_labels == seg_id] = candidate_id
        target = segment_graph.segments[candidate_id]
        total_voxels = target.n_centerline_voxels + segment.n_centerline_voxels
        if total_voxels > 0:
            target.mean_radius_mm = (
                target.mean_radius_mm * target.n_centerline_voxels
                + segment.mean_radius_mm * segment.n_centerline_voxels
            ) / total_voxels
        target.length_mm += segment.length_mm
        target.n_centerline_voxels = total_voxels
        target.centerline_voxels.extend(segment.centerline_voxels)
        if segment_graph.graph.has_edge(segment.node_u, segment.node_v):
            edge_data = segment_graph.graph[segment.node_u][segment.node_v]
            if edge_data.get("segment_id") == seg_id:
                segment_graph.graph.remove_edge(segment.node_u, segment.node_v)
        to_remove.append(seg_id)
    for seg_id in to_remove:
        segment_graph.segments.pop(seg_id, None)
    refresh_segment_neighbors(segment_graph.graph, segment_graph.segments)
    return updated_labels, segment_graph


def second_pass_merge(
    label_volume: np.ndarray,
    segment_graph: SegmentGraph,
    spacing: Tuple[float, float, float],
    angle_thr_deg: float,
    radius_ratio_thr: float,
    max_combined_length_mm: float,
) -> Tuple[np.ndarray, SegmentGraph]:
    if max_combined_length_mm <= 0:
        return label_volume, segment_graph
    updated_labels = label_volume.copy()
    merged = True
    while merged:
        merged = False
        for seg_id, segment in list(segment_graph.segments.items()):
            candidate_id = select_merge_candidate(
                segment,
                segment_graph,
                spacing,
                angle_thr_deg,
                radius_ratio_thr,
            )
            if candidate_id is None:
                continue
            candidate = segment_graph.segments.get(candidate_id)
            if candidate is None:
                continue
            if segment.length_mm + candidate.length_mm > max_combined_length_mm:
                continue
            updated_labels[updated_labels == seg_id] = candidate_id
            total_voxels = candidate.n_centerline_voxels + segment.n_centerline_voxels
            if total_voxels > 0:
                candidate.mean_radius_mm = (
                    candidate.mean_radius_mm * candidate.n_centerline_voxels
                    + segment.mean_radius_mm * segment.n_centerline_voxels
                ) / total_voxels
            candidate.length_mm += segment.length_mm
            candidate.n_centerline_voxels = total_voxels
            candidate.centerline_voxels.extend(segment.centerline_voxels)
            if segment_graph.graph.has_edge(segment.node_u, segment.node_v):
                edge_data = segment_graph.graph[segment.node_u][segment.node_v]
                if edge_data.get("segment_id") == seg_id:
                    segment_graph.graph.remove_edge(segment.node_u, segment.node_v)
            segment_graph.segments.pop(seg_id, None)
            merged = True
            break
    refresh_segment_neighbors(segment_graph.graph, segment_graph.segments)
    return updated_labels, segment_graph


def curvature_merge_segments(
    label_volume: np.ndarray,
    segment_graph: SegmentGraph,
    spacing: Tuple[float, float, float],
    angle_thr_deg: float,
    length_thr_mm: float,
    radius_ratio_thr: float,
) -> Tuple[np.ndarray, SegmentGraph]:
    if length_thr_mm <= 0:
        return label_volume, segment_graph
    updated_labels = label_volume.copy()
    changed = True
    while changed:
        changed = False
        for node_id in list(segment_graph.graph.nodes):
            incident = list(segment_graph.graph.edges(node_id, data=True))
            if len(incident) < 3:
                continue
            vectors: Dict[int, np.ndarray] = {}
            for _, _, data in incident:
                seg_id = data["segment_id"]
                seg = segment_graph.segments.get(seg_id)
                if seg is None:
                    continue
                vectors[seg_id] = segment_direction(seg, node_id, segment_graph.node_positions, spacing)
            for seg_id, direction in vectors.items():
                segment = segment_graph.segments.get(seg_id)
                if segment is None or segment.length_mm >= length_thr_mm:
                    continue
                for other_id, other_dir in vectors.items():
                    if other_id == seg_id:
                        continue
                    dot_val = np.clip(np.dot(direction, other_dir), -1.0, 1.0)
                    angle = math.degrees(math.acos(dot_val))
                    if angle > angle_thr_deg:
                        continue
                    other = segment_graph.segments.get(other_id)
                    if other is None:
                        continue
                    radius_ratio = abs(segment.mean_radius_mm - other.mean_radius_mm) / max(
                        segment.mean_radius_mm,
                        other.mean_radius_mm,
                        1e-6,
                    )
                    if radius_ratio > radius_ratio_thr:
                        continue
                    updated_labels[updated_labels == seg_id] = other_id
                    total_voxels = other.n_centerline_voxels + segment.n_centerline_voxels
                    if total_voxels > 0:
                        other.mean_radius_mm = (
                            other.mean_radius_mm * other.n_centerline_voxels
                            + segment.mean_radius_mm * segment.n_centerline_voxels
                        ) / total_voxels
                    other.length_mm += segment.length_mm
                    other.n_centerline_voxels = total_voxels
                    other.centerline_voxels.extend(segment.centerline_voxels)
                    if segment_graph.graph.has_edge(segment.node_u, segment.node_v):
                        edge_data = segment_graph.graph[segment.node_u][segment.node_v]
                        if edge_data.get("segment_id") == seg_id:
                            segment_graph.graph.remove_edge(segment.node_u, segment.node_v)
                    segment_graph.segments.pop(seg_id, None)
                    changed = True
                    break
                if changed:
                    break
            if changed:
                break
    refresh_segment_neighbors(segment_graph.graph, segment_graph.segments)
    return updated_labels, segment_graph


def remove_isolated_nodes(segment_graph: SegmentGraph) -> None:
    isolated = [node for node in list(segment_graph.graph.nodes) if segment_graph.graph.degree(node) == 0]
    for node in isolated:
        segment_graph.graph.remove_node(node)
        segment_graph.node_positions.pop(node, None)
        segment_graph.node_radii.pop(node, None)


def drop_small_components(
    label_volume: np.ndarray,
    segment_graph: SegmentGraph,
    keep_components: int,
    min_voxels: int,
) -> Tuple[np.ndarray, SegmentGraph]:
    components = list(nx.connected_components(segment_graph.graph))
    if not components:
        return label_volume, segment_graph

    edge_lookup: Dict[Tuple[int, int], int] = {
        tuple(sorted((u, v))): data["segment_id"] for u, v, data in segment_graph.graph.edges(data=True)
    }

    comp_metrics: List[Tuple[int, float, set[int], set[int]]] = []
    for comp in components:
        seg_ids: set[int] = set()
        for u in comp:
            for v in segment_graph.graph.neighbors(u):
                if v not in comp:
                    continue
                seg_ids.add(edge_lookup[tuple(sorted((u, v)))])
        volume = int(np.count_nonzero(np.isin(label_volume, list(seg_ids)))) if seg_ids else 0
        total_length = sum(
            segment_graph.segments[sid].length_mm for sid in seg_ids if sid in segment_graph.segments
        )
        comp_metrics.append((volume, total_length, set(comp), seg_ids))

    comp_metrics.sort(reverse=True, key=lambda x: (x[0], x[1]))
    valid = [info for info in comp_metrics if info[0] >= min_voxels]
    if len(valid) >= keep_components:
        keep_candidates = valid[:keep_components]
    else:
        keep_candidates = comp_metrics[:keep_components]
    if min_voxels > 0:
        filtered = [info for info in keep_candidates if info[0] >= min_voxels]
        if filtered:
            keep_candidates = filtered
        elif keep_candidates:
            keep_candidates = [keep_candidates[0]]

    if not keep_candidates:
        return label_volume, segment_graph

    keep_nodes = set().union(*(nodes for _, _, nodes, _ in keep_candidates))
    keep_seg_ids = {
        data["segment_id"]
        for u, v, data in segment_graph.graph.edges(data=True)
        if u in keep_nodes and v in keep_nodes
    }

    kept_coords: List[Coordinate] = []
    kept_ids: List[int] = []
    for seg_id in keep_seg_ids:
        seg = segment_graph.segments.get(seg_id)
        if seg is None:
            continue
        kept_coords.extend(seg.centerline_voxels)
        kept_ids.extend([seg_id] * len(seg.centerline_voxels))

    kd_tree = cKDTree(np.array(kept_coords, dtype=float)) if kept_coords else None
    keep_ids_array = np.array(kept_ids, dtype=int) if kept_coords else None

    for u, v, data in list(segment_graph.graph.edges(data=True)):
        seg_id = data["segment_id"]
        if seg_id not in segment_graph.segments:
            continue
        if u in keep_nodes and v in keep_nodes:
            continue
        seg = segment_graph.segments[seg_id]
        if kd_tree is not None and seg.centerline_voxels:
            coords = np.array(seg.centerline_voxels, dtype=float)
            _, idx = kd_tree.query(coords, k=1)
            targets = keep_ids_array[idx]
            for coord, target in zip(seg.centerline_voxels, targets):
                label_volume[coord] = target
        segment_graph.graph.remove_edge(u, v)
        segment_graph.segments.pop(seg_id, None)

    remove_nodes = [node for node in list(segment_graph.graph.nodes) if node not in keep_nodes]
    for node in remove_nodes:
        if node in segment_graph.graph:
            segment_graph.graph.remove_node(node)
        segment_graph.node_positions.pop(node, None)
        segment_graph.node_radii.pop(node, None)

    refresh_segment_neighbors(segment_graph.graph, segment_graph.segments)
    return label_volume, segment_graph


def prune_leaf_segments(
    label_volume: np.ndarray,
    segment_graph: SegmentGraph,
    spacing: Tuple[float, float, float],
    leaf_length_mm: float,
) -> Tuple[np.ndarray, SegmentGraph]:
    if leaf_length_mm <= 0:
        return label_volume, segment_graph
    updated_labels = label_volume.copy()
    merged = True
    while merged:
        merged = False
        for seg_id, segment in list(segment_graph.segments.items()):
            if segment.length_mm >= leaf_length_mm:
                continue
            deg_u = segment_graph.graph.degree(segment.node_u)
            deg_v = segment_graph.graph.degree(segment.node_v)
            if deg_u == 1 and deg_v == 1:
                # isolated stub; remove whichever node arbitrarily
                leaf_node = segment.node_u
                branch_node = segment.node_v
            elif deg_u == 1:
                leaf_node = segment.node_u
                branch_node = segment.node_v
            elif deg_v == 1:
                leaf_node = segment.node_v
                branch_node = segment.node_u
            else:
                continue
            candidates = []
            seg_dir = segment_direction(segment, branch_node, segment_graph.node_positions, spacing)
            for _, _, data in segment_graph.graph.edges(branch_node, data=True):
                neighbor_id = data["segment_id"]
                if neighbor_id == seg_id:
                    continue
                neighbor = segment_graph.segments.get(neighbor_id)
                if neighbor is None:
                    continue
                neigh_dir = segment_direction(neighbor, branch_node, segment_graph.node_positions, spacing)
                if np.linalg.norm(seg_dir) == 0 or np.linalg.norm(neigh_dir) == 0:
                    angle = 0.0
                else:
                    angle = math.degrees(math.acos(np.clip(np.dot(seg_dir, neigh_dir), -1.0, 1.0)))
                candidates.append((angle, neighbor))
            if not candidates:
                continue
            candidates.sort()
            target = candidates[0][1]
            updated_labels[updated_labels == seg_id] = target.segment_id
            total_voxels = target.n_centerline_voxels + segment.n_centerline_voxels
            if total_voxels > 0:
                target.mean_radius_mm = (
                    target.mean_radius_mm * target.n_centerline_voxels
                    + segment.mean_radius_mm * segment.n_centerline_voxels
                ) / total_voxels
            target.length_mm += segment.length_mm
            target.n_centerline_voxels = total_voxels
            target.centerline_voxels.extend(segment.centerline_voxels)
            if segment_graph.graph.has_edge(segment.node_u, segment.node_v):
                segment_graph.graph.remove_edge(segment.node_u, segment.node_v)
            segment_graph.segments.pop(seg_id, None)
            if segment_graph.graph.degree(leaf_node) == 0:
                segment_graph.graph.remove_node(leaf_node)
                segment_graph.node_positions.pop(leaf_node, None)
                segment_graph.node_radii.pop(leaf_node, None)
            merged = True
            break
    refresh_segment_neighbors(segment_graph.graph, segment_graph.segments)
    return updated_labels, segment_graph


def save_nifti(
    volume: np.ndarray,
    spacing: Tuple[float, float, float],
    path: Path,
    reference_path: Optional[Path] = None,
) -> None:
    """
    Save NIfTI/NRRD volume, preserving orientation from reference image.
    
    Args:
        volume: Volume data to save
        spacing: Voxel spacing (z, y, x) in mm
        path: Output file path
        reference_path: Reference image path to copy orientation/affine from
    """
    if nib is not None:
        affine = None
        
        # Try to load affine from reference file to preserve orientation
        if reference_path is not None and reference_path.exists():
            try:
                suffix = "".join(reference_path.suffixes).lower()
                if suffix.endswith(".nii") or suffix.endswith(".nii.gz"):
                    ref_img = nib.load(str(reference_path))
                    ref_affine = ref_img.affine.copy()
                    ref_spacing = tuple(float(v) for v in ref_img.header.get_zooms()[:3])
                    
                    # Use original affine if spacing matches
                    if len(ref_spacing) == 3 and all(abs(ref_spacing[i] - spacing[i]) < 1e-6 for i in range(3)):
                        affine = ref_affine
                    else:
                        # Update spacing while preserving orientation
                        # Extract rotation matrix (normalize columns to get unit direction vectors)
                        rotation = ref_affine[:3, :3]
                        # Normalize each column to get direction vectors
                        for i in range(3):
                            direction_vec = rotation[:, i]
                            norm = np.linalg.norm(direction_vec)
                            if norm > 1e-6:
                                # Preserve direction, scale by new spacing
                                rotation[:, i] = direction_vec / norm * spacing[i]
                        # Construct new affine with updated spacing but same rotation and origin
                        affine = np.eye(4)
                        affine[:3, :3] = rotation
                        affine[:3, 3] = ref_affine[:3, 3]  # Preserve origin
            except Exception:
                pass
        
        # Fallback to simple diagonal affine if no reference
        if affine is None:
            affine = np.diag([spacing[0], spacing[1], spacing[2], 1.0])
        
        img = nib.Nifti1Image(volume.astype(np.int32), affine=affine)
        nib.save(img, str(path))
        return
    
    if sitk is None:
        raise RuntimeError("Install nibabel or SimpleITK to save NIfTI.")
    
    # SimpleITK save
    img = sitk.GetImageFromArray(volume.astype(np.int32))
    img.SetSpacing(spacing[::-1])  # SimpleITK uses (x, y, z) but we have (z, y, x)
    
    # Try to copy orientation from reference file
    if reference_path is not None and reference_path.exists():
        try:
            ref_img = sitk.ReadImage(str(reference_path))
            # Copy direction and origin to preserve orientation
            img.SetDirection(ref_img.GetDirection())
            img.SetOrigin(ref_img.GetOrigin())
            # Also try to match spacing if possible
            ref_spacing = ref_img.GetSpacing()
            if len(ref_spacing) == 3:
                # Check if spacing matches (accounting for axis order)
                # Reference spacing is (x, y, z), our spacing is (z, y, x)
                ref_spacing_xyz = ref_spacing
                our_spacing_xyz = (spacing[2], spacing[1], spacing[0])
                if np.allclose(ref_spacing_xyz, our_spacing_xyz, atol=1e-4):
                    img.SetSpacing(ref_spacing)
                else:
                    # Use our spacing but preserve direction
                    img.SetSpacing(our_spacing_xyz)
        except Exception:
            pass
    
    sitk.WriteImage(img, str(path))


def voxel_to_mm(coord: Coordinate, spacing: Tuple[float, float, float]) -> List[float]:
    return [coord[0] * spacing[0], coord[1] * spacing[1], coord[2] * spacing[2]]


def segments_to_json(
    segment_graph: SegmentGraph,
    label_volume: np.ndarray,
    spacing: Tuple[float, float, float],
) -> Dict[str, object]:
    segments_payload: List[Dict[str, object]] = []
    for seg_id, segment in sorted(segment_graph.segments.items()):
        n_voxels = int(np.count_nonzero(label_volume == seg_id))
        payload = {
            "id": int(seg_id),
            "node_u": int(segment.node_u),
            "node_v": int(segment.node_v),
            "node_u_coord_vox": [int(v) for v in segment_graph.node_positions[segment.node_u]],
            "node_v_coord_vox": [int(v) for v in segment_graph.node_positions[segment.node_v]],
            "node_u_coord_mm": voxel_to_mm(segment_graph.node_positions[segment.node_u], spacing),
            "node_v_coord_mm": voxel_to_mm(segment_graph.node_positions[segment.node_v], spacing),
            "length_mm": float(segment.length_mm),
            "mean_radius_mm": float(segment.mean_radius_mm),
            "n_voxels": n_voxels,
        }
        segments_payload.append(payload)
    nodes_payload = [
        {
            "id": int(node_id),
            "coord_vox": [int(v) for v in coord],
            "coord_mm": voxel_to_mm(coord, spacing),
            "radius_mm": float(segment_graph.node_radii[node_id]),
            "degree": int(segment_graph.graph.degree(node_id)),
        }
        for node_id, coord in sorted(segment_graph.node_positions.items())
    ]
    return {"segments": segments_payload, "nodes": nodes_payload}


def save_centerlines_json(
    path: Path,
    segment_graph: SegmentGraph,
    spacing: Tuple[float, float, float],
) -> None:
    payload = {
        "centerlines": [
            {
                "id": int(seg.segment_id),
                "node_u": int(seg.node_u),
                "node_v": int(seg.node_v),
                "coords_vox": [[int(v) for v in c] for c in seg.centerline_voxels],
                "coords_mm": [voxel_to_mm(c, spacing) for c in seg.centerline_voxels],
            }
            for seg in sorted(segment_graph.segments.values(), key=lambda s: s.segment_id)
        ]
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def diagnostics(
    segment_graph: SegmentGraph,
    label_volume: np.ndarray,
    mask: np.ndarray,
) -> Dict[str, float]:
    graph = segment_graph.graph
    components = max(nx.number_connected_components(graph), 1)
    cycles = len(nx.cycle_basis(graph))
    nodes = graph.number_of_nodes()
    edges = graph.number_of_edges()
    segments = len(segment_graph.segments)
    unlabeled = int(np.sum(mask & (label_volume == 0)))
    short_segments = sum(1 for seg in segment_graph.segments.values() if seg.length_mm < 2.0)
    short_ratio = short_segments / max(segments, 1)
    return {
        "components": float(components),
        "cycles": float(cycles),
        "nodes": float(nodes),
        "edges": float(edges),
        "segments": float(segments),
        "unlabeled_voxels": float(unlabeled),
        "short_segments": float(short_segments),
        "short_ratio": float(short_ratio),
    }


def print_report(stats: Dict[str, float], segment_graph: SegmentGraph) -> None:
    print("=== Segment Report ===")
    print(f"Nodes: {int(stats['nodes'])}, Edges: {int(stats['edges'])}, Segments: {int(stats['segments'])}")
    print(f"Components: {int(stats['components'])}, Cycles: {int(stats['cycles'])}")
    print(f"Unlabeled voxels within mask: {int(stats['unlabeled_voxels'])}")
    print(f"Short segments (<2mm): {int(stats['short_segments'])} ({stats['short_ratio']*100:.2f}%)")
    lengths = [seg.length_mm for seg in segment_graph.segments.values()]
    if lengths:
        print(
            f"Length mm: min={min(lengths):.2f}, median={np.median(lengths):.2f}, max={max(lengths):.2f}"
        )
    radii = [seg.mean_radius_mm for seg in segment_graph.segments.values()]
    if radii:
        print(
            f"Radius mm: min={min(radii):.2f}, median={np.median(radii):.2f}, max={max(radii):.2f}"
        )


def visualize_junctions(
    label_volume: np.ndarray,
    mask: np.ndarray,
    segment_graph: SegmentGraph,
    spacing: Tuple[float, float, float],
    count: int,
    seed: int,
) -> None:
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except ImportError:  # pragma: no cover - optional path
        print("matplotlib not available; skipping visualisation.")
        return
    random.seed(seed)
    junction_nodes = [node for node in segment_graph.graph.nodes if segment_graph.graph.degree(node) >= 3]
    if not junction_nodes:
        print("No junction nodes available for visualisation.")
        return
    samples = random.sample(junction_nodes, k=min(count, len(junction_nodes)))
    for node_id in samples:
        coord = segment_graph.node_positions[node_id]
        z = coord[0]
        plt.figure(figsize=(6, 6))
        plt.title(f"Junction {node_id} at z={z}")
        plt.imshow(label_volume[z], cmap="tab20", alpha=0.8)
        plt.contour(mask[z], levels=[0.5], colors="white", linewidths=0.5)
        plt.scatter([coord[2]], [coord[1]], c="red", marker="x")
        plt.show()


def assert_diagnostics(stats: Dict[str, float], args: argparse.Namespace) -> None:
    if stats["components"] > args.max_components:
        raise RuntimeError(f"components={int(stats['components'])} exceeds limit {args.max_components}")
    if stats["cycles"] > 0:
        raise RuntimeError("cycle_count must be 0 after corrections.")
    if stats["unlabeled_voxels"] > 0:
        raise RuntimeError(f"unlabeled voxels remain: {int(stats['unlabeled_voxels'])}")
    if stats["edges"] != stats["segments"]:
        raise RuntimeError("segments count must equal edge count after compression.")


def main() -> None:
    args = parse_args()
    mask, spacing_raw = load_volume(args.mask_path)
    spacing = ensure_spacing(spacing_raw, args.spacing_override)
    out_dir = args.out_dir or args.mask_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    mask = keep_topk_cc(mask, args.mask_topk)
    mask = morph_smooth(mask, args.morph_radius, args.sigma)
    distance_map = ndimage.distance_transform_edt(mask, sampling=spacing)
    skeleton = skeletonize_mask(mask)
    skeleton = bridge_endpoints(
        mask,
        skeleton,
        spacing,
        radius=args.bridge_radius_vox,
        max_length=args.bridge_max_length,
        cosine=args.bridge_cosine,
    )
    voxel_graph = build_voxel_graph(skeleton)
    voxel_graph = prune_short_twigs(voxel_graph, spacing, distance_map, args.prune_length_mm)
    voxel_graph = keep_topk_graph_components(voxel_graph, args.graph_topk)
    voxel_graph = enforce_tree(voxel_graph, distance_map)
    skeleton = graph_to_skeleton(voxel_graph, skeleton.shape)

    endpoints, junction_voxels = find_endpoints_and_junctions(voxel_graph)
    junction_clusters = cluster_junctions(voxel_graph, junction_voxels, distance_map)
    junction_clusters = merge_close_clusters(
        junction_clusters,
        spacing,
        args.junction_min_distance_mm,
    )

    segment_graph = compress_graph(
        voxel_graph,
        endpoints,
        junction_clusters,
        distance_map,
        spacing,
        angle_threshold_deg=args.junction_cluster_angle,
        angle_threshold_large_deg=args.junction_cluster_angle_large,
        radius_adapt_thresh_mm=args.radius_adapt_threshold_mm,
    )

    label_volume, seg_id_map = kd_assign_segments(mask, skeleton, segment_graph)

    if not args.quick:
        label_volume = geodesic_refine(
            label_volume,
            mask,
            segment_graph,
            distance_map,
            spacing,
            radius_scale=args.junction_radius_scale,
            connectivity=args.geodesic_neighborhood,
            prefix_length=args.geodesic_prefix_length,
        )
        
        # Merge fragmented labels in junction zones using dominant label strategy
        # This prevents over-segmentation at bifurcations caused by overlapping sphere cuts
        label_volume = merge_junction_zones(
            label_volume,
            mask,
            segment_graph,
            spacing,
            radius_scale=args.junction_zone_radius_scale,
            enable_merge=args.junction_zone_merge,
        )

    label_volume = fill_unlabeled(mask, label_volume, skeleton, seg_id_map)

    label_volume, segment_graph = merge_short_segments(
        label_volume,
        segment_graph,
        spacing,
        length_thr_mm=args.merge_length_mm,
        angle_thr_deg=args.merge_angle_deg,
        radius_ratio_thr=args.merge_radius_ratio,
        branch_min_length_mm=args.branch_min_length_mm,
        branch_min_large_mm=args.branch_min_large_mm,
        radius_adapt_thresh_mm=args.radius_adapt_threshold_mm,
    )

    label_volume, segment_graph = curvature_merge_segments(
        label_volume,
        segment_graph,
        spacing,
        angle_thr_deg=args.curvature_angle_deg,
        length_thr_mm=args.curvature_length_mm,
        radius_ratio_thr=args.curvature_radius_ratio,
    )

    label_volume, segment_graph = second_pass_merge(
        label_volume,
        segment_graph,
        spacing,
        angle_thr_deg=args.second_merge_angle_deg,
        radius_ratio_thr=args.second_merge_radius_ratio,
        max_combined_length_mm=args.second_merge_max_length_mm,
    )
    label_volume, segment_graph = prune_leaf_segments(
        label_volume,
        segment_graph,
        spacing,
        leaf_length_mm=args.leaf_prune_length_mm,
    )
    remove_isolated_nodes(segment_graph)
    label_volume, segment_graph = merge_short_segments(
        label_volume,
        segment_graph,
        spacing,
        length_thr_mm=args.merge_length_mm,
        angle_thr_deg=args.merge_angle_deg,
        radius_ratio_thr=args.merge_radius_ratio,
        branch_min_length_mm=args.branch_min_length_mm,
        branch_min_large_mm=args.branch_min_large_mm,
        radius_adapt_thresh_mm=args.radius_adapt_threshold_mm,
    )
    label_volume, segment_graph = second_pass_merge(
        label_volume,
        segment_graph,
        spacing,
        angle_thr_deg=args.second_merge_angle_deg,
        radius_ratio_thr=args.second_merge_radius_ratio,
        max_combined_length_mm=args.second_merge_max_length_mm,
    )
    label_volume, segment_graph = prune_leaf_segments(
        label_volume,
        segment_graph,
        spacing,
        leaf_length_mm=args.leaf_prune_length_mm,
    )
    remove_isolated_nodes(segment_graph)
    label_volume, segment_graph = drop_small_components(
        label_volume,
        segment_graph,
        keep_components=args.max_components,
        min_voxels=args.component_min_voxels,
    )
    remove_isolated_nodes(segment_graph)

    stats = diagnostics(segment_graph, label_volume, mask)
    print_report(stats, segment_graph) if args.report else None
    assert_diagnostics(stats, args)
    if stats["short_ratio"] > args.max_short_segment_rate:
        print(
            f"Warning: short segment ratio {stats['short_ratio']*100:.2f}% exceeds "
            f"{args.max_short_segment_rate*100:.1f}%",
            file=sys.stderr,
        )

    seg_path = out_dir / f"{args.out_prefix}_labels.nii.gz"
    save_nifti(label_volume, spacing, seg_path, reference_path=args.mask_path)
    json_path = out_dir / f"{args.out_prefix}_segments.json"
    json_path.write_text(json.dumps(segments_to_json(segment_graph, label_volume, spacing), indent=2), encoding="utf-8")

    if args.save_centerlines:
        centerline_path = out_dir / f"{args.out_prefix}_centerlines.json"
        save_centerlines_json(centerline_path, segment_graph, spacing)

    if args.vis > 0:
        visualize_junctions(label_volume, mask, segment_graph, spacing, args.vis, args.seed)

    print(f"Segmentation labels saved to {seg_path}")
    print(f"Segments metadata saved to {json_path}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # pragma: no cover - CLI guard
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


