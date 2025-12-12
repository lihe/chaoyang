#!/usr/bin/env python3
"""
Robust lung vessel segmentation-by-branch pipeline.

Implements the augmented "split at every bifurcation" algorithm described in
`silu.md`, covering preprocessing, skeleton graph construction, junction
clustering, KD-tree assignment, junction-ball geodesic refinement, optional
short-segment merging, statistics, and visualization utilities.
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
    n_voxels: int
    neighbors: List[int]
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
        description="Segment lung vessels into branches (split at every bifurcation).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "mask_path",
        type=Path,
        help="Input 3D binary mask (NIfTI .nii/.nii.gz or NRRD; 1=vessel, 0=background).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory. Defaults to the input file's parent.",
    )
    parser.add_argument("--out-prefix", type=str, default="seg", help="Output filename prefix.")

    # Preprocessing
    parser.add_argument("--sigma", type=float, default=0.5, help="Gaussian smoothing sigma (voxels).")
    parser.add_argument(
        "--morph-radius",
        type=int,
        default=1,
        help="Radius (voxels) for closing/opening structuring element (0 skips morphology).",
    )

    # Graph construction
    parser.add_argument(
        "--prune-length-mm",
        type=float,
        default=1.5,
        help="Minimum physical length (mm) for leaf branches; shorter twigs are removed.",
    )
    parser.add_argument(
        "--junction-cluster-radius",
        type=int,
        default=1,
        help="Maximum Manhattan radius (voxels) to cluster raw junction voxels.",
    )

    # Geodesic refinement
    parser.add_argument(
        "--junction-radius-scale",
        type=float,
        default=0.9,
        help="Scale factor applied to the max EDT radius when building junction balls.",
    )
    parser.add_argument(
        "--geodesic-neighborhood",
        type=int,
        choices=[6, 18, 26],
        default=18,
        help="Neighborhood connectivity used inside junction balls.",
    )
    parser.add_argument(
        "--geodesic-prefix-length",
        type=int,
        default=4,
        help="Number of centerline voxels per incident edge used as geodesic seeds.",
    )

    # Post processing
    parser.add_argument(
        "--merge-length-mm",
        type=float,
        default=2.0,
        help="Segments shorter than this are candidates for merging (set <=0 to disable).",
    )
    parser.add_argument(
        "--merge-angle-deg",
        type=float,
        default=25.0,
        help="Maximum angle (deg) between a short segment and merge target.",
    )
    parser.add_argument(
        "--merge-radius-ratio",
        type=float,
        default=0.3,
        help="Maximum relative radius difference when merging small segments.",
    )

    # Optional execution modes
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Skip junction geodesic refinement (faster, but less accurate near branches).",
    )
    parser.add_argument(
        "--vis",
        type=int,
        default=0,
        help="Visualize N random junction balls (requires matplotlib).",
    )
    parser.add_argument(
        "--report",
        action="store_true",
        help="Print structural statistics and validation checks.",
    )
    parser.add_argument(
        "--use-vmtk",
        action="store_true",
        help="Attempt to use VMTK for centerline extraction (experimental; requires vmtk).",
    )
    parser.add_argument("--save-centerlines", action="store_true", help="Export centerlines JSON.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed (visualization sampling).")
    parser.add_argument(
        "--spacing-override",
        type=float,
        nargs=3,
        metavar=("SZ", "SY", "SX"),
        default=None,
        help="Override spacing if missing from header (mm).",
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
        spacing = tuple(float(z) for z in img.header.get_zooms()[:3])
        return (data > 0.5).astype(bool, copy=False), spacing
    if suffix.endswith(".nrrd"):
        if sitk is None:
            raise ImportError("SimpleITK is required to read NRRD volumes.")
        img = sitk.ReadImage(str(path))
        data = sitk.GetArrayFromImage(img)
        spacing = tuple(float(z) for z in img.GetSpacing()[::-1])
        return (data > 0.5).astype(bool, copy=False), spacing
    if sitk is not None:
        img = sitk.ReadImage(str(path))
        data = sitk.GetArrayFromImage(img)
        spacing = tuple(float(z) for z in img.GetSpacing()[::-1])
        return (data > 0.5).astype(bool, copy=False), spacing
    raise ValueError(f"Unsupported format for {path}. Install SimpleITK for non-NIfTI files.")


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


def keep_largest_cc(mask: np.ndarray) -> np.ndarray:
    structure = np.ones((3, 3, 3), dtype=np.uint8)
    labeled, n = ndimage.label(mask, structure=structure)
    if n <= 1:
        return mask
    counts = np.bincount(labeled.ravel())
    counts[0] = 0
    largest = np.argmax(counts)
    return labeled == largest


def morph_smooth(mask: np.ndarray, radius: int, sigma: float) -> np.ndarray:
    if radius > 0:
        selem = ball(radius)
        mask = binary_closing(mask, selem)
        mask = binary_opening(mask, selem)
    if sigma > 0:
        blurred = ndimage.gaussian_filter(mask.astype(np.float32), sigma=sigma)
        mask = blurred > 0.5
    return mask


def skeletonize_mask(mask: np.ndarray, use_vmtk: bool) -> np.ndarray:
    if use_vmtk:
        try:
            from vmtk import vmtkscripts  # type: ignore
        except ImportError as exc:  # pragma: no cover - optional path
            raise ImportError("--use-vmtk requested but vmtk is not installed.") from exc
        raise NotImplementedError("VMTK centerline integration is not implemented yet.")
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
    graph: Dict[Coordinate, set[Coordinate]] = {}
    skel_set = {tuple(c) for c in coords}
    for coord in skel_set:
        neighbors = set()
        for nb in voxel_neighbors(coord, connectivity=26):
            if nb in skel_set:
                neighbors.add(nb)
        graph[coord] = neighbors
    return graph


def degree_map(graph: Dict[Coordinate, set[Coordinate]]) -> Dict[Coordinate, int]:
    return {node: len(neighbors) for node, neighbors in graph.items()}


def physical_distance(a: Coordinate, b: Coordinate, spacing: Tuple[float, float, float]) -> float:
    dz = (a[0] - b[0]) * spacing[0]
    dy = (a[1] - b[1]) * spacing[1]
    dx = (a[2] - b[2]) * spacing[2]
    return math.sqrt(dz * dz + dy * dy + dx * dx)


def prune_short_twigs(
    graph: Dict[Coordinate, set[Coordinate]],
    spacing: Tuple[float, float, float],
    min_length_mm: float,
) -> Dict[Coordinate, set[Coordinate]]:
    """Iteratively remove leaf branches shorter than threshold."""
    if min_length_mm <= 0:
        return graph
    graph = {node: set(neigh) for node, neigh in graph.items()}
    degrees = degree_map(graph)
    queue = deque([node for node, deg in degrees.items() if deg == 1])

    while queue:
        start = queue.popleft()
        if degrees.get(start, 0) != 1 or not graph[start]:
            continue
        neighbor = next(iter(graph[start]))
        path = [start]
        length = 0.0
        prev = start
        current = neighbor
        while True:
            path.append(current)
            length += physical_distance(prev, current, spacing)
            deg = degrees.get(current, len(graph[current]))
            if deg != 2 or not graph[current]:
                break
            next_candidates = [n for n in graph[current] if n != prev]
            if not next_candidates:
                break
            prev, current = current, next_candidates[0]
        if length < min_length_mm:
            # Remove entire path except the last node (junction)
            for node in path[:-1]:
                for nb in list(graph[node]):
                    graph[nb].discard(node)
                    degrees[nb] = len(graph[nb])
                graph[node].clear()
                degrees[node] = 0
            tail = path[-1]
            degrees[tail] = len(graph[tail])
            if degrees[tail] == 1:
                queue.append(tail)
    return {node: neighbors for node, neighbors in graph.items() if neighbors}


def break_cycles(
    graph: Dict[Coordinate, set[Coordinate]],
    distance_map: np.ndarray,
) -> Dict[Coordinate, set[Coordinate]]:
    """Project the voxel graph onto a maximum-spanning tree to eliminate cycles."""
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
    tree_graph: Dict[Coordinate, set[Coordinate]] = {node: set() for node in graph}
    for u, v in mst.edges:
        tree_graph[u].add(v)
        tree_graph[v].add(u)
    return {node: neigh for node, neigh in tree_graph.items() if neigh}


def find_endpoints_and_junctions(
    graph: Dict[Coordinate, set[Coordinate]]
) -> Tuple[List[Coordinate], List[Coordinate]]:
    degrees = degree_map(graph)
    endpoints = [node for node, deg in degrees.items() if deg == 1]
    junctions = [node for node, deg in degrees.items() if deg >= 3]
    return endpoints, junctions


def cluster_junctions(
    graph: Dict[Coordinate, set[Coordinate]],
    junctions: List[Coordinate],
    radius: int,
) -> List[List[Coordinate]]:
    if not junctions:
        return []
    clusters: List[List[Coordinate]] = []
    remaining = set(junctions)
    while remaining:
        seed = remaining.pop()
        cluster = [seed]
        queue = deque([seed])
        while queue:
            current = queue.popleft()
            for nb in graph.get(current, []):
                if nb not in remaining:
                    continue
                remaining.remove(nb)
                cluster.append(nb)
                queue.append(nb)
        clusters.append(cluster)
    return clusters


def weighted_centroid(cluster: List[Coordinate], distance_map: np.ndarray) -> Coordinate:
    weights = np.array([max(distance_map[c], 1e-6) for c in cluster], dtype=np.float64)
    coords = np.array(cluster, dtype=np.float64)
    centroid = np.average(coords, axis=0, weights=weights)
    rounded = tuple(int(round(v)) for v in centroid)
    if rounded in cluster:
        return rounded
    # fallback: closest voxel
    distances = np.sum((coords - centroid) ** 2, axis=1)
    return cluster[int(np.argmin(distances))]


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
        neighbors = [n for n in graph[current] if n != prev]
        if not neighbors:
            raise RuntimeError("Broken chain encountered while compressing graph.")
        if len(neighbors) > 1:
            raise RuntimeError(
                f"Encountered branching voxel without junction clustering at {current} "
                f"(degree={len(graph[current])})"
            )
        next_node = neighbors[0]
        chain.append(next_node)
        prev, current = current, next_node


def chain_length(voxels: Sequence[Coordinate], spacing: Tuple[float, float, float]) -> float:
    if len(voxels) < 2:
        return 0.0
    total = 0.0
    for a, b in zip(voxels, voxels[1:]):
        total += physical_distance(a, b, spacing)
    return total


def compress_graph(
    graph: Dict[Coordinate, set[Coordinate]],
    endpoints: List[Coordinate],
    junction_clusters: List[List[Coordinate]],
    distance_map: np.ndarray,
    spacing: Tuple[float, float, float],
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
        center = weighted_centroid(cluster, distance_map)
        node_positions[next_node_id] = center
        node_radii[next_node_id] = float(max(distance_map[c] for c in cluster))
        voxel_to_node[center] = next_node_id
        for vox in cluster:
            voxel_to_node[vox] = next_node_id
        next_node_id += 1

    segments: Dict[int, SegmentMeta] = {}
    G = nx.Graph()
    for node_id, coord in node_positions.items():
        G.add_node(node_id, coord=coord, radius=node_radii[node_id])

    visited_edges = set()
    segment_id = 1
    for node_id, node_coord in node_positions.items():
        for nb in graph.get(node_coord, []):
            edge_key = tuple(sorted((node_coord, nb)))
            if edge_key in visited_edges:
                continue
            visited_edges.add(edge_key)
            chain, other_node_id = trace_chain(node_coord, nb, graph, voxel_to_node)
            visited_edges.update(
                tuple(sorted((chain[i], chain[i + 1]))) for i in range(len(chain) - 1)
            )
            length_mm = chain_length(chain, spacing)
            mean_radius_mm = float(np.mean([distance_map[c] for c in chain]))
            G.add_edge(node_id, other_node_id, segment_id=segment_id)
            segments[segment_id] = SegmentMeta(
                segment_id=segment_id,
                node_u=node_id,
                node_v=other_node_id,
                length_mm=length_mm,
                mean_radius_mm=mean_radius_mm,
                n_voxels=len(chain),
                neighbors=[],
                centerline_voxels=list(chain),
            )
            segment_id += 1

    # populate neighbor lists
    for node_u, node_v, data in G.edges(data=True):
        seg_id = data["segment_id"]
        neighbors = set()
        for node in (node_u, node_v):
            for _, _, edge_data in G.edges(node, data=True):
                nbr_seg = edge_data["segment_id"]
                if nbr_seg != seg_id:
                    neighbors.add(nbr_seg)
        segments[seg_id].neighbors = sorted(neighbors)

    return SegmentGraph(
        graph=G,
        segments=segments,
        node_positions=node_positions,
        node_radii=node_radii,
        voxel_to_node=voxel_to_node,
    )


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

    kd_tree = cKDTree(cl_coords)
    fg_coords = np.argwhere(mask)
    distances, indices = kd_tree.query(fg_coords, k=1)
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
    if prefix_length <= 0:
        return []
    if segment.node_u == node_id:
        return coords[: min(prefix_length, len(coords))]
    if segment.node_v == node_id:
        rev = list(reversed(coords))
        return rev[: min(prefix_length, len(rev))]
    # fallback: find nearest index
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
    for node_id in segment_graph.graph.nodes:
        degree = segment_graph.graph.degree[node_id]
        if degree < 3:
            continue
        center = segment_graph.node_positions[node_id]
        radius_mm = radius_scale * max(segment_graph.node_radii[node_id], 1e-3)
        ball_coords = extract_ball_indices(mask, center, radius_mm, spacing)
        if len(ball_coords) <= degree:
            continue
        ball_set = set(ball_coords)
        seeds: Dict[int, List[Coordinate]] = {}
        for _, neighbor, edge_data in segment_graph.graph.edges(node_id, data=True):
            seg_id = edge_data["segment_id"]
            if seg_id not in segment_graph.segments:
                continue
            prefix = segment_prefix(
                segment_graph.segments[seg_id],
                node_id,
                prefix_length,
                segment_graph.node_positions,
            )
            prefix_in_ball = [c for c in prefix if c in ball_set]
            if not prefix_in_ball:
                # fallback: use the node position itself
                prefix_in_ball = [center]
            seeds.setdefault(seg_id, []).extend(prefix_in_ball)
        if len(seeds) < 2:
            continue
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
        raise ValueError("Segment does not touch the provided node.")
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


def merge_short_segments(
    label_volume: np.ndarray,
    segment_graph: SegmentGraph,
    spacing: Tuple[float, float, float],
    length_thr_mm: float,
    angle_thr_deg: float,
    radius_ratio_thr: float,
) -> Tuple[np.ndarray, SegmentGraph]:
    if length_thr_mm <= 0:
        return label_volume, segment_graph
    updated_labels = label_volume.copy()
    removed: List[int] = []
    for seg_id, segment in list(segment_graph.segments.items()):
        if segment.length_mm >= length_thr_mm:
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
        total_voxels = target.n_voxels + segment.n_voxels
        if total_voxels > 0:
            target.mean_radius_mm = (
                target.mean_radius_mm * target.n_voxels
                + segment.mean_radius_mm * segment.n_voxels
            ) / total_voxels
        target.length_mm += segment.length_mm
        target.n_voxels = total_voxels
        target.centerline_voxels.extend(segment.centerline_voxels)
        removed.append(seg_id)
        if segment_graph.graph.has_edge(segment.node_u, segment.node_v):
            if segment_graph.graph[segment.node_u][segment.node_v].get("segment_id") == seg_id:
                segment_graph.graph.remove_edge(segment.node_u, segment.node_v)
        del segment_graph.segments[seg_id]
    if removed:
        for seg in segment_graph.segments.values():
            seg.neighbors = sorted(
                set(
                    edge_data["segment_id"]
                    for node in (seg.node_u, seg.node_v)
                    for _, _, edge_data in segment_graph.graph.edges(node, data=True)
                    if edge_data["segment_id"] in segment_graph.segments and edge_data["segment_id"] != seg.segment_id
                )
            )
    return updated_labels, segment_graph


def select_merge_candidate(
    segment: SegmentMeta,
    segment_graph: SegmentGraph,
    spacing: Tuple[float, float, float],
    angle_thr_deg: float,
    radius_ratio_thr: float,
) -> Optional[int]:
    degree_u = segment_graph.graph.degree(segment.node_u)
    degree_v = segment_graph.graph.degree(segment.node_v)
    candidates: List[Tuple[float, int]] = []
    for node in (segment.node_u, segment.node_v):
        degree = segment_graph.graph.degree(node)
        if degree < 2:
            continue
        seg_dir = segment_direction(segment, node, segment_graph.node_positions, spacing)
        for _, _, edge_data in segment_graph.graph.edges(node, data=True):
            neighbor_id = edge_data["segment_id"]
            if neighbor_id == segment.segment_id or neighbor_id not in segment_graph.segments:
                continue
            neighbor = segment_graph.segments[neighbor_id]
            neigh_dir = segment_direction(neighbor, node, segment_graph.node_positions, spacing)
            dot = float(np.clip(np.dot(seg_dir, neigh_dir), -1.0, 1.0))
            angle = math.degrees(math.acos(dot)) if np.linalg.norm(seg_dir) > 0 and np.linalg.norm(neigh_dir) > 0 else 180.0
            if angle > angle_thr_deg:
                continue
            radius_ratio = abs(segment.mean_radius_mm - neighbor.mean_radius_mm) / max(
                segment.mean_radius_mm, neighbor.mean_radius_mm, 1e-6
            )
            if radius_ratio > radius_ratio_thr:
                continue
            candidates.append((angle, neighbor_id))
    if not candidates:
        return None
    candidates.sort()
    return candidates[0][1]


def save_nifti(volume: np.ndarray, spacing: Tuple[float, float, float], path: Path) -> None:
    if nib is not None:
        affine = np.diag([spacing[0], spacing[1], spacing[2], 1.0])
        img = nib.Nifti1Image(volume.astype(np.int32), affine=affine)
        nib.save(img, str(path))
        return
    if sitk is None:
        raise RuntimeError("Cannot save NIfTI: install nibabel or SimpleITK.")
    img = sitk.GetImageFromArray(volume.astype(np.int32))
    img.SetSpacing(spacing[::-1])
    sitk.WriteImage(img, str(path))


def segments_to_json(
    segment_graph: SegmentGraph,
    label_volume: np.ndarray,
    spacing: Tuple[float, float, float],
) -> Dict[str, object]:
    segments_payload: List[Dict[str, object]] = []
    for seg_id, segment in sorted(segment_graph.segments.items()):
        n_voxels = int(np.count_nonzero(label_volume == seg_id))
        seg_payload = {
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
            "neighbors": [int(n) for n in segment.neighbors],
        }
        segments_payload.append(seg_payload)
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


def voxel_to_mm(coord: Coordinate, spacing: Tuple[float, float, float]) -> List[float]:
    return [coord[0] * spacing[0], coord[1] * spacing[1], coord[2] * spacing[2]]


def save_centerlines_json(
    path: Path,
    segment_graph: SegmentGraph,
    spacing: Tuple[float, float, float],
) -> None:
    payload = {
        "centerlines": [
            {
                "id": seg.segment_id,
                "node_u": seg.node_u,
                "node_v": seg.node_v,
                "coords_vox": [list(c) for c in seg.centerline_voxels],
                "coords_mm": [voxel_to_mm(c, spacing) for c in seg.centerline_voxels],
            }
            for seg in sorted(segment_graph.segments.values(), key=lambda s: s.segment_id)
        ]
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def print_report(
    segment_graph: SegmentGraph,
    label_volume: np.ndarray,
    mask: np.ndarray,
) -> None:
    seg_ids = sorted(segment_graph.segments.keys())
    lengths = [segment_graph.segments[sid].length_mm for sid in seg_ids]
    radii = [segment_graph.segments[sid].mean_radius_mm for sid in seg_ids]
    n_voxels = [int(np.count_nonzero(label_volume == sid)) for sid in seg_ids]
    print("=== Segment Report ===")
    print(f"Segments: {len(seg_ids)}")
    if lengths:
        print(
            f"Length mm: min={min(lengths):.2f}, median={np.median(lengths):.2f}, "
            f"max={max(lengths):.2f}"
        )
    if radii:
        print(
            f"Radius mm: min={min(radii):.2f}, median={np.median(radii):.2f}, "
            f"max={max(radii):.2f}"
        )
    short_segments = sum(1 for l in lengths if l < 2.0)
    print(f"Segments shorter than 2 mm: {short_segments}")
    degrees = [segment_graph.graph.degree(n) for n in segment_graph.graph.nodes]
    print(f"Nodes: {segment_graph.graph.number_of_nodes()}, edges: {segment_graph.graph.number_of_edges()}")
    if degrees:
        print(
            f"Node degree: min={min(degrees)}, median={int(np.median(degrees))}, "
            f"max={max(degrees)}"
        )
    cycles = list(nx.cycle_basis(segment_graph.graph))
    print(f"Cycle count (should be zero for trees): {len(cycles)}")
    hanging = int(np.sum(mask & (label_volume == 0)))
    print(f"Unlabeled voxels within mask (should be 0): {hanging}")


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
        print("matplotlib not available; skipping visualization.")
        return
    random.seed(seed)
    junction_nodes = [node for node in segment_graph.graph.nodes if segment_graph.graph.degree(node) >= 3]
    if not junction_nodes:
        print("No junction nodes available for visualization.")
        return
    samples = random.sample(junction_nodes, k=min(count, len(junction_nodes)))
    for node_id in samples:
        coord = segment_graph.node_positions[node_id]
        radius_mm = max(segment_graph.node_radii[node_id], 1e-3)
        radius_mm *= 1.0
        coords = extract_ball_indices(mask, coord, radius_mm, spacing)
        if not coords:
            continue
        slices = sorted(coords)
        zs = [c[0] for c in slices]
        z_min, z_max = min(zs), max(zs)
        z_mid = coord[0]
        plt.figure(figsize=(6, 6))
        plt.title(f"Junction {node_id} (z={z_mid})")
        plt.imshow(label_volume[z_mid], cmap="tab20", alpha=0.8)
        plt.contour(mask[z_mid], levels=[0.5], colors="white", linewidths=0.5)
        plt.scatter([coord[2]], [coord[1]], c="red", marker="x")
        plt.show()


def main() -> None:
    args = parse_args()
    mask, spacing_raw = load_volume(args.mask_path)
    spacing = ensure_spacing(spacing_raw, args.spacing_override)
    out_dir = args.out_dir or args.mask_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    mask = keep_largest_cc(mask)
    mask = morph_smooth(mask, args.morph_radius, args.sigma)

    distance_map = ndimage.distance_transform_edt(mask, sampling=spacing)
    skeleton = skeletonize_mask(mask, args.use_vmtk)

    voxel_graph = build_voxel_graph(skeleton)
    voxel_graph = prune_short_twigs(voxel_graph, spacing, args.prune_length_mm)
    voxel_graph = break_cycles(voxel_graph, distance_map)
    endpoints, junction_voxels = find_endpoints_and_junctions(voxel_graph)
    junction_clusters = cluster_junctions(voxel_graph, junction_voxels, args.junction_cluster_radius)

    segment_graph = compress_graph(
        voxel_graph,
        endpoints,
        junction_clusters,
        distance_map,
        spacing,
    )

    label_volume, _ = kd_assign_segments(mask, skeleton, segment_graph)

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

    label_volume, segment_graph = merge_short_segments(
        label_volume,
        segment_graph,
        spacing,
        args.merge_length_mm,
        args.merge_angle_deg,
        args.merge_radius_ratio,
    )

    seg_json = segments_to_json(segment_graph, label_volume, spacing)

    seg_path = out_dir / f"{args.out_prefix}_labels.nii.gz"
    save_nifti(label_volume, spacing, seg_path)
    json_path = out_dir / f"{args.out_prefix}_segments.json"
    json_path.write_text(json.dumps(seg_json, indent=2), encoding="utf-8")

    if args.save_centerlines:
        centerline_path = out_dir / f"{args.out_prefix}_centerlines.json"
        save_centerlines_json(centerline_path, segment_graph, spacing)

    if args.report:
        print_report(segment_graph, label_volume, mask)

    if args.vis > 0:
        visualize_junctions(label_volume, mask, segment_graph, spacing, args.vis, args.seed)

    print(f"Segmentation labels saved to {seg_path}")
    print(f"Segments metadata saved to {json_path}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # pragma: no cover - CLI safety
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


