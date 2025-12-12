#!/usr/bin/env python3
"""
Label post-processing: smart eraser + merger.

Pipeline (based on houchuli.md):
  0) Keep largest connected component on nonzero labels (remove far floating pieces)
  1) Compute per-label stats (volume, connectivity), and label–label adjacency (approx. by neighboring voxel pairs)
  2) Two-stage action per label in ascending volume:
       - debris: very small and weakly-adjacent labels -> delete to 0
       - small: merge into neighbor with the largest shared boundary (by adjacency area)
       - large: keep
  3) Optional: stronger merging around junction neighborhoods (future extension)

Inputs:
  - NIfTI/NRRD label volume (0=background, 1..K=segment ids)
  - Spacing (mm) read from header or provided via CLI override

Outputs:
  - Cleaned NIfTI (same shape/spacing)
  - Simple report with before/after counts and removed ratios
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
from scipy import ndimage

try:
    import nibabel as nib  # type: ignore
except ImportError:
    nib = None

try:
    import SimpleITK as sitk  # type: ignore
except ImportError:
    sitk = None


def load_labels(path: Path) -> Tuple[np.ndarray, Tuple[float, float, float], Optional[np.ndarray], Optional[Tuple], Optional[Tuple]]:
    """
    Load label volume and return array, spacing, and orientation info.
    Returns: (array, spacing, affine_or_none, direction_or_none, origin_or_none)
    """
    suffix = "".join(path.suffixes).lower()
    if suffix.endswith(".nii") or suffix.endswith(".nii.gz"):
        if nib is None:
            raise RuntimeError("nibabel not available; cannot read NIfTI")
        img = nib.load(str(path))
        arr = img.get_fdata().astype(np.int32)
        spacing = tuple(float(z) for z in img.header.get_zooms()[:3])
        return arr, (spacing[0], spacing[1], spacing[2]), img.affine, None, None
    if sitk is None:
        raise RuntimeError("SimpleITK not available; cannot read non-NIfTI labels")
    img = sitk.ReadImage(str(path))
    arr = sitk.GetArrayFromImage(img).astype(np.int32)  # z,y,x
    spacing = tuple(float(z) for z in img.GetSpacing()[::-1])
    direction = img.GetDirection()
    origin = img.GetOrigin()
    return arr, (spacing[0], spacing[1], spacing[2]), None, direction, origin


def save_labels(
    arr: np.ndarray,
    spacing: Tuple[float, float, float],
    path: Path,
    reference_path: Optional[Path] = None,
) -> None:
    """
    Save label volume, preserving orientation from reference if provided.
    """
    if nib is not None and (path.suffix.lower().endswith(".nii") or str(path).lower().endswith(".nii.gz")):
        if reference_path and reference_path.exists():
            # Load reference to get original affine
            ref_img = nib.load(str(reference_path))
            ref_affine = ref_img.affine.copy()
            ref_spacing = tuple(float(z) for z in ref_img.header.get_zooms()[:3])
            # If spacing matches, use original affine directly
            if np.allclose(ref_spacing, spacing, atol=1e-4):
                affine = ref_affine
            else:
                # Extract direction vectors and scale with new spacing
                direction = ref_affine[:3, :3]
                # Normalize direction vectors
                norms = np.linalg.norm(direction, axis=0)
                direction_normalized = direction / (norms + 1e-10)
                # Scale by new spacing
                affine = np.eye(4)
                affine[:3, :3] = direction_normalized * np.array(spacing)[:, None]
                affine[:3, 3] = ref_affine[:3, 3]  # Preserve origin
        else:
            affine = np.diag([spacing[0], spacing[1], spacing[2], 1.0])
        img = nib.Nifti1Image(arr.astype(np.int32), affine=affine)
        nib.save(img, str(path))
        return
    if sitk is None:
        raise RuntimeError("No writer available (install nibabel or SimpleITK).")
    img = sitk.GetImageFromArray(arr.astype(np.int32))
    img.SetSpacing(spacing[::-1])
    if reference_path and reference_path.exists():
        # Load reference to get original direction and origin
        ref_img = sitk.ReadImage(str(reference_path))
        img.SetDirection(ref_img.GetDirection())
        img.SetOrigin(ref_img.GetOrigin())
    sitk.WriteImage(img, str(path))


def keep_largest_component(labels: np.ndarray) -> np.ndarray:
    mask = labels > 0
    cc, num = ndimage.label(mask, structure=ndimage.generate_binary_structure(3, 2))
    if num <= 1:
        return labels
    sizes = ndimage.sum(mask, cc, index=np.arange(1, num + 1))
    largest = 1 + int(np.argmax(sizes))
    kept = cc == largest
    out = labels.copy()
    out[~kept] = 0
    return out


def compute_label_stats(labels: np.ndarray, spacing: Tuple[float, float, float]):
    sx, sy, sz = spacing
    voxel_vol = sx * sy * sz
    ids = np.unique(labels)
    ids = ids[ids != 0]
    counts = ndimage.sum(np.ones_like(labels, dtype=np.int32), labels, index=ids)
    volumes_mm3 = counts * voxel_vol
    adjacency: Dict[Tuple[int, int], int] = {}

    def accumulate_pairs(a: np.ndarray, b: np.ndarray) -> None:
        mask = (a != b) & (a > 0) & (b > 0)
        if not np.any(mask):
            return
        li = a[mask].ravel()
        lj = b[mask].ravel()
        # sort pair to keep (i<j)
        swap = li > lj
        li2 = li.copy()
        lj2 = lj.copy()
        li2[swap], lj2[swap] = lj[swap], li[swap]
        pairs = np.stack([li2, lj2], axis=1)
        # bincount on pairs
        if pairs.size == 0:
            return
        # convert to tuple keys
        for i, j in pairs:
            key = (int(i), int(j))
            adjacency[key] = adjacency.get(key, 0) + 1

    accumulate_pairs(labels[:-1, :, :], labels[1:, :, :])
    accumulate_pairs(labels[:, :-1, :], labels[:, 1:, :])
    accumulate_pairs(labels[:, :, :-1], labels[:, :, 1:])

    return ids.astype(int), counts.astype(int), volumes_mm3.astype(float), adjacency


def postprocess_labels(
    labels: np.ndarray,
    spacing: Tuple[float, float, float],
    V_debris_mm3: float = 2.0,
    V_small_mm3: float = 20.0,
    A_min: int = 5,
    max_iters: int = 2,
) -> np.ndarray:
    out = labels.copy()
    for _ in range(max_iters):
        ids, counts, volumes_mm3, adjacency = compute_label_stats(out, spacing)
        if ids.size == 0:
            return out
        neighbor_map: Dict[int, Dict[int, int]] = {int(i): {} for i in ids}
        for (i, j), a in adjacency.items():
            neighbor_map[i][j] = neighbor_map[i].get(j, 0) + a
            neighbor_map[j][i] = neighbor_map[j].get(i, 0) + a
        order = np.argsort(volumes_mm3)
        changed = False
        for idx in order:
            label_id = int(ids[idx])
            vol = float(volumes_mm3[idx])
            if vol <= 0:
                continue
            neigh = neighbor_map.get(label_id, {})
            total_adj_area = sum(neigh.values())
            # debris -> delete
            if vol < V_debris_mm3 and total_adj_area < A_min:
                out[out == label_id] = 0
                changed = True
                continue
            # small -> merge to neighbor with max adjacency
            if vol < V_small_mm3 and len(neigh) > 0:
                tgt = max(neigh.items(), key=lambda kv: kv[1])[0]
                out[out == label_id] = int(tgt)
                changed = True
                continue
        if not changed:
            break
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Post-process vessel segment labels (debris removal + small-segment merge).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("labels", type=Path, help="Input labels NIfTI/NRRD (0=bg, 1..K=segment ids)")
    p.add_argument("--out", type=Path, required=True, help="Output labels path (NIfTI/NRRD)")
    p.add_argument("--spacing-override", type=float, nargs=3, metavar=("SZ", "SY", "SX"), default=None)
    p.add_argument("--keep-largest-cc", action="store_true", help="Keep largest connected component of nonzero labels first")
    p.add_argument("--debris-mm3", type=float, default=2.0, help="Debris threshold (mm^3) to delete small isolated labels")
    p.add_argument("--small-mm3", type=float, default=20.0, help="Small label threshold (mm^3) to merge into max-adjacent neighbor")
    p.add_argument("--adj-min", type=int, default=5, help="Minimum adjacency area (voxel-face count) to resist deletion")
    p.add_argument("--max-iters", type=int, default=2, help="Maximum passes of merge after each recomputation")
    p.add_argument("--report", action="store_true", help="Print before/after stats")
    p.add_argument("--save-report", type=Path, default=None, help="Optional JSON report path")
    return p.parse_args()


def _build_junction_mask(shape, spacing, junction_points_vox, radius_mm):
    """Return boolean mask (Z,Y,X) of voxels within radius_mm of any junction point."""
    import numpy as _np
    zdim, ydim, xdim = shape
    sz, sy, sx = spacing
    mask = _np.zeros(shape, dtype=bool)
    rZ = int(_np.ceil(float(radius_mm) / max(sz, 1e-8)))
    rY = int(_np.ceil(float(radius_mm) / max(sy, 1e-8)))
    rX = int(_np.ceil(float(radius_mm) / max(sx, 1e-8)))
    for p in junction_points_vox:
        zc, yc, xc = int(round(p[0])), int(round(p[1])), int(round(p[2]))
        z0 = max(0, zc - rZ); z1 = min(zdim - 1, zc + rZ)
        y0 = max(0, yc - rY); y1 = min(ydim - 1, yc + rY)
        x0 = max(0, xc - rX); x1 = min(xdim - 1, xc + rX)
        zz, yy, xx = _np.ogrid[z0:z1+1, y0:y1+1, x0:x1+1]
        dz = (zz - zc) * sz
        dy = (yy - yc) * sy
        dx = (xx - xc) * sx
        sphere = (dz**2 + dy**2 + dx**2) <= (radius_mm ** 2 + 1e-6)
        sub = mask[z0:z1+1, y0:y1+1, x0:x1+1]
        sub |= sphere
        mask[z0:z1+1, y0:y1+1, x0:x1+1] = sub
    return mask


def _load_junction_points_vox(junction_json_path):
    """Load junction node voxel coordinates from a segments.json-like file."""
    with open(junction_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    pts = []
    nodes = data.get("nodes", [])
    if isinstance(nodes, list) and nodes:
        for n in nodes:
            deg = n.get("degree", None)
            if deg is None or deg >= 3:
                cv = n.get("coord_vox") or n.get("coord", None)
                if isinstance(cv, list) and len(cv) == 3:
                    pts.append(tuple(cv))
    else:
        # Fallback: derive node degrees from segments list if nodes absent.
        segs = data.get("segments", [])
        if segs:
            deg = {}
            coords = {}
            for s in segs:
                u = s.get("node_u"); v = s.get("node_v")
                if u is None or v is None:
                    continue
                deg[u] = deg.get(u, 0) + 1
                deg[v] = deg.get(v, 0) + 1
                if "node_u_coord_vox" in s:
                    coords[u] = s["node_u_coord_vox"]
                if "node_v_coord_vox" in s:
                    coords[v] = s["node_v_coord_vox"]
            for nid, d in deg.items():
                if d >= 3 and nid in coords:
                    pts.append(tuple(coords[nid]))
    return pts


def postprocess_labels_local(labels, spacing, mask, V_small_mm3=15.0, A_min=5, max_iters=1):
    """
    Stronger local merging inside a boolean mask.
    Only merge (no deletion): labels with small local volume and sufficient adjacency inside mask.
    """
    import numpy as _np
    out = labels.copy()
    for _ in range(max_iters):
        # Build masked view for statistics
        temp = _np.where(mask, out, 0)
        ids = _np.unique(temp[temp > 0])
        if ids.size == 0:
            break
        # Reuse global stats on masked array
        # (volumes/adjs are restricted to masked area)
        # Note: compute_label_stats uses full array; masking via zeros is fine.
        stats_ids, volumes = [], []
        neighbor_map = {}
        # Build stats via compute_label_stats on masked array
        mids, vols = _np.unique(temp, return_counts=True)
        vol_map = {int(i): float(v) * spacing[0]*spacing[1]*spacing[2] for i, v in zip(mids, vols) if i != 0}
        # adjacency inside mask
        def _adj_in_mask(arr):
            adj = {}
            for axis in (0, 1, 2):
                shifted = _np.roll(arr, -1, axis=axis)
                # zero out last slice to avoid wrap
                slicer = [slice(None)] * 3
                slicer[axis] = -1
                arr[tuple(slicer)] = 0
                shifted[tuple(slicer)] = 0
                a = arr
                b = shifted
                m = (a != 0) & (b != 0) & (a != b)
                ai = a[m]; bi = b[m]
                for A, B in zip(ai, bi):
                    i1, i2 = int(A), int(B)
                    if i1 == 0 or i2 == 0:
                        continue
                    if i1 == i2:
                        continue
                    key = (min(i1, i2), max(i1, i2))
                    adj[key] = adj.get(key, 0) + 1
            return adj
        adj = _adj_in_mask(temp.copy())
        neighbor_map = {i: {} for i in ids}
        for (i, j), a in adj.items():
            neighbor_map[i][j] = neighbor_map[i].get(j, 0) + a
            neighbor_map[j][i] = neighbor_map[j].get(i, 0) + a
        # Merge only small local pieces
        order = sorted([(vol_map.get(int(i), 0.0), int(i)) for i in ids])
        changed = False
        for v, lid in order:
            if v <= 0:
                continue
            neigh = neighbor_map.get(lid, {})
            total_adj = sum(neigh.values())
            if v < V_small_mm3 and total_adj >= A_min and len(neigh) > 0:
                tgt = max(neigh.items(), key=lambda kv: kv[1])[0]
                sel = (out == lid) & mask
                out[sel] = int(tgt)
                changed = True
        if not changed:
            break
    return out


def main() -> None:
    # Extend parser with optional junction-local merging flags
    # (Kept here for backward compatibility without changing parse_args signature)
    parser = None
    try:
        # Rebuild parser to include extra options
        import argparse as _argparse
        parser = _argparse.ArgumentParser(
            description="Post-process segmented label volume with optional junction-local merging",
            formatter_class=_argparse.ArgumentDefaultsHelpFormatter,
        )
        parser.add_argument("labels", type=str, help="Input NIfTI/NRRD label volume")
        parser.add_argument("--out", type=str, required=True, help="Output NIfTI/NRRD path")
        parser.add_argument("--spacing-override", type=float, nargs=3, metavar=("SZ", "SY", "SX"))
        parser.add_argument("--keep-largest-cc", action="store_true")
        parser.add_argument("--debris-mm3", type=float, default=2.0)
        parser.add_argument("--small-mm3", type=float, default=20.0)
        parser.add_argument("--adj-min", type=float, default=5.0)
        parser.add_argument("--max-iters", type=int, default=2)
        parser.add_argument("--report", action="store_true", default=False)
        parser.add_argument("--save-report", type=str)
        # New options for junction-local merging
        parser.add_argument("--junction-json", type=str, help="Path to segments.json containing junction nodes")
        parser.add_argument("--junction-radius-mm", type=float, default=6.0, help="Radius for junction mask (mm)")
        parser.add_argument("--local-small-mm3", type=float, default=15.0, help="Local small-piece threshold (mm^3)")
        parser.add_argument("--local-adj-min", type=float, default=5.0, help="Local min adjacency for merging")
        parser.add_argument("--local-iters", type=int, default=1, help="Iterations for local merging")
        args = parser.parse_args()
    except Exception:
        # Fallback to original parser if something goes wrong
        args = parse_args()
    from pathlib import Path as _Path
    in_path = _Path(args.labels)
    out_path = _Path(args.out)
    labels, spacing, _, _, _ = load_labels(in_path)
    if args.spacing_override is not None:
        spacing = (float(args.spacing_override[0]), float(args.spacing_override[1]), float(args.spacing_override[2]))

    before_ids = np.unique(labels[labels > 0])
    before_count = int(before_ids.size)
    before_vox = int(np.count_nonzero(labels))

    if args.keep_largest_cc:
        labels = keep_largest_component(labels)

    cleaned = postprocess_labels(
        labels,
        spacing,
        V_debris_mm3=args.debris_mm3,
        V_small_mm3=args.small_mm3,
        A_min=args.adj_min,
        max_iters=args.max_iters,
    )

    # Optional: stronger local merging around junctions (degree>=3) if provided
    # by a segments.json with "nodes":[{"coord_vox":[z,y,x], "degree":int}, ...]
    junction_json = getattr(args, "junction_json", None)
    if junction_json:
        try:
            pts_vox = _load_junction_points_vox(junction_json)
        except Exception as e:
            pts_vox = []
        if pts_vox:
            radius_mm = getattr(args, "junction_radius_mm", 6.0)
            local_small = getattr(args, "local_small_mm3", 15.0)
            local_adj = getattr(args, "local_adj_min", 5)
            local_iters = getattr(args, "local_iters", 1)
            jmask = _build_junction_mask(cleaned.shape, spacing, pts_vox, radius_mm)
            cleaned = postprocess_labels_local(
                cleaned, spacing, jmask,
                V_small_mm3=local_small,
                A_min=local_adj,
                max_iters=local_iters,
            )

    save_labels(cleaned, spacing, out_path, reference_path=in_path)

    after_ids = np.unique(cleaned[cleaned > 0])
    after_count = int(after_ids.size)
    after_vox = int(np.count_nonzero(cleaned))
    report = {
        "before_segments": before_count,
        "after_segments": after_count,
        "before_nonzero_voxels": before_vox,
        "after_nonzero_voxels": after_vox,
        "removed_voxel_ratio": float((before_vox - after_vox) / max(before_vox, 1)),
    }
    if args.report:
        print(json.dumps(report, indent=2))
    if args.save_report is not None:
        args.save_report.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()


