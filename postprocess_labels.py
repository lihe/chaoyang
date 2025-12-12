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
from typing import Dict, Tuple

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


def load_labels(path: Path) -> Tuple[np.ndarray, Tuple[float, float, float]]:
    suffix = "".join(path.suffixes).lower()
    if suffix.endswith(".nii") or suffix.endswith(".nii.gz"):
        if nib is None:
            raise RuntimeError("nibabel not available; cannot read NIfTI")
        img = nib.load(str(path))
        arr = img.get_fdata().astype(np.int32)
        spacing = tuple(float(z) for z in img.header.get_zooms()[:3])
        return arr, (spacing[0], spacing[1], spacing[2])
    if sitk is None:
        raise RuntimeError("SimpleITK not available; cannot read non-NIfTI labels")
    img = sitk.ReadImage(str(path))
    arr = sitk.GetArrayFromImage(img).astype(np.int32)  # z,y,x
    spacing = tuple(float(z) for z in img.GetSpacing()[::-1])
    return arr, (spacing[0], spacing[1], spacing[2])


def save_labels(arr: np.ndarray, spacing: Tuple[float, float, float], path: Path) -> None:
    if nib is not None and (path.suffix.lower().endswith(".nii") or str(path).lower().endswith(".nii.gz")):
        affine = np.diag([spacing[0], spacing[1], spacing[2], 1.0])
        img = nib.Nifti1Image(arr.astype(np.int32), affine=affine)
        nib.save(img, str(path))
        return
    if sitk is None:
        raise RuntimeError("No writer available (install nibabel or SimpleITK).")
    img = sitk.GetImageFromArray(arr.astype(np.int32))
    img.SetSpacing(spacing[::-1])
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


def main() -> None:
    args = parse_args()
    labels, spacing = load_labels(args.labels)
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

    save_labels(cleaned, spacing, args.out)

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


