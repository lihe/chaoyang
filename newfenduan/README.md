# Lung Vessel Branch Segmentation

`segment_vessels.py` 实现了 `silu.md / fenxi.md` 里梳理的“遇分叉即切段”稳健流程。它读取 3D 血管 mask，输出：

- 按分叉切分后的标签体（NIfTI）
- 分段拓扑/属性（JSON）
- 可选中心线导出、诊断报告、分叉球可视化

## 关键特性

- **连通性修复**：mask top-k、端点桥接、最大生成树断环，保证中心线是 1~2 个连通分量且无环。
- **安全剪枝**：叶子长度 < 阈值时剪除，同时确保组件不被剪空。
- **分叉簇压缩**：26 邻域聚簇+方向聚类，将所有 deg≥3 体素折叠成单节点，只保留“端点/分叉节点”。
- **分段与赋值**：压缩图→段列表→KDTree 最近邻赋段；分叉球多源 geodesic 精修保证球内无漏标。
- **可选短段合并**：按方向/半径限制对超短段进行邻段合并（默认关闭，可按需开启）。
- **诊断报告**：输出节点/边/连通分量/环/短段比例等指标，并在越界时抛出错误或警告。
- **工具化 CLI**：所有阈值都有参数开关（mask top-k、桥接半径、分叉球半径比例、方向角阈值等）。

## Installation

```bash
python3 -m venv venv
source venv/bin/activate
pip install numpy scipy scikit-image networkx nibabel matplotlib SimpleITK
# (Optional) pip install vmtk if you plan to replace the skeletonizer
```

## Usage

```bash
python segment_vessels.py /path/to/mask.nii.gz \
  --out-dir /path/to/output \
  --out-prefix lung_segments \
  --mask-topk 1 \
  --sigma 0.5 \
  --morph-radius 1 \
  --prune-length-mm 2.5 \
  --bridge-radius-vox 2 \
  --bridge-max-length 2 \
  --junction-cluster-angle 45 \
  --junction-radius-scale 1.2 \
  --geodesic-prefix-length 4 \
  --merge-length-mm 2.5 \
  --branch-min-large-mm 5.0 \
  --junction-min-distance-mm 5.0 \
  --leaf-prune-length-mm 2.0 \
  --component-min-voxels 1500 \
  --report \
  --vis 3 \
  --save-centerlines
```

常用开关：

- `--mask-topk / --graph-topk`：控制保留的 mask / 中心线组件个数。
- `--bridge-*`：端点桥接参数；默认只补短断裂，可加大阈值连接近邻分量。
- `--junction-cluster-angle`：分叉方向聚类阈值（°），用于消除 “kissing vessel” 伪分叉。
- `--junction-min-distance-mm` / `--junction-merge-angle-deg`：在中心线级别合并距离过近、方向近似的相邻分叉（默认 5 mm / 25°）。
- `--junction-radius-scale`：分叉球半径系数（默认 1.2），并在重叠球簇内做一次统一 geodesic。
- `--quick`：跳过 geodesic 精修，只做 KDTree 映射（调试时使用）。
- `--merge-*`：短段合并策略，默认 2.5 mm；同时结合 `--branch-min-length-mm` / `--branch-min-large-mm` 实现分叉触发的滞后判定。
- `--leaf-prune-length-mm`：对末端短支做二次合并（默认 2.0 mm，确保短端直接并回父段）。
- `--curvature-angle-deg` / `--curvature-length-mm`：控制曲率触发的段合并，防止轻微弯折被识别为新分叉。
- `--component-min-voxels`：额外组件的最小体素数阈值（默认 1500 体素），过滤漂浮碎片。
- `--spacing-override SZ SY SX`：当影像 header 缺失 spacing 时手动指定。
- `--vis N`：随机展示 N 个分叉球切割结果（需要 `matplotlib`）。

Outputs (under `--out-dir`):

- `<prefix>_labels.nii.gz`: int32 label map (0 = background, 1..K = segment IDs).
- `<prefix>_segments.json`: serialized node/segment graph with geometry and statistics.
- `<prefix>_centerlines.json` (optional): per-segment centerline coordinates (voxel + mm space).

## Testing & Validation Checklist

After running the script:

- `--report` 输出的指标需满足：components≤指定阈值（默认 2）、cycles=0、unlabeled_voxels=0、segments==edges。
- 短段比例建议 <5%。可通过提高 `--prune-length-mm`、调大 `--branch-min-*` 或调整 leaf pruning 参数进一步压缩。
- 通过 MIP/CT 叠加检查分叉球边界是否穿越；`--vis` 可快速抽检。
- 对比 segments.json 的长度/半径分布，以便监控数据漂移。

## Notes

- VMTK 中心线路径仍保留 TODO；当前默认使用 `skimage.morphology.skeletonize_3d`。
- Geodesic 精修仅在分叉球内执行，整体速度主要取决于球的数量与大小。
- `drop_small_components` 会把主树之外的小型组件回收至最近段，避免“断枝”残留。
- leaf pruning + 二次合并 + 曲率合并会把伪分叉和末端短枝并回主干，必要时可下调 `--leaf-prune-length-mm` 以保留更多末端分支。

Refer to `silu.md` for the full rationale, parameter recommendations, and threat-model analysis that informed this implementation.

