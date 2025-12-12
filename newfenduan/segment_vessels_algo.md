# `segment_vessels.py` 算法总览

本文概述当前 `segment_vessels.py` 的关键逻辑与处理流程，便于理解参数含义、数据流和各阶段的目标。

---

## 1. 预处理

1. **连通域筛选**  
   - 通过 `--mask-topk`（默认 1）仅保留最大的血管连通域，去除随机噪声。
2. **形态学 & 平滑**  
   - 可选闭运算→开运算（`--morph-radius`）与高斯滤波（`--sigma`）抑制尖刺和毛刺。
3. **距离变换**  
   - 计算 EDT (`ndimage.distance_transform_edt`) 得到局部半径，供后续阈值自适应。

---

## 2. 骨架生成与修复

1. **细化骨架**  
   - 默认 `skimage.morphology.skeletonize_3d`；可依赖 `--use-vmtk` 扩展。
2. **端点桥接**  
   - 在半径与方向阈值（`--bridge-radius-vox`, `--bridge-max-length`, `--bridge-cosine`）内搜索相近端点，弥补细化断裂。
3. **短枝剪枝**  
   - 迭代删除长度低于 `--prune-length-mm` 的叶节点链条，同时避免剪空整个分量。
4. **连通性与断环**  
   - `keep_topk_graph_components(..., --graph-topk)` 只保留最大骨架分量；  
   - `enforce_tree` 通过最大生成树移除潜在环。
5. **骨架回写**  
   - 将修剪后的骨架重新 rasterize，确保后续赋段使用的是干净的中心线。

---

## 3. 分叉簇聚类与压缩

1. **节点分类**  
   - 按 26 邻域度数区分端点与分叉体素。
2. **分叉簇聚类**  
   - `cluster_junctions` 聚合度 ≥3 的体素团；`merge_close_clusters` 进一步按 `--junction-min-distance-mm` 合并距离过近的簇。
3. **方向聚类**  
   - `compress_graph` 在簇内部以半径自适应的角度阈值（`--junction-cluster-angle` / `--junction-cluster-angle-large`）合并近似同向出支，避免轻微折弯造成多段。
4. **边链压缩**  
   - 在端点/分叉簇之间沿度数=2的链生成边段。  
   - 跳过自环与重复节点对，保持压缩后的中心线图仍是一棵树。

---

## 4. 体素赋段

1. **KDTree 最近邻**  
   - 将每个中心线体素映射到所属段；若出现未赋值骨架体素，使用最近合法中心线段补全。
2. **Mask 体素赋段**  
   - 对 mask 中所有体素基于最近中心线体素标签进行传播，得到初始 `label_volume`。

---

## 5. 分叉球 geodesic 精修（可选）

1. **分叉球定义**  
   - 半径 `r = --junction-radius-scale × max_radius`，通常 1.1× EDT 最大值，覆盖真实分叉区域。
2. **多源最短路**  
   - 每条 incident edge 提供前缀中心线作为源，利用 Dijkstra/FMM 在球内重新划分标签，确保分叉处标签分界清晰、无穿越。

---

## 6. 合并与后处理

1. **分支滞后判定**  
   - `merge_short_segments` 只有当段长 ≥ `max(--merge-length-mm, --branch-min-length-mm/--branch-min-large-mm)` 才视为合法独立分段；粗管使用更严格阈值。
2. **二次合并**  
   - `second_pass_merge` 对方向夹角、半径差都很小的邻段再次合并，并限定最大合并长度（`--second-merge-max-length-mm`），进一步消除“香肠串”。
3. **叶节点回灌**  
   - `prune_leaf_segments` 将过短的末端分支并回父段（阈值 `--leaf-prune-length-mm`），维持末端结构合理性。
4. **组件回收**  
   - `drop_small_components` 仅保留 `--max-components` 个长度最大的主树，其余小组件的体素回灌到最近的主树段。
5. **孤节点清理**  
   - `remove_isolated_nodes` 删除图中度数为 0 的节点，保证段与节点一一对应。

---

## 7. 诊断与输出

1. **指标校验**  
   - 断言 `components ≤ --max-components`、`cycle_count=0`、`unlabeled=0`、`segments == edges`，并在短段率超过 `--max-short-segment-rate` 时给出警告。
2. **结果导出**  
   - 输出 `seg_label` (NIfTI)、`segments.json`（段长度/半径/邻接信息）、可选中心线 JSON。  
   - `--report` 打印节点/边/短段率/长度分布等摘要，`--vis` 可随机抽取分叉球生成可视化图以人工复查。

---

## 8. 默认参数摘要

| 参数 | 默认值 | 作用 |
| ---- | ------ | ---- |
| `--prune-length-mm` | 2.5 | 叶子剪枝阈值 |
| `--junction-cluster-angle` / `--junction-cluster-angle-large` | 45° / 50° | 分叉方向聚类阈值（粗管更严） |
| `--junction-radius-scale` | 1.1 | 分叉球半径系数 |
| `--merge-length-mm` | 2.5 | 第一阶段短段合并阈值 |
| `--branch-min-length-mm` / `--branch-min-large-mm` | 2.5 / 3.0 | 分叉滞后判定阈值 |
| `--leaf-prune-length-mm` | 1.5 | 末端短枝回灌阈值 |
| `--junction-min-distance-mm` | 3.0 | 相邻分叉最小间距，用于簇合并 |
| `--second-merge-*` | 18° / 0.2 / 15 mm | 二次合并的角度/半径/长度限制 |

这些参数均可通过 CLI 调整，以适配不同体积、噪声水平或分段保留程度的需求。

---

## 9. 快速定位与调参建议

1. **短段过多** → 调大 `--prune-length-mm`、`--branch-min-*`、`--leaf-prune-length-mm`，必要时提高 `--junction-min-distance-mm`。
2. **真实分叉被过度合并** → 下调 `--junction-cluster-angle` 或减小 `--leaf-prune-length-mm`，放宽 `--branch-min-*`。
3. **仍有多组件** → 增加桥接半径/长度；检查 `drop_small_components` 是否需更高 `--max-components`。
4. **效率不足** → `--quick` 跳过 geodesic；减少 `--vis` 数量；调整 `--graph-topk` 限制体积分支。

---

通过以上步骤，程序实现了“遇到真实分叉即成新段”的设计目标，同时通过多阶段合并和组件回灌有效抑制过分切割。≈0–1% 的短段率通常可以满足临床结构化或后续分析的需求。需要更细腻的控制时，可逐项调整表格中的阈值。  

