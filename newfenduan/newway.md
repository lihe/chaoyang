

✅【总 Prompt｜推荐直接使用】

你可以整体复制给代码模型（GPT-4 / Cursor / Copilot / Claude Code），
一般一次就能生成可工作的版本。

⸻

🧠 SYSTEM CONTEXT

你是一名医学图像与计算几何方向的高级算法工程师，
精通血管中心线建模、图论、多源最短路、Fast Marching、Voronoi 分割。

你的任务不是讲原理，而是写出稳定、鲁棒、可调参的工程实现。


⸻

🎯 TASK DEFINITION

请实现 Centerline-Constrained Geodesic Voronoi Segmentation 算法，
用于对 3D 血管体数据进行“以中心线分支为单位”的区域分割。

目标效果：
- 每一个中心线分支对应一块连续血管区域
- 父分支不会被子分支切断
- 分叉处边界平滑、拓扑一致
- 不出现 sphere-cut 那种碎块、交叉覆盖问题


⸻

📥 INPUT SPECIFICATION

输入：
1. vessel_mask: np.ndarray, shape (Z,Y,X), bool 或 {0,1}
   - 血管整体分割 mask

2. branches: List[Branch]
   每个 Branch 包含：
     - branch.id : int
     - branch.centerline : ndarray (N,3), 世界坐标或体素坐标
     - branch.radius    : ndarray (N,), 对应半径（mm）
     - branch.parent_id : Optional[int]

3. spacing: Tuple[float,float,float]
   - (sx, sy, sz), mm per voxel


⸻

📤 OUTPUT SPECIFICATION

输出：
label_volume: np.ndarray, shape (Z,Y,X), int32
- 0 = background
- i = branch.id

要求：
- 每个分支 label 连通
- 不产生新的 label


⸻

🧮 CORE ALGORITHM REQUIREMENTS

必须满足以下算法约束（否则视为错误实现）：

1. 所有分支必须同时作为“多源种子”
   - 禁止“for branch in branches: region_grow(...)”这种顺序算法

2. 使用 Geodesic / 最短路思想，而不是球体覆盖
   - 推荐 Multi-source Dijkstra 或 Fast Marching

3. 代价函数必须以“法向距离 + 半径归一化”为核心：

   对每个 voxel v 和分支 e：
   cost(v, e) = d_perp(v, centerline_e) / max(r_e, eps)^beta

   其中：
   - d_perp(v, centerline) = voxel 到中心线折线的最小欧氏距离（mm）
   - r_e = 就近中心线点的半径
   - beta ∈ [0.7, 1.0]

4. 空间邻接：
   - 使用 18 或 26 邻接
   - 仅在 vessel_mask 内传播

5. 标签分配规则：
   - 每个 voxel 只分配给 cost 最小的分支
   - 全局最优，不依赖分支处理顺序


⸻

⚙️ IMPLEMENTATION DETAILS

实现要求：

1. 用 Python + numpy + heapq 实现
2. 必须包含以下函数：
   - distance_point_to_polyline(point, polyline)
   - initialize_multi_source_heap(branches)
   - geodesic_voronoi_segmentation(...)
3. 明确说明每一步的时间复杂度
4. 代码中必须有详细中文或英文注释


⸻

🧪 ROBUSTNESS & POST-CHECKS

实现完成后，请额外添加：

1. 连通性检查：
   - 每个 label 仅保留最大连通域
   - 小碎块自动合并给最近邻分支

2. 防数值爆炸：
   - cost 归一化或限制在合理区间

3. 参数说明：
   - beta 对结果边界形态的影响
   - spacing 对距离计算的影响


⸻

✅ DELIVERABLE FORMAT

请直接输出：
1. 完整 Python 实现代码（一个 .py 文件级别）
2. 不要省略任何关键步骤
3. 不要只给伪代码


⸻

🟢【可选强化 Prompt（更像你给出的“理想分段图”】【推荐】】

如果你希望模型非常严格地对齐你那张“理想分段效果”，在 Prompt 末尾再加一句：

请确保算法在主干→分叉→远端分支处遵守以下规则：
- 父分支在分叉邻域内具有天然支配权
- 子分支只能在法向距离明显更近时夺取体素
- 不允许出现主干被切断的现象


⸻

✅ 最后给你一个“判断是否成功”的 checklist

当你用这个 Prompt 生成代码后，对照以下 6 条：
	•	是否完全没有 sphere / radius sweep？
	•	是否用 heap / 优先队列？
	•	是否一次性全分支竞争？
	•	是否用 d⊥ / r^β？
	•	父分支是否连续？
	•	红框问题是否自然消失？

如果 6/6 ✅，说明你已经拿到了你那张“理想分段图”。

