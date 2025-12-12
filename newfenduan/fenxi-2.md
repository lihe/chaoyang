进步很大！从数据看，核心结构性问题已经解决：
	•	Components=1、Cycles=0、Unlabeled=0 ✅
	•	Segments=Edges，图压缩逻辑正确 ✅

现在主要剩下两类“质量问题”，都和**过度分段（over-segmentation）**有关：

⸻

还存在的问题（从报告与渲染判断）
	1.	短段偏多

	•	22 段 <2 mm，比例 6.16% > 5%（你的阈值告警）。
	•	视觉上主干与较粗叶段上出现“香肠串”式的连续短段，多由密集伪分叉或分叉簇过近导致。

	2.	分叉密度过高 / 相邻分叉距离过近

	•	部分“分叉”之间的端点间距 < 2–3 mm，常见成因：
	•	骨架在粗管处有细小径向毛刺（被当作出支）；
	•	分叉簇半径设得偏小，导致一个真实分叉被拆成 2–3 个相邻节点；
	•	方向判定过敏感（角度阈值大，误把轻微弯折当成新分支）；
	•	表面小“瓶颈/孔洞”使骨架短暂收缩后再扩张，被识别为新分叉。

⸻

精准可改的 7 条策略（参数级别给到位）

目标：把 6.16% 拉到 ≤3–4%，同时不破坏真实分叉。

	1.	分叉“最小出支长度”门槛（hysteresis）
只有当分叉出的每条分支的连续中心线长度 ≥ L_branch_min 才认可该分叉；否则与父段合并，不切段。

	•	推荐：L_branch_min = max(2.5 mm, 4 个体素)
	•	作用：过滤粗管壁上的小毛刺/短突起。

	2.	相邻分叉“最小间距”合并
若两个分叉节点的沿中心线距离 < d_junc_min 且夹角差小（同向），合并为一个分叉簇。

	•	推荐：d_junc_min = max(3.0 mm, 5 个体素)；夹角阈值 θ_merge ≈ 25°
	•	作用：把被“拆碎”的一个真实分叉重新合并，减少“香肠串”。

	3.	方向聚类阈值调严
分叉簇里对出边方向的合并阈值从 35°→**45°**（或对粗段设置更严：半径>3 mm 时用 50°）。

	•	作用：轻微折弯不再被视为新方向，从而不新建分支。

	4.	分叉球半径放大
r = α * max_radius_in_cluster 的 α 从 0.9 → 1.1（上限 1.2），确保一个真实分叉周围的“决策域”更大，避免球外立刻又被切一次。

	•	若球间重叠，先做簇级别的球并集后再 geodesic 分区。

	5.	曲率/半径连续性门槛（防止瓶颈误识别）
把“是否创建新分叉”再加两个条件：

	•	新旧两段的平均半径比需差异明显：|r1-r2| / max(r1,r2) > 0.35 才更可能是真分叉；
	•	否则若只是高曲率弯折（局部曲率 > κ_thr 但无多方向出支），不切段。
	•	推荐：κ_thr 按 5–10 mm 的滑窗拟合多项式后阈值化。

	6.	两阶段合并（post-merge×2）

	•	第 1 轮：按你现在的规则（<2 mm + 小夹角 + 半径差<30%）。
	•	第 2 轮：对相邻段对再做一次启发式合并：
	•	若两段的方向夹角 < 18° 且连接处半径差 < 20%，且合并后长度 < 15 mm，则合并。
	•	作用：把“香肠串”再压一压，同时限制合并后过长。

	7.	尺度自适应阈值（粗管更严、细管更松）

	•	当局部半径 r_local > 3 mm（粗管），用更严的规则：
	•	L_branch_min = 3.0 mm，d_junc_min = 4.0 mm，θ_merge = 50°；
	•	当 r_local ≤ 2 mm（末端细枝），放松到当前参数，避免欠分段。

⸻

代码落点（伪代码 50 行内能加上去）

# A) 最小出支长度
def is_valid_junction(node):
    branch_lens = [length_along_edge(e, from=node, upto=L_check_mm=6.0) for e in incident_edges(node)]
    return sum(l >= L_branch_min_mm for l in branch_lens) >= 2

# B) 相邻分叉合并
def fuse_close_junctions(nodes, d_min_mm=3.0, theta_merge_deg=25):
    for u,v in pairs(nodes):
        if geodesic_centerline_dist(u,v) < d_min_mm:
            if angle_between(main_dir(u), main_dir(v)) < theta_merge_deg:
                merge_clusters(u,v)

# C) 方向聚类更严
DIR_THR_DEG = 45  # or 50 when local radius > 3 mm

# D) 分叉球半径
alpha = 1.1

# E) 曲率 / 半径连续性
def should_split(edge_prev, edge_next):
    if angle(edge_prev, edge_next) < 18: return False
    if abs(mean_r(edge_prev)-mean_r(edge_next))/max(mean_r(edge_prev),mean_r(edge_next)) < 0.35:
        return False
    return True

# F) 二次合并
def second_pass_merge(seg_graph):
    for (a,b) in adjacent_pairs(seg_graph):
        if angle(a,b) < 18 and radius_ratio(a,b) < 0.2 and length(a)+length(b) < 15:
            merge(a,b)


⸻

验收清单（跑完就看这几个数）
	•	Short segments ratio ≤ 4%（最好 ≤3%）；
	•	Median length 继续 ≥10 mm（你当前 10.85 mm 很好）；
	•	Segments ≈ Nodes-1、Cycles=0、Unlabeled=0 持续满足；
	•	分叉间距分布：5–95 百分位应大致在 3–25 mm，显著<3 mm 的数量下降；
	•	抽查 30 个分叉球，球外 5–10 mm 内不再出现“紧接着再切一次”的现象。

⸻

小结
	•	结构性指标已经达标；
	•	现阶段主要是**“如何不把一个真实分叉拆成多段”**的问题；
	•	上述 7 条策略本质是“收紧新分叉的成立条件 + 合并过近/同向的伪分叉”。
按这个顺序改，基本能把短段率压到 3–4% 同时保持真实分叉完整。需要的话我可以基于你当前 segments.json 写一段二次合并后处理脚本（独立运行，直接输入 seg_graph 输出新标签），你把路径告诉我，我就给成品代码。