

目前得到的分段结果存在以下问题：

1. 分叉区域边界不够自然，拓扑不够连贯  
2. 主干附近出现“小色块碎片”  
3. 远端分支有过度分裂，分支数量比真实血管多  
4. β 半径归一化不足以平衡粗细分支  
5. 当前 Voronoi 是“单尺度竞争”，无法处理多半径层级  
6. 主干到分叉过渡不够平滑
7. KNN 候选分支裁剪仍然过宽，计算慢，而且导致噪声分支竞争  
8. 没有显式 enforcing parent-child dominance  
9. 没有使用分叉几何结构构造“分叉平滑面”

理想效果是这样（附图参考）：
- 每个分支对应一条中心线
- 分叉过渡自然
- 主干连续，不被切断
- 少量合理的标签数量
- 每个 label 是一片完整自然的 blood vessel 区域（类似临床 segmentation）

现在请你对这个分段算法进行**全面工程优化**，目标是达到“理想示例图”的效果。

请对算法从以下几个方向进行系统优化，并实现具体代码：

1. **分叉处的 parent-child dominance rule**
   - 主干分支在分叉处先占据区域
   - 子分支只在法向距离显著更近时才“切分”

2. **多尺度 radius-aware Voronoi**
   - 粗血管使用低 β，细血管使用高 β
   - 实现 radius-adaptive β(e)

3. **分叉区域 geometric splitting plane 优化**
   - 使用两个分支中心线方向向量计算一个平滑切割面
   - 平滑过渡，避免硬切分

4. **改进候选分支过滤**
   - 不要只用 KDTree 最近 K 点
   - 使用“最近 L 条中心线（curve-level）”，而不是 point-level
   - 自动调整 ROI 大小基于血管等级（主干大，末梢小）

5. **远端过度分裂修复**
   - 自动合并 radius < threshold mm 且 angle < θ 的 sibling branches

6. **主干保护策略**
   - 对 radius > R 的大分支扩大 Voronoi 权重，使其保持“支配性”

7. **速度优化**
   - 将 d_perp 计算缓存
   - 对每个 voxel 只计算 2–5 个候选分支
   - ROI-first propagation（减少 heap item）

8. **最终构造更接近真实视觉效果的 label volume**
