# Centerline-Constrained Geodesic Voronoi Segmentation

基于中心线约束的测地 Voronoi 分割算法实现。

## 算法概述

本算法实现了 `newway.md` 中描述的 **Centerline-Constrained Geodesic Voronoi Segmentation** 算法，用于对 3D 血管体数据进行"以中心线分支为单位"的区域分割。

### 核心特性

- ✅ **多源种子**：所有分支同时作为种子，全局最优分配
- ✅ **测地传播**：使用 Fast Marching / 多源 Dijkstra 思想
- ✅ **法向距离代价**：代价函数基于体素到中心线的法向距离
- ✅ **半径归一化**：使用半径归一化确保分叉处边界合理
- ✅ **连通性保证**：后处理确保每个分支标签连通

### 目标效果

- 每一个中心线分支对应一块连续血管区域
- 父分支不会被子分支切断
- 分叉处边界平滑、拓扑一致
- 不出现 sphere-cut 那种碎块、交叉覆盖问题

## 算法原理

### 代价函数

对每个体素 `v` 和分支 `e`：

```
cost(v, e) = d_perp(v, centerline_e) / max(r_e, eps)^beta
```

其中：
- `d_perp(v, centerline)`：体素到中心线折线的最小欧氏距离（mm）
- `r_e`：就近中心线点的半径（mm）
- `beta`：归一化指数，范围 [0.7, 1.0]，默认 0.85
- `eps`：防止除零的小值，默认 0.1 mm

### 算法流程

1. **初始化**：将所有分支的中心线点作为多源种子，代价为 0
2. **传播**：使用 Fast Marching 从所有种子同时向外传播
3. **代价计算**：对每个体素，计算到所有分支中心线的法向距离代价
4. **标签分配**：每个体素分配给代价最小的分支
5. **后处理**：连通性检查，确保每个分支标签连通

### 时间复杂度

- 初始化：O(B × N)，B 是分支数，N 是每个分支的平均点数
- Fast Marching：O(V × log(V))，V 是 mask 内体素数
- 代价计算：O(B × log(N))，每个体素需要查询所有分支的 KDTree

总复杂度：**O(V × log(V) + V × B × log(N))**

## 使用方法

### 基本用法

```python
from geodesic_voronoi_segmentation import (
    Branch,
    geodesic_voronoi_segmentation_with_postprocessing,
)
import numpy as np

# 1. 准备输入数据
vessel_mask = np.array(...)  # (Z, Y, X) bool
spacing = (0.5, 0.5, 0.5)  # (sz, sy, sx) in mm

# 2. 构建 Branch 对象列表
branches = [
    Branch(
        id=1,
        centerline=np.array([[10, 20, 30], [11, 21, 31], ...]),  # (N, 3) 体素坐标
        radius=np.array([1.0, 1.1, 1.2, ...]),  # (N,) 半径（mm）
        parent_id=None,
    ),
    Branch(
        id=2,
        centerline=np.array([[15, 25, 35], [16, 26, 36], ...]),
        radius=np.array([0.8, 0.9, 1.0, ...]),
        parent_id=1,
    ),
]

# 3. 执行分割
label_volume = geodesic_voronoi_segmentation_with_postprocessing(
    vessel_mask=vessel_mask,
    branches=branches,
    spacing=spacing,
    beta=0.85,  # 半径归一化指数
    eps=0.1,    # 防止除零的小值
    connectivity=26,  # 6/18/26 邻接
    ensure_connectivity_flag=True,
    min_component_size=10,
)

# 4. 结果：label_volume (Z, Y, X) int32
# - 0 = background
# - i = branch.id
```

### 从 segment_vessels.py 输出加载

```python
from geodesic_voronoi_segmentation import create_branches_from_segment_graph
from segment_vessels import SegmentGraph

# 假设已有 SegmentGraph 对象
segment_graph = ...  # 从 segment_vessels.py 获得
spacing = (0.5, 0.5, 0.5)

# 转换为 Branch 列表
branches = create_branches_from_segment_graph(segment_graph, spacing)

# 执行分割
label_volume = geodesic_voronoi_segmentation_with_postprocessing(
    vessel_mask=vessel_mask,
    branches=branches,
    spacing=spacing,
)
```

## 参数说明

### 主要参数

- **beta** (float, 默认 0.85)：半径归一化指数
  - 范围：[0.7, 1.0]
  - 影响：控制边界形态，beta 越大，边界越倾向于沿着半径等值线
  
- **eps** (float, 默认 0.1)：防止除零的小值（mm）
  - 影响：当半径很小时，防止代价函数爆炸
  
- **connectivity** (int, 默认 26)：邻接类型
  - 6：仅面邻接
  - 18：面和边邻接
  - 26：所有邻接（推荐）

### 后处理参数

- **ensure_connectivity_flag** (bool, 默认 True)：是否进行连通性检查
- **min_component_size** (int, 默认 10)：最小连通域大小，小于此值的碎块会被合并

## 算法检查清单

根据 `newway.md` 的要求，成功的实现应该满足：

- ✅ 是否完全没有 sphere / radius sweep？
- ✅ 是否用 heap / 优先队列？
- ✅ 是否一次性全分支竞争？
- ✅ 是否用 d⊥ / r^β？
- ✅ 父分支是否连续？
- ✅ 红框问题是否自然消失？

## 文件说明

- `geodesic_voronoi_segmentation.py`：核心算法实现
- `test_geodesic_voronoi.py`：测试和示例脚本
- `README_geodesic_voronoi.md`：本文档

## 与现有方法的区别

### 与 segment_vessels.py 的区别

| 特性 | segment_vessels.py | geodesic_voronoi_segmentation.py |
|------|-------------------|----------------------------------|
| 初始分配 | KDTree 最近邻 | 多源种子 + Fast Marching |
| 代价函数 | 欧氏距离 | 法向距离 / 半径归一化 |
| 传播方式 | 分叉球内 geodesic 精修 | 全局 Fast Marching |
| 分支竞争 | 顺序处理 | 同时竞争 |
| 父分支保护 | 依赖后处理 | 算法本身保证 |

### 优势

1. **全局最优**：所有分支同时竞争，不依赖处理顺序
2. **父分支连续**：算法本身保证父分支不会被切断
3. **边界平滑**：基于法向距离的代价函数产生平滑边界
4. **无碎块**：Fast Marching 传播确保连通性

## 注意事项

1. **内存使用**：对于大型数据集，可能需要较多内存
2. **计算时间**：时间复杂度较高，可能需要优化
3. **半径数据**：需要每个中心线点对应的半径，如果只有平均半径，所有点使用相同值
4. **坐标系统**：确保 centerline 使用体素坐标，spacing 正确

## 未来优化方向

1. **并行化**：代价计算可以并行化
2. **近似算法**：对于大型数据集，可以使用近似方法
3. **自适应 beta**：根据局部几何特征自适应调整 beta
4. **GPU 加速**：使用 GPU 加速距离计算

## 参考文献

- `newway.md`：算法设计文档
- Fast Marching Method
- Voronoi Diagram
- Geodesic Distance




