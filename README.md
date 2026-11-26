# 地幔柱–岩石圈相互作用动态模拟器

## Mantle Plume–Lithosphere Interaction Simulator

这是一个基于 **Python + NumPy + SciPy + Matplotlib + Streamlit** 开发的二维地幔柱–岩石圈相互作用教学模型，用于模拟高温地幔柱上升后与大洋岩石圈和大陆岩石圈相互作用的基本动力学过程。

模型以经典地幔柱–移动岩石圈数值研究为物理基础，并将研究级地球动力学模型简化为可在普通计算机和 Streamlit 网页中实时运行的二维降阶模型。

模型主要展示：

- 深部高温地幔柱的形成与持续补给
- 温度异常产生的热浮力
- 浮力驱动的动态二维地幔流场
- 大陆和大洋岩石圈不同热结构
- 板块运动对地幔柱头的拖曳
- 克拉通岩石圈根对地幔柱的阻挡和侧向导流
- 热平流与热扩散
- 热岩石圈底界 LAB 的动态变化
- 地幔减压熔融
- 拉格朗日地幔示踪粒子
- 热隆升代理量
- 大陆与大洋端元响应的动态比较

---

# 1. 模型核心思想

模型研究的基本问题是：

> 为什么相似的深部地幔柱，在大洋岩石圈和大陆岩石圈下方会产生不同的流动、熔融和地表响应？

模型使用相同的地幔柱条件，仅改变上覆岩石圈结构和板块运动状态，从而比较两个端元：

### 大洋岩石圈

大洋岩石圈的热结构主要由板块年龄控制。年轻大洋岩石圈较薄，老大洋岩石圈较厚，同时较快的板块水平运动能够明显拖曳地幔柱头。

### 大陆岩石圈

大陆岩石圈具有明显的横向非均一性，可存在深厚的克拉通岩石圈根。厚岩石圈能够阻碍地幔柱直接上升，并使高温地幔物质沿岩石圈底界向较薄区域发生侧向迁移。

因此模型的基本计算链条为：

```text
大陆 / 大洋背景岩石圈热结构
              ↓
        深部地幔柱热异常
              ↓
          热浮力产生
              ↓
      动态求解地幔流场
              ↓
       热平流 + 热扩散
              ↓
         更新温度场
              ↓
        再次计算浮力
              ↓
      重新求解新的流场
              ↓
          动态反馈循环
              ↓
 ┌────────────┼────────────┐
 ↓            ↓            ↓
LAB热侵蚀   减压熔融    地幔物质迁移
                           ↓
                       热隆升响应
```

---

# 2. 总体地幔柱–板块构型

模型总体构型主要受 **Ribe & Christensen (1994)** 的地幔柱–移动岩石圈模型启发。

基本结构包括：

```text
移动岩石圈
──────────────────────────────
                ← / → plate motion

            plume head
        ─────────────────
             \       /
              \     /
               │   │
               │   │
               │   │
           plume conduit
               │
               │
──────────────────────────────
       深部持续高温异常
```

模型底部持续加入局部高温异常，使地幔柱能够形成：

- plume conduit
- plume head
- 岩石圈底部横向铺展

这种构型直接受到 Ribe & Christensen (1994) 地幔柱–岩石圈相互作用模型的启发。

---

# 3. 大洋岩石圈热结构

大洋岩石圈采用经典 **half-space cooling model（半空间冷却模型）**。

温度随深度和板块年龄变化：

```text
T(z,t) = Ts + (Tm − Ts) erf[z / (2√κt)]
```

其中：

- `T`：温度
- `Ts`：地表温度
- `Tm`：地幔参考温度
- `z`：深度
- `κ`：热扩散系数
- `t`：大洋板块年龄

该模型主要参考：

**Parsons & Sclater (1977)**

其基本意义为：

```text
板块年龄增加
      ↓
冷却时间增加
      ↓
热量向上散失
      ↓
1200 °C 等温面加深
      ↓
热岩石圈逐渐增厚
```

模型允许直接调整：

```text
Oceanic plate age
```

从而比较年轻和老大洋岩石圈对地幔柱活动的影响。

---

# 4. 大陆岩石圈与克拉通根

大陆岩石圈不能简单使用海洋板块年龄描述，因此模型直接构建横向变化的 LAB。

背景大陆 LAB 上叠加一个 Gaussian 型克拉通岩石圈根：

```text
zLAB(x) =
z0 + A exp{−0.5[(x − xc)/σ]²}
```

其中：

- `z0`：背景大陆 LAB 深度
- `A`：克拉通岩石圈根增加的厚度
- `xc`：克拉通根中心位置
- `σ`：克拉通根横向尺度

默认情况下：

```text
背景大陆 LAB ≈ 120 km

克拉通根增加 ≈ 80 km

最大 LAB ≈ 200 km
```

该几何构型主要参考：

**Manglik & Christensen (2006)**

以及后续有关地幔柱与克拉通岩石圈相互作用的数值研究。

需要特别说明：

> Gaussian 型克拉通根公式并不是 Manglik & Christensen (2006) 论文中的原始方程，而是本模型为了保持 LAB 连续、便于参数调整以及适合 Streamlit 实时计算所采用的简化几何表示。

因此这里属于：

**文献约束下的教学模型简化。**

---

# 5. 地幔柱初始热异常

地幔柱通过二维 Gaussian 温度异常初始化：

```text
ΔT(x,z) =
ΔT0 exp{
−0.5[(x − xp)/Rp]²
−0.5[(z − zp)/(1.05Rp)]²
}
```

其中：

- `ΔT0`：地幔柱超温
- `xp`：地幔柱中心位置
- `zp`：初始地幔柱头深度
- `Rp`：地幔柱半径

模型底部同时持续输入 Gaussian 型高温异常，以维持 plume conduit。

因此模型并不是单个高温热团，而是：

```text
       plume head
           ↑
           │
     plume conduit
           │
           │
   continuous thermal source
```

当前默认地幔柱参数位于经典 plume–lithosphere 数值研究所使用的合理量级内，但具体默认值属于本模型的教学参数，而不是对某一篇论文参数的直接复制。

---

# 6. 热浮力

模型采用标准 **Boussinesq approximation** 描述温度异常导致的密度变化：

```text
ρ′ = −ρ α T′
```

其中：

- `ρ′`：密度异常
- `ρ`：参考地幔密度
- `α`：热膨胀系数
- `T′`：相对于背景地幔的温度异常

因此：

```text
温度升高
    ↓
热膨胀
    ↓
密度降低
    ↓
产生正浮力
    ↓
地幔物质上升
```

这是地幔热对流和热地幔柱模型中的标准物理关系。

---

# 7. 动态 Stokes 流场

模型并没有预先固定地幔柱速度场。

相反，每一个时间步都会根据当前温度异常重新计算热浮力和二维流场。

对于无限 Prandtl 数、高黏度不可压缩地幔，在二维 streamfunction–vorticity 表述下，模型使用：

```text
η ∇²ω = ρ α g ∂T′/∂x
```

其中：

- `η`：地幔动力黏度
- `ω`：涡量
- `ρ`：地幔密度
- `α`：热膨胀系数
- `g`：重力加速度
- `T′`：温度异常

该形式基于标准 Boussinesq–Stokes 地幔对流理论，主要参考：

**Schubert, Turcotte & Olson (2001)**

等经典地幔动力学文献。

---

# 8. 流函数与速度场

首先由涡量求解流函数：

```text
∇²ψ = −ω
```

然后计算速度：

```text
u = ∂ψ/∂z
```

```text
w = −∂ψ/∂x
```

其中：

- `ψ`：二维流函数
- `u`：水平速度
- `w`：垂向速度

使用流函数的一个重要优势是自动满足二维不可压缩条件：

```text
∂u/∂x + ∂w/∂z = 0
```

即：

```text
∇ · u = 0
```

因此适合描述百万年尺度下近似不可压缩的固态地幔流动。

---

# 9. 温度–流场动态反馈

这是当前模型与固定流场动画的本质区别。

模型每一个时间步执行：

```text
当前温度场 T
       ↓
计算温度异常 T′
       ↓
计算横向浮力梯度
       ↓
求解涡量 ω
       ↓
求解流函数 ψ
       ↓
计算实时速度场 u、w
       ↓
速度场输运热量
       ↓
获得新的温度场
       ↓
再次计算新的流场
```

因此模型形成：

```text
Temperature
     ↓
Buoyancy
     ↓
Velocity field
     ↓
Thermal advection
     ↓
Temperature
```

即：

```text
T → buoyancy → u → T
```

的动态反馈。

---

# 10. 热平流–扩散方程

温度演化由标准能量守恒方程控制：

```text
∂T/∂t + u ∂T/∂x + w ∂T/∂z = κ ∇²T
```

其中：

### 热平流

```text
u ∂T/∂x + w ∂T/∂z
```

表示高温地幔物质随地幔流动发生迁移。

### 热扩散

```text
κ ∇²T
```

表示由于热传导导致温度梯度逐渐降低。

因此地幔柱的热结构实际上受两个过程竞争控制：

```text
热平流
   ↓
维持和搬运高温异常

       VS

热扩散
   ↓
逐渐削弱温度异常
```

---

# 11. 数值求解方法

为了保证模型能够在 Streamlit 中实时运行，采用相对简单且稳定的有限差分方法。

### 热平流

采用一阶迎风格式：

```text
First-order upwind scheme
```

根据局部速度方向选择上游网格进行差分。

### 热扩散

采用二阶中心差分：

```text
Second-order central difference
```

### 时间积分

采用：

```text
Explicit Euler method
```

即：

```text
Tⁿ⁺¹ =
Tⁿ + Δt(−Advection + Diffusion)
```

### 稳定条件

时间步根据 CFL 条件以及热扩散稳定条件自动限制。

因此当地幔流速增加时，模型自动减小时间步，从而保证数值稳定。

---

# 12. 温度依赖 mobility

研究级地球动力学模型通常使用强温度依赖黏度、扩散蠕变、位错蠕变和塑性屈服等复杂流变关系。

为了让课堂模型保持简单，当前模型使用一个平滑的 tanh mobility function：

```text
M(T) =
0.5 {1 + tanh[(T − Tm)/ΔTm]}
```

其物理目的不是描述真实流变定律，而是近似表示：

```text
冷岩石圈
   ↓
高强度 / 高有效黏度
   ↓
不容易发生地幔对流

热软流圈
   ↓
低强度 / 较低有效黏度
   ↓
可以发生明显流动
```

因此：

> 温度 mobility 没有对应某一篇特定地球动力学论文中的原始公式，而属于本模型的教学简化。

---

# 13. 板块运动

模型将背景板块运动与浮力驱动流动叠加：

```text
utotal = uconv + uplate
```

在岩石圈内部，板块近似作为刚性层整体移动。

LAB 以下的板块拖曳采用指数衰减：

```text
uplate(z) =
Vplate exp[−(z − zLAB)/Hs]
```

其中：

- `Vplate`：板块速度
- `Hs`：剪切衰减尺度

这一指数衰减形式主要用于在岩石圈刚性运动和软流圈流动之间建立平滑过渡。

因此：

> 板块速度的指数衰减并不是直接复制某篇论文中的特定流变方程，而是本模型的运动学简化。

---

# 14. 热岩石圈底界 LAB

模型使用：

```text
T = 1200 °C
```

等温面作为 thermal lithosphere–asthenosphere boundary，即热岩石圈底界。

该选择属于地球动力学和岩石圈热结构研究中常见的近似定义。

在模型中，LAB 会随着地幔柱加热而发生动态变化：

```text
plume heating
      ↓
1200 °C 等温面上移
      ↓
热岩石圈减薄
      ↓
LAB 热侵蚀
```

需要注意：

> 真实 LAB 可能同时由热学、流变学、熔融、含水状态和地震学性质控制，因此 1200 °C LAB 是一个热学代理量。

---

# 15. 地幔减压熔融

模型使用 **Katz et al. (2003)** 的橄榄岩熔融参数化作为基础。

干橄榄岩固相线：

```text
Ts =
1085.7 + 132.9P − 5.1P²
```

lherzolite liquidus：

```text
Tl =
1475 + 80P − 3.2P²
```

其中：

```text
P = pressure in GPa
```

压力近似由：

```text
P = ρgz
```

计算。

模型进一步定义归一化温度：

```text
θ =
(T − Ts) / (Tl − Ts)
```

并使用：

```text
F = θ^1.5
```

作为部分熔融度的简化估计。

同时限制：

```text
0 ≤ F ≤ 1
```

因此图中的绿色等值线表示不同程度的部分熔融。

这一部分的 solidus 和 liquidus 参数直接来源于：

**Katz, Spiegelman & Langmuir (2003)**

---

# 16. 减压熔融的物理意义

地幔柱产生熔融并不只是因为温度较高。

更加重要的是：

```text
高温地幔物质上升
        ↓
压力下降
        ↓
近似绝热减压
        ↓
温度路径跨越橄榄岩固相线
        ↓
发生部分熔融
```

因此模型中的熔融主要代表：

**decompression melting（减压熔融）**

---

# 17. 拉格朗日地幔示踪粒子

模型同时使用白色示踪粒子追踪地幔物质运动。

粒子满足：

```text
dxp/dt = u(xp,t)
```

以及：

```text
dzp/dt = w(xp,t)
```

每个时间步通过速度场插值得到粒子当前位置的速度。

因此粒子能够直接显示：

```text
深部地幔物质
      ↓
沿 plume conduit 上升
      ↓
进入 plume head
      ↓
到达岩石圈底部
      ↓
发生横向铺展
      ↓
受到板块运动或克拉通根导流
```

需要区分：

- **青色箭头**：Eulerian instantaneous velocity field
- **白色粒子**：Lagrangian material tracers

箭头所在网格位置本身固定，但方向和大小会随流场变化；白色粒子则真正随地幔流动发生位移。

---

# 18. 热隆升代理量

模型采用简单的热浮力积分估算潜在地表隆升：

```text
h ~ α ∫ ΔT⁺ dz
```

其中：

```text
ΔT⁺ = max(T − Tbackground, 0)
```

该关系反映：

```text
地幔升温
   ↓
热膨胀
   ↓
密度降低
   ↓
岩石柱体积增加
   ↓
潜在地表隆升
```

这一结果在程序中称为：

```text
Thermal uplift proxy
```

它只是热浮力导致的地形响应代理量。

并不是严格意义上的完整：

```text
dynamic topography
```

因为真实动态地形还需要求解：

- 地幔正应力
- 岩石圈弹性
- 黏塑性变形
- 地壳均衡
- 自由表面

因此这一公式属于：

**基于热浮力思想的教学简化代理量。**

---

# 19. 模型公式、参数与文献来源

| 模型内容 | 公式 / 参数 | 主要参考 | 性质 |
|---|---|---|---|
| 总体 plume–plate 构型 | 底部热异常 + 移动岩石圈 | **Ribe & Christensen, 1994** | 文献直接启发 |
| 大洋岩石圈热结构 | `T = Ts + (Tm − Ts) erf[z / (2√κt)]` | **Parsons & Sclater, 1977** | 经典半空间冷却解 |
| 大陆克拉通根 | 背景 LAB + 局部加深至约 200 km | **Manglik & Christensen, 2006**；近期 craton models | 几何参考；Gaussian 公式为本模型简化 |
| 热浮力 | `ρ′ = −ρ α T′` | Boussinesq approximation | 标准地球动力学关系 |
| Stokes 流动 | `η∇²ω = ρ α g ∂T′/∂x` | **Schubert et al., 2001** 等 | 标准二维地幔对流形式 |
| 流函数 | `∇²ψ = −ω` | Streamfunction–vorticity formulation | 标准方法 |
| 速度场 | `u = ∂ψ/∂z`；`w = −∂ψ/∂x` | 同上 | 标准方法 |
| 热输运 | `∂T/∂t + u·∇T = κ∇²T` | 能量守恒 | 标准热平流–扩散方程 |
| 热 LAB | `T = 1200 °C` | Thermal LAB studies | 文献支持的常用近似 |
| 橄榄岩熔融 | solidus + liquidus | **Katz et al., 2003** | 文献直接参数化 |
| 温度 mobility | tanh function | 无单一直接来源 | 本模型教学简化 |
| Gaussian cratonic root | Gaussian LAB 加深 | 无直接原式 | 本模型教学简化 |
| 板块速度衰减 | exponential decay | 无直接原式 | 本模型运动学简化 |
| 热隆升 proxy | `h ~ α ∫ΔT⁺dz` | 热浮力思想 | 简化代理量 |

---

# 20. 主要默认参数

当前模型采用的一组典型默认参数包括：

| 参数 | 默认值 | 含义 |
|---|---:|---|
| 地幔密度 `ρ` | 3300 kg m⁻³ | 参考上地幔密度 |
| 热膨胀系数 `α` | 3 × 10⁻⁵ K⁻¹ | 控制热浮力 |
| 重力加速度 `g` | 9.81 m s⁻² | 重力 |
| 热扩散系数 `κ` | 1 × 10⁻⁶ m² s⁻¹ | 地幔热扩散 |
| 参考地幔黏度 `η` | ~10²¹ Pa s | 控制地幔流动 |
| 地幔参考温度 | ~1350 °C | 背景软流圈温度 |
| 地幔柱半径 | ~75 km | 地幔柱几何尺度 |
| 地幔柱超温 | ~350 °C | 相对于背景地幔 |
| 大洋板块年龄 | ~70 Ma | 控制大洋热结构 |
| 背景大陆 LAB | ~120 km | 普通大陆岩石圈 |
| 最大克拉通 LAB | ~200 km | 克拉通岩石圈根 |
| Thermal LAB | 1200 °C | 热岩石圈底界 |
| 模拟时间 | 20 Myr | 默认演化时间 |

这些数值属于：

- 标准地球动力学参数量级；
- 经典 plume–lithosphere 文献约束；
- 以及为了保证教学模型计算稳定和交互速度所采用的合理默认值。

它们不应该全部理解为某一篇文献中的原始参数组合。

---

# 21. Streamlit 图像如何读取

主图中：

### 黄–橙–紫色区域

表示：

```text
T − Tbackground
```

即地幔温度异常。

颜色越亮，表示相对于背景地幔的超温越高。

### 白色曲线

表示：

```text
1200 °C thermal LAB
```

用于追踪热岩石圈底界。

### 青色箭头

表示当前时刻的二维速度场：

```text
u(x,z,t)
w(x,z,t)
```

箭头：

- 方向 = 地幔流动方向
- 长度 = 相对速度大小

### 白色移动粒子

表示拉格朗日地幔示踪粒子。

用于直接观察地幔物质从 plume conduit 上升并在岩石圈底部发生横向铺展的过程。

### 绿色等值线

表示部分熔融度：

```text
F
```

用于识别减压熔融区域。

### 左下图

表示：

```text
Thermal uplift proxy
```

即沿水平方向的潜在热隆升。

### 右下图

表示：

```text
2-D melt-area proxy
```

用于比较大陆和大洋模型中整体熔融响应随时间的变化。

---

# 22. 大洋与大陆模型的主要预期差异

### 大洋端元

```text
相对较薄的热岩石圈
        ↓
plume 可上升至较浅深度
        ↓
较强减压熔融
        ↓
快速板块运动
        ↓
plume head 向下游拖曳
        ↓
形成非对称热异常和 swell
```

### 大陆端元

```text
较厚且横向非均一的岩石圈
        ↓
克拉通根阻碍 plume 垂向上升
        ↓
plume 在 LAB 下方横向铺展
        ↓
向较薄岩石圈或 craton edge 导流
        ↓
克拉通正下方熔融受抑制
        ↓
岩浆活动可偏离 plume 中心
```

---

# 23. 模型定位与局限

这是一个：

**二维降阶热–动力学地幔柱–岩石圈相互作用模型**

主要目标是展示核心物理机制，而不是替代研究级地球动力学程序。

当前模型没有完整求解：

- 三维 Stokes 流动
- 强温度依赖黏度
- 扩散蠕变
- 位错蠕变
- 塑性屈服
- 地壳–岩石圈分层流变
- 熔体抽取和迁移
- 熔融潜热
- 熔融–流变反馈
- 热化学地幔柱
- 含水地幔柱
- 矿物相变
- 自由表面
- 完整动态地形

研究级模型通常使用：

- ASPECT
- CitcomS
- I3ELVIS
- Underworld

等地球动力学程序解决上述问题。

---

# 24. 前沿扩展方向

当前教学模型可以进一步发展为：

### 1. 热化学地幔柱

同时考虑：

```text
thermal buoyancy
+
compositional buoyancy
```

研究 plume source composition 对上升和铺展的影响。

### 2. 非牛顿复合流变

加入：

```text
diffusion creep
+
dislocation creep
+
plastic yielding
```

研究地幔柱对岩石圈破坏的影响。

### 3. 含水地幔柱

加入 H₂O 对橄榄岩固相线的降低作用，比较：

```text
dry plume
vs.
hydrous plume
```

### 4. 熔融–流变反馈

进一步考虑：

```text
melting
   ↓
viscosity reduction
   ↓
lithospheric weakening
   ↓
enhanced deformation
```

### 5. 三维模拟

将二维模型扩展为 3-D，以研究：

- plume head radial spreading
- plume pancake
- hotspot swell
- 非年龄递变大洋火山活动

### 6. 数据约束

可以进一步与：

- 地震层析成像
- hotspot tracks
- 大火成岩省
- 动态地形
- 岩浆年龄
- 地球化学
- LAB 深度

进行联合比较。

---

# 25. 安装

推荐 Python 3.10 或以上版本。

安装依赖：

```bash
pip install streamlit numpy scipy matplotlib
```

或者：

```bash
pip install -r requirements_plume.txt
```

---

# 26. 运行

进入项目目录后运行：

```bash
streamlit run mantle_plume_dynamic_streamlit.py
```

Streamlit 将启动本地网页。

通常可通过：

```text
http://localhost:8501
```

访问模型。

---

# 27. 主要参考文献

**Ribe, N. M. & Christensen, U. R. (1994).**  
Three-dimensional modeling of plume-lithosphere interaction.  
*Journal of Geophysical Research: Solid Earth*, 99(B1), 669–682.  
DOI: 10.1029/93JB02386.

**Parsons, B. & Sclater, J. G. (1977).**  
An analysis of the variation of ocean floor bathymetry and heat flow with age.  
*Journal of Geophysical Research*, 82, 803–827.

**Manglik, A. & Christensen, U. R. (2006).**  
Effect of lithospheric root on decompression melting in plume–lithosphere interaction models.  
*Geophysical Journal International*, 164, 259–270.

**Schubert, G., Turcotte, D. L. & Olson, P. (2001).**  
*Mantle Convection in the Earth and Planets.*  
Cambridge University Press.

**Katz, R. F., Spiegelman, M. & Langmuir, C. H. (2003).**  
A new parameterization of hydrous mantle melting.  
*Geochemistry, Geophysics, Geosystems*, 4, 1073.  
DOI: 10.1029/2002GC000433.

---
