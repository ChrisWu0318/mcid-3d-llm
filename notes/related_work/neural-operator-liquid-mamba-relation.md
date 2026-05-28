---
title: "Neural Operator / Liquid Neural Network / Mamba 的关系"
aliases:
  - "神经算子 Liquid Neural Network Mamba 关系"
  - "Liquid-Mamba Neural Operator"
created: 2026-05-28
updated: 2026-05-28
type: related-work
tags: [neural-operator, liquid-neural-network, mamba, state-space-model, world-model, video-generation, physical-ai, 3d-llm]
sources:
  - "https://arxiv.org/abs/2010.08895"
  - "https://arxiv.org/abs/2006.04439"
  - "https://arxiv.org/abs/2312.00752"
  - "https://arxiv.org/abs/2409.03231"
  - "https://arxiv.org/abs/2410.02113"
  - "https://arxiv.org/abs/2506.10973"
  - "https://arxiv.org/abs/2507.23428"
  - "https://arxiv.org/abs/2603.15569"
  - "https://arxiv.org/abs/2604.18274"
status: active
---

# Neural Operator / Liquid Neural Network / Mamba 的关系

结论先放前面：

> **Neural Operator、Liquid Neural Network、Mamba 不是同一类模型。真正能统一它们的不是“网络结构”，而是“状态演化算子”这个视角。**

如果目标是 [[action-relevant-3d-world-operator-video-generation]]，最稳的说法是：

> 用 Neural Operator 描述连续 3D 世界状态的空间/时空算子；用 Liquid/LTC 提供自适应连续时间尺度；用 Mamba/SSM 提供长程选择性记忆。三者共同服务一个可验证的 3D world-state transition，而不是被硬拼成一个新 backbone。

## 三者分别是什么

### 1. Neural Operator

Neural Operator 学的是函数空间之间的映射：

$$
\mathcal{G}_{\theta}: a(x)\mapsto u(x), \quad a,u\in \mathcal{F}(\Omega).
$$

FNO 把 kernel 放到 Fourier space 中参数化：

$$
v_{l+1}(x)=
\sigma
\left(
Wv_l(x)+
\int_{\Omega}\kappa_{\theta}(x,y)v_l(y)\,dy
\right).
$$

它的核心价值不是“频域很酷”，而是：

- 输入/输出是连续场，不是固定长度 token。
- 可以跨分辨率泛化。
- 很适合 PDE、流体、物理场、3D scene field 这种本来就定义在空间域上的对象。

对 3D/video/Physical AI 来说，它对应：

$$
S_t: \Omega\subset\mathbb{R}^3 \rightarrow \mathbb{R}^{d_s},
\quad
\Phi_{\theta}: S_t \mapsto S_{t+\Delta t}.
$$

也就是把世界状态从一帧推进到下一段时间，而不是在 2D latent token 上做外推。

### 2. Liquid Neural Network / LTC

Liquid Time-constant Network 属于连续时间 recurrent dynamics。典型抽象是：

$$
\frac{dh(t)}{dt}=f_{\theta}(h(t),x(t),t).
$$

LTC 的关键不是“连续时间”本身，而是 **time constant 会随输入/状态变化**。可抽象为：

$$
\frac{dh}{dt}
=
-\lambda_{\theta}(h,x,t)\odot h
+g_{\theta}(h,x,t),
$$

其中 $\lambda_{\theta}$ 是 learned/adaptive decay rate。

它适合表达：

- 什么时候应该快速更新；
- 什么时候应该缓慢遗忘；
- 不同实体、动作、接触事件应该有不同时间尺度；
- 长视频里“静态背景”和“快速动作”不应被同一个时间步长处理。

但要注意：**LNN/LTC 本身通常是有限维 hidden state dynamics，不天然等价于 Neural Operator。** 它和神经算子的关系是：

$$
\text{LNN: finite-dimensional continuous-time state dynamics}
$$

$$
\text{Neural Operator: function-space map or evolution operator}
$$

只有当我们把每个空间点/实体/场变量的 continuous-time dynamics 提升到函数空间上时，它才变成 operator-like：

$$
\partial_t S(x,t)
=
-\lambda_{\theta}(S(x,t),c,a,t,x)S(x,t)
+g_{\theta}(S,c,a,t,x).
$$

所以，LNN 对本方向的价值更像 **liquid time-scale gate**，而不是完整 backbone。

### 3. Mamba / State Space Model

Mamba 是 selective state space model。它把状态空间模型的参数变成 input-dependent：

$$
h_{k+1}
=
A_{\theta}(z_k)h_k+B_{\theta}(z_k)z_k,
\quad
y_k=C_{\theta}(z_k)h_k.
$$

它解决的是：

- 长序列线性复杂度；
- 选择性记忆/遗忘；
- 比普通 SSM 更强的 content-based state tracking；
- 对视频、轨迹、实体历史、相机路径这类长上下文更友好。

Mamba 和 Neural Operator 的关系是三者里最实的：2024-2026 已经有多篇工作直接把 SSM/Mamba 推向 operator learning：

- State-space models are accurate and efficient neural operators for dynamical systems：用 Mamba 做 dynamical-system operator learning，并强调长程依赖、外推和低计算成本。
- Mamba Neural Operator：明确提出 MNO，并声称建立 structured SSM 与 neural operator 的 formal connection。
- State Space Neural Operator：把 SSM 扩展为时空神经算子，强调 adaptive damping、frequency modulation、parameter efficiency，并证明相关 universality。

这说明：**Mamba/SSM 可以被解释为一种高效的时序/时空 operator parameterization。**

## 关系图

```mermaid
flowchart LR
  S["3D world state field<br/>S_t: Omega -> R^d"]
  NO["Neural Operator<br/>function-space transition"]
  LNN["Liquid/LTC gate<br/>adaptive time scale"]
  MAMBA["Mamba/SSM<br/>selective long-memory"]
  V["verifiers<br/>SE(3), reprojection, contact, action"]
  Y["video / policy output"]

  S --> NO
  NO --> LNN
  LNN --> MAMBA
  MAMBA --> S2["S_{t+Delta t}"]
  S2 --> Y
  S2 --> V
  V --> NO
```

## 一个可用的统一公式

定义 3D 世界状态：

$$
S_t(x)=
[o_t(x), r_t(x), e_t(x), v_t(x), u_t(x), q_t(x), \sigma_t(x)]
$$

其中 $o$ 是 occupancy/SDF，$r$ 是 radiance，$e$ 是 entity feature，$v$ 是 velocity，$u$ 是 affordance/contact，$q$ 是 uncertainty。

先用空间神经算子做局部/全局场交互：

$$
Z_t
=
\mathcal{N}_{\theta}(S_t,c_t,a_t)
$$

再用 liquid gate 产生动作相关时间尺度：

$$
\tilde{Z}_{t+\Delta t}
=
\exp(-\lambda_{\theta}(Z_t,c_t,a_t)\Delta t)\odot Z_t
+
\left(1-\exp(-\lambda_{\theta}(Z_t,c_t,a_t)\Delta t)\right)
\odot G_{\theta}(Z_t,c_t,a_t).
$$

再用 Mamba/SSM 存长期事件、实体和镜头记忆：

$$
h_{k+1}
=
A_{\theta}(\tilde{z}_k)h_k+B_{\theta}(\tilde{z}_k)\tilde{z}_k,
\quad
m_k=C_{\theta}(\tilde{z}_k)h_k.
$$

最后输出下一状态：

$$
S_{t+\Delta t}
=
P_{\theta}(\tilde{Z}_{t+\Delta t},m_k).
$$

如果写成一句话：

> **Neural Operator 负责“空间连续场怎么相互作用”，Liquid gate 负责“每个部分按什么时间尺度演化”，Mamba 负责“长程历史中哪些信息该被保留”。**

## 和视频生成的关系

视频生成模型的问题不是不会生成漂亮图像，而是缺少持久、可检查的世界状态。

用这个三件套时，不应该说“我们发明一个更强视频 backbone”。更好的定位是：

1. 先从视频/多视角估计一个 3D state field；
2. 用 world operator 预测下一段 state；
3. 用 video DiT / renderer / decoder 把 state 渲染成视频；
4. 用 verifier 约束几何、身份、接触、动作后果；
5. 用 preference/RL/reranking 把 reward 反馈给生成模型或 adapter。

这样它可以解释 Kling 类模型的真实痛点：

- 多镜头身份一致：entity field + Mamba memory；
- 空间布局不漂移：3D state + neural operator；
- 动作控制不稳定：action-conditioned liquid time scale；
- 长视频因果断裂：semigroup consistency + long-horizon selective memory；
- 物理接触错误：SDF/contact verifier。

## 和 Physical AI 的关系

Physical AI 需要的不是“更会看图的 VLM”，而是可用于动作选择的世界状态：

$$
a^*
=
\arg\max_a V(S_t,a).
$$

如果只用静态 spatial QA，模型可能知道“杯子在桌上”，但不知道“从左侧推杯子会不会撞到旁边物体”。这就是 action-relevant 3D state 的价值。

三类模型在 Physical AI 中的分工可以写成：

| 组件 | 对 Physical AI 的作用 | 风险 |
|---|---|---|
| Neural Operator | 学空间场和物理场的状态转移 | 如果缺少 verifier，会变成普通预测器 |
| Liquid/LTC | 自适应时间尺度，处理快慢混合动态 | 容易被质疑只是门控技巧 |
| Mamba/SSM | 长程记忆、低成本 rollout、实体历史 | 可能保留 token history，但不保证 3D 正确 |
| Verifier | 把几何/物理/动作正确性变成可训练信号 | verifier 构造难，需先做小规模诊断 |

## 对选题的硬判断

### 可以用

可以把它作为方法模块写进论文：

> Verifiable 3D World Operator uses a function-space state transition module with liquid time-scale gating and selective state-space memory.

这个说法成立，因为 Neural Operator 与 SSM/Mamba 的连接已有论文支撑，Liquid dynamics 也已有 video temporal action detection 的并行化例子。

### 不能这么写

不要把论文主创新写成：

> We unify Neural Operators, Liquid Neural Networks and Mamba.

这个会很危险。原因：

1. Neural Operator 是函数空间映射；
2. LNN 是连续时间有限维动力系统；
3. Mamba 是选择性 SSM 序列模型；
4. 三者统一需要严密理论，不是一个模块图就能成立；
5. 审稿人会问：为什么不是 FNO+GRU、FNO+Transformer、S4+operator、Mamba-only？

更稳的主创新应该是：

> **可验证的 action-relevant 3D world state/operator。**

架构只是为了实现这个状态转移，不能抢走论文主线。

## 最小实验路线

### 实验 1：Mamba/SSM 是否真的比 Transformer 更适合长视频 state memory

输入：多镜头视频中的 entity state sequence。

对比：

- Transformer memory；
- GRU/LSTM；
- Mamba/SSM；
- no memory。

指标：

- identity-field consistency；
- layout graph drift；
- semigroup error；
- long-horizon reprojection error。

### 实验 2：Liquid gate 是否真的有用

对比：

- fixed $\Delta t$ transition；
- learned scalar time embedding；
- liquid time-scale gate；
- liquid gate without action condition。

关键验证：不同动作速度、镜头间隔、接触事件下，liquid gate 是否降低 rollout drift。

### 实验 3：Neural Operator 是否比 token-only transition 更适合 3D state

对比：

- 2D latent cache；
- point-token transformer；
- FNO/NO on 3D grid/tri-plane；
- factorized SS-NO/Mamba-NO。

关键指标：

- SE(3) equivariance；
- multi-view consistency；
- contact/collision；
- action consequence correctness。

## 与主论文方案的关系

这页笔记支持 [[verifiable-3d-world-operator-paper-proposal-v1]] 中的方法贡献：

> continuous 3D field operator + liquid time-scale gate + selective long-horizon memory。

但是投稿时主标题仍建议保持：

> Verifiable 3D World Operators for Action-Relevant Multi-Shot Video Generation

不要在标题里堆 Neural Operator / Liquid / Mamba。它们应该出现在 method section，而不是成为论文卖点本身。

## 推荐定位

最终定位：

> **Neural Operator 是空间/函数场骨架；Liquid dynamics 是自适应时间尺度；Mamba 是长期选择性记忆；verifier 才是让它变成 3D/Physical AI 论文的关键。**

这条线如果做成：

- benchmark + verifier；
- world-state memory；
- operator adapter；
- 对 Kling/视频生成多镜头一致性的真实提升；

就有顶会潜力。

如果只做：

- FNO + LNN + Mamba block；
- 换 backbone；
- 没有可验证 3D/action 指标；

那基本会变成“架构拼装论文”，不建议。
