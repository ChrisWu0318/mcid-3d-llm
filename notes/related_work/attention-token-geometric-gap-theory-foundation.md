---
title: "Attention / Token 表示与 3D 几何理解缺口的理论基础"
aliases:
  - "Attention Token Geometric Gap"
  - "LLM 三维理解缺陷的理论基础"
  - "语义 token 到 metric causal world model"
created: 2026-05-28
updated: 2026-05-28
type: related-work
tags: [transformer, attention, 3d-llm, vlm, spatial-reasoning, geometric-deep-learning, equivariance, video-generation, world-model, theory-foundation]
sources:
  - "https://arxiv.org/abs/1706.03762"
  - "https://arxiv.org/abs/1906.06755"
  - "https://arxiv.org/abs/2103.03404"
  - "https://arxiv.org/abs/2104.13478"
  - "https://arxiv.org/abs/2006.10503"
  - "https://arxiv.org/abs/1802.08219"
  - "https://arxiv.org/abs/2102.09844"
  - "https://arxiv.org/abs/2310.02207"
  - "https://arxiv.org/abs/2401.12168"
  - "https://arxiv.org/abs/2506.03135"
  - "https://arxiv.org/abs/2509.17664"
  - "https://arxiv.org/abs/2605.18162"
  - "https://arxiv.org/abs/2512.03453"
  - "https://arxiv.org/abs/2604.24764"
  - "https://arxiv.org/abs/2605.18365"
status: active
---

# Attention / Token 表示与 3D 几何理解缺口的理论基础

## 核心判断

用户提出的直觉可以严谨化为：

> **当前 LLM/VLM 的 3D 缺陷不是单纯数据不足，而是 token-attention 表示范式与 3D 世界的 metric-causal structure 不匹配。**

更尖锐的论文命题：

> Attention is sufficient for semantic correlation, but not sufficient as a native representation for metric-causal 3D world understanding.

注意：Transformer 不是“天然二维”。原始 Transformer 是序列模型；ViT/DiT 把图像/视频 patch 化后才呈现 2D/3D token 网格。更准确地说：

> **Transformer 是非几何的 token relation machine。它的原生 inductive bias 是 token-to-token correlation，而不是 SE(3) geometry、metric distance、object permanence、occlusion、contact、action consequence。**

## 1. Attention 的数学形式不内生几何

标准 self-attention：

$$
\operatorname{Attn}(X)
=
\operatorname{softmax}
\left(
\frac{QK^\top}{\sqrt{d}}
\right)V,
\quad
Q=XW_Q,\ K=XW_K,\ V=XW_V.
$$

核心是 token embedding 相似度 $Q_i^\top K_j$。

如果没有 positional encoding，self-attention 对 token permutation 是等变的：

$$
\operatorname{Attn}(PX)=P\operatorname{Attn}(X).
$$

这说明它本身不区分 token 在序列/图像/空间中的位置。位置、空间、几何必须通过额外 encoding 或数据学习注入。

但 3D 世界需要的是：

$$
x_i,x_j\in\mathbb{R}^3,\quad
\|x_i-x_j\|,\quad
g\cdot x=Rx+t,\quad
u=\Pi(K[R|t]X).
$$

也就是：

- metric distance；
- SE(3) rotation/translation；
- camera projection；
- visibility / occlusion；
- contact / collision；
- dynamics / action consequence。

普通 attention 的 $QK^\top$ 没有保证这些结构。

## 2. 理论上已有 self-attention 限制

### Hahn 2019 / TACL 2020

Theoretical Limitations of Self-Attention in Neural Sequence Models 证明：纯 self-attention 在处理某些形式语言、周期结构、层级结构时有理论限制，除非 depth/head 数随输入长度增长。

这不是直接证明 Transformer 不能懂 3D，但它支持一个底层观点：

> self-attention 的计算能力和 inductive bias 不是无约束万能的；对结构化问题需要额外机制。

### Attention is Not All You Need

Attention is Not All You Need: Pure Attention Loses Rank Doubly Exponentially with Depth 证明纯 attention 有 token uniformity / rank collapse 的强 inductive bias。skip connection 和 MLP 可以缓解，但这说明 attention 本身有偏置，不是“自然学会一切结构”。

对本方向的启发：

> 如果结构是几何/物理/拓扑，而模型核心机制只做 token mixing，那么模型需要大量数据和外部损失才能稳定学到这些结构；架构本身不保证。

## 3. Geometric Deep Learning 给出正面理论框架

Geometric Deep Learning: Grids, Groups, Graphs, Geodesics, and Gauges 的核心思想是：真实任务不是任意高维函数，而带有低维结构和对称性；神经网络应把这些 regularities 编入架构。

3D 世界最关键的 symmetry 是 $SE(3)$ / $E(3)$：

$$
f(g\cdot S)=\rho(g)f(S), \quad g\in SE(3).
$$

也就是场景旋转/平移后，模型输出应按同样方式变换，而不是重新“猜”。

相关模型线：

- Tensor Field Networks：在 3D 点云上实现 rotation/translation equivariance。
- SE(3)-Transformer：把 attention 做成 SE(3)-equivariant attention。
- EGNN：用更轻量方式实现 $E(n)$ equivariance，用于动力系统、分子、图结构。

这条线说明：

> 不是 attention 不能用于 3D，而是普通 attention 必须被几何化。3D 需要 equivariant attention / geometric operator，而不是 vanilla token attention。

## 4. LLM 确实能学到空间，但不是充分的 3D 世界模型

Language Models Represent Space and Time 发现 LLM 内部存在空间/时间的线性表示，甚至可以找到 space/time neurons。

这篇论文很重要，因为它反驳了一个过强说法：

> 不能说 LLM 完全没有空间表示。

但它支持一个更精确的说法：

> LLM 可以从文本统计中形成弱 spatiotemporal embedding；但这种 embedding 不等于 metric-causal 3D world state。

原因：

- 它主要来自语言/实体共现，而不是投影几何和物理交互；
- 它可以编码城市/地点的粗坐标，但不保证物体级接触、遮挡、相机变换；
- 它是 implicit representation，不是可验证、可更新、可行动的 state。

所以我们的命题应该写成：

> LLM has latent spatiotemporal representations, but lacks an explicit, verifiable, action-relevant metric 3D world state.

## 5. 近年 VLM 空间推理论文已经直接支持这个 gap

### SpatialVLM

SpatialVLM 明确说 VLM 缺少 3D spatial reasoning，尤其是距离、尺寸等 quantitative physical relationships；因此构建 metric-space 3D spatial reasoning 数据。

这支持：

> 语义 VQA 不够，需要 metric-space 监督。

### OmniSpatial

OmniSpatial 认为现有 left/right、near/far、counting 已接近饱和，但复杂空间逻辑、动态推理、交互、perspective-taking 仍是瓶颈。它的实验显示 open/closed VLM 都有明显限制。

这支持：

> 简单空间词关系不能代表真实 3D cognition。

### SD-VLM

SD-VLM 的摘要很直接：VLM 擅长 2D semantic visual understanding，但 quantitative 3D spatial reasoning 不足，原因在于 2D image spatial representation 的缺陷；它用 depth positional encoding 和精确空间标注增强能力。

这几乎直接支持用户的判断：

> 当前 VLM 的语义视觉表示缺少足够的深度/度量结构。

### SAGE / Geometric Logic Consistency

2026 的 SAGE 指出：VLM 即使原始问题答对，也会在几何变换后的 paired input 上失败，说明 instance-level correctness 与 robust spatial reasoning 之间有 gap。它用 geometric/linguistic duality operations + GRPO reward 来约束。

这支持：

> 可验证几何一致性 reward 是合理路线，不只是 intuition。

## 6. 视频生成方向也已经转向 3D constraint / geometric reward

### GeoVideo

GeoVideo 指出当前 diffusion/DiT 视频生成多数在 2D pixel/latent space 工作，缺少 explicit 3D structure，导致 temporal geometry inconsistency、implausible motion 和 structural artifacts。它引入 depth prediction 和 multi-view geometric loss。

### World-R1

World-R1 是 2026 ICML 论文，用 RL 把 text-to-video generation 对齐到 3D constraints。它用预训练 3D foundation model / VLM 的反馈，结合 Flow-GRPO 和 periodic decoupled training，不改底层视频模型也能提升 3D consistency。

这条线非常接近我们的选题，但它的核心仍是：

> 给视频生成加入 3D constraints/rewards。

我们的可扩展空间在：

> 不只是 reward alignment，而是把 token video model 升级成维护 persistent metric-causal 3D world state/operator 的模型。

## 7. 本选题的理论支点

可以把论文动机写成四段论：

### 命题 1：Token attention 不内生 metric geometry

Self-attention 的原生结构是 token relation：

$$
A_{ij}
=
\operatorname{softmax}_j(q_i^\top k_j).
$$

但 3D world understanding 需要：

$$
d_{ij}=\|x_i-x_j\|,\quad
g\in SE(3),\quad
\Pi(K[R|t]X),\quad
\operatorname{contact}(O_i,O_j).
$$

因此，token correlation 与 metric geometry 之间存在 representation gap。

### 命题 2：普通 Transformer 不保证几何等变

对 3D 世界状态 $S$，合理模型应满足：

$$
F(g\cdot S)=\rho(g)F(S),\quad g\in SE(3).
$$

Vanilla Transformer 没有这个保证。SE(3)-Transformer / TFN / EGNN 等说明，几何任务需要把 symmetry 编进模型。

### 命题 3：VLM 的语义正确不推出几何稳健

如果一个模型对原图问题 $q$ 回答正确：

$$
f(I,q)=y,
$$

不代表对几何变换 $T_g(I)$ 满足：

$$
f(T_g(I),T_g(q))=T_g(y).
$$

SAGE 类工作正是利用这种 transformation consistency gap 来训练。

### 命题 4：视频/Physical AI 需要 metric-causal state

多镜头视频和机器人动作需要：

$$
S_{t+\Delta t}
=
\Phi(S_t,c_t,a_t,\Delta t),
$$

而不是：

$$
z_{t+\Delta t}
=
\operatorname{Transformer}(z_{1:t},c).
$$

区别在于 $S_t$ 是可验证的 3D world state，$z_t$ 是不可解释的 latent token。

## 8. 对我们原选题的升级

旧主线：

> 可验证 3D World Operator 修复视频生成/Physical AI 的 3D 一致性。

升级主线：

> 当前 LLM/VLM/Video DiT 继承了 token-attention 范式：它擅长语义相关性和大规模模式压缩，但缺少内生 metric-causal 3D structure。我们提出从 semantic token space 到 verifiable metric 3D world state/operator 的转换框架，使模型不仅能“说出三维关系”，还能在几何变换、镜头切换、遮挡、接触和动作后果下维护世界。

论文标题可以更理论化：

> Beyond Token Attention: Verifiable Metric-Causal 3D World Operators for Multi-Shot Video Generation

或者更稳一点：

> Verifiable Metric-Causal 3D World Operators for Action-Relevant Video Generation

## 9. 已有工作和我们的差异

| 已有工作 | 解决什么 | 还缺什么 |
|---|---|---|
| SpatialVLM / SD-VLM | 给 VLM 注入 metric-space/depth spatial ability | 多数仍是 QA，不是 persistent world state |
| OmniSpatial / 3DSRBench | 证明 VLM 空间推理不足 | benchmark 多，修复机制弱 |
| SAGE | 用几何逻辑一致性做 GRPO | 主要是 input transformation consistency，不是完整 3D state evolution |
| SE(3)-Transformer / EGNN / TFN | 几何等变架构 | 多用于点云/分子/动力系统，不直接解决视频生成 |
| GeoVideo / World-R1 / GeoFlow | 给视频生成加几何约束或 reward | 多数仍是对 latent video model 外部约束，没有显式持久 3D world operator |

我们的空位：

> 把理论上的 geometric inductive bias、VLM 的 metric spatial gap、视频生成的 3D constraint reward，合并为一个可验证、可更新、可行动的 3D world state/operator。

## 10. 结论

这个方向有理论基础，而且比单纯“LLM 3D 理解差”更强。

最好的核心命题不是：

> Transformer 天然二维。

而是：

> Token attention is not a native metric-causal world representation.

它缺的不是更多空间词汇，而是：

- metric field；
- SE(3) equivariance；
- camera projection consistency；
- object permanence；
- contact / collision；
- action-conditioned state transition；
- verifier-driven training signal。

因此，[[action-relevant-3d-world-operator-video-generation]] 可以升级为一个理论更稳的方向：**从 semantic token model 到 metric-causal 3D world model**。
