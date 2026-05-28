---
title: "ACPS/MCID v2 修订版论文 Idea"
aliases:
  - "MCID revised idea v2"
  - "Action-Conditioned Predictive Sufficiency"
created: 2026-05-28
updated: 2026-05-28
type: paper-idea
status: active
tags: [paper-idea, mcid, acps, 3d-llm, diagnostic, predictive-sufficiency, representation]
review_result: "[[mcid-strict-review-result-v1]]"
supersedes: "[[mcid-paper-idea-full-description-v1]]"
---

# ACPS/MCID v2 修订版论文 Idea

对应严格 review：[[mcid-strict-review-result-v1]]

旧版方案：[[mcid-paper-idea-full-description-v1]]

## 0. 修订决策

我认同 review 的主体判断：旧版把 **theory + benchmark + method + world operator + video generation** 全部放进一篇 paper，顶会风险很高。真正有机会立住的不是“提出一个全新信息论量”，而是：

> 构造一个 action-conditioned 3D outcome 诊断框架，证明冻结视觉基础模型的 token representation 在语义相近但三维后果不同的样本上存在可测的 predictive sufficiency gap，并且这个 gap 比 PVI、depth-probe-error、bisimulation-style distance 等 baseline 更能预测模型失败。

因此 v2 做三件事：

1. **改名和降调**：主概念从 Metric-Causal Information Defect 降级为 **Action-Conditioned Predictive Sufficiency Gap, ACPS-Gap**。MCID 只作为项目内部旧称或直观描述，不作为“全新理论量”宣传。
2. **修数学定义**：用 Hilbert outcome embedding 和 oracle-state 风险差定义 gap，显式扣除 aleatoric uncertainty，避免把条件方差恒等式包装成定理。
3. **砍主方法范围**：主 paper 不做 world operator 和 video generation，只做诊断 benchmark + 轻量 representation intervention。world operator 放 future work 或 appendix speculation。

## 1. 新论文定位

推荐标题：

> **Action-Conditioned Predictive Sufficiency: Diagnosing 3D Outcome Information Loss in Vision Foundation Representations**

备选标题：

> **Where Vision Tokens Lose 3D Outcomes: A Predictive-Sufficiency Diagnostic for Action-Conditioned Spatial Reasoning**

论文类型：

- ICLR / NeurIPS：analysis + diagnostic + small intervention；
- CVPR / ICCV：3D/VLM benchmark + diagnostic method，前提是实验视觉侧足够强。

不要再主打：

- 新信息论定理；
- causal world model；
- video generation quality；
- 任意下游模型的不可消除下界。

主打：

- representation-level diagnostic；
- decoupled scene-pair benchmark；
- structured 3D outcome sufficiency；
- cross-backbone failure prediction；
- depth-confound-controlled intervention。

## 2. Formal Setup

### 2.1 状态、观测和表示

令真实世界状态为：

$$
S \in \mathcal{S}.
$$

观测为：

$$
I \sim p(I \mid S).
$$

冻结视觉基础模型或 VLM 的表示为：

$$
Z_\theta = T_\theta(I).
$$

这里的 $Z_\theta$ 必须被明确限定为 **readout bottleneck**。也就是说，所有关于 gap 的 claim 只对以下模型族成立：

$$
\hat Y = f(Z_\theta, u), \quad f \in \mathcal{F}.
$$

如果一个完整 VLM/DiT 在预测时还能重新访问 raw image token、early feature、pixel、depth 或外部工具，那么 ACPS-Gap 不能自动作为它的不可消除误差下界。这个限制必须写在正文里。

### 2.2 动作条件或控制变量

令：

$$
u \in \mathcal{U}
$$

表示动作、相机变化、视角控制、时间间隔或任务条件。

在模拟器或可控环境中，若 $u$ 由实验者随机化或反事实设定，可以写成：

$$
Y_u = \eta(\Phi(S, \operatorname{do}(u), \epsilon)).
$$

在真实静态数据或不可干预数据中，不能写 causal claim，只能写：

$$
Y_u = \eta(\Phi(S, u, \epsilon)).
$$

因此本文主名使用 **action-conditioned predictive**，只有在 simulator split 中使用 interventional language。

### 2.3 结构化 3D outcome

三维后果为：

$$
Y_u \in \mathcal{Y}.
$$

例子：

$$
Y_u =
\left[
\tau_{\text{traj}},
y_{\text{contact}},
y_{\text{collision}},
y_{\text{occlusion}},
y_{\text{reappear}},
y_{\text{layout}},
y_{\text{id}},
y_{\text{success}}
\right].
$$

旧版直接定义混合距离：

$$
d_{\mathcal{Y}} =
w_1d_{\text{traj}}+
w_2d_{\text{contact}}+
\cdots
$$

这个写法会导致经验估计量不一致，因为任意混合距离未必是负型距离，也未必能嵌入 Hilbert 空间。

v2 改成显式 outcome embedding：

$$
\phi: \mathcal{Y} \rightarrow \mathcal{H},
$$

其中 $\mathcal{H}$ 是 Hilbert space，实际实现中是标准化后的欧氏向量空间：

$$
\phi(Y_u)=
\left[
\lambda_1 \phi_{\text{traj}}(\tau),
\lambda_2 \phi_{\text{contact}}(y_{\text{contact}}),
\lambda_3 \phi_{\text{collision}}(y_{\text{collision}}),
\lambda_4 \phi_{\text{occlusion}}(y_{\text{occlusion}}),
\lambda_5 \phi_{\text{layout}}(y_{\text{layout}}),
\lambda_6 \phi_{\text{id}}(y_{\text{id}}),
\lambda_7 \phi_{\text{success}}(y_{\text{success}})
\right].
$$

定义 outcome distance：

$$
d_\phi(Y_i,Y_j)^2 =
\|\phi(Y_i)-\phi(Y_j)\|_{\mathcal{H}}^2.
$$

这样 pairwise variance identity 成立：

$$
\operatorname{Var}_{\mathcal{H}}(Y)
=
\mathbb{E}\|\phi(Y)-\mathbb{E}\phi(Y)\|_{\mathcal{H}}^2
=
\frac{1}{2}
\mathbb{E}
\|\phi(Y)-\phi(Y')\|_{\mathcal{H}}^2.
$$

其中 $Y'$ 是同分布独立样本。这一修改直接修掉 review 指出的 “pairwise estimator 估的不是 MCID” 的硬伤。

## 3. 核心定义：ACPS-Gap

### 3.1 Readout-family risk

给定表示 $A$，例如 $A=Z_\theta$ 或 $A=S$，定义 action-conditioned readout risk：

$$
\mathcal{R}_{\mathcal{F}}(A;u)
=
\inf_{f\in\mathcal{F}}
\mathbb{E}
\left[
\left\|
f(A,u)-\phi(Y_u)
\right\|_{\mathcal{H}}^2
\right].
$$

这里 $\mathcal{F}$ 是固定的 probe/readout family，例如 linear probe、MLP probe 或 frozen-head-compatible readout。

定义 ACPS-Gap：

$$
\boxed{
\operatorname{ACPS}_{\mathcal{F}}(T_\theta;u)
=
\mathcal{R}_{\mathcal{F}}(Z_\theta;u)
-
\mathcal{R}_{\mathcal{F}}(S;u)
}
$$

如果真实 $S$ 不可用，用可信几何状态代理 $\hat S$ 或 oracle annotations：

$$
\operatorname{ACPS}_{\mathcal{F}}(T_\theta;u)
\approx
\mathcal{R}_{\mathcal{F}}(Z_\theta;u)
-
\mathcal{R}_{\mathcal{F}}(\hat S;u).
$$

解释：

- $\mathcal{R}_{\mathcal{F}}(Z_\theta;u)$：只读 token representation 时的最优可用风险；
- $\mathcal{R}_{\mathcal{F}}(S;u)$：读真实状态时的 oracle 风险；
- 差值才是 representation 的 sufficiency gap；
- 这避免把真实世界随机性、标签噪声、混沌动力学也错算成 token 缺陷。

### 3.2 Unrestricted Hilbert-risk 版本

当 $\mathcal{F}$ 是所有平方可积可测函数，最优读出为条件均值：

$$
m_Z(z,u)=\mathbb{E}[\phi(Y_u)\mid Z_\theta=z,u],
$$

$$
m_S(s,u)=\mathbb{E}[\phi(Y_u)\mid S=s,u].
$$

若 $Z_\theta$ 是由 $S$ 经过观测和模型得到的较粗表示，即 $\sigma(Z_\theta)\subseteq\sigma(S,I)$，则有条件方差分解：

$$
\mathbb{E}
\operatorname{Var}_{\mathcal{H}}(\phi(Y_u)\mid Z_\theta,u)
=
\mathbb{E}
\operatorname{Var}_{\mathcal{H}}(\phi(Y_u)\mid S,u)
+
\mathbb{E}
\left\|
m_S(S,u)-m_Z(Z_\theta,u)
\right\|_{\mathcal{H}}^2.
$$

因此定义 unrestricted ACPS：

$$
\boxed{
\operatorname{ACPS}(T_\theta;u)
=
\mathbb{E}
\left\|
m_S(S,u)-m_Z(Z_\theta,u)
\right\|_{\mathcal{H}}^2
}
$$

等价地：

$$
\operatorname{ACPS}(T_\theta;u)
=
\mathbb{E}
\operatorname{Var}_{\mathcal{H}}(\phi(Y_u)\mid Z_\theta,u)
-
\mathbb{E}
\operatorname{Var}_{\mathcal{H}}(\phi(Y_u)\mid S,u).
$$

这是 v2 的核心公式。

它不是新信息论定理，而是一个清晰、可估计、可对照的 representation diagnostic。理论角色是：把“token 是否丢掉 action-relevant 3D outcome 信息”变成可测风险差。

### 3.3 多动作聚合

旧版使用：

$$
\sup_{u\in\mathcal{U}}
$$

这容易被极端动作支配，也难以估计。v2 使用任务分布加权：

$$
\boxed{
\operatorname{ACPS}(T_\theta)
=
\mathbb{E}_{u\sim p_{\text{task}}(u)}
\left[
\operatorname{ACPS}(T_\theta;u)
\right]
}
$$

必要时报告 worst-group：

$$
\operatorname{ACPS}_{\max}(T_\theta)
=
\max_{g\in\mathcal{G}}
\mathbb{E}_{u\in g}
\left[
\operatorname{ACPS}(T_\theta;u)
\right].
$$

这样比 $\sup$ 更符合 benchmark 实证，也更容易给置信区间。

## 4. 经验估计量

### 4.1 Local conditional Hilbert variance

对每个 anchor $i$，定义在表示空间中的局部权重：

$$
K_{ij}^{Z,u}
=
\exp
\left(
-
\frac{
\|\rho(Z_i)-\rho(Z_j)\|_2^2
}{\tau_Z^2}
\right)
\cdot
\mathbf{1}[u_i=u_j],
$$

其中 $\rho$ 是固定降维/白化变换，例如 PCA、random projection 或 backbone-specific standardized feature。必须报告 $\rho$ 后的有效维度。

归一化：

$$
\alpha_{ij}^{Z,u}
=
\frac{K_{ij}^{Z,u}}
{\sum_k K_{ik}^{Z,u}}.
$$

局部均值：

$$
\bar \phi_i^{Z,u}
=
\sum_j
\alpha_{ij}^{Z,u}
\phi(Y_j).
$$

局部条件方差估计：

$$
\widehat V_Z(i,u)
=
\sum_j
\alpha_{ij}^{Z,u}
\left\|
\phi(Y_j)-\bar\phi_i^{Z,u}
\right\|_{\mathcal{H}}^2.
$$

等价 pairwise 形式：

$$
\widehat V_Z(i,u)
=
\frac{1}{2}
\sum_{j,k}
\alpha_{ij}^{Z,u}
\alpha_{ik}^{Z,u}
\left\|
\phi(Y_j)-\phi(Y_k)
\right\|_{\mathcal{H}}^2.
$$

这只有在 $d^2$ 来自 Hilbert embedding 时才成立，所以 v2 必须使用 $\phi(Y)$，不能使用任意混合距离。

### 4.2 Oracle-state 方差

同样定义 state/oracle 邻域：

$$
K_{ij}^{S,u}
=
\exp
\left(
-
\frac{
\|\psi(S_i)-\psi(S_j)\|_2^2
}{\tau_S^2}
\right)
\cdot
\mathbf{1}[u_i=u_j],
$$

其中 $\psi(S)$ 是 3D state descriptor，例如位置、深度、接触图、遮挡状态、轨迹初值等。

估计：

$$
\widehat V_S(i,u)
=
\sum_j
\alpha_{ij}^{S,u}
\left\|
\phi(Y_j)-\bar\phi_i^{S,u}
\right\|_{\mathcal{H}}^2.
$$

最终：

$$
\boxed{
\widehat{\operatorname{ACPS}}(T_\theta)
=
\frac{1}{n}
\sum_{i=1}^n
\left(
\widehat V_Z(i,u_i)
-
\widehat V_S(i,u_i)
\right)
}
$$

实际报告中不应强行截断为非负，因为有限样本下会有估计噪声。可以同时报告：

$$
\widehat{\operatorname{ACPS}}_+(T_\theta)
=
\frac{1}{n}
\sum_i
\max
\left(
0,
\widehat V_Z(i,u_i)-\widehat V_S(i,u_i)
\right)
$$

作为稳定性指标。

### 4.3 必须报告的统计诊断

有效样本数：

$$
n_{\text{eff}}(i)
=
\frac{1}
{\sum_j(\alpha_{ij}^{Z,u})^2}.
$$

如果大量 anchor 的 $n_{\text{eff}}<10$，则不允许声称估计稳定。

Bootstrap 置信区间：

$$
\widehat{\operatorname{CI}}_{95\%}
=
\operatorname{Bootstrap}
\left(
\widehat{\operatorname{ACPS}}
\right).
$$

敏感性必须覆盖：

- $\tau_Z$；
- $\tau_S$；
- outcome weights $\lambda_k$；
- 降维维度 $\dim(\rho(Z))$；
- backbone；
- synthetic vs real split。

## 5. 数据构造：去循环化的 pair benchmark

旧版使用 token-neighbor 参与 pair 构造：

$$
\|Z_i-Z_j\|<\tau_Z.
$$

review 指出这是循环论证：用某个模型的 token 近邻构造 pair，再证明这个模型有 token aliasing。

v2 改成两层结构。

### 5.1 Dataset construction 不使用被评模型的 $Z_\theta$

为每个样本构造独立 semantic signature：

$$
q_i =
\operatorname{SemanticSignature}(I_i,\text{metadata}_i,\text{human labels}).
$$

$q_i$ 可以来自：

- 人工属性标注；
- simulator metadata；
- 多模型一致 caption 后人工过滤；
- object/relation tuple；
- 不参与评测的外部 semantic parser。

构造四类 split：

1. **SN-OF**：semantic-near, outcome-far；
2. **SN-ON**：semantic-near, outcome-near，负控；
3. **SF-OF**：semantic-far, outcome-far，普通容易对照；
4. **MR**：matched random，按类别、长度、数据源匹配的随机对照。

定义：

$$
\operatorname{sim}(q_i,q_j)>\tau_q
$$

且：

$$
\|\phi(Y_i)-\phi(Y_j)\|_{\mathcal{H}}>\delta_Y
$$

则进入 SN-OF。

注意：这里不使用被评估 backbone 的 $Z_\theta$。

### 5.2 Token aliasing 只作为被测属性

对每个 backbone $\theta$，事后测：

$$
A_\theta(i,j)
=
\mathbf{1}
\left[
\|\rho(Z_{\theta,i})-\rho(Z_{\theta,j})\|_2
\le
\tau_\theta
\right].
$$

核心问题变成：

> 在独立构造的 SN-OF pair 中，哪些 backbone 更容易把 outcome-far 场景压成 token-near？这种 aliasing 是否预测它们的 3D/action failure？

这避免了“用同一模型选 hard case 再证明它差”的循环。

### 5.3 标注可靠性

必须报告：

$$
\kappa_{\text{Cohen}}
\quad \text{or} \quad
\alpha_{\text{Krippendorff}}.
$$

硬门槛：

- 关键 outcome label 的 $\kappa < 0.6$：不能作为主结果；
- SN-OF 与 SN-ON 的人工区分不稳定：benchmark 无效；
- synthetic-only result：只能写 pilot，不能写 general 3D foundation model claim。

## 6. 实验闭环

### H1：表示缺陷存在

在多个 frozen backbone 上测：

$$
\widehat{\operatorname{ACPS}}(T_\theta)
$$

并比较：

- SN-OF vs SN-ON；
- synthetic vs real；
- token alias vs token separated；
- metric oracle vs token representation。

支持条件：

$$
\widehat{\operatorname{ACPS}}_{\text{SN-OF}}
>
\widehat{\operatorname{ACPS}}_{\text{SN-ON}}
$$

且 bootstrap CI 不跨 0。

### H2：ACPS 比 baseline 更能预测 failure

被预测变量：

$$
F_i =
\mathbf{1}[\text{model fails on action-conditioned 3D task } i].
$$

预测指标：

- $\widehat{\operatorname{ACPS}}$；
- PVI / log-loss difficulty；
- depth-probe-error；
- bisimulation-style outcome distance；
- semantic similarity；
- token distance；
- uncertainty / entropy；
- sample length / source controls。

核心检验：

$$
\operatorname{AUC}(\widehat{\operatorname{ACPS}}\rightarrow F)
>
\operatorname{AUC}(\text{baseline}\rightarrow F)
$$

并报告 DeLong test 或 bootstrap paired CI。

如果 ACPS 不能超过 PVI 或 depth-probe-error，则不应继续主打该指标。

### H3：降低 ACPS 后是否有额外收益

为了隔离 depth confound，必须比较：

1. $Z$ only；
2. $Z +$ depth-as-token；
3. $Z +$ depth positional encoding；
4. $Z +$ geometry-aware relative bias；
5. $Z + M_{\text{geo-unsup}}$，只用几何一致性训练；
6. $Z + M_{\text{acps}}$，用训练集 outcome embedding 的 ACPS loss；
7. oracle state。

如果第 6 项只比第 1 项好，但不比第 2 至 4 项好，则说明提升只是来自 depth/geometry expert，不是 ACPS 机制。

支持条件：

$$
\Delta \widehat{\operatorname{ACPS}} < 0
$$

且：

$$
\Delta \operatorname{FailureRate} < 0
$$

并且在 depth/pose 已对齐后仍显著。

## 7. 方法架构 v2

主 paper 架构应非常克制：

```mermaid
flowchart LR
  I["Image / Video"] --> T["Frozen backbone T_theta"]
  T --> Z["Representation Z_theta"]
  I --> Q["Independent semantic signature q"]
  I --> S["Oracle / estimated 3D state S_hat"]
  S --> Y["Structured outcome embedding phi(Y_u)"]
  Z --> E["ACPS estimator"]
  S --> E
  Y --> E
  E --> D["Failure prediction + diagnostic report"]
  Z --> H["Lightweight intervention head"]
  S --> H
  H --> P["Controlled outcome probe"]
```

保留：

- frozen backbone；
- outcome embedding；
- oracle/state proxy；
- ACPS estimator；
- failure prediction；
- lightweight intervention head。

删除出主 paper：

- metric-causal attention；
- world operator；
- long video rollout；
- generation quality claim；
- semigroup/equivariance/rollout loss。

这些不是错，而是会把 paper 变成另一个不完整 world model。当前阶段应该把刀口收窄。

## 8. 轻量干预目标

定义一个 metric head：

$$
M_i = g_\psi(Z_i, \hat S_i)
$$

或更严格地分开：

$$
M_i^{\text{geo}} = g_\psi(\hat S_i)
$$

用训练集 outcome embedding 做 supervised metric alignment：

$$
\mathcal{L}_{\text{align}}
=
\sum_{(i,j)\in\mathcal{B}_{\text{train}}}
\left(
\|M_i-M_j\|_2
-
\|\phi(Y_i)-\phi(Y_j)\|_{\mathcal{H}}
\right)^2.
$$

防 collapse：

$$
\mathcal{L}_{\text{rank}}
=
\sum_{(i,j,k)}
\max
\left(
0,
\gamma
+
\|M_i-M_j\|_2
-
\|M_i-M_k\|_2
\right),
$$

其中 $j$ 是 outcome-near，$k$ 是 outcome-far。

总目标：

$$
\mathcal{L}
=
\mathcal{L}_{\text{task}}
+
\lambda_{\text{align}}\mathcal{L}_{\text{align}}
+
\lambda_{\text{rank}}\mathcal{L}_{\text{rank}}.
$$

评估必须在 held-out outcome 上进行。不能用同一批 outcome label 训练 $M$ 再宣称 benchmark 被解决。

## 9. 与已有理论的关系

### 9.1 与 V-usable information / PVI

ACPS 是 representation-relative difficulty。它应该被写成 V-usable information / PVI 的结构化回归版本，而不是全新信息论对象。

区别只允许这样写：

- PVI 多用于 discrete label 和 log-loss；
- ACPS 使用 Hilbert-embedded structured 3D outcome；
- ACPS 显式扣除 oracle-state aleatoric risk；
- ACPS 用在 action-conditioned 3D failure 和 cross-backbone token aliasing 上。

不能写：

- “我们首次提出 representation information defect”；
- “PVI 无法描述这个问题”。

### 9.2 与 bisimulation metric

Bisimulation 关注 MDP 中状态在奖励和转移上的行为等价。ACPS 与它相邻，但不完全相同：

- ACPS 是 finite-horizon outcome sufficiency diagnostic；
- 不要求学习完整 recursive transition metric；
- 不要求 RL policy value；
- 用于 frozen visual representation 的 failure diagnosis。

但必须把 bisimulation-style distance 作为 baseline。不能假装它不存在。

### 9.3 与 conditional Fréchet variance

旧版 Proposition 1 是标准条件风险恒等式。v2 不把它当理论贡献，只作为定义解释。

真正可以放正文的理论支撑是：

1. Hilbert outcome embedding 让 pairwise estimator 一致；
2. oracle-state risk subtraction 分离 representation insufficiency 与 aleatoric uncertainty；
3. readout-family risk 让 claim 与实际 probe 能力对齐；
4. decoupled pair construction 避免 benchmark selection bias。

## 10. No-Go Tests

两周内必须跑出的最小验证：

### T1：解耦 pair 的 failure gap

构造约 300 个不依赖被测 $Z_\theta$ 的 pairs。

成功条件：

$$
\operatorname{FailureRate}_{\text{SN-OF}}
-
\operatorname{FailureRate}_{\text{SN-ON}}
> 0
$$

且置信区间不跨 0。

### T2：ACPS vs baseline 的预测 AUC

比较：

- ACPS；
- PVI；
- depth-probe-error；
- token distance；
- semantic similarity；
- bisimulation-style outcome distance。

成功条件：

$$
\operatorname{AUC}_{\text{ACPS}}
\ge
\max(\operatorname{AUC}_{\text{baseline}})
-
\epsilon
$$

最好显著更高。如果低于 PVI 或 depth-probe-error，必须收缩为 dataset/failure-analysis，不做 metric contribution。

### T3：敏感性稳定

改变 $\tau_Z,\lambda_k,\dim(\rho)$ 后，backbone 排序不能大幅翻转。

失败条件：

$$
\operatorname{rankcorr}
\left(
\widehat{\operatorname{ACPS}}_{\text{default}},
\widehat{\operatorname{ACPS}}_{\text{perturbed}}
\right)
<0.7.
$$

若 T1、T2、T3 任一失败，原 framing No-Go。

## 11. 最小可投稿版本

数据：

- 2k 至 5k pairs；
- 至少一个 synthetic interventional split；
- 至少一个 real-world spatial split；
- SN-OF、SN-ON、SF-OF、MR 四类 control；
- 人工验收和 inter-annotator agreement。

模型：

- 4 至 6 个 frozen backbone；
- 至少包括一个强 VLM、一个 video model、一个 geometry-aware baseline；
- oracle state upper bound。

指标：

- ACPS；
- PVI；
- depth-probe-error；
- bisimulation-style distance；
- failure AUC；
- calibration；
- bootstrap CI。

干预：

- lightweight embedding/probe；
- depth/pose controlled；
- train/eval outcome split；
- no world operator。

## 12. 贡献重写

旧版贡献：

> 提出 MCID 新理论量，证明 token-only predictor 不可消除误差，训练 world operator 降低 MCID 并提升视频生成。

v2 贡献：

1. **Diagnostic formalization**：把 action-conditioned 3D outcome failure 写成 representation predictive-sufficiency gap，并显式扣除 oracle-state uncertainty。
2. **Consistent estimator**：用 Hilbert outcome embedding 给出可计算的 local conditional variance estimator，并报告有效样本数与置信区间。
3. **Decoupled benchmark**：构造不依赖被测 backbone 的 semantic-near/outcome-far pair benchmark，并加入负控和跨 backbone 迁移。
4. **Failure prediction**：证明 ACPS 比 PVI、depth-probe-error、token distance 等 baseline 更能预测 3D/action failure。
5. **Controlled intervention**：在 depth/pose 对齐后，用轻量 head 降低 residual ACPS，并验证 failure 下降。

## 13. 我对 review 的反驳边界

可以反驳：

- “这个方向完全没有价值”：不对。收缩后可以成为诊断型 paper。
- “只能叫换名”：如果我们正面承认 V-info / bisimulation / conditional variance 的关系，并把贡献放在 structured 3D outcome、oracle-risk subtraction、decoupled pair benchmark 和 failure prediction 上，就不是单纯换名。
- “causal 完全不能用”：在 simulator/randomized action split 中可以用 interventional language，但不能扩展到全论文。

不能反驳：

- Proposition 1 不是新定理；
- 任意混合距离下 pairwise estimator 不一致；
- $Z$ 不是完整模型的信息瓶颈；
- world operator 作为主线太膨胀；
- 500 至 1000 pairs 不够支撑大 claim；
- 必须正面对比 PVI、bisimulation、depth-probe 和 geometry-aware baselines。

## 14. v2 的一句话

> We do not claim a new information theory. We operationalize a structured, action-conditioned predictive-sufficiency gap for 3D outcomes, estimate it with a Hilbert-embedded outcome variance corrected by oracle-state uncertainty, and test whether it predicts and reduces real failures of frozen vision foundation representations better than existing difficulty and geometry baselines.

## 15. 关键理论参考

- Predictive $\mathcal{V}$-information: [A Theory of Usable Information Under Computational Constraints](https://arxiv.org/abs/2002.10689)
- PVI / dataset difficulty: [Understanding Dataset Difficulty with $\mathcal{V}$-Usable Information](https://proceedings.mlr.press/v162/ethayarajh22a.html)
- Deep bisimulation / control-relevant representation: [Learning Invariant Representations for Reinforcement Learning without Reconstruction](https://arxiv.org/abs/2006.10742)
- Negative type metric / Hilbert embedding: [Distance covariance in metric spaces](https://arxiv.org/abs/1106.5758)
- Energy distance / RKHS equivalence: [Equivalence of distance-based and RKHS-based statistics in hypothesis testing](https://arxiv.org/abs/1207.6076)
