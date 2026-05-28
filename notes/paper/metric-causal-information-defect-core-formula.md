---
title: "Metric-Causal Information Defect 核心公式"
aliases:
  - "MCID"
  - "Metric-Causal Information Defect"
  - "三维因果信息缺陷"
created: 2026-05-28
updated: 2026-05-28
type: paper-theory
tags: [paper-proposal, core-formula, theory, 3d-llm, video-generation, physical-ai, transformer, attention, world-model]
sources:
  - "https://arxiv.org/abs/1706.03762"
  - "https://arxiv.org/abs/1906.06755"
  - "https://arxiv.org/abs/2103.03404"
  - "https://arxiv.org/abs/2104.13478"
  - "https://arxiv.org/abs/2401.12168"
  - "https://arxiv.org/abs/2509.17664"
  - "https://arxiv.org/abs/2512.03453"
  - "https://arxiv.org/abs/2604.24764"
  - "https://arxiv.org/abs/2605.18162"
  - "https://arxiv.org/abs/2605.18365"
status: active
---

# Metric-Causal Information Defect 核心公式

主选题：[[action-relevant-3d-world-operator-video-generation]]

理论闭环：[[metric-causal-world-operator-theory-closed-loop]]

设备与执行路线：[[mcid-project-equipment-and-roadmap]]

## 为什么需要一个新公式

之前的公式还像是：

$$
\text{video loss}
+\text{3D reward}
+\text{duality reward}
+\text{equivariance loss}.
$$

这会被审稿人质疑成“把 World-R1、GeoFlow、SAGE 拼在一起”。

更本质的公式应该直接回答：

> **一个 token representation 到底丢掉了多少对未来三维动作后果有用的信息？**

所以这里提出一个新的核心数学对象：

> **Metric-Causal Information Defect, MCID**

中文可叫：

> **三维度量-因果信息缺陷**

它不是一个普通 reward，而是一个 representation-level defect。它衡量：

> 在 token 表示里看起来很相似的两个场景，是否会在三维动作后果上完全不同。

如果会，那么说明这个 token 表示存在 3D 理解的本质缺陷。

## 1. 基本变量

真实三维世界状态：

$$
S_t\in\mathcal{S}.
$$

图像/视频/文本经过 Transformer 得到 token 表示：

$$
Z_t=T_{\theta}(I_{\le t},c_{\le t}).
$$

控制或干预变量：

$$
u=(a,c,\Delta t,E)
$$

其中 $a$ 是动作，$c$ 是 prompt/storyboard，$\Delta t$ 是时间间隔，$E$ 是相机或视角控制。

给定真实世界动力学：

$$
S_{t+\Delta t}
=
\Phi^*(S_t,u).
$$

定义我们关心的三维后果：

$$
Y_u(S_t)
=
\eta(\Phi^*(S_t,u)).
$$

$Y_u$ 可以是：

- 未来 3D 位置；
- 接触/碰撞状态；
- 可见性/遮挡；
- 物体是否被拿起；
- 多镜头身份和布局；
- 重投影轨迹；
- 机器人动作是否成功；
- 视频中应当出现的物理后果。

关键：$Y_u$ 不是语义标签，而是 **action-conditioned metric-causal outcome**。

## 2. 理想表示的条件

一个 representation $Z_t$ 真正理解 3D，不是因为它能回答空间 QA，而是因为：

$$
Y_u(S_t)
\perp
S_t
\mid
Z_t,u.
$$

意思是：

> 一旦知道 token 表示 $Z_t$ 和干预 $u$，真实三维状态 $S_t$ 对未来三维后果 $Y_u$ 不再提供额外信息。

这就是 **metric-causal sufficiency**。

如果这个条件不成立，说明 $Z_t$ 压缩掉了某些对未来 3D 后果有用的信息。

## 3. 核心新公式：MCID

对连续三维后果，用条件 Fréchet 方差定义：

$$
\operatorname{Var}_{d_{\mathcal{Y}}}
\left(
Y_u
\mid
Z=z,u
\right)
=
\inf_{y\in\mathcal{Y}}
\mathbb{E}
\left[
d_{\mathcal{Y}}(Y_u,y)^2
\mid
Z=z,u
\right].
$$

其中 $d_{\mathcal{Y}}$ 是三维后果空间的距离，例如：

$$
d_{\mathcal{Y}}
=
w_1d_{\text{traj}}
+w_2d_{\text{contact}}
+w_3d_{\text{layout}}
+w_4d_{\text{id}}
+w_5d_{\text{reproj}}.
$$

定义：

$$
\boxed{
\operatorname{MCID}(T_{\theta})
=
\sup_{u\in\mathcal{U}}
\mathbb{E}_{z}
\left[
\operatorname{Var}_{d_{\mathcal{Y}}}
\left(
Y_u
\mid
T_{\theta}(I)=z,u
\right)
\right]
}
$$

这就是核心公式。

直觉：

- 如果两个场景在 token space 里被压成同一个 $z$，但在未来三维后果上不同，那么条件方差大，MCID 大。
- 如果 token 表示保留了足够的 metric-causal 信息，那么给定 $z$ 后未来后果基本确定，MCID 接近 0。

一句话：

> **MCID 衡量 token 表示对三维因果未来的不可消除不确定性。**

## 4. 为什么这个公式比普通 3D reward 更本质

World-R1 / GeoFlow 的 reward 是：

$$
R(V)
$$

或者：

$$
R(I_t,I_{t+1}).
$$

它们问的是：

> 这个视频结果是否几何一致？

MCID 问的是：

> 这个模型内部表示是否保留了足够信息，使未来几何/动作后果可预测？

所以 MCID 是 representation-level，而不是 output-level。

这就是新角度。

## 5. Bayes 风险命题

### Proposition 1：MCID 是 token-only predictor 的不可消除误差

给定任意只依赖 token 表示的预测器：

$$
f(Z,u)\rightarrow \hat{Y}_u.
$$

其最小可能误差为：

$$
\inf_f
\mathbb{E}
\left[
d_{\mathcal{Y}}
\left(
f(Z,u),Y_u
\right)^2
\right]
=
\mathbb{E}_{z}
\left[
\operatorname{Var}_{d_{\mathcal{Y}}}
\left(
Y_u
\mid
Z=z,u
\right)
\right].
$$

因此：

$$
\inf_f
\mathbb{E}
\left[
d_{\mathcal{Y}}
\left(
f(Z,u),Y_u
\right)^2
\right]
\ge
\operatorname{MCID}_u(T_{\theta}).
$$

更直接写：

$$
\boxed{
\forall f,\quad
\mathcal{R}_{u}(f\circ T_{\theta})
\ge
\operatorname{MCID}_{u}(T_{\theta})
}
$$

其中：

$$
\operatorname{MCID}_{u}(T_{\theta})
=
\mathbb{E}_{z}
\left[
\operatorname{Var}_{d_{\mathcal{Y}}}
\left(
Y_u
\mid
Z=z,u
\right)
\right].
$$

证明草图：

给定 $Z=z,u$，最优预测是 Fréchet mean：

$$
y^*(z,u)
=
\arg\min_y
\mathbb{E}
\left[
d_{\mathcal{Y}}(Y_u,y)^2
\mid
Z=z,u
\right].
$$

最优条件风险正是条件 Fréchet 方差。对 $z$ 取期望即得。

意义：

> 如果 MCID 大，不是 head 不够强，也不是 CoT 不够长，而是 token 表示本身已经丢掉了必要的 metric-causal 信息。

## 6. 分类版本：Fano 风险界

如果 $Y_u$ 是离散事件，例如：

- 是否碰撞；
- 是否接触；
- 是否可通过；
- 是否拿起成功；
- 物体是否仍在遮挡后存在；

且 $Y_u$ 由真实 state 决定：

$$
Y_u=h(S_t,u),
$$

则：

$$
I(Y_u;S_t\mid Z,u)
=
H(Y_u\mid Z,u)
$$

因为：

$$
H(Y_u\mid S_t,Z,u)=0.
$$

Fano 下界给出：

$$
\boxed{
P_e
\ge
\frac{
H(Y_u\mid Z,u)-1
}{
\log|\mathcal{Y}|
}
}
$$

也就是说：

> token 表示条件下未来三维事件熵越大，任何 classifier 的错误率下界越高。

这给论文一个很硬的理论说法：

> 3D 理解不是靠更大 decoder 就能补回来；如果表示没有保留 metric-causal information，下游预测存在信息论下界。

## 7. 可计算经验估计式

真实条件分布难以直接算。用 pairwise kernel 估计。

对样本 $i,j$，token 距离：

$$
d_Z(i,j)
=
\|Z_i-Z_j\|_2.
$$

未来三维后果距离：

$$
D_{\text{MC}}^u(i,j)
=
d_{\mathcal{Y}}
\left(
Y_u(S_i),
Y_u(S_j)
\right).
$$

定义 token-neighborhood kernel：

$$
K_{\tau}(i,j)
=
\exp
\left(
-
\frac{\|Z_i-Z_j\|_2^2}{\tau^2}
\right).
$$

经验 MCID：

$$
\boxed{
\widehat{\operatorname{MCID}}_{\tau}(T_{\theta})
=
\frac{
\sum_{u\in\mathcal{U}}
\sum_{i,j}
K_{\tau}(i,j)
\left[
D_{\text{MC}}^u(i,j)
\right]^2
}{
2
\sum_{u\in\mathcal{U}}
\sum_{i,j}
K_{\tau}(i,j)
}
}
$$

解释：

> 在 token space 里越相近的样本，权重越大；如果它们的未来三维后果差异很大，MCID 就高。

这就是最能打的公式。

它直接量化：

> semantic token collapse 是否掩盖了 metric-causal difference。

## 8. 防止 trivial solution

如果直接最小化 MCID，模型可能把所有样本都推得很远，让 $K_\tau$ 接近 0。要加两个约束。

### 8.1 表示归一化

令：

$$
\|Z_i\|_2=1.
$$

或只在 frozen base token neighborhood 上计算：

$$
K_{\tau}^{0}(i,j)
=
\exp
\left(
-
\frac{\|Z_i^0-Z_j^0\|_2^2}{\tau^2}
\right).
$$

其中 $Z^0$ 是冻结基模型表示。这样 MCID 变成诊断项，不会被训练逃掉。

### 8.2 双 Lipschitz metric-causal embedding

学习一个 metric-causal head：

$$
M_i=G_{\psi}(I_i,D_i,K_i,E_i).
$$

要求：

$$
c_1D_{\text{MC}}(i,j)
\le
\|M_i-M_j\|_2
\le
c_2D_{\text{MC}}(i,j)+\epsilon.
$$

训练 loss：

$$
\mathcal{L}_{\text{biLip}}
=
\sum_{i,j}
\left[
\max
\left(
0,
c_1D_{\text{MC}}(i,j)-\|M_i-M_j\|_2
\right)
\right]^2
$$

$$
+
\sum_{i,j}
\left[
\max
\left(
0,
\|M_i-M_j\|_2-c_2D_{\text{MC}}(i,j)-\epsilon
\right)
\right]^2.
$$

它的作用：

- 下界项：metric-causally 不同的状态不能被压成同一个 embedding；
- 上界项：metric-causally 相同的状态不能被无意义拉远。

## 9. 新的训练目标

最终模型表示：

$$
R_t=[Z_t;M_t].
$$

其中 $Z_t$ 是 semantic token representation，$M_t$ 是 metric-causal state representation。

训练目标：

$$
\boxed{
\mathcal{L}_{\text{MCWO}}
=
\mathcal{L}_{\text{gen}}
+\lambda_1
\widehat{\operatorname{MCID}}_{\tau}(R)
+\lambda_2
\mathcal{L}_{\text{biLip}}
+\lambda_3
\mathcal{L}_{\text{world}}
+\lambda_4
\mathcal{L}_{\text{eq}}
+\lambda_5
\mathcal{L}_{\text{semi}}
}
$$

其中：

$$
\mathcal{L}_{\text{world}}
=
\sum_t
d_S
\left(
S_{t+\Delta t},
\Phi_{\omega}(S_t,u_t)
\right)^2.
$$

核心不是这些项都新，而是：

> $\widehat{\operatorname{MCID}}$ 是主公式，其他 loss 是为了降低这个 representation defect。

## 10. 新的 attention 写法只是实现

如果要落到 Transformer / Video DiT：

$$
\ell_{ij}
=
\frac{q_i^\top k_j}{\sqrt{d}}
+b_{\psi}(M_i,M_j)
$$

其中：

$$
b_{\psi}(M_i,M_j)
=
\operatorname{MLP}
\left(
\|X_i-X_j\|,\,
\operatorname{dir}(X_i,X_j),\,
\operatorname{vis}_{ij},\,
\operatorname{contact}_{ij}
\right).
$$

attention：

$$
A_{ij}
=
\operatorname{softmax}_j(\ell_{ij}).
$$

但这不是论文最核心。真正核心是 MCID：

> attention 怎么改只是实现；MCID 才是新的问题定义。

## 11. 和现有论文的差异

| 工作 | 公式核心 | 还缺什么 |
|---|---|---|
| World-R1 | $R=R_{3D}+\lambda R_{gen}$ | 终端视频 reward，不衡量 representation 丢失 |
| GeoFlow | $R_\tau=\lambda R_{geo}+(1-\lambda)R_{dino}$ | pairwise output reward，不处理 latent aliasing |
| GeoVideo | $L=L_{diff}^{RGB}+\lambda L_{diff}^D+\lambda L_{geo}$ | depth consistency，不衡量 action-conditioned future |
| SAGE | $C_T=\Pr[\phi(\hat a)=\hat a']$ | answer consistency，不排除稳定地错 |
| SD-VLM | $E_{vision}=E_{image}+E_{depth}$ | depth scalar encoding，不衡量 token collapse |
| MCID | $\operatorname{Var}(Y_u\mid Z,u)$ | 直接定义 3D 因果信息缺陷 |

## 12. 新论文主张

### Claim

LLM/VLM/Video DiT 的 3D 缺陷不是简单的 depth 缺失，而是：

> semantic token representation can collapse states that are indistinguishable semantically but divergent under metric-causal interventions.

### Formula

$$
\operatorname{MCID}(T_{\theta})
=
\sup_{u\in\mathcal{U}}
\mathbb{E}_{z}
\left[
\operatorname{Var}_{d_{\mathcal{Y}}}
\left(
Y_u
\mid
T_{\theta}(I)=z,u
\right)
\right].
$$

### Method

Learn a metric-causal world representation $M_t$ and world operator $\Phi$ that reduce MCID while preserving generative quality.

### Verification

1. Construct semantic-neighbor scenes with different metric-causal futures.
2. Measure frozen base model MCID.
3. Train MCWO to reduce MCID.
4. Show MCID reduction predicts improvements in:
   - spatial/action QA;
   - multi-shot video consistency;
   - contact/collision correctness;
   - occlusion/reappearance;
   - Physical AI action outcome prediction.

## 13. 最强一句话

> **We define Metric-Causal Information Defect, the conditional variance of action-conditioned 3D outcomes under a model's token representation, and show that reducing this defect is necessary for robust 3D reasoning beyond semantic attention.**

中文：

> 我们定义三维度量-因果信息缺陷：在模型 token 表示给定后，动作条件下未来三维后果仍然存在的条件方差；如果这个缺陷不为零，那么任何只依赖 token 的模型都有不可消除的 3D 推理误差。

这比“加 3D reward”更 solid，也更像一个新方向。
