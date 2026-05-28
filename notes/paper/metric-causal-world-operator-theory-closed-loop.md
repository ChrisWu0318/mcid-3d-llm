---
title: "Metric-Causal 3D World Operator 理论闭环 v1"
aliases:
  - "从论文痛点到 Metric-Causal 3D World Operator"
  - "Attention Token Geometric Gap 选题闭环"
created: 2026-05-28
updated: 2026-05-28
type: paper-theory
tags: [paper-proposal, theory, 3d-llm, video-generation, physical-ai, transformer, attention, geometric-reward, world-model, rigorous-math]
sources:
  - "https://arxiv.org/abs/1706.03762"
  - "https://arxiv.org/abs/1906.06755"
  - "https://arxiv.org/abs/2103.03404"
  - "https://arxiv.org/abs/2104.13478"
  - "https://arxiv.org/abs/2006.10503"
  - "https://arxiv.org/abs/2401.12168"
  - "https://arxiv.org/abs/2509.17664"
  - "https://arxiv.org/abs/2512.03453"
  - "https://arxiv.org/abs/2604.24764"
  - "https://arxiv.org/abs/2605.18162"
  - "https://arxiv.org/abs/2605.18365"
status: active
---

# Metric-Causal 3D World Operator 理论闭环 v1

主选题：[[action-relevant-3d-world-operator-video-generation]]

理论背景：[[attention-token-geometric-gap-theory-foundation]]

核心新公式：[[metric-causal-information-defect-core-formula]]

## 最终方向

从现有论文痛点推出来的更硬方向是：

> **State-Grounded Metric-Causal 3D World Operator**：把现有 VLM/Video DiT 的几何 reward、depth encoding、duality consistency 从“输出约束”升级为“显式 3D 世界状态约束”，让模型在 token attention 之外维护一个可验证、可变换、可 rollout 的 metric-causal world state。

一句话：

> 现有工作已经证明 3D reward、depth prior、duality consistency 有用；我们的切口是证明这些约束如果不锚定到 persistent 3D state，就会停留在局部输出修正，无法闭合长期多镜头/动作因果一致性。

## 1. 现有论文痛点与公式缺口

### A. World-R1

World-R1 的目标是用 RL 把视频生成对齐到 3D constraints。它的 reward 写成：

$$
R(x,c)=R_{3D}(x,E,c)+\lambda_{\text{gen}}R_{\text{gen}}(x,c)
$$

其中：

$$
R_{3D}=S_{\text{meta}}+S_{\text{recon}}+S_{\text{traj}}.
$$

痛点来自它自己的设计和 limitation：

- 如果 3D constraint 太强，会压制 non-rigid dynamics。
- 如果 reward 太窄，会 reward hacking，比如生成近静态视频。
- RL rollout 成本高。
- 3D-aware reward 本质还是终端视频级评价，不维护中间世界状态。

公式缺口：

$$
R_{3D}(x,E,c)
$$

只评价最终视频 $x$ 是否能被 3DGS / VLM / trajectory evaluator 解释；它没有变量表示：

$$
S_t,\quad S_{t+\Delta t},\quad \Phi(S_t,a_t,\Delta t).
$$

所以它能说“这个生成结果更 3D-consistent”，但不能保证模型内部真的学会：

> 当前世界状态如何因动作、镜头和时间而变化。

### B. GeoFlow

GeoFlow 先写出理想目标：

$$
\theta^*
=
\arg\min_{\theta}
\mathbb{E}_{\tau}
\left[
\frac{1}{|X^*|}
\sum_{x\in X^*}
\left\|
\hat{u}_{\tau}(x;\theta)-P_{\tau}x
\right\|_2^2
\right].
$$

但因为真实 3D 场景 $X^*$ 和相机 $P_\tau$ 未知，它改用 surrogate reward：

$$
R(\theta)\propto-\mathcal{E}_{\text{reproj}}(\theta).
$$

具体 reward 是 pairwise frame 级别：

$$
\bar{E}_{\text{epe}}(u)
=
\frac{
\|F_{\text{pred}}(u)-F_{\text{rig}}(u)\|_2
}{
\|F_{\text{pred}}(u)\|_2+\|F_{\text{rig}}(u)\|_2+\epsilon
}
$$

$$
E_{\text{depth}}(u)
=
\frac{
|\tilde{D}_{\tau\rightarrow\tau+1}(u)-D_{\tau+1}(u)|
}{
D_{\tau+1}(u)+\epsilon
}
$$

$$
Q_{\text{geo}}(u)
=
\left(1-\min(\bar{E}_{\text{epe}}(u),1)\right)
\left(1-\min(E_{\text{depth}}(u),1)\right).
$$

再加 DINO feature consistency：

$$
R_{\tau}
=
\lambda R_{\text{geo}}
+(1-\lambda)R_{\text{dino}}.
$$

它的 limitation 很关键：

- 严重遮挡/拓扑变化时，pixel persistence 假设失效。
- flow/depth estimator 失败会污染 reward。
- static/dynamic 边界模糊时会误惩罚可接受动态。
- 它主要是 alignment method，不能完全消除 inconsistency。

公式缺口：

GeoFlow 的 reward 是局部 pairwise：

$$
(I_\tau,I_{\tau+1})\mapsto R_\tau.
$$

它没有全局状态变量记录：

- 物体是否被遮挡但仍存在；
- 拓扑事件是否发生；
- 某个实体跨多个镜头是否保持身份；
- 动作是否改变了物体状态。

所以它能修局部几何漂移，但难以处理：

$$
\text{occlusion} \rightarrow \text{reappearance},
\quad
\text{contact} \rightarrow \text{object motion},
\quad
\text{multi-shot identity/layout persistence}.
$$

### C. GeoVideo

GeoVideo 把 RGB-D 共同建模：

$$
z=[z^{RGB};z^D]=[E(x^{RGB}_{1:T});E(x^D_{1:T})]
$$

并加入几何正则：

$$
X_i=P_i\cdot\pi^{-1}(D_i,K),
\quad
X_{\text{global}}=\bigcup_{i=1}^{T}X_i.
$$

重投影深度：

$$
\hat{D}_i(u)=\pi_z(P_i^{-1}\cdot x),\quad x\in X_{\text{global}}.
$$

几何 loss：

$$
L_{\text{geo}}
=
\frac{1}{T}
\sum_i
\frac{1}{|V_i|}
\sum_{u\in V_i}
\mathbf{1}(|\hat{D}_i(u)-D_i(u)|<\delta)
|\hat{D}_i(u)-D_i(u)|.
$$

总目标：

$$
L_{\text{total}}
=
L^{RGB}_{\text{diff}}
+\lambda_{\text{depth}}L^D_{\text{diff}}
+\lambda_{\text{geo}}L_{\text{geo}}.
$$

痛点：

- depth frame 有局部 3D cues，但不保证跨帧一致。
- RGB-D joint modeling 本身不够，必须加 $L_{\text{geo}}$。
- depth 是几何代理，但缺少实体、语义、动作、接触。

公式缺口：

GeoVideo 的 $L_{\text{geo}}$ 只约束 depth reprojection；它没有把三维状态拆成：

$$
S_t(x)=
[o_t(x),r_t(x),e_t(x),v_t(x),u_t(x),q_t(x),\sigma_t(x)].
$$

也就是说它能更好地保持形状/深度，但不天然表达：

- entity identity；
- action affordance；
- contact/collision；
- object permanence under occlusion；
- causal state transition。

### D. SAGE

SAGE 的 duality operation 定义为：

$$
T=(\mathcal{T},\phi,S),
$$

其中：

$$
\forall(v,q)\in S:
a^*(\mathcal{T}(v,q))
=
\phi(a^*(v,q)).
$$

duality consistency：

$$
C_T(\theta)
=
\mathbb{E}_{(v,q)\sim D|S}
\left[
\mathbf{1}
\left(
\phi(\hat{a}_{\theta}(v,q))
=
\hat{a}_{\theta}(\mathcal{T}(v,q))
\right)
\right].
$$

GRPO reward：

$$
r(o_i)
=
r_{\text{acc}}(o_i)
+r_{\text{fmt}}(o_i)
+r_{\text{cons}}(o_i)
$$

其中：

$$
r_{\text{cons}}(o_i)
=
\lambda
\frac{1}{G/2}
\sum_{j=1}^{G/2}
\mathbf{1}
\left[
\phi(\operatorname{ans}(o_i))
=
\operatorname{ans}(o'_j)
\right].
$$

它的 theorem 证明 inconsistency 会导致风险下界：

$$
R(\theta)+R^T(\theta)
\ge
1-C_T(\theta).
$$

痛点来自它自己的 limitation：

- 如果 original 和 dual 都错但一致，也会拿到 consistency reward。
- symmetry-based supervision 不保证正确性。

公式缺口：

SAGE 的 consistency 是 answer-level consistency：

$$
\phi(\hat{a})=\hat{a}'.
$$

但它没有要求答案被真实几何状态锚定：

$$
\hat{a}=m_q(S).
$$

所以它约束的是“变换前后别自相矛盾”，不是“变换前后都对应真实 metric state”。

### E. SD-VLM / SpatialVLM

SD-VLM 的 Depth Positional Encoding：

$$
E_{\text{depth}}(i,j,2t)
=
\sin
\left(
\frac{D'(i,j)}{10000^{2t/d}}
\right)
$$

$$
E_{\text{depth}}(i,j,2t+1)
=
\cos
\left(
\frac{D'(i,j)}{10000^{2t/d}}
\right)
$$

最终：

$$
E_{\text{vision}}=E_{\text{image}}+E_{\text{depth}}.
$$

SD-VLM 还证明，从像素到 3D 点需要 depth 和 camera intrinsics：

$$
P=dK^{-1}p.
$$

metric constraint：

$$
L^2=\|P_1-P_2\|_2^2.
$$

痛点：

- depth map alone 不足以完整恢复 3D structure，因为缺 camera intrinsics。
- depth-as-token 效果差，说明简单把 3D 信息 token 化不够。
- estimated depth 噪声会影响性能。

SpatialVLM 也有一个关键发现：

> frozen ViT 对 fine-grained distance estimation 明显更差，作者怀疑 contrastive/classification pretraining 是 lossy 的 fine-grained spatial information。

公式缺口：

SD-VLM 的 DPE 只把 depth 当作 scalar positional embedding 加到 image token：

$$
E_{\text{vision}}=E_{\text{image}}+E_{\text{depth}}.
$$

但 3D 几何不是每个 token 一个深度标量，而是 token pair / entity pair 的 metric relation：

$$
\|X_i-X_j\|,\quad
\frac{X_i-X_j}{\|X_i-X_j\|},\quad
\operatorname{vis}(X_i,X_j),\quad
\operatorname{contact}(O_i,O_j).
$$

## 2. 从痛点推出我们的方向

现有工作共同说明：

1. **Depth / 3D reward 有效**：GeoVideo、GeoFlow、World-R1 都证明几何监督能提升视频生成。
2. **Consistency 有效**：SAGE 证明 duality consistency 可以限制 hypothesis space。
3. **Depth token 化不够**：SD-VLM/SpatialVLM 说明必须引入 metric 信息，但简单 depth-as-token 或 frozen ViT 不够。
4. **当前公式都缺 persistent state**：它们多数是 output-level reward、pairwise frame reward、answer-level consistency 或 scalar depth encoding。

所以我们不应只做一个新 reward，而应提出：

> **State-Grounded Consistency**：所有几何一致性、duality consistency、视频 reward 都必须经过同一个显式 metric-causal 3D state $S_t$。

## 3. 我们的公式改法

### 3.1 Camera-aware metric attention

先改 Attention：

Vanilla attention：

$$
A_{ij}
=
\operatorname{softmax}_j
\left(
\frac{q_i^\top k_j}{\sqrt{d}}
\right).
$$

我们引入 camera-aware metric bias。给每个 patch/entity token 一个 3D 坐标：

$$
X_i
=
d_iK^{-1}p_i.
$$

定义 pairwise metric feature：

$$
g_{ij}
=
\left[
\|X_i-X_j\|_2,\,
\frac{X_i-X_j}{\|X_i-X_j\|_2+\epsilon},\,
\operatorname{vis}_{ij},\,
\operatorname{contact}_{ij}
\right].
$$

修改 attention logits：

$$
A_{ij}
=
\operatorname{softmax}_j
\left(
\frac{q_i^\top k_j}{\sqrt{d}}
+b_{\theta}(g_{ij})
\right).
$$

解释：

- $q_i^\top k_j$ 仍然表示 semantic correlation；
- $b_{\theta}(g_{ij})$ 表示 metric-causal relation；
- token attention 从纯语义相关性变成 semantic + metric relation。

如果只想保证 SE(3) invariant，可以只用距离和 contact：

$$
b_{\theta}(g_{ij})
=
b_{\theta}
\left(
\|X_i-X_j\|_2,\operatorname{contact}_{ij},\operatorname{vis}_{ij}
\right).
$$

因为刚体变换 $X'_i=RX_i+t$ 下：

$$
\|X'_i-X'_j\|_2
=
\|R(X_i-X_j)\|_2
=
\|X_i-X_j\|_2.
$$

所以几何 bias 不会随相机/世界坐标旋转平移而改变。

### Proposition 1：metric-biased attention 的不变性

令：

$$
\ell_{ij}
=
\frac{q_i^\top k_j}{\sqrt{d}}
+b_{\theta}(\|X_i-X_j\|_2).
$$

如果 token semantic embedding 在刚体变换下保持同一实体对应，且 $X'_i=RX_i+t$，则：

$$
\ell'_{ij}=\ell_{ij}
\quad\Rightarrow\quad
A'_{ij}=A_{ij}.
$$

证明：

$$
\|X'_i-X'_j\|_2
=
\|R(X_i-X_j)\|_2
=
\|X_i-X_j\|_2.
$$

因此 $b_{\theta}$ 不变；若同一实体 token 的 $q,k$ 不变，则 logits 不变，softmax 后 attention weights 不变。

意义：

> Vanilla attention 没有这个性质；metric-biased attention 至少把相对距离不变性写进了结构。

### 3.2 State-grounded duality consistency

SAGE 的 consistency：

$$
\phi(\hat{a}(v,q))=\hat{a}(\mathcal{T}(v,q))
$$

有一个漏洞：两个答案都错但一致。

我们加一个 state grounding term。

令：

$$
\hat{S}=G_{\psi}(v)
$$

是从视觉输入估计的 metric 3D state。问题 $q$ 对应一个 metric readout：

$$
m_q(\hat{S})\in A.
$$

比如：

- left/right readout；
- distance readout；
- collision readout；
- contact readout；
- action consequence readout。

定义 state-grounded correctness：

$$
B_q(\theta,\psi)
=
\mathbf{1}
\left[
\hat{a}_{\theta}(v,q)
=
m_q(\hat{S})
\right].
$$

对变换 $\mathcal{T}_g$，状态也应变换：

$$
\hat{S}'=g\cdot \hat{S}.
$$

定义 grounded duality consistency：

$$
C^S_T(\theta,\psi)
=
\mathbb{E}
\left[
\mathbf{1}
\left[
\phi(\hat{a}_{\theta}(v,q))
=
\hat{a}_{\theta}(\mathcal{T}(v,q))
\right]
\cdot
B_q(\theta,\psi)
\cdot
B_{\mathcal{T}q}(\theta,\psi)
\right].
$$

新的 consistency reward：

$$
r_{\text{gdc}}(o_i)
=
\lambda
\frac{1}{G/2}
\sum_j
\mathbf{1}
\left[
\phi(\operatorname{ans}(o_i))
=
\operatorname{ans}(o'_j)
\right]
\cdot
\mathbf{1}
\left[
\operatorname{ans}(o_i)=m_q(\hat{S})
\right]
\cdot
\mathbf{1}
\left[
\operatorname{ans}(o'_j)=m_{\mathcal{T}q}(g\cdot \hat{S})
\right].
$$

这直接修复 SAGE 的 limitation：

> 两边都错但一致时，第一个 indicator 为 1，但 state-grounding indicators 为 0，因此不会拿到 consistency reward。

### Proposition 2：grounded consistency 消除 mutually-wrong false positive

假设 readout $m_q(S^*)$ 对问题 $q$ 是完备的，即：

$$
a^*(v,q)=m_q(S^*).
$$

如果 state estimator 满足：

$$
d_S(\hat{S},S^*)\le \epsilon
$$

且 readout 在 margin $\gamma$ 下稳定：

$$
d_S(\hat{S},S^*)\le\epsilon<\gamma
\Rightarrow
m_q(\hat{S})=m_q(S^*),
$$

那么：

$$
B_q(\theta,\psi)=1
\Rightarrow
\hat{a}_{\theta}(v,q)=a^*(v,q).
$$

因此 $r_{\text{gdc}}>0$ 时，不仅保证 original/dual 一致，还保证它们与 metric state 一致。

意义：

> SAGE 的 $C_T$ 只能证明 inconsistency 会带来风险；我们的 $C^S_T$ 能把 consistency 和 correctness 绑定。

### 3.3 State-based video reward

World-R1 / GeoFlow 的 reward 都是：

$$
R(V)
$$

即看最终视频或 frame pair。我们改成：

$$
q_{\psi}(S_{1:T},E_{1:T},Z_{1:T}|V,c)
$$

其中：

- $S_t$：3D world state；
- $E_t$：camera pose；
- $Z_t$：event / visibility / topology variables。

学习 world operator：

$$
\hat{S}_{t+\Delta t}
=
\Phi_{\theta}(S_t,c_t,a_t,\Delta t).
$$

核心 state transition loss：

$$
L_{\text{state}}
=
\sum_t
d_S
\left(
S_{t+\Delta t},
\Phi_{\theta}(S_t,c_t,a_t,\Delta t)
\right).
$$

观察一致性：

$$
L_{\text{obs}}
=
\sum_t
\sum_{u}
\rho
\left(
I_t(u)
-
\mathcal{R}_{\psi}(S_t,E_t)(u)
\right).
$$

几何等变：

$$
L_{\text{eq}}
=
\mathbb{E}_{g\sim SE(3)}
d_S
\left(
\Phi_{\theta}(g\cdot S_t,c_t,g\cdot a_t,\Delta t),
g\cdot \Phi_{\theta}(S_t,c_t,a_t,\Delta t)
\right).
$$

半群一致性：

$$
L_{\text{semi}}
=
d_S
\left(
\Phi_{\theta}(\Phi_{\theta}(S_t,\Delta_1),\Delta_2),
\Phi_{\theta}(S_t,\Delta_1+\Delta_2)
\right).
$$

遮挡/拓扑事件变量：

$$
Z_t(x)
\in
\{\text{visible},\text{occluded},\text{newly-revealed},\text{topology-change}\}.
$$

事件感知 reprojection reward：

$$
R_{\text{reproj-state}}
=
-
\sum_{t,u}
w_t(u)
\left\|
u-
\Pi(E_tX_t(u))
\right\|_2^2
$$

其中：

$$
w_t(u)
=
\Pr[
Z_t(u)=\text{visible and persistent}
].
$$

这修复 GeoFlow 的 pixel persistence assumption：如果发生遮挡、揭示、拓扑变化，不再强行用光流匹配。

### 3.4 总目标

训练目标：

$$
\mathcal{L}
=
\mathcal{L}_{\text{video}}
+\lambda_{\text{obs}}L_{\text{obs}}
+\lambda_{\text{state}}L_{\text{state}}
+\lambda_{\text{eq}}L_{\text{eq}}
+\lambda_{\text{semi}}L_{\text{semi}}
+\lambda_{\text{contact}}L_{\text{contact}}
+\lambda_{\text{dual}}L_{\text{gdc}}.
$$

RL / reranking reward：

$$
R_{\text{MCWO}}
=
R_{\text{gen}}
+\alpha_1R_{\text{reproj-state}}
+\alpha_2R_{\text{gdc}}
+\alpha_3(1-L_{\text{eq}})
+\alpha_4(1-L_{\text{semi}})
+\alpha_5R_{\text{contact}}
-\alpha_6R_{\text{uncertain}}.
$$

其中：

$$
R_{\text{uncertain}}
=
\sum_{t,x}
H(q_{\psi}(Z_t(x)|V,c)).
$$

也就是惩罚模型在关键几何/遮挡/接触状态上高不确定性。

## 4. 理论闭环

### Hypothesis 1：token attention 的 semantic aliasing 下界

设真实 3D state 为 $S$，token representation 为：

$$
Z=T(S).
$$

如果存在两个状态 $S_1,S_2$：

$$
T(S_1)=T(S_2),
\quad
y(S_1)\ne y(S_2),
$$

则任何只依赖 $Z$ 的预测器 $f(Z)$ 都无法同时正确区分二者。

若混淆集合为：

$$
\mathcal{A}
=
\{(S_1,S_2):T(S_1)=T(S_2),\,y(S_1)\ne y(S_2)\},
$$

Bayes error 下界：

$$
\inf_f
\Pr[f(T(S))\ne y(S)]
\ge
\mathbb{E}_{z}
\left[
1-\max_y
\Pr(y(S)=y|T(S)=z)
\right].
$$

解释：

> 如果 token representation 把两个不同 metric state 压成同一个语义表示，而答案/动作后果不同，那么再大的 LLM head 也无法从这个 representation 中恢复正确答案。

这就是 LLM/VLM 3D 不稳的理论根。

### Hypothesis 2：state grounding 降低 aliasing

引入 metric state estimator：

$$
\hat{S}=G_{\psi}(I,D,K,E).
$$

如果：

$$
d_S(\hat{S},S^*)\le\epsilon
$$

且目标函数 $y=m_q(S)$ 对 $S$ 是 $L$-Lipschitz 或 margin-stable，则预测误差受 state error 控制。

对于连续目标：

$$
|m_q(\hat{S})-m_q(S^*)|
\le
L_q d_S(\hat{S},S^*).
$$

对于分类目标，如果 margin：

$$
\Delta_q(S^*)>\epsilon L_q,
$$

则：

$$
m_q(\hat{S})=m_q(S^*).
$$

解释：

> 只要 state estimator 在 metric 上足够准，空间/动作答案就可以被状态读出，而不是靠 token 语义猜。

### Hypothesis 3：world operator error 控制视频 reprojection error

假设 renderer projection 对 state 是 Lipschitz：

$$
\|\mathcal{R}(S,E)-\mathcal{R}(S',E)\|
\le
L_R d_S(S,S').
$$

如果 world operator 满足：

$$
d_S
\left(
S_{t+\Delta t},
\Phi_{\theta}(S_t,a_t,\Delta t)
\right)
\le
\epsilon_{\Phi},
$$

则单步视频重投影误差满足：

$$
\|\mathcal{R}(S_{t+\Delta t},E)
-
\mathcal{R}(\Phi_{\theta}(S_t,a_t,\Delta t),E)\|
\le
L_R\epsilon_{\Phi}.
$$

多步 rollout 如果 $\Phi$ 对 state 是 $L_{\Phi}$-Lipschitz：

$$
e_{k+1}
\le
L_{\Phi}e_k+\epsilon_{\Phi}.
$$

递推得到：

$$
e_K
\le
\epsilon_{\Phi}
\sum_{i=0}^{K-1}L_{\Phi}^{i}
=
\begin{cases}
\epsilon_{\Phi}\frac{1-L_{\Phi}^{K}}{1-L_{\Phi}}, & L_{\Phi}<1,\\
K\epsilon_{\Phi}, & L_{\Phi}=1,\\
\epsilon_{\Phi}
\frac{L_{\Phi}^{K}-1}{L_{\Phi}-1}, & L_{\Phi}>1.
\end{cases}
$$

如果 $L_{\Phi}\le 1$，则有简单上界：

$$
e_K\le K\epsilon_{\Phi}.
$$

这说明为什么要加 semigroup / stability regularization：让 $\Phi$ 不在长视频 rollout 中指数漂移。

### Hypothesis 4：grounded duality 的风险界

SAGE 证明：

$$
R(\theta)+R^T(\theta)
\ge
1-C_T(\theta).
$$

这只说明低 consistency 会坏，但没有说明高 consistency 一定好。

我们定义 state-grounded consistency：

$$
C_T^S
=
\Pr[
\phi(f(x,q))=f(T(x,q))
\land
f(x,q)=m_q(\hat{S})
\land
f(T(x,q))=m_{Tq}(g\cdot\hat{S})
].
$$

若 state estimator/readout 正确率为：

$$
\Pr[m_q(\hat{S})=a^*(x,q)]\ge 1-\delta,
$$

则在 grounded event 上错误概率至多 $\delta$。因此：

$$
R_{\text{aug}}(\theta)
\le
1-C_T^S+\delta.
$$

直觉：

> 高 $C_T$ 可能只是“稳定地错”；高 $C_T^S$ 表示“变换一致且被 metric state 锚定”，才能推出低风险。

## 5. 可以投稿的具体方法

### 方法名

**Metric-Causal World Operator with Grounded Duality**

或者更短：

**MCWO：Metric-Causal World Operator**

### 组件

1. **Metric State Extractor**
   - 输入视频/图像、depth、pose、track、mask。
   - 输出 $S_t$：occupancy/depth/entity/motion/contact/uncertainty。

2. **Metric-Biased Attention**
   - 在 video DiT/VLM 的 attention logits 里加入 pairwise 3D relation bias。
   - 解决 SD-VLM “只加 depth scalar”不够的问题。

3. **Grounded Duality Reward**
   - 扩展 SAGE。
   - 要求答案不仅 transformation-consistent，还要 state-grounded。

4. **State Transition Operator**
   - 学习 $S_{t+\Delta t}=\Phi(S_t,c_t,a_t,\Delta t)$。
   - 用 semigroup / equivariance / contact loss 约束。

5. **Event-Aware Geometric Reward**
   - 扩展 GeoFlow/World-R1。
   - 用 visibility/topology event 变量替代强 pixel persistence。

## 6. 实验闭环

### Experiment 1：证明 token semantic aliasing 存在

构造 paired scenes：

- 语义描述相同；
- RGB token 相似；
- metric relation 不同；
- action consequence 不同。

例子：

- 杯子和手机都在桌上，但间距不同；
- 人物手与杯子接触/未接触；
- 相机视角相似，但遮挡后物体位置不同；
- “能否通过桌椅之间的通道”取决于真实 gap width。

验证：

$$
\text{Acc}_{\text{semantic QA}}
-
\text{Acc}_{\text{metric/action}}
>0.
$$

### Experiment 2：metric-biased attention 是否优于 DPE / depth-token

对比：

- RGB-only；
- depth-as-token；
- SD-VLM DPE；
- our pairwise metric attention bias。

指标：

- quantitative distance error；
- transformation consistency；
- action consequence accuracy；
- robustness under camera perturbation。

### Experiment 3：grounded duality 是否修复 SAGE false positive

构造 original/dual 都错但一致的样本。

对比：

- SAGE $r_{\text{cons}}$；
- ours $r_{\text{gdc}}$。

指标：

$$
\text{FalsePositiveRate}
=
\Pr[
r>0
\land
\hat{a}\ne a^*
].
$$

预期：

$$
\text{FPR}_{\text{ours}}
<
\text{FPR}_{\text{SAGE}}.
$$

### Experiment 4：event-aware reward 是否优于 GeoFlow pairwise reward

构造：

- severe occlusion；
- object reappearance；
- drawer open / hidden object reveal；
- breaking/assembling topology；
- fast contact motion。

对比：

- GeoFlow reward；
- World-R1 reward；
- ours event-aware state reward。

指标：

- reward-human agreement；
- occlusion consistency；
- identity reappearance；
- topology event correctness；
- long-shot drift。

### Experiment 5：world operator 是否提升多镜头视频

对比：

- prompt-only video generation；
- 2D keyframe cache；
- GeoFlow/World-R1-style reward tuning；
- MCWO state memory/operator。

指标：

- identity-field consistency；
- layout graph edit distance；
- contact/collision violation；
- semigroup error；
- state-action entailment。

## 7. 为什么这个方向比直接追 World-R1/GeoFlow 更强

World-R1 / GeoFlow 的核心是：

> 视频结果是否几何一致。

我们的核心是：

> 模型是否维护了一个能解释视频、能承受几何变换、能预测动作后果、能长期 rollout 的 metric-causal world state。

这是层级更高的问题。

它不是替代 World-R1/GeoFlow，而是把它们的 reward 升级为 state-grounded reward。

## 8. 论文主张闭环

### Claim

Token-attention video/VLM models suffer from a semantic-to-metric aliasing gap: they can preserve semantic correlation while failing metric-causal 3D consistency.

### Theory

If two distinct 3D states collapse to the same token representation but require different spatial/action answers, any token-only predictor has irreducible error.

### Method

Introduce metric-biased attention, state-grounded duality, and event-aware world-state reward.

### Verification

Use paired aliasing scenes, transformation consistency, occlusion/topology stress tests, and multi-shot video evaluation.

### Expected contribution

1. First formalization of token-semantic aliasing for 3D VLM/video generation.
2. Grounded duality consistency that fixes SAGE-style mutually-wrong consistency.
3. Event-aware state reward that fixes GeoFlow's pixel persistence failure.
4. Metric-causal world operator connecting VLM spatial reasoning, video generation, and Physical AI.

## 9. 最推荐的论文标题

更理论：

> Beyond Token Attention: Metric-Causal 3D World Operators for Action-Relevant Video Generation

更 CVPR：

> Grounded Geometric Consistency for Metric-Causal Multi-Shot Video Generation

更 NeurIPS/ICLR：

> State-Grounded Duality and Metric-Causal World Operators for 3D Reasoning

我个人建议：

> **Beyond Token Attention: Verifiable Metric-Causal 3D World Operators for Multi-Shot Video Generation**

这个标题把用户的核心直觉、视频生成场景、3D 理论缺口都放进去了。

## 10. Go / No-Go 判断

### Go 条件

1. 在 paired aliasing scenes 上，RGB/token-only 模型明显失败。
2. metric-biased attention 比 DPE/depth-token 更强。
3. grounded duality FPR 明显低于 SAGE-style consistency。
4. event-aware state reward 在 occlusion/topology stress test 上比 GeoFlow/World-R1 reward 更接近人工判断。
5. MCWO 在多镜头 identity/layout/contact 三项里至少两项显著提升。

### No-Go 条件

1. token-only baseline 在 metric/action tests 上已经接近饱和。
2. state estimator 噪声太大，导致 grounded reward 比 SAGE/GeoFlow 更不稳定。
3. metric-biased attention 只提升 depth QA，不提升 action/video consistency。
4. 多镜头指标提升只来自 reranking，而不是 state operator。

## 11. 最终判断

这个方向比“给视频生成加 3D reward”更有论文空间，因为它抓住了现有论文都绕开的共同问题：

> reward/consistency/depth prior 都在修输出，但没有证明模型形成了可验证的 metric-causal state。

我们的创新点不是多加一个 loss，而是把这些局部约束统一到：

$$
S_{t+\Delta t}
=
\Phi(S_t,c_t,a_t,\Delta t)
$$

并用：

$$
\{L_{\text{obs}},L_{\text{state}},L_{\text{eq}},L_{\text{semi}},L_{\text{gdc}},R_{\text{reproj-state}}\}
$$

闭合“表示、变换、生成、动作、验证”的理论链条。
