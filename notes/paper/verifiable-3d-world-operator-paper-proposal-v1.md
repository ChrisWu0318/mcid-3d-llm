---
title: "Verifiable 3D World Operators 论文方案 v1"
aliases:
  - "verifiable-3d-world-operator-paper-proposal-v1"
  - "可验证三维世界算子论文方案"
created: 2026-05-28
updated: 2026-05-28
type: paper-proposal
tags: [paper-proposal, 3d-llm, physical-ai, video-generation, world-model, neural-operator, mamba, liquid-neural-network, rigorous-math, experiment-design]
sources:
  - "https://arxiv.org/abs/2010.08895"
  - "https://arxiv.org/abs/2006.04439"
  - "https://arxiv.org/abs/2312.00752"
  - "https://arxiv.org/abs/2409.03231"
  - "https://arxiv.org/abs/2410.02113"
  - "https://arxiv.org/abs/2501.12948"
  - "https://arxiv.org/abs/2506.10973"
  - "https://arxiv.org/abs/2507.23428"
  - "https://arxiv.org/abs/2603.15569"
  - "https://arxiv.org/abs/2604.18274"
  - "https://arxiv.org/abs/2603.03160"
  - "https://ojs.aaai.org/index.php/AAAI/article/view/37711"
  - "https://arxiv.org/abs/2605.22882"
  - "https://arxiv.org/abs/2605.12090"
  - "https://arxiv.org/abs/2605.24642"
status: active
---

# Verifiable 3D World Operators 论文方案 v1

## 论文定位

主笔记：[[action-relevant-3d-world-operator-video-generation]]

架构关系笔记：[[neural-operator-liquid-mamba-relation]]

理论闭环笔记：[[metric-causal-world-operator-theory-closed-loop]]

核心新公式：[[metric-causal-information-defect-core-formula]]

这篇 proposal 把 idea 固化成可投稿论文形态。目标不是提出一个“听起来像大一统”的架构，而是提出一个可以被验证的科学命题：

> 现有视频生成和 3D/VLM 模型缺少持久、可验证、行动相关的 3D 世界状态。静态空间问答正确、单镜头视觉逼真、多镜头 2D cache 一致，都不能保证生成视频满足 3D 几何一致、物理因果和动作可用。我们提出 3D World Operator 表示、可验证 reward 和 state-action consistency benchmark，量化并修复这个断裂。

## 目标会议

首选：CVPR / ICCV。

备选：NeurIPS / ICLR。

理由：

- 如果主打 multi-shot video generation + 3D consistency，最像 CVPR/ICCV。
- 如果主打 verifiable RL + operator dynamics + benchmark，适合 NeurIPS/ICLR。
- 如果资源有限，先投 NeurIPS Datasets/Benchmarks 或 ICLR，风险小于直接训练大视频模型。

## 核心贡献

1. **概念贡献**：提出 action-relevant 3D world state 作为视频生成、3D-LLM 和 Physical AI 的共同中间表示。
2. **理论贡献**：证明静态 spatial QA accuracy 对 action/video physical consistency 没有保证；给出 world-state error 到 action regret 的可检验上界。
3. **方法贡献**：提出 Verifiable 3D World Operator：continuous 3D field operator + liquid time-scale gate + selective long-horizon memory。
4. **评测贡献**：提出 state-action consistency benchmark 和 verifier，包括 SE(3) equivariance、multi-view reprojection、identity-field consistency、contact/collision、action consequence。
5. **实证贡献**：证明 3D state memory / operator 比 2D keyframe cache、plain prompt、static 3D QA route 更能提升多镜头一致性和行动相关物理一致性。

## 形式化定义

### 1. 3D 世界状态

令空间域为 $\Omega \subset \mathbb{R}^3$。视频/物理场景在时间 $t$ 的状态定义为：

$$
S_t: \Omega \rightarrow \mathbb{R}^{d_s}
$$

并拆成：

$$
S_t(x)=
\left[
o_t(x), r_t(x), e_t(x), v_t(x), u_t(x), q_t(x), \sigma_t(x)
\right]
$$

其中：

- $o_t$：occupancy / density；
- $r_t$：radiance / appearance；
- $e_t$：semantic identity embedding；
- $v_t$：velocity / flow；
- $u_t$：uncertainty / visibility；
- $q_t$：action utility / affordance；
- $\sigma_t$：support/contact/safety field。

视频帧由相机投影和渲染得到：

$$
I_t = \mathcal{R}_{\psi}(S_t,\pi_t)+\epsilon_t
$$

其中 $\pi_t\in SE(3)$ 是相机位姿。

### 2. 3D 世界算子

定义 prompt / storyboard / style / reference 为 $c_t$，动作或控制为 $a_t$。世界演化为：

$$
S_{t+\Delta t}=\Phi_{\theta}(S_t,c_t,a_t,\Delta t)
$$

要求 $\Phi_{\theta}$ 满足四个性质：

1. **Semigroup consistency**

$$
\Phi_{\theta}(\Phi_{\theta}(S_t,\Delta t_1),\Delta t_2)
\approx
\Phi_{\theta}(S_t,\Delta t_1+\Delta t_2)
$$

2. **SE(3) equivariance**

$$
\Phi_{\theta}(g\cdot S_t,g\cdot a_t,c_t,\Delta t)
\approx
g\cdot \Phi_{\theta}(S_t,a_t,c_t,\Delta t)
$$

3. **Observation consistency**

$$
\mathcal{R}_{\psi}(\Phi_{\theta}(S_t,c_t,a_t,\Delta t),\pi_{t+\Delta t})
\approx
I_{t+\Delta t}
$$

4. **Action entailment**

$$
S_t,a_t \models y_{t+\Delta t}
$$

即状态和动作应蕴含未来结果标签，包括成功、碰撞、失败、恢复方向。

## 理论命题

### 命题 1：静态空间 QA 不保证行动正确

令 $Z$ 是完整 3D 状态，$Q=f_Q(Z)$ 是静态空间问题的充分统计，$Y_A=f_A(Z,a)$ 是动作结果。若存在两个状态 $Z_1,Z_2$ 满足：

$$
f_Q(Z_1)=f_Q(Z_2), \quad f_A(Z_1,a)\neq f_A(Z_2,a)
$$

则任意只依赖 $Q$ 的策略 $\pi(a|Q)$ 在 $Y_A$ 上存在不可消除错误：

$$
\inf_{\pi}
\mathbb{P}\left[\pi(Q)\neq a^*(Z)\right]
\ge
\mathbb{E}_{Q}
\left[
1-\max_a \mathbb{P}(a^*(Z)=a|Q)
\right]
$$

解释：如果两个场景在静态问答上等价，但动作后果不同，那么答对静态 3D QA 不能保证选对动作。

论文里这就是“static 3D understanding/action-relevant 3D understanding gap”的数学表达。

### 命题 2：3D 状态误差给出动作 regret 上界

设真实 action value 为 $V(S,a)$，并对状态满足 Lipschitz 条件：

$$
|V(S,a)-V(\hat{S},a)|\le L_S d(S,\hat{S})
$$

令 $a^*=\arg\max_a V(S,a)$，$\hat{a}=\arg\max_a V(\hat{S},a)$。则：

$$
V(S,a^*)-V(S,\hat{a})
\le
2L_S d(S,\hat{S})
$$

证明很短：

$$
V(S,a^*)\le V(\hat{S},a^*)+L_S d(S,\hat{S})
\le V(\hat{S},\hat{a})+L_S d(S,\hat{S})
\le V(S,\hat{a})+2L_S d(S,\hat{S})
$$

意义：如果我们能把 $d(S,\hat{S})$ 降下来，就能给 action regret 一个可解释上界。2D cache 无法提供这个界，因为它没有可定义的 3D state distance。

### 命题 3：多镜头一致性需要 3D state，而不只是 2D identity cache

令 $C_k$ 是第 $k$ 个镜头的 2D cache，$S_k$ 是 3D state。若两个镜头存在相机变换 $g_k$，则 3D 一致性要求：

$$
S_{k+1}\approx g_{k\rightarrow k+1}\cdot S_k
$$

而 2D cache 只能约束：

$$
\operatorname{sim}(E(I_k),E(I_{k+1})) \text{ high}
$$

存在反例：主体外观 embedding 相似，但背景 layout、遮挡关系、接触状态发生不可解释跳变。因此：

$$
\operatorname{sim}(E(I_k),E(I_{k+1})) \nRightarrow
d_{SE(3)}(S_{k+1},gS_k)\le \epsilon
$$

这就是为什么 FilmWeaver 类 2D cache 是强 baseline，但不是终点。

## Verifier 指标

### 1. Multi-view reprojection error

给定 3D points $X_j$ 和相机 $\pi_t$：

$$
E_{\text{reproj}}
=
\frac{1}{N}
\sum_{t,j}
\rho\left(
\left\|
\Pi(\pi_t X_j)-\hat{p}_{t,j}
\right\|_2
\right)
$$

其中 $\rho$ 是 Huber / Tukey robust loss。对应 reward：

$$
R_{\text{reproj}}=\exp(-E_{\text{reproj}}/\tau_r)
$$

### 2. SE(3) equivariance error

$$
E_{\text{eq}}
=
\mathbb{E}_{g\sim \mathcal{G}}
\left[
d_S
\left(
\Phi_{\theta}(gS,ga,c),
g\Phi_{\theta}(S,a,c)
\right)
\right]
$$

### 3. Semigroup error

$$
E_{\text{semi}}
=
d_S\left(
\Phi_{\theta}(\Phi_{\theta}(S_t,\Delta_1),\Delta_2),
\Phi_{\theta}(S_t,\Delta_1+\Delta_2)
\right)
$$

用于检测长视频 rollout 是否会累积漂移。

### 4. Identity-field consistency

对 entity $i$：

$$
E_{\text{id}}
=
\frac{1}{K-1}
\sum_{k=1}^{K-1}
\left[
1-\cos
\left(
\mu(e_k^i),\mu(e_{k+1}^i)
\right)
\right]
$$

其中 $e_k^i$ 是第 $k$ 镜头中 entity $i$ 的 3D-normalized embedding。

### 5. Layout consistency

构建 3D relation graph：

$$
G_t=(V_t,E_t), \quad E_t=\{(i,j,r_{ij})\}
$$

layout drift：

$$
E_{\text{layout}}
=
\operatorname{GED}
\left(
G_{k+1},
g_{k\rightarrow k+1}G_k
\right)
$$

### 6. Contact / collision violation

用 signed distance field $D_{\text{env}}(x)$：

$$
E_{\text{collision}}
=
\sum_{x\in \mathcal{O}_{\text{moving}}}
\max(0,-D_{\text{env}}(x))
$$

接触缺失：

$$
E_{\text{contact-miss}}
=
\mathbb{1}[\text{action requires contact}]
\cdot
\min_{x\in \mathcal{O}_1,y\in \mathcal{O}_2}
\|x-y\|_2
$$

### 7. State-action entailment score

$$
\operatorname{SAE}
=
\mathbb{1}
\left[
S\models \operatorname{precond}(a)
\right]
\cdot
\mathbb{1}
\left[
\operatorname{do}(a;S)\models y
\right]
$$

连续版本：

$$
R_{\text{SAE}}
=
\sigma
\left(
w^\top
\left[
R_{\text{precond}},
R_{\text{collision}},
R_{\text{success}},
R_{\text{recovery}}
\right]
\right)
$$

## 总 reward

视频生成版本：

$$
R_{\text{V3WO}}
=
\,w_1R_{\text{reproj}}
+w_2(1-E_{\text{eq}})
+w_3(1-E_{\text{semi}})
+w_4(1-E_{\text{id}})
+w_5(1-E_{\text{layout}})
+w_6R_{\text{SAE}}
+w_7R_{\text{prompt}}
-w_8E_{\text{collision}}
$$

训练目标可以是 RL / reranking / DPO / GRPO 风格：

$$
\max_{\theta}
\mathbb{E}_{\hat{V}\sim p_{\theta}(\cdot|c)}
\left[
R_{\text{V3WO}}(\hat{V},c)
\right]
$$

如果做 pairwise preference：

$$
\mathcal{L}_{\text{DPO-3D}}
=
-\log\sigma
\left(
\beta
\left[
\log\frac{p_{\theta}(V^+|c)}{p_0(V^+|c)}
-
\log\frac{p_{\theta}(V^-|c)}{p_0(V^-|c)}
\right]
\right)
$$

其中 $V^+$ 和 $V^-$ 不是人工主观偏好，而是由 $R_{\text{V3WO}}$ 自动构造的正负样本。

## 数据构造

### 数据源

低成本优先：

1. 多镜头人物/短剧公开视频：用于 identity/layout/motion consistency。
2. Objaverse / CO3D / ScanNet / ARKitScenes：用于多视角 3D consistency。
3. Kubric / BlenderProc / ManiSkill / RoboCasa：用于可控动作、碰撞、接触。
4. 自有快手/Kling 内部数据：如果可用，只作为后期工业验证，不作为第一版依赖。

### 样本结构

每条样本：

```json
{
  "id": "sample_0001",
  "input": {
    "frames": [],
    "camera_poses": [],
    "prompt": "",
    "reference_entities": [],
    "action_or_motion": ""
  },
  "state_proxy": {
    "depth": [],
    "tracks": [],
    "entity_masks": [],
    "scene_graph": [],
    "contact_labels": []
  },
  "questions": {
    "static_spatial": "",
    "action_consequence": "",
    "recovery": "",
    "counterfactual_view": ""
  },
  "labels": {
    "spatial_answer": "",
    "safe_action": "",
    "failure_type": "",
    "recovery_action": ""
  }
}
```

## 实验设计

### Pilot 0：断裂是否存在

目标：证明静态 3D/spatial QA 高分不代表 action/video consistency。

模型：

- plain VLM / MLLM；
- geometry-augmented VLM；
- video generation model outputs；
- 2D cache long-video method；
- 3D state scratchpad baseline。

指标：

$$
\Delta_{\text{gap}}
=
\operatorname{Acc}_{\text{spatialQA}}
-
\operatorname{Acc}_{\text{action}}
$$

还要算相关性：

$$
\rho
=
\operatorname{corr}
\left(
\operatorname{SpatialQAAcc}_i,
\operatorname{SAE}_i
\right)
$$

如果 $\Delta_{\text{gap}}>0.2$ 且 $\rho<0.4$，说明有强 gap。

### Pilot 1：Verifier 是否有效

人工标注 100 个视频对，分为 grounded / drift / contact violation / identity drift。

计算：

$$
\operatorname{AUC}(R_{\text{V3WO}}, y_{\text{human}})
$$

Go 条件：

$$
\operatorname{AUC}>0.75
$$

否则 verifier 不够强。

### Pilot 2：3D memory 是否超过 2D cache

对比：

1. no memory；
2. 2D keyframe cache；
3. entity embedding cache；
4. 3D entity-field memory；
5. 3D world operator memory。

主指标：

$$
\Delta R
=
R_{\text{V3WO}}^{\text{3D-memory}}
-
R_{\text{V3WO}}^{\text{2D-cache}}
$$

Go 条件：

$$
\Delta R>0.05
$$

并且在 identity/layout/contact 三类至少两类显著。

## 统计检验

### 1. 置信区间

对二值指标 accuracy：

$$
\hat{p}\pm 1.96\sqrt{\frac{\hat{p}(1-\hat{p})}{n}}
$$

若希望 95% CI 半径 $\le 0.05$，最坏情况下 $\hat{p}=0.5$：

$$
n\ge \frac{1.96^2\cdot 0.25}{0.05^2}\approx 385
$$

所以正式 benchmark 至少 400 条样本；pilot 50 条只能看趋势。

### 2. 两模型差异样本量

若期望检测 $p_1=0.65$ vs $p_2=0.55$，双侧 $\alpha=0.05$，power $0.8$，近似样本量：

$$
n
\approx
\frac{
\left[
1.96\sqrt{2\bar{p}(1-\bar{p})}
+0.84\sqrt{p_1(1-p_1)+p_2(1-p_2)}
\right]^2
}{
(p_1-p_2)^2
}
$$

其中 $\bar{p}=0.6$，得到：

$$
n\approx 387 \text{ per group}
$$

如果用 paired design / McNemar，样本数可更少，但前提是两模型在同一批样本上的 disagreement rate 足够高。

### 3. Paired bootstrap

最终论文建议用 paired bootstrap 报告 $\Delta R$：

$$
\Delta R_b
=
\frac{1}{n}
\sum_{i\in \mathcal{B}_b}
\left[
R_i^{A}-R_i^{B}
\right]
$$

取 2.5% / 97.5% 分位数作为 95% CI。

## 最小可行工程路线

### Stage A：不训练生成模型

只做 verifier + benchmark：

- 输入现有视频/生成视频；
- 自动提取 depth、pose、track、mask、scene graph；
- 计算 $R_{\text{V3WO}}$；
- 证明现有模型有系统失败。

产出：benchmark/diagnostic paper。

### Stage B：不训练基础 DiT

做 world-state memory adapter：

- 对多镜头生成，先建立 entity-field memory；
- 把 memory 转成 control prompts / control maps / reference constraints；
- 用 reranking 或 LoRA 验证提升。

产出：method paper。

### Stage C：训练 operator block

训练 lightweight $\Phi_{\theta}$：

- 输入 depth/track/entity field；
- 预测下一状态；
- 用 video decoder 或 renderer 辅助生成。

产出：完整方法 paper。

## 审稿风险与防守

| 风险 | 审稿人攻击 | 防守 |
|---|---|---|
| idea 太大 | 你没有真的训练 world model | 先明确第一版贡献是 verifier + memory/operator-lite，不宣称 foundation model |
| 3D proxy 噪声 | depth/pose 伪标签不可靠 | 做人工审计 subset，报告 verifier-human AUC |
| 和 FilmWeaver 相似 | 都是 memory | 强调 FilmWeaver 是 2D shot/temporal memory，本方法是可验证 3D state + SE(3)/contact/action reward |
| 和 GEM-4D 相似 | 都用 geometry-enhanced video world model | GEM-4D 关注 4D correspondence 和 robot trajectory，本方法关注 multi-shot video + state-action verifier + DeepSeek-style verifiable reward |
| 和 Physical AI benchmark 相似 | 只是 robot eval | 本方法评估视频生成/3D state/action entailment 的断裂，不只 success rate |
| 神经算子/LNN/Mamba 太拼装 | 模块堆叠无必要 | 做 ablation：operator-only、Mamba-only、liquid gate-only、full |

## 论文大纲

1. Introduction
   - 单镜头视频生成进步很快，但缺 persistent verifiable 3D world state。
   - Static spatial QA / visual realism / 2D cache 不足以保证 action-relevant consistency。

2. Related Work
   - video generation and multi-shot consistency；
   - 3D spatial reasoning in VLMs；
   - Physical AI and world action models；
   - neural operators / liquid dynamics / Mamba；
   - verifiable RL and DeepSeek-R1。

3. Problem Formulation
   - 3D scene field；
   - world operator；
   - state-action entailment；
   - verifiable reward。

4. Benchmark and Verifier
   - dataset construction；
   - metrics；
   - human audit。

5. Method
   - 3D state memory；
   - operator-lite；
   - reward/reranking/RL。

6. Experiments
   - gap diagnosis；
   - verifier validity；
   - memory/operator improvement；
   - ablation；
   - human preference。

7. Limitations
   - 3D proxy noise；
   - simulator bias；
   - long-horizon compounding；
   - commercial model access。

## 当前推荐执行

第一阶段不要直接训练 Liquid-Mamba Neural Operator。先做：

```text
Benchmark + Verifier + 3D memory baseline
```

如果这一步跑通，论文已经有骨架；如果 verifier 或 gap 不成立，就及时止损。

最小可行成果：

1. 400 条 action-relevant 3D/video 样本。
2. 100 条人工审计 subset。
3. 5 类 baseline。
4. 证明 static spatial QA 和 state-action consistency 解耦。
5. 证明 3D memory baseline 相比 2D cache 有统计显著提升。

## Links

- [[action-relevant-3d-world-operator-video-generation]]
- [[3d-physical-ai-frontier-refresh-2026-05-28]]
- [[physical-ai-and-3d-llm-spatial-reasoning]]
