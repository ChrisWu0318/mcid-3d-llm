---
title: "Action-Relevant 3D World Operator for Video Generation and Physical AI"
aliases:
  - "action-relevant-3d-world-operator-video-generation"
  - "3D世界算子视频生成"
  - "三维世界算子与Physical AI"
created: 2026-05-28
updated: 2026-05-28
type: research-idea
tags: [paper-idea, 3d-llm, physical-ai, video-generation, world-model, neural-operator, liquid-neural-network, mamba, deepseek, kling, top-conference]
sources:
  - "https://arxiv.org/abs/2010.08895"
  - "https://arxiv.org/abs/2006.04439"
  - "https://arxiv.org/abs/2312.00752"
  - "https://arxiv.org/abs/2409.03231"
  - "https://arxiv.org/abs/2410.02113"
  - "https://arxiv.org/abs/2403.06977"
  - "https://arxiv.org/abs/2403.09626"
  - "https://arxiv.org/abs/2407.08476"
  - "https://arxiv.org/abs/2501.12948"
  - "https://arxiv.org/abs/2506.10973"
  - "https://arxiv.org/abs/2507.23428"
  - "https://arxiv.org/abs/2603.15569"
  - "https://arxiv.org/abs/2604.18274"
  - "https://arxiv.org/abs/2412.19437"
  - "https://arxiv.org/abs/2412.10302"
  - "https://arxiv.org/abs/2501.17811"
  - "https://arxiv.org/abs/2603.03160"
  - "https://arxiv.org/abs/2506.19774"
  - "https://arxiv.org/abs/2509.09595"
  - "https://ojs.aaai.org/index.php/AAAI/article/view/37711"
  - "https://arxiv.org/abs/2605.22882"
  - "https://arxiv.org/abs/2605.12090"
  - "https://arxiv.org/abs/2605.16713"
  - "https://arxiv.org/abs/2605.24642"
  - "https://arxiv.org/abs/1706.03762"
  - "https://arxiv.org/abs/1906.06755"
  - "https://arxiv.org/abs/2103.03404"
  - "https://arxiv.org/abs/2310.02207"
  - "https://arxiv.org/abs/2401.12168"
  - "https://arxiv.org/abs/2506.03135"
  - "https://arxiv.org/abs/2604.24764"
status: active
---

# Action-Relevant 3D World Operator for Video Generation and Physical AI

## 一句话创新点

理论基础：[[attention-token-geometric-gap-theory-foundation]]。

核心新公式：[[metric-causal-information-defect-core-formula]]。

公式闭环：[[metric-causal-world-operator-theory-closed-loop]]。

把视频生成和 Physical AI 里的“世界模型”从 **semantic token attention 的相关性建模**，重塑为一个 **metric-causal 3D 世界状态算子**：

> 学习一个 action/prompt-conditioned 3D world operator，在连续 3D scene field 上预测未来状态，并用 DeepSeek-R1 式可验证奖励训练它满足视角一致、物理一致、动作可用和视频可生成。

这不是单纯神经算子、LNN、Mamba、VLA 或视频 DiT 的拼接。真正的核心是：**把 LLM/VLM/Video DiT 从 token-level semantic correlation 推向可验证、可更新、可行动的 metric-causal 3D world state。**

更尖锐的论文命题：

> Attention is sufficient for semantic correlation, but not sufficient as a native representation for metric-causal 3D world understanding.

## 为什么现在有机会

当前几条线各自卡在不同痛点：

1. **3D-LLM / spatial VLM**：能做静态 QA，但没有 action utility。见 [[3d-physical-ai-frontier-refresh-2026-05-28]]。
2. **Physical AI / VLA**：能做动作，但几何弱。2026 年大量 VLA 论文开始补 SE(3)、point-action、affordance、geometric foundation models。
3. **视频生成 / Kling 类产品**：单镜头质量很强，但多镜头身份、空间布局、物理因果、可控动作仍然是硬问题。FilmWeaver 说明 multi-shot consistency 已经是 Kling/Kuaishou 公开论文线；Kling-MotionControl 说明动作控制已从整体 motion 进入 body/face/hands 分解。
4. **DeepSeek-R1**：证明纯 RL 可以在可验证任务上诱发 self-reflection、verification、dynamic strategy adaptation；但它的 verifiable reward 主要是数学/代码/STEM，不是 3D/视频/动作。
5. **神经算子 / LNN / Mamba**：都在处理状态演化，但还没有被统一用于 action-relevant 3D video world model。

机会点：把 DeepSeek 式可验证 RL 从符号推理迁移到 **3D 世界状态推理**，把 Kling 式视频生成从“像素/latent 生成”拉到 **可检查的 3D state evolution**。

## 神经算子、LNN、Mamba 的关系

它们不是同一个东西，但可以放进一个统一视角：**都是学习状态转移算子，只是状态空间、时间形式和计算约束不同。**

### Neural Operator

神经算子学习函数空间到函数空间的映射：

$$
\mathcal{G}_{\theta}: a(x) \mapsto u(x), \quad a,u \in \mathcal{F}(\Omega)
$$

FNO 的核心是用 Fourier space 参数化 integral kernel：

$$
v_{l+1}(x)=\sigma\left(Wv_l(x)+\int_{\Omega}\kappa_{\theta}(x,y)v_l(y)\,dy\right)
$$

它适合学 PDE family、连续场、resolution-invariant dynamics。对本方向的启发是：不要把视频当 token 序列，而是把 3D scene 当连续场：

$$
S_t: \Omega \subset \mathbb{R}^3 \rightarrow \mathbb{R}^d
$$

其中 $S_t(x)$ 可以包含 occupancy、semantic feature、radiance、velocity、uncertainty、affordance、contact probability。

### Liquid Neural Network / LTC

Liquid Time-constant Network 是连续时间 RNN。它不是学一个固定离散转移，而是学输入调制的动态系统：

$$
\frac{dh(t)}{dt}=f_{\theta}(h(t), x(t), t)
$$

LTC 的关键是 time constant 会随状态和输入变化，可写成抽象形式：

$$
\frac{dh(t)}{dt}= -\alpha_{\theta}(h,x)h(t)+\beta_{\theta}(h,x)
$$

其中 $\alpha_{\theta}$ 控制遗忘/更新速度。对本方向的启发是：视频和机器人不是均匀时间尺度。人物表情、手指、身体、镜头、背景、物体接触的时间常数不同。Kling-MotionControl 把 body/face/hands 分治，正好说明“多时间尺度动力学”是工业视频生成的真实痛点。

### Mamba / Selective SSM

Mamba 是 selective state space model。离散形式可抽象为：

$$
h_t = A(x_t)h_{t-1}+B(x_t)x_t,\quad y_t=C(x_t)h_t
$$

关键不是普通 SSM，而是 $A,B,C$ 随输入变化，模型可以按内容选择保留或遗忘信息，并保持线性序列复杂度。对本方向的启发是：长视频、多镜头、多视角、长时 robot rollout 都需要长程记忆，但 full attention 成本太高。

### 统一视角

详见：[[neural-operator-liquid-mamba-relation]]。

三者可统一成：

$$
S_{t+\Delta t} = \Phi_{\theta}(S_t, c_t, a_t, \Delta t)
$$

其中：

- $S_t$ 是 3D scene field；
- $c_t$ 是 text / storyboard / camera / style control；
- $a_t$ 是 action / motion / interaction control；
- $\Phi_{\theta}$ 是 world operator。

神经算子提供 spatial continuous operator；LNN 提供 adaptive continuous-time dynamics；Mamba 提供 efficient long-horizon memory。

硬判断：三者的关系不能写成“我们统一了 Neural Operator / LNN / Mamba”。更稳的写法是：**Neural Operator 是连续 3D 场的状态转移骨架，Liquid/LTC 是自适应时间尺度门控，Mamba/SSM 是长程选择性记忆；真正的论文主线仍是可验证的 action-relevant 3D world state/operator。**

## 核心方法：Action-Relevant 3D World Operator

### 状态表示

定义一个 3D 世界状态：

$$
S_t(x)=\left[o_t(x), r_t(x), e_t(x), v_t(x), u_t(x), q_t(x)\right]
$$

其中：

- $o_t(x)$：occupancy / density；
- $r_t(x)$：radiance / appearance；
- $e_t(x)$：semantic / identity embedding；
- $v_t(x)$：velocity / motion field；
- $u_t(x)$：uncertainty / visibility；
- $q_t(x)$：affordance / contact / action utility。

输入为：

$$
c_t = \{\text{text prompt}, \text{storyboard}, \text{camera pose}, \text{reference image/video}\}
$$

动作或生成控制为：

$$
a_t = \{\text{camera motion}, \text{object motion}, \text{body/hand/face control}, \text{robot action}\}
$$

目标是学习：

$$
\Phi_{\theta}: (S_t,c_t,a_t,\Delta t)\mapsto S_{t+\Delta t}
$$

再通过渲染器或 video decoder 生成视频：

$$
\hat{I}_{t+\Delta t} = \mathcal{R}_{\psi}(S_{t+\Delta t}, \pi_{t+\Delta t})
$$

其中 $\pi_t$ 是 camera pose。

### 架构草案

1. **3D state encoder**
   - 从单图/视频/多视角恢复 $S_t$。
   - 可用 depth、VGGT/geometry foundation model、3D Gaussian/NeRF latent、scene graph。

2. **World Operator block**
   - spatial operator：FNO / graph neural operator / sparse 3D kernel。
   - temporal operator：LTC-style adaptive dynamics。
   - long memory：Mamba-style selective state memory for shots and entities。

3. **Action-video decoder**
   - 视频生成仍用 DiT / diffusion transformer。
   - 但 denoising 不只 conditioned on text，而 conditioned on predicted 3D state:

$$
\epsilon_{\eta}(z_{\tau},\tau,c,S_{0:T})
$$

4. **Verifier / RL head**
   - 对生成视频或 predicted state 计算可验证 reward。
   - 用 DeepSeek-R1 式 RL，不依赖人工写 chain-of-thought，而依赖可验证几何/动作/视频指标。

## 训练目标

总损失：

$$
\mathcal{L}
= \mathcal{L}_{\text{video}}
+\lambda_{\text{op}}\mathcal{L}_{\text{operator}}
+\lambda_{\text{geo}}\mathcal{L}_{\text{geometry}}
+\lambda_{\text{act}}\mathcal{L}_{\text{action}}
+\lambda_{\text{eq}}\mathcal{L}_{\text{equiv}}
+\lambda_{\text{rl}}\mathcal{L}_{\text{RL}}
$$

### 视频生成损失

标准 diffusion / flow matching：

$$
\mathcal{L}_{\text{video}}
=\mathbb{E}_{z_0,\epsilon,\tau}
\left[
\|\epsilon-\epsilon_{\eta}(z_{\tau},\tau,c,S_{0:T})\|_2^2
\right]
$$

### 世界算子损失

如果有 3D/多视角/深度监督：

$$
\mathcal{L}_{\text{operator}}
=
\sum_t
d\left(
\Phi_{\theta}(S_t,c_t,a_t,\Delta t),
S_{t+\Delta t}^{*}
\right)
$$

其中 $d$ 可以是 Chamfer、depth error、occupancy BCE、feature cosine、scene graph edit distance 的组合。

### SE(3) 等变约束

真实 3D 状态必须满足坐标变换一致：

$$
\mathcal{L}_{\text{equiv}}
=
\mathbb{E}_{g\in SE(3)}
\left[
\|
\Phi_{\theta}(g\cdot S_t, g\cdot a_t, c_t)
-g\cdot \Phi_{\theta}(S_t,a_t,c_t)
\|_2
\right]
$$

这直接针对当前 VLM/视频模型的视角不一致问题。

### 多镜头身份/场景记忆约束

借鉴 FilmWeaver 的 shot memory，但从 2D keyframe cache 升级成 3D entity memory：

$$
\mathcal{M}_{k}^{i}
=
\operatorname{Agg}_{t\in \text{shot }k}
\left[
e_t(x), o_t(x), r_t(x), \pi_t
\right]_{x\in \text{entity }i}
$$

跨镜头一致性：

$$
\mathcal{L}_{\text{id}}
=
\sum_{i,k}
\left(
1-\cos(\mathcal{M}_{k}^{i},\mathcal{M}_{k+1}^{i})
\right)
+
\operatorname{Dist}_{\text{layout}}(S_k,S_{k+1})
$$

### Action utility reward

如果是 Physical AI / robot：

$$
R_{\text{act}}
=
\alpha R_{\text{success}}
-\beta R_{\text{collision}}
-\gamma R_{\text{unsafe}}
-\delta R_{\text{recovery-cost}}
$$

如果是视频生成：

$$
R_{\text{video-phys}}
=
\alpha R_{\text{3D-consistency}}
+\beta R_{\text{motion-plausibility}}
+\gamma R_{\text{identity}}
+\delta R_{\text{prompt}}
-\eta R_{\text{physics-violation}}
$$

DeepSeek-R1 启发不是“抄 RL”，而是把可验证 reward 从数学答案换成 3D/video/action verifier：

$$
\max_{\theta}
\mathbb{E}_{\hat{V}\sim p_{\theta}}
\left[
R_{\text{verifiable}}(\hat{V},S,a,c)
\right]
$$

这里的 $R_{\text{verifiable}}$ 不需要人写解释链，可以由 depth consistency、multi-view reprojection、collision check、identity memory、action consequence oracle 自动给出。

## 顶会级 Idea 1：3D World Operator for Multi-Shot Video Generation

### 痛点

FilmWeaver 已经解决一部分 multi-shot consistency，但它仍主要是 cache-guided diffusion：shot memory + temporal memory。问题是 cache 存的是 keyframes/frames，不是可验证 3D world state。所以当镜头转向、角色遮挡、物体交互、空间布局变化时，模型可能保持外观但失去 3D 因果。

### 创新

把 shot memory 从 2D cache 升级为 3D world operator memory：

```text
2D keyframe cache -> 3D entity-field memory -> action/camera-conditioned operator -> video DiT
```

### 实验

- 数据：电影/短剧/多镜头人物视频 + 自动/半自动 depth/pose/track。
- Baseline：FilmWeaver、StoryDiffusion、CogVideoX/VideoCrafter style long video、Kling-public task if accessible。
- 指标：
  - character identity consistency；
  - background layout consistency；
  - multi-view geometry consistency；
  - action continuity；
  - human preference；
  - 3D verifier false-support rate。

### 顶会定位

CVPR/ICCV/NeurIPS 都可。更像 CVPR：video generation + 3D consistency + controllability。

### 风险

需要强工程。最小版本可以不训练基础视频模型，只做 plug-in state memory + reranking/verifier + LoRA。

## 顶会级 Idea 2：Action-Relevant 3D Spatial Reasoning Benchmark

### 痛点

当前 3D VLM benchmark 测“答题”，Physical AI benchmark 测“成功率”，中间缺一个桥：模型生成的 3D state 是否真的支持动作决策。

### 创新

构造 benchmark，每个样本包含：

$$
x_i=(I_{1:T}, P_{1:T}, q, A_i, S_i^*, y_i)
$$

其中：

- $I_{1:T}$：视频/多视角；
- $P_{1:T}$：camera pose；
- $q$：语言任务；
- $A_i=\{a_i^1,\dots,a_i^K\}$：动作候选；
- $S_i^*$：可验证 3D state；
- $y_i$：安全/成功/失败/恢复标签。

评测两种能力是否解耦：

$$
\Delta
=
\operatorname{Acc}_{\text{spatialQA}}
-
\operatorname{Acc}_{\text{actionChoice}}
$$

如果 $\Delta$ 大，说明静态 3D 理解不能推出行动相关 3D 理解。

### 方法贡献

提出 state-action entailment：

$$
E(S,a,y)=\mathbb{1}\left[
S \models \operatorname{precond}(a)
\land
\operatorname{do}(a;S)\models y
\right]
$$

模型不仅要回答，还要产出 $S$，再验证 $S$ 是否蕴含动作后果。

### 顶会定位

NeurIPS Datasets/Benchmarks、ICLR、CVPR。成本最低、最稳。

### 风险

如果只做 benchmark，容易被认为“诊断不够方法”。需要加一个简单但有效的 world-state scratchpad baseline。

## 顶会级 Idea 3：Liquid-Mamba Neural Operator for Long-Horizon 3D Video Dynamics

### 痛点

视频 DiT/Transformer 长视频成本高，Mamba 解决长程序列效率，但它通常在 2D token 上工作；神经算子处理连续场，但缺少内容选择和多时间尺度；LNN 有 adaptive time constant，但不擅长大规模并行视频生成。

### 创新

提出一个混合动力学 block：

$$
\frac{dS(t)}{dt}
=
\mathcal{N}_{\theta}(S(t), c(t), a(t))
+
\mathcal{L}_{\theta}(S(t), c(t))
$$

其中：

- $\mathcal{N}_{\theta}$ 是 neural operator，处理空间场传播；
- $\mathcal{L}_{\theta}$ 是 liquid gate，控制局部时间常数；
- Mamba memory 存储 long-horizon entity/shot state：

$$
m_t=A(S_t,c_t)m_{t-1}+B(S_t,c_t)\rho(S_t)
$$

最终：

$$
S_{t+\Delta t}
=
\operatorname{ODESolve}
\left(
S_t,
\mathcal{N}_{\theta}+\mathcal{L}_{\theta},
\Delta t;
m_t
\right)
$$

### 为什么可能新

现在 3D/VLA 论文在补 geometry，视频 Mamba 在补长程效率，world model 在补 dynamics，但很少有人把三者统一成 **continuous 3D field operator + adaptive liquid dynamics + selective memory**。

注意：这里的“统一”应该是工程/建模统一，不是理论上声称三类架构完全等价。Mamba/SSM 与 Neural Operator 已经有 MNO、SS-NO 等论文支撑；LNN 与 Neural Operator 的连接更像 continuous-time gate / relaxation operator，需要在实验中证明它确实降低长视频 rollout drift。

### 实验

- synthetic 3D dynamics：物体运动、遮挡、碰撞、相机运动；
- video generation：长镜头/多镜头一致性；
- physical AI：动作后果预测；
- 消融：Transformer temporal block vs Mamba memory；fixed time step vs liquid time constant；2D latent vs 3D field。

### 顶会定位

NeurIPS/ICLR 方法味更强，但工程风险最大。

## 三个 Idea 的优先级

| 方向 | 顶会潜力 | 可行性 | 和快手/Kling关系 | 个人建议 |
|---|---:|---:|---:|---|
| Idea 1: 3D World Operator for Multi-Shot Video Generation | 高 | 中 | 最强 | 最适合你当前位置 |
| Idea 2: Action-Relevant 3D Spatial Benchmark | 中高 | 高 | 中 | 最稳，适合作为第一阶段 |
| Idea 3: Liquid-Mamba Neural Operator | 高 | 低中 | 中高 | 方法野心最大，但要小心做成空架构 |

推荐路线：

```text
先做 Idea 2 的 benchmark/pilot
-> 用 pilot 证明静态 3D QA 与 action/video physical consistency 解耦
-> 再做 Idea 1 的 3D world operator memory 修复
-> Idea 3 作为核心模块或 appendix/ablation，而不是一开始就主打
```

## 和 DeepSeek / Kling 的真实关系

### DeepSeek 可迁移的不是 MoE，而是 verifiable RL

DeepSeek-V3 的 MLA/MoE/auxiliary-loss-free load balancing 对本方向不是最直接。可借鉴的是工程效率和 sparse activation 思路，但不是论文核心。

DeepSeek-R1 更关键：它证明了在可验证任务上，RL 可以诱发复杂推理模式。我们可以把“可验证答案”替换为：

- 3D reprojection consistency；
- SE(3) equivariance；
- collision / contact checks；
- identity memory consistency；
- action consequence correctness；
- audio-video sync / motion-event sync。

这会比“用 CoT 让视频模型解释 3D”更硬。

### Kling 可迁移的是真实产品痛点

公开 Kling 线索显示：

- Kling-MotionControl 已经关注 body/face/hands 的 heterogeneous motion；
- Kling-Foley 做视频到音频的 frame-level audio-visual synchronization；
- Kling-Avatar 做 multimodal instruction grounding 的长时 avatar animation；
- FilmWeaver 解决 multi-shot video consistency，用 shot memory + temporal memory。

这些都指向同一个工业问题：**生成质量已经不只看单帧美观，而看长时、多模态、多镜头、多身份、多动作的一致性。**

你的选题如果能提出 “3D world state as a shared consistency substrate”，就比单纯提高画质更像下一代 Kling 问题。

## 最终推荐题目

**Verifiable 3D World Operators for Action-Relevant Multi-Shot Video Generation**

中文：

**面向行动相关多镜头视频生成的可验证三维世界算子**

### 摘要草案

Current video generation models achieve strong single-shot visual quality, but still lack a persistent and verifiable 3D world state for multi-shot consistency, physical plausibility, and action-relevant control. We propose Verifiable 3D World Operators, a framework that represents videos as evolving 3D scene fields and learns action/prompt-conditioned operators over these fields. The operator combines continuous spatial neural operators, adaptive liquid dynamics, and selective long-horizon memory. We further introduce verifiable 3D rewards, including multi-view reprojection, SE(3) equivariance, identity-field consistency, and action consequence correctness, enabling RL-style optimization without human-written reasoning traces. Experiments on multi-shot video generation and action-relevant spatial reasoning show that static visual or spatial QA accuracy does not guarantee physical consistency, while our world-operator representation improves consistency, controllability, and action utility.

## 最小实验闭环

### Phase 0: 50 样本诊断

- 从已有视频/仿真构造 50 个多镜头或动作样本。
- 每个样本含：
  - reference subject/entity；
  - camera changes；
  - action/motion instruction；
  - 3D/depth/pose proxy；
  - failure label：identity drift、layout drift、impossible motion、contact violation。

### Phase 1: Verifier

实现无需训练大模型的 verifier：

$$
R = R_{\text{id}} + R_{\text{geo}} + R_{\text{motion}} + R_{\text{prompt}} - R_{\text{violation}}
$$

先证明现有视频模型在这些 verifier 上会失败。

### Phase 2: World-state memory baseline

不从零训练 video DiT，只做：

- 3D/depth/pose/entity memory extraction；
- prompt augmentation / control signal；
- sample reranking；
- LoRA or adapter if compute allows。

### Phase 3: Operator module

加入 lightweight operator：

- spatial graph/neural operator；
- Mamba entity memory；
- liquid time-scale gates。

证明相对 2D cache memory 更强。

## Go / No-Go

Go 条件：

1. 50 样本 pilot 中，现有模型有明显 3D/action consistency failure。
2. Verifier 能自动区分至少 3 类失败：identity、layout、motion/contact。
3. 3D state memory baseline 比 2D keyframe cache 有稳定提升。
4. 指标和人工偏好相关。

No-Go 条件：

1. 自动 3D/depth/pose proxy 太噪，无法支撑结论。
2. 现有 commercial model 已经在 pilot 上几乎不失败。
3. 只靠 prompt/rerank 就解决，world operator 没有边际贡献。
4. 数据构造成本超过可控范围。

## Links

- [[verifiable-3d-world-operator-paper-proposal-v1]]
- [[3d-physical-ai-frontier-refresh-2026-05-28]]
- [[physical-ai-and-3d-llm-spatial-reasoning]]
- [[3d-llm-spatial-understanding-landscape]]
- [[physical-ai-research-ideas]]
