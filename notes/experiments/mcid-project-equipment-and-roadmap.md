---
title: "MCID 项目设备需求与执行路线"
aliases:
  - "MCID equipment roadmap"
  - "Metric-Causal Information Defect 项目计划"
created: 2026-05-28
updated: 2026-05-28
type: experiment-plan
tags: [project-plan, equipment, gpu, video-generation, 3d-llm, physical-ai, mcid, budget]
sources:
  - "https://arxiv.org/abs/2604.24764"
  - "https://arxiv.org/abs/2605.18365"
  - "https://arxiv.org/abs/2512.03453"
  - "https://arxiv.org/abs/2605.18162"
  - "https://www.coreweave.com/pricing"
  - "https://www.nvidia.com/ja-jp/data-center/h200/"
  - "https://www.nvidia.com/content/dam/en-zz/Solutions/data-center/rtx-pro-6000-blackwell-workstation-edition/workstation-blackwell-rtx-pro-6000-workstation-edition-nvidia-us-3519208-web.pdf"
  - "https://docs.nvidia.com/dgx/dgxb200-user-guide/dgxb200-user-guide.pdf"
  - "https://www.runpod.io/product/cloud-gpus"
status: active
---

# MCID 项目设备需求与执行路线

主公式：[[metric-causal-information-defect-core-formula]]

主选题：[[action-relevant-3d-world-operator-video-generation]]

数据构造：[[mcid-scene-pair-data-sourcing]]

## 一句话判断

这个项目不能一上来按 World-R1 的 48/96 张 H200 规模做。正确路线是：

> **先用 1-2 张大显存 GPU 做 MCID 诊断和 benchmark，证明 token representation 的 metric-causal information defect 存在；再用 4-8 张 GPU 做 metric-causal representation/head；最后才考虑 16-48 张 H100/H200 做视频生成 LoRA/RL。**

如果第一阶段 MCID 不显著，大训练没有意义。

## 外部参照

现有论文的资源量级：

- World-R1：Small variant 用 48 张 H200，Large variant 用 96 张 H200。
- GeoFlow：Wan2.1-T2V-1.3B 上用 16 张 H100，训练约 24 小时。
- GeoVideo：CogVideoX-5B 上用 8 张 H20，20K steps。
- SAGE：Qwen2.5-VL-7B 上用 8 张 A100-80GB 做 GRPO。

所以我们的低成本策略必须绕开“直接训练视频模型”，先做 representation-level MCID。

## 设备分级

### A. 本地/个人最低可行环境

用途：写代码、抽小规模 embedding、跑 depth/flow/pose、做 500-1000 样本诊断。

建议：

- CPU：Apple Silicon M 系列或 16 核以上 x86。
- 内存：64GB 可用，128GB 更舒服。
- 本地存储：至少 4TB NVMe，建议 8TB。
- GPU：不强制本地有；如果有，RTX 4090/5090 24-32GB 只能做轻量推理和小模型 LoRA。

能做：

- MCID 公式实现；
- sample pair 构造；
- CLIP/DINO/Qwen-VL embedding 抽取；
- Depth Anything / flow / tracking 小批量；
- 小规模 benchmark 原型。

不能做：

- 可靠训练 5B/14B video diffusion；
- 大规模 GRPO 视频 rollout；
- 高分辨率多镜头训练。

### B. 推荐起步云资源

用途：正式跑 MCID benchmark、抽 3D/视频特征、训练 metric-causal head。

建议：

- 1x A100-80GB / H100-80GB / H200-141GB。
- 或 1x RTX PRO 6000 Blackwell 96GB。
- CPU：32-64 vCPU。
- 内存：256-512GB。
- 本地 NVMe：2-8TB。
- 对象存储：10-20TB。

能做：

- 5K-20K 样本 MCID benchmark；
- Qwen2.5-VL-7B / InternVL / LLaVA-Video 推理；
- Depth/flow/pose/track 批量提取；
- metric-causal embedding head；
- small world-state adapter；
- 初版图表和统计检验。

### C. 顶会 submission 推荐资源

用途：形成完整 method + ablation + benchmark。

建议：

- 4-8x A100-80GB / H100-80GB。
- 如果视频生成实验更重：8-16x H100/H200。
- 如果要接近 GeoFlow 级别 RL video LoRA：16x H100 级别。
- 如果要接近 World-R1：48x H200 起步，不建议第一版依赖。

能做：

- 20K-100K 样本 benchmark；
- Qwen2.5-VL-7B/32B 的 MCID 评估；
- metric-biased attention / LoRA；
- small-scale video model LoRA；
- MCID reduction vs video consistency correlation；
- 完整 ablation。

### D. 不建议一开始购买的设备

- 不建议买 DGX/HGX 级别整机。
- 不建议先买机械臂。
- 不建议为了这个项目购买 8 卡 H100/H200 服务器。

原因：项目第一阶段是 theory/diagnostic/benchmark，不是工程堆卡。大训练只有在 MCID gap 明确、指标和数据闭环跑通后才值得。

## 是否需要机器人硬件

第一版不需要。

Physical AI 部分可以先用：

- ManiSkill；
- RoboCasa；
- Kubric；
- BlenderProc；
- Objaverse；
- ScanNet / ARKitScenes；
- CO3D；
- 公开机器人视频。

可选硬件只在后期做 demo：

- RealSense D455 或同类 RGB-D 相机；
- 一个低成本桌面机械臂；
- AprilTag / Charuco 标定板；
- 简单 tabletop object set。

但这不是论文第一阶段必要条件。

## 项目阶段计划

### Phase 0：MCID proof-of-concept

周期：1-2 周。

目标：

证明 frozen token representation 存在 semantic-neighbor / metric-causal-divergent failure。

任务：

1. 构造 500-1000 对 scene pairs。
2. 每对样本语义相似，但 metric-causal outcome 不同。
3. 抽取 frozen token embedding $Z$。
4. 计算未来三维后果距离 $D_{\text{MC}}$。
5. 估计：

$$
\widehat{\operatorname{MCID}}_{\tau}
=
\frac{
\sum_{u,i,j}K_{\tau}(i,j)[D^u_{\text{MC}}(i,j)]^2
}{
2\sum_{u,i,j}K_{\tau}(i,j)
}.
$$

设备：

- 1x A100-80GB / H100 / RTX PRO 6000 96GB。
- 或者分批用 24GB GPU，但速度慢。

Go 条件：

- token-neighbor pairs 的 $D_{\text{MC}}$ 显著高于 random control；
- MCID 与 action/video failure rate 正相关；
- 至少 3 类 failure 成立：contact、occlusion、layout/action。

### Phase 1：MCID Benchmark

周期：3-5 周。

目标：

把 MCID 从小实验变成 benchmark。

任务：

1. 扩展到 5K-20K pairs。
2. 分成四类：
   - metric distance/gap；
   - contact/collision；
   - occlusion/reappearance；
   - multi-shot identity/layout。
3. 评估多个模型：
   - CLIP/ViT；
   - Qwen2.5-VL；
   - GPT/Gemini/Claude 类 VLM；
   - video VLM；
   - depth-enhanced baseline。
4. 报告 MCID、QA accuracy、action outcome accuracy、video consistency 之间的相关性。

设备：

- 1-2x H100/H200/A100-80GB。
- 10-20TB 存储。

产出：

- benchmark paper backbone；
- 主要表格；
- failure taxonomy；
- MCID 统计置信区间。

### Phase 2：Metric-Causal Representation

周期：4-6 周。

目标：

证明 MCID 可以被降低，且降低后模型更懂 3D。

任务：

1. 学 metric-causal embedding：

$$
M=G_{\psi}(I,D,K,E).
$$

2. 加双 Lipschitz 约束：

$$
c_1D_{\text{MC}}(i,j)
\le
\|M_i-M_j\|_2
\le
c_2D_{\text{MC}}(i,j)+\epsilon.
$$

3. 对比：
   - RGB token；
   - depth-as-token；
   - SD-VLM style DPE；
   - ours metric-causal embedding。

设备：

- 4x A100-80GB/H100 推荐。
- 1x H100/H200 也能跑小版。

Go 条件：

- MCID 显著下降；
- action outcome / spatial metric QA 提升；
- 不是靠把 embedding 全部拉远作弊。

### Phase 3：Metric-Causal World Operator

周期：6-8 周。

目标：

从静态 representation 进入状态转移：

$$
S_{t+\Delta t}
=
\Phi_{\omega}(S_t,u_t).
$$

任务：

1. 建立 $S_t$：entity、depth、pose、velocity、contact、visibility。
2. 学 world operator。
3. 加 equivariance / semigroup：

$$
L_{\text{eq}},\quad L_{\text{semi}}.
$$

4. 在 synthetic + real video 上验证 rollout。

设备：

- 4-8x A100/H100。
- 如果状态场较大，优先 H100/H200。

Go 条件：

- multi-step rollout drift 低于 baseline；
- occlusion/reappearance 更稳；
- contact/action consequence 更准。

### Phase 4：Video Generation 接入

周期：8-12 周。

目标：

把 MCID/MCWO 接到视频生成。

低成本路线：

- 不训练大视频模型；
- 用 MCID 做 reranking / verifier / adapter；
- 对 Wan/CogVideo/HunyuanVideo 输出做选择和修正。

中成本路线：

- LoRA 训练 1.3B/2B video model；
- 参考 GeoFlow，16x H100 约 24h 是一个现实参照。

高成本路线：

- full RL post-training；
- 48x H200 起步；
- 只有在企业/实验室资源可用时做。

推荐：

> 第一篇论文不要依赖 Phase 4 高成本路线。最稳是 Phase 0-3 做成理论 + benchmark + representation/memory method，Phase 4 只做轻量 video reranking 或 LoRA proof。

## 时间线

### 8 周最小论文雏形

- Week 1-2：Phase 0，MCID 小样本证明。
- Week 3-5：Phase 1，benchmark 5K+。
- Week 6-8：Phase 2，小模型降低 MCID。

产出：

- workshop / arXiv / 内部汇报级别。

### 16 周顶会预投稿

- Week 1-2：MCID PoC。
- Week 3-6：MCID benchmark。
- Week 7-10：metric-causal representation。
- Week 11-14：world operator / multi-step rollout。
- Week 15-16：消融、统计、论文。

产出：

- CVPR/ICCV/NeurIPS/ICLR 主会尝试版。

### 24 周完整强版

- 前 16 周完成主线；
- Week 17-22：video generation LoRA/reranking；
- Week 23-24：大规模 ablation、rebuttal-style 风险补洞。

产出：

- 更像顶会强投稿。

## 成本控制原则

1. 先证明 MCID，不先训练视频模型。
2. 先用 frozen representation 做诊断，不急着改 backbone。
3. 先 synthetic + public real video，不依赖内部数据。
4. 先 1-2 卡云 GPU，不买服务器。
5. 只有当 MCID 与 failure rate 显著相关，才扩展到 4-8 卡。
6. 只有当 metric-causal representation 能显著降低 MCID，才进入 video generation LoRA。

## 结论

完成这个项目的最低设备不是 48 张 H200，而是：

> 1 张 80GB/96GB 级 GPU + 4-8TB NVMe + 10TB 数据存储 + 合理的数据构造。

冲顶会的现实配置是：

> 4-8 张 A100/H100 做 benchmark 和 representation；16 张 H100 做视频 LoRA；48 张 H200 只作为企业级强化版，不作为第一篇论文的前提。

最推荐路径：

```text
MCID 诊断
-> MCID benchmark
-> metric-causal embedding 降低 MCID
-> world operator rollout
-> video generation reranking/LoRA proof
```

如果前两步做不出显著结果，后面的训练都不值得做。
