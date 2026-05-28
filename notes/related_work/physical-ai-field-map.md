---
title: "Physical AI 物理AI文献与产业谱系"
aliases:
  - "physical-ai-field-map"
  - "物理AI文献谱系"
created: 2026-05-24
updated: 2026-05-24
type: literature-map
tags: [physical-ai, robotics, world-model, vla, ai-for-physics, survey]
sources:
  - "https://www.ibm.com/think/topics/physical-ai"
  - "https://arxiv.org/abs/2501.03575"
  - "https://arxiv.org/abs/2410.24164"
  - "https://arxiv.org/abs/2504.16054"
  - "https://arxiv.org/abs/2503.20020"
  - "https://arxiv.org/abs/2510.03342"
  - "https://arxiv.org/abs/2605.12090"
  - "https://arxiv.org/abs/2512.01989"
  - "https://arxiv.org/abs/2604.15395"
  - "https://arxiv.org/abs/2307.15818"
  - "https://arxiv.org/abs/2310.08864"
  - "https://arxiv.org/abs/2405.12213"
  - "https://arxiv.org/abs/2406.09246"
  - "https://arxiv.org/abs/2503.01238"
  - "https://arxiv.org/abs/2503.24278"
status: active
---

# Physical AI 物理AI文献与产业谱系

## 一句话结论

Physical AI 不是“AI懂物理题”，也不等于传统 AI for Science。当前主流含义是：**能在物理世界中感知、预测、规划并执行动作的AI系统**，核心载体是机器人、自动驾驶、工业机器、数字孪生和仿真训练平台。

## 需要区分的三个概念

| 名称 | 主要对象 | 核心问题 | 代表 |
|---|---|---|---|
| Physical AI | 机器人/自动机器/物理代理 | 感知-预测-规划-行动闭环 | [[cosmos-world-foundation-model-physical-ai]], [[isaac-groot-n1-humanoid-foundation-model]], [[gemini-robotics-physical-world]] |
| Embodied AI | 有身体的智能体 | 具身感知、导航、操作、任务执行 | VLA、WAM、robot foundation models |
| AI for Physics | 物理仿真和科学发现 | 学习物理系统/替代或辅助仿真 | [[gphyt-towards-physics-foundation-model]], [[walrus-continuum-dynamics-foundation-model]] |

## 技术主线

### 1. VLA：视觉-语言-动作模型

VLA 把视觉输入、语言指令和机器人动作接到一个模型里。代表：

- [[rt2-vla-web-knowledge-robot-control]]
- [[openvla-open-source-vla]]
- [[pi0-vla-flow-model-general-robot-control]]
- [[pi05-vla-open-world-generalization]]
- [[gemini-robotics-physical-world]]
- [[gemini-robotics-15-embodied-reasoning]]
- [[lingbot-vla-pragmatic-foundation-model]]

关键问题不是“能不能做demo”，而是跨任务、跨房间、跨机器人、长时任务、失败恢复和安全。

### 2. World Model：世界模型

World model 学习环境如何随时间和动作变化。代表：

- [[cosmos-world-foundation-model-physical-ai]]
- [[v-jepa-2-world-model-physical-reasoning]]
- [[world-action-models-embodied-ai]]
- Google DeepMind Genie 3

关键问题：视频像真不等于物理因果正确。Physical AI需要action-relevant world model，即能帮助行动和避免错误的世界模型。

### 3. Simulation + Synthetic Data：仿真与合成数据

NVIDIA的路线很清楚：Cosmos/Omniverse/Isaac/GR00T/Newton/Jetson形成cloud-to-robot stack。核心价值是降低真实机器人采数、训练、评测和部署成本。

风险：sim-to-real gap、接触/摩擦/形变/长尾环境、合成数据偏差。

### 4. Evaluation：评测成为瓶颈

代表：

- [[pai-bench-comprehensive-benchmark-physical-ai]]
- [[foundation-models-in-robotics-review]]
- [[star-gen-taxonomy-robot-policy-evaluation]]
- [[autoeval-real-world-robot-policy-evaluation]]
- VLA evaluation harness / taxonomy for generalist robot policies

Physical AI 的评测不能只看任务成功率，还要看：

- progress depth：走到第几步失败。
- intervention frequency：多久需要人帮一次。
- reset cost：失败后恢复成本。
- latency：感知到动作的闭环延迟。
- safety violation：碰撞、夹伤、掉落、越界。
- distribution shift：新物体、新房间、新机器人、新摩擦/光照。

### 5. AI for Physics 邻接线

[[gphyt-towards-physics-foundation-model]] 和 [[walrus-continuum-dynamics-foundation-model]] 说明物理仿真本身也在基础模型化。它们不是Physical AI的主线，但可以为机器人world model提供物理先验、仿真压缩和评测工具。

## 产业格局

| 公司/组织 | 主要路线 | 判断 |
|---|---|---|
| NVIDIA | Cosmos + Isaac + GR00T + Omniverse + Jetson | 最完整的Physical AI基础设施栈 |
| Google DeepMind | Gemini Robotics + Genie + robot reasoning | reasoning + action + world simulation |
| Physical Intelligence | π0 / π0.5 | 强调真实世界长时家庭任务泛化 |
| Meta | V-JEPA 2 | latent world model / self-supervised video prediction |
| Open X / Berkeley / Stanford ecosystem | Open X-Embodiment, Octo, OpenVLA | 开源VLA和跨机器人数据基座 |
| Polymathic AI | Walrus | AI for physics / continuum dynamics foundation model |
| Microsoft | Aurora | Earth-system foundation model，偏AI for Science |

## 当前真实痛点

- 数据：真实机器人数据贵，合成数据不一定物理正确。
- 评测：demo很容易，公平复现很难。
- embodiment：不同机器人形态和控制接口迁移困难。
- action representation：离散token、连续控制、flow/diffusion policy各有成本。
- latency：大模型慢，机器人闭环需要实时性。
- world model：视觉逼真不等于因果正确。
- safety：物理行动有伤害和财产损失风险。
- sim-to-real：接触、摩擦、形变、传感器误差仍是硬问题。

## 研究判断

如果要做论文，不建议只说“我们做了一个Physical AI大模型”。这条路资源门槛太高，而且大厂已经在堆。更有价值的是抓住大模型落地时暴露出的硬问题：**评测、失败恢复、合成数据有效性、world model物理一致性、跨embodiment适配、低延迟部署、安全边界**。

## Links

- [[3d-physical-ai-frontier-refresh-2026-05-28]]
- [[physical-ai-research-ideas]]
- [[physical-ai-and-3d-llm-spatial-reasoning]]
- [[3d-llm-spatial-understanding-landscape]]
