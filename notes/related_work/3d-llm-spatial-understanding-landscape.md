---
title: "AI/大模型的3D理解能力文献图谱"
aliases:
  - "3d-llm-spatial-understanding-landscape"
  - "大模型3D理解文献图谱"
  - "3D空间理解与大模型"
created: 2026-05-27
updated: 2026-05-27
type: literature-map
tags: [3d-llm, spatial-reasoning, visual-spatial-intelligence, embodied-ai, physical-ai, world-model, skeptical]
sources:
  - "https://arxiv.org/abs/1912.08830"
  - "https://arxiv.org/abs/2112.10482"
  - "https://arxiv.org/abs/2210.07474"
  - "https://arxiv.org/abs/2307.12981"
  - "https://arxiv.org/abs/2308.08769"
  - "https://arxiv.org/abs/2311.18651"
  - "https://arxiv.org/abs/2401.12168"
  - "https://arxiv.org/abs/2403.11401"
  - "https://arxiv.org/abs/2406.01584"
  - "https://arxiv.org/abs/2411.06048"
  - "https://arxiv.org/abs/2412.07825"
  - "https://arxiv.org/abs/2412.18450"
  - "https://arxiv.org/abs/2503.13111"
  - "https://arxiv.org/abs/2505.20426"
  - "https://arxiv.org/abs/2509.18905"
  - "https://arxiv.org/abs/2602.07864"
  - "https://arxiv.org/abs/2603.23023"
  - "https://arxiv.org/abs/2603.23404"
  - "https://arxiv.org/abs/2603.25411"
  - "https://arxiv.org/abs/2604.24300"
status: active
---

# AI/大模型的 3D 理解能力：文献与判断框架

## 核心判断

当前 LLM/VLM 可以识别很多 3D 相关词汇、物体和粗粒度图像线索；专门的 3D-LLM 在给定点云、深度、3D box、scene graph 或多视角输入时，也能完成不少数据集式的 3D 问答。但它们总体还没有稳定、可度量、跨视角一致、可用于行动的 3D world model。

失败集中在：视角变换、第一人称/第三人称坐标转换、距离和尺寸估计、朝向、遮挡、多物体关系链、非常规视角、拓扑/物理约束、以及基于 3D 状态的导航或操作规划。

一个很强的信号是：最新方法反复在给模型补显式结构，比如 depth、RGB-D point map、3D scene graph、cognitive map、文本化空间 scratchpad、frame-aware evaluation protocol。也就是说，领域本身已经默认：原生 VLM/LLM 的 token 流里没有足够可靠的 3D 状态。

## 什么才算真正的 3D 理解

我建议把能力分成六层：

1. 2D 图像里的空间词识别：看到物体，回答 left/right/near。
2. 度量感知：估计 depth、distance、size、height、orientation。
3. 物体级 3D grounding：把语言绑定到 3D box、点云、对象和关系。
4. 视角变换：从另一个 observer/camera 的位置回答，做 mental rotation 和 perspective taking。
5. 场景级记忆：跨多视角/时间构建稳定 3D map。
6. 具身/action 理解：用 3D 状态完成导航、操作、装配、规划。

通用 MLLM 通常在第 1 层还行，第 2-4 层很脆，第 5-6 层基本需要显式外部结构。

## 支持“当前模型 3D 很弱”的证据

### 早期 3D QA / grounding 基准

- ScanRefer 提出 RGB-D 扫描中的语言引导 3D object localization，说明“把描述落到真实 3D 场景”不是普通 2D VQA。
  - 来源：https://arxiv.org/abs/1912.08830

- ScanQA 把 3D QA 定义为对 RGB-D indoor scan 的问答，明确指出传统 2D-QA 模型在 3D alignment、directions、object identification 上失败。
  - 来源：https://arxiv.org/abs/2112.10482

- SQA3D 要求智能体先理解自己在 3D 场景中的位置和朝向，再回答问题。一个关键 gap：当时最佳模型约 47.20%，普通人约 90.06%。
  - 来源：https://arxiv.org/abs/2210.07474

### 近年的空间推理基准

- Spatial-MM 发现：bounding boxes 和 scene graphs 能显著帮助空间推理；human-perspective 问题比 camera-perspective 更难；CoT 对复杂 multi-hop spatial reasoning 并不稳定有效。
  - 来源：https://arxiv.org/abs/2411.06048

- 3DSRBench 专门测 height、orientation、location、multi-object reasoning、viewpoint robustness；结果显示模型在非常规 6D viewpoint 下明显退化。
  - 来源：https://arxiv.org/abs/2412.07825

- MMPerspective 测 perspective geometry。模式很清楚：模型可以做一些表层 perspective perception，但在组合式 3D reasoning 和扰动下保持空间一致性上很弱。
  - 来源：https://arxiv.org/abs/2505.20426

- SIBench / Visual Spatial Intelligence 综述式 benchmark 指出：模型在 basic perception 上相对强，但在 numerical estimation、multi-view reasoning、temporal dynamics、spatial imagination 上显著弱。
  - 来源：https://arxiv.org/abs/2509.18905

- SSI-Bench 是 2026 年很有杀伤力的 constrained-manifold benchmark：最佳开源模型 22.2%，最强闭源模型 33.6%，人类 91.6%。它尽量去掉 2D shortcut，测 mental rotation、cross-section inference、occlusion、force-path reasoning。
  - 来源：https://arxiv.org/abs/2602.07864

- ReVSI 指出很多 3D-spatial evaluation 本身也有问题，因为问题可能从模型实际看到的 sparse frames 中不可回答，或者 point-cloud annotation 有伪影。这说明领域已经开始反省“我们到底有没有正确测 3D 理解”。
  - 来源：https://arxiv.org/abs/2604.24300

## 主流技术路线

### 路线 A：把 3D 输入注入 LLM

- 3D-LLM：把 point cloud/features 接进 LLM，覆盖 captioning、QA、grounding、navigation、dialogue。但它仍大量依赖多视角渲染特征和 2D VLM backbone。
  - 来源：https://arxiv.org/abs/2307.12981

- Chat-3D：把 3D representation 对齐到 LLM feature space，用 object-centric prompt 做 3D scene dialogue。
  - 来源：https://arxiv.org/abs/2308.08769

- LL3DA：直接吃 point cloud，并支持文本指令和 visual prompts，用于 3D captioning / QA。
  - 来源：https://arxiv.org/abs/2311.18651

- Scene-LLM：结合 scene-level 和 ego-centric 3D 信息，用于 indoor scene QA 和 planning。
  - 来源：https://arxiv.org/abs/2403.11401

- 3DGraphLLM：显式使用 3D scene graph 和 semantic relations，而不仅是 coordinates，在 ScanRefer/Multi3DRefer/ScanQA/SQA3D/Scan2Cap 等数据集上优于不用关系结构的 baseline。
  - 来源：https://arxiv.org/abs/2412.18450

结论：这些方法一旦给模型显式 3D 结构就进步，这反而说明 base LLM/VLM 没有强原生 3D 理解。

### 路线 B：给 2D VLM 补 depth、RGB-D、metric point map 或空间 VQA 数据

- SpatialVLM 构造 internet-scale 3D spatial VQA 数据，目标是 distance、size 等 quantitative spatial relations。
  - 来源：https://arxiv.org/abs/2401.12168

- SpatialRGPT 加入来自 3D scene graph 的 region representation 和 depth plugin，改善 relative direction / distance reasoning。
  - 来源：https://arxiv.org/abs/2406.01584

- MM-Spatial / CA-VQA 加入 metric depth、多视角输入、relationship prediction、size/distance estimation、3D grounding。
  - 来源：https://arxiv.org/abs/2503.13111

- HiSpatial 用分层 3D task design 和带 metric-scale point maps 的 RGB-D VLM，把 3D 理解拆成从 geometric perception 到 abstract spatial reasoning 的层级。
  - 来源：https://arxiv.org/abs/2603.25411

结论：scale 有用，但有效 recipe 仍然在不断补显式几何。

### 路线 C：构建显式 spatial memory / cognitive map

- Cog3DMap 从多视角图像构建显式 3D memory，每个 token 都绑定到 3D space，并带有 semantic + geometric information。
  - 来源：https://arxiv.org/abs/2603.23023

- TRACE 把 egocentric video 转成文本化 allocentric spatial representation，包括 context、camera trajectory、object details，再回答空间问题。
  - 来源：https://arxiv.org/abs/2603.23404

结论：最新工作越来越把 3D reasoning 看成需要 intermediate world representation，而不是只靠更大的 image-language token stream。

## 3D generation 不等于 3D understanding

- DreamFusion 用 2D diffusion prior 优化 NeRF，绕开大规模 3D 标注数据。
  - 来源：https://arxiv.org/abs/2209.14988

- Shap-E 生成可以渲染为 textured mesh 或 NeRF 的 implicit functions。
  - 来源：https://arxiv.org/abs/2305.02463

- 3D-GPT 用 LLM agents 驱动 Blender 等程序化 3D 建模工具。
  - 来源：https://arxiv.org/abs/2310.12945

- LLaMA-Mesh 把 mesh vertices/faces 表示成文本，让 LLM 生成和解释 mesh。
  - 来源：https://arxiv.org/abs/2411.09595

- Proc3D 用 procedural compact graph 做可编辑 3D generation 和参数化自然语言编辑。
  - 来源：https://arxiv.org/abs/2601.12234

结论：能生成一个看起来像 3D 的资产，不等于具备 3D 理解。很多方法依赖 2D prior、procedural tool、或 text serialization。它们可能会造形状，但这和维护可推理、可行动的一致 3D 世界状态是两回事。

## 为什么现在的模型有限

1. 训练信号大多是 2D 图像和语言；文本里的空间关系不是 calibrated geometry。
2. patch-token VLM 语义强、几何弱；视觉 token 不天然等于 metric coordinate。
3. 单张图本来就是欠定问题：真实 depth、遮挡面、物理尺度、camera pose 都有歧义。
4. 多视角推理需要 memory 和 alignment，不只是抽几帧。
5. 坐标系变换很脆：left/right/front/behind 会随 camera、agent、object、world frame 改变。
6. CoT 常常只是语言推理，不是几何推理；它可以讲得像空间推理，但内部没有有效 3D 状态。
7. benchmark 有噪声；但即使清理 benchmark 或提高难度，人类-模型 gap 仍然很大。

## 可能的研究机会

不要做单纯的“证明 VLM 不懂 3D”的论文，这个方向已经拥挤。

更强的 thesis 是：

当前 MLLM 的 3D 失败，不只是数据不够，而是中间表示没有被约束为跨坐标系、跨视角、跨 action 一致的几何状态。解决方案应该引入显式、可检查、frame-aware 的 3D reasoning state，再用 counterfactual viewpoint 和 action consistency 去测。

具体方向：

1. Frame-consistent spatial scratchpad：强制模型维护 object coordinates、reference frames、uncertainty，再通过可验证坐标变换回答。
2. Counterfactual viewpoint benchmark/training：同一场景从多个 camera/agent 提问，答案必须不变或按规则变换。
3. 3D causal intervention benchmark：移动/删除/旋转物体，测试模型是否更新 relation、affordance、navigation plan。
4. Action-grounded evaluation：不要只做 QA，用 robot/game agent 的导航、装配、操作成功率评估 3D 状态。
5. Evaluation-validity work：构建 frame-aware QA，保证每个问题都能从模型实际 visual input budget 中回答。

## 工作结论

领域正在收敛到一个挺直白的答案：base LLM 不具备人类/具身意义上的 3D 理解。它们有来自语言、图像和训练先验的空间能力碎片；专门系统在给定显式几何输入或经过空间数据训练后可以完成一些 3D 任务。但稳健的 3D intelligence 很可能需要一个外部或内化的 world model：metric、multi-view、frame-aware、persistent、action-grounded。

## Links

- [[3d-physical-ai-frontier-refresh-2026-05-28]]
- [[physical-ai-and-3d-llm-spatial-reasoning]]
- [[physical-ai-field-map]]
- [[physical-ai-research-ideas]]
- [[VSI-Bench]]
