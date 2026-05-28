---
title: "MCID Scene Pairs 数据来源与构造方案"
aliases:
  - "MCID scene pair sourcing"
  - "MCID pairs 数据集"
created: 2026-05-28
updated: 2026-05-28
type: experiment-plan
tags: [mcid, dataset, scene-pairs, 3d-llm, video-generation, physical-ai, benchmark]
sources:
  - "https://github.com/google-research/kubric/blob/main/challenges/movi/README.md"
  - "https://research.ibm.com/publications/clevrer-collision-events-for-video-representation-and-reasoning"
  - "https://physion-benchmark.github.io/"
  - "https://ai2thor.allenai.org/manipulathor"
  - "https://www.scan-net.org/ScanNet/"
  - "https://machinelearning.apple.com/research/arkitscenes"
  - "https://ai.meta.com/datasets/co3d-dataset/"
  - "https://robocasa.ai/"
  - "https://behavior.stanford.edu/"
  - "https://github.com/3dlg-hcvc/hssd/"
  - "https://objaverse.allenai.org/objaverse-1.0"
status: active
---

# MCID Scene Pairs 数据来源与构造方案

主公式：[[metric-causal-information-defect-core-formula]]

设备计划：[[mcid-project-equipment-and-roadmap]]

## 结论

不存在现成的 “MCID scene pairs” 数据集。我们不需要从零采集数据，但需要从现有数据集中 **派生/构造 pairs**。

准确说：

> 原始场景、视频、3D 状态、物理事件可以来自已有数据集；但“semantic-neighbor / metric-causal-divergent pairs” 这个配对关系要我们自己定义和挖掘。

这是好事。因为 pair 构造本身就是论文贡献的一部分。

## 什么才是 MCID pair

一对样本 $(i,j)$ 要满足：

1. 语义相近：

$$
\operatorname{sim}_{\text{sem}}(i,j)>\tau_{\text{sem}}
$$

2. token 表示相近：

$$
\|Z_i-Z_j\|_2<\tau_Z
$$

3. 三维因果后果不同：

$$
D_{\text{MC}}^u(i,j)
=
d_{\mathcal{Y}}
\left(
Y_u(S_i),Y_u(S_j)
\right)
>\delta_{\text{MC}}.
$$

这就是：

> 看起来/说起来差不多，但真实三维后果不同。

例如：

- 两张图都可描述为 “cup on table near phone”，但一个手会撞到手机，一个不会；
- 两个视频都可描述为 “ball rolling toward blocks”，但一个会碰撞，一个不会；
- 两个室内场景都可描述为 “path between chair and table”，但一个机器人能通过，一个不能；
- 两个多视角视频都是同一个物体绕拍，但一个遮挡后身份保持，一个重现时几何/身份漂移。

## 推荐数据源分级

### Tier 1：最适合 Phase 0

#### 1. Kubric / MOVi

用途：

- 合成多物体视频；
- 物体分割、depth、3D bounding box、camera 等信息完整；
- 可自动提取遮挡、接触、轨迹、layout drift。

优点：

- 最适合自动构造 500-1000 pairs；
- 语义简单，metric-causal label 干净；
- 可扩展到自己再渲染。

缺点：

- 视觉偏合成；
- 不够接近真实视频生成场景。

MCID pair 类型：

- 相同 object categories，不同 collision outcome；
- 相同 coarse layout，不同 gap/contact；
- 相同视觉语义，不同遮挡后重现轨迹。

#### 2. CLEVRER / CLEVRER-Humans

用途：

- 碰撞事件；
- predictive / counterfactual / explanatory questions；
- 适合 action-conditioned causal outcome。

优点：

- 和 MCID 的 “未来三维后果” 非常贴；
- 已经有 causal / counterfactual 任务。

缺点：

- 视觉过于简单；
- metric state 不如 Kubric/MOVi 方便。

MCID pair 类型：

- 描述相近但碰撞结果不同；
- 预测问题答案不同；
- counterfactual outcome 不同。

#### 3. Physion

用途：

- realistic physical prediction；
- rolling、sliding、falling、colliding、support、contain、attach 等事件；
- 直接预测 upcoming object contact。

优点：

- 比 CLEVRER 更接近真实物理直觉；
- 与 “action/physical future” 非常吻合。

缺点：

- 场景数量比合成生成少；
- 需要适配其任务标签。

MCID pair 类型：

- 视觉/语义相似但是否接触不同；
- 支撑/掉落/碰撞 outcome 不同；
- 物理 future 不同。

#### 4. AI2-THOR / ManipulaTHOR / ProcTHOR

用途：

- 家居场景；
- RGB-D、object metadata、agent action；
- 适合 passability、reachability、pick/place、collision、object relation。

优点：

- 可以主动构造 counterfactual scene；
- 与 Physical AI/robot action 贴合；
- 不需要真实机器人。

缺点：

- 需要写模拟器脚本；
- 图像真实感不如真实视频。

MCID pair 类型：

- 同一语义布局，不同 gap width；
- 同一 pick action，不同 collision/reachability；
- 同一房间描述，不同路径可通行性。

### Tier 2：真实 3D 数据，适合增强可信度

#### 5. ScanNet

用途：

- RGB-D video；
- camera poses；
- surface reconstruction；
- instance-level semantic segmentation。

优点：

- 真实室内场景；
- 2.5M views / 1500+ scans 量足够；
- 可构造真实 metric distance/gap/layout pairs。

缺点：

- 静态为主；
- 没有 action outcome；
- 数据使用要走申请协议。

MCID pair 类型：

- 同类 room/object relation，但 gap/distance 不同；
- 相似视觉语义，不同 passability；
- 多视角下同一物体遮挡/重现。

#### 6. ARKitScenes

用途：

- iPhone/iPad LiDAR RGB-D；
- high-res depth；
- 3D oriented bounding boxes for furniture。

优点：

- 真实移动设备采集，更接近用户视频；
- 室内家具尺度、3D bbox 对 gap/passability 有用。

缺点：

- 静态居多；
- 需要自己构建 QA/outcome labels。

MCID pair 类型：

- 相似 room layout，不同家具间距；
- doorway / path / table-chair gap；
- camera viewpoint 变化下的 metric relation。

#### 7. CO3D

用途：

- object-centric multi-view images；
- camera poses；
- point clouds；
- 50 MS-COCO categories。

优点：

- 真实物体多视角；
- 适合 object permanence / view consistency。

缺点：

- 多为单物体/物体中心；
- 不适合接触、碰撞、action。

MCID pair 类型：

- 同类物体，不同 3D shape/pose；
- 遮挡或视角变化下 identity/geometric consistency。

### Tier 3：后续扩展，适合 action / robot

#### 8. RoboCasa / RoboCasa365

用途：

- kitchen manipulation；
- everyday tasks；
- human + synthetic demonstrations。

优点：

- 直接对应 action outcome；
- RoboCasa365 有 365 tasks、2500 environments、600+ hours human demos、1600+ hours synthetic demos。

缺点：

- 系统较重；
- Phase 0 不必先用。

#### 9. BEHAVIOR / OmniGibson

用途：

- household activities；
- long-horizon mobile manipulation；
- interactive scenes。

优点：

- 1000 household activities；
- 适合 Physical AI 长程因果。

缺点：

- 环境复杂，工程成本较高。

#### 10. HSSD / Habitat / ReplicaCAD

用途：

- navigation；
- object-goal；
- indoor 3D scene realism。

优点：

- 有 3D scenes；
- 可做 passability / view / layout pairs。

缺点：

- 更偏导航，不是接触物理。

## 我建议的 Phase 0 数据组合

不要一开始用太多数据源。Phase 0 只需要证明 MCID gap 存在。

推荐组合：

| 类别 | 数据源 | pairs 数 | 目标 |
|---|---:|---:|---|
| collision/contact | CLEVRER + Physion | 200-300 | 未来接触/碰撞 outcome |
| occlusion/reappearance | Kubric/MOVi | 200-300 | object permanence / trajectory |
| metric gap/passability | AI2-THOR 或 ScanNet/ARKitScenes | 200-300 | path / gap / reachability |
| multi-view identity/layout | CO3D 或 ScanNet/ARKitScenes | 100-200 | view consistency |

总量：700-1100 pairs。

最低可行版：

| 类别 | 数据源 | pairs 数 |
|---|---:|---:|
| collision/contact | CLEVRER / Physion | 250 |
| occlusion/layout | Kubric/MOVi | 250 |
| metric gap | ScanNet / ARKitScenes | 250 |

总量：750 pairs。

## Pair mining 算法

### Step 1：统一 scene record

每个样本统一成：

```json
{
  "id": "...",
  "source": "kubric|clevrer|physion|scannet|ai2thor",
  "rgb_or_video": "...",
  "objects": [
    {"category": "cup", "bbox2d": [], "bbox3d": [], "pose": [], "track": []}
  ],
  "camera": {"K": [], "E_t": []},
  "depth": "...",
  "events": ["contact", "occlusion", "fall", "collision"],
  "semantic_signature": "...",
  "outcome_vector": []
}
```

### Step 2：定义 semantic signature

粗语义签名：

$$
\sigma(i)=
\{\text{object categories},\text{coarse relations},\text{action phrase}\}.
$$

例如：

```text
cup/table/phone + on/near + reach/pick
ball/block + rolling toward + collision prediction
chair/table + between/path + passability
```

### Step 3：定义 outcome vector

不同任务用不同 $Y_u$：

```text
contact: [will_contact, contact_time, contact_pair]
collision: [will_collide, collision_time, collision_impulse_proxy]
gap: [gap_width, agent_radius_passable]
occlusion: [is_occluded, reappear_same_identity, reappear_position_error]
layout: [3D_relation_graph]
```

### Step 4：先按语义筛，再按三维差异筛

保留：

$$
\operatorname{sim}_{\text{sem}}(i,j)>\tau_{\text{sem}}
$$

且：

$$
D_{\text{MC}}^u(i,j)>\delta_{\text{MC}}.
$$

### Step 5：再检查 token-neighbor

抽 frozen model token：

$$
Z_i=T_{\theta}^{0}(I_i).
$$

保留 token 相近：

$$
\|Z_i-Z_j\|<\tau_Z.
$$

如果 token 不相近，这对样本不能证明 token aliasing。

### Step 6：人工验收小样本

Phase 0 至少人工看 100 对：

- 语义是否真的相似；
- 三维后果是否真的不同；
- 是否存在 label 噪声；
- 是否太像 synthetic trick。

## 是否必须自己构造？

答案分三层：

### 不必自己采集

原始图像/视频/3D 状态不用自己拍，已有数据够。

### 必须自己配对

MCID 的核心不是单个样本，而是：

> token-neighbor but metric-causal divergent.

这个 pairing 基本没有现成数据集直接提供。

### 最好自己补一部分 counterfactual

为了让审稿人信服，应该用模拟器生成一部分 controlled pairs：

- 只移动一个物体 5cm；
- 只改变 gap width；
- 只改变接触角度；
- 只改变遮挡物位置；
- 语义 caption 保持不变。

这部分最好用 Kubric / AI2-THOR / ManipulaTHOR 做。

## 最推荐的启动方案

第一周不要下载十几个大数据集。先这样：

1. Kubric/MOVi：100-200 pairs。
2. CLEVRER 或 Physion：100-200 pairs。
3. ScanNet 或 ARKitScenes：100-200 pairs。
4. AI2-THOR 自生成：100-200 pairs。

总计 400-800 pairs。够做 Phase 0。

如果结果成立，再扩到：

- Kubric/MOVi 1000+；
- ScanNet/ARKitScenes 1000+；
- AI2-THOR/ManipulaTHOR 1000+；
- RoboCasa/BEHAVIOR 后续加入 action-heavy tasks。

## 风险

### 风险 1：合成数据太简单

解决：

- Phase 0 用合成证明概念；
- Phase 1 加 ScanNet/ARKitScenes/CO3D；
- 论文中分 synthetic-controlled 和 real-derived 两个 split。

### 风险 2：pair 的语义相似性不够

解决：

- 用 caption 模板 + CLIP text similarity；
- 用 VLM 生成 coarse description；
- 只保留 semantic signature 相同的 pairs。

### 风险 3：metric-causal label 噪声

解决：

- 合成数据用真实 3D state；
- 真实数据只做 static metric/gap/view consistency；
- action/contact 类先用 CLEVRER/Physion/AI2-THOR。

### 风险 4：token-neighbor 不成立

解决：

- 不预设 pair；
- 先生成候选池，再用 frozen embedding 近邻检索；
- 从近邻中筛 $D_{\text{MC}}$ 高的 pairs。

## 最终判断

500-1000 对 pairs 完全可行，但方式是：

> **已有数据集 + 自己派生配对 + 少量模拟器 counterfactual 补齐。**

不要纯手工构造，也不要指望现成数据集直接给出 MCID pair。  
真正的论文贡献之一，就是把已有 3D/physical/video datasets 重组为一个 metric-causal aliasing benchmark。
