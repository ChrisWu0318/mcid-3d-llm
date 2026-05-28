---
title: "MCID Idea 严格校验 Prompt v1"
aliases:
  - "MCID strict review prompt"
  - "MCID 客观批判 prompt"
created: 2026-05-28
updated: 2026-05-28
type: review-prompt
tags: [review, prompt, paper-idea, mcid, critique, validation]
status: active
---

# MCID Idea 严格校验 Prompt v1

对应 idea 文档：[[mcid-paper-idea-full-description-v1]]

## 使用方式

把下面整段 prompt 复制给一个强模型、领域专家或自己另开一个审查线程。输入时同时附上 `mcid-paper-idea-full-description-v1.md` 的全文。

## Prompt

```text
你是一名非常严格、客观、没有情绪安慰倾向的顶会审稿人和研究顾问。你需要审查一个拟投稿 CVPR/ICCV/NeurIPS/ICLR 的论文 idea。你的任务不是帮作者润色，而是判断这个 idea 是否真的成立，找出目前最不合理、最脆弱、最容易被拒稿的地方。

请严格评估我提供的论文 idea：Metric-Causal Information Defect (MCID) for 3D world understanding / action-relevant video generation。

重要要求：
1. 不要照顾作者情绪。
2. 不要默认这个 idea 是好的。
3. 不要泛泛而谈。
4. 不要只给建议，要先给判决。
5. 如果某个定义、公式、实验或 claim 不严谨，直接指出。
6. 如果这个 idea 只是已有概念的换名，请明确说出它像什么已有方向。
7. 如果缺少关键 baseline、数据、理论假设或可验证路径，请明确指出。
8. 如果你无法判断某点是否成立，不要编造结论，要标记为“需要证据”。

请从以下维度审查。

一、总体判决

请给出：
- 总体 verdict：Strong Reject / Reject / Weak Reject / Borderline / Weak Accept / Accept。
- 目标会议适配度：CVPR、ICCV、NeurIPS、ICLR 中分别给出 1-10 分。
- 你认为这个 idea 当前最像哪类论文：benchmark、theory、method、diagnostic、video generation、3D/VLM、Physical AI，还是四不像。
- 一句话总结：如果你是 Area Chair，你会怎么描述这篇工作的主要问题。

二、核心新意审查

审查 MCID 是否真的新。

请回答：
1. MCID 是否只是 conditional variance、Bayes risk、predictive uncertainty、information bottleneck、causal representation learning、bisimulation metric、contrastive metric learning、successor representation 或 representation probing 的重新包装？
2. 如果是，请指出最接近的已有数学对象是什么。
3. MCID 相比已有对象新增了什么不可替代的东西？
4. “metric-causal” 这个词是否只是包装？它是否有清晰可操作定义？
5. 如果删掉 MCID 这个名字，只保留公式，论文贡献是否还成立？
6. 这个 idea 是否能形成一个审稿人能记住的新概念？

请给出：
- Novelty score: 1-10。
- Novelty failure modes: 至少列 5 条。
- 最强的 novelty 修正建议。

三、数学定义审查

逐条检查以下公式是否严谨。

1. Metric-causal sufficiency:

Y_u(S) ⟂ S | Z,u

请判断：
- 这个条件是否过强？
- 是否可验证？
- 如果 S 本身不可观测，这个条件如何实证估计？
- u 是 intervention 还是普通 conditioning？如果不是因果干预，使用 causal 是否过度？

2. MCID:

MCID(Tθ) = sup_u E_z [ Var_dY(Y_u | Tθ(I)=z,u) ]

请判断：
- sup over u 是否可计算？
- 条件事件 Tθ(I)=z 在连续空间中是否需要 kernel/regular conditional distribution？
- Frechet variance 在混合离散/连续 outcome 空间里是否定义清楚？
- d_Y 的权重 w_i 是否会引入人为调参，导致结果可操控？
- 如果 outcome 维度很多，MCID 是否会退化为任意距离工程？

3. 经验 MCID:

MCID_hat = sum Kτ(i,j)[D_MC^u(i,j)]² / (2 sum Kτ(i,j))

请判断：
- 这个估计量是否无偏/一致？
- 它是否只是局部 pairwise dispersion？
- tau 如何选择？
- token embedding 的尺度和归一化如何影响结果？
- 这个估计是否会被 hard negative mining 选择偏差放大？
- 需要多少样本才能稳定估计？

4. Bayes risk proposition:

R_u(f∘Tθ) ≥ MCID_u(Tθ)

请判断：
- 这个命题是不是几乎由条件方差定义直接推出，因此理论贡献偏弱？
- 是否需要把它包装成 theorem？
- 若 d_Y 不是平方欧氏距离，Frechet mean 的存在唯一性是否需要假设？
- 如果 predictor 可以访问原始图像而不只访问 Z，这个下界是否失效？

5. Fano bound:

Pe ≥ (H(Y_u|Z,u)-1)/log|Y|

请判断：
- 这个 bound 是否太松？
- 对二分类/多标签/结构化事件是否合适？
- 是否真的能带来实证 insight？

请输出：
- 数学严谨性 score: 1-10。
- 最致命的数学漏洞 top 5。
- 每个漏洞应该如何修补。

四、数据构造审查

论文计划构造 semantic-neighbor / token-neighbor / metric-causal-divergent pairs：

sim_sem(i,j) > tau_sem
||Z_i-Z_j|| < tau_Z
D_MC^u(i,j) > delta_MC

请审查：
1. 这种 pair 是否真的能证明 token representation 的 3D 缺陷？
2. semantic similarity 如何定义才不会循环论证？
3. token-neighbor 是否依赖某个特定模型？如果换模型，pairs 是否还成立？
4. D_MC 的 label 从 Kubric/CLEVRER/Physion/AI2-THOR/ScanNet/ARKitScenes 派生是否可靠？
5. 合成数据是否会导致结论只对 toy world 成立？
6. 真实数据缺少 action outcome 时，如何避免把任务降级为静态 3D QA？
7. 人工验收 100 对是否足够？
8. 500-1000 pairs 是否足以支撑顶会 claim？

请输出：
- Dataset validity score: 1-10。
- 最高风险的数据偏差。
- 必须增加的 control split。
- 必须报告的人工标注一致性指标。

五、方法架构审查

论文提出：
- frozen token encoder Z；
- metric-causal state extractor S_hat；
- metric-causal embedding M；
- metric-causal attention；
- world operator Phi；
- outcome readout。

请审查：
1. 架构是否过于庞杂？
2. 哪个模块是真正必要的，哪个像堆料？
3. 如果只做 MCID benchmark，不做 world operator，论文是否还成立？
4. 如果加 world operator，是否变成另一个不完整的视频/物理世界模型？
5. metric-causal attention 是否只是 relative position bias / geometry-aware attention 的变体？
6. bi-Lipschitz loss 是否真的防止 collapse？
7. L_dist 是否会把 outcome label 泄漏进 representation，导致评价不公平？
8. 如果 depth/pose/tracks 来自外部专家模型，贡献到底属于谁？

请输出：
- Method clarity score: 1-10。
- 需要砍掉的模块。
- 最小可行方法版本。
- 一个最能证明方法有效的 killer experiment。

六、实验闭环审查

论文声称需要三个闭环：
1. MCID 高的 token-neighbor pairs 更容易发生 3D/action failure。
2. metric-causal representation 能降低 MCID。
3. 降低 MCID 能带来 action-relevant 3D reasoning 或 video consistency 提升。

请审查：
1. 每个闭环是否有明确因果关系？
2. 是否可能只是 correlation 而非 causation？
3. 需要哪些 ablation 才能证明不是 depth、pose 或数据标签本身带来的提升？
4. 必须比较哪些 baseline？
5. 哪些结果如果失败，整篇论文应该直接 No-Go？

必须包含这些 baseline 的审查：
- RGB-only token。
- depth-as-token。
- depth positional encoding。
- geometry-aware attention / relative position bias。
- SAGE-style consistency。
- GeoFlow/World-R1-style reward。
- 2D keyframe cache / entity cache。
- oracle 3D state。

请输出：
- Experimental closure score: 1-10。
- 必须跑的 ablation list。
- No-Go criteria。
- 如果资源有限，最小实验矩阵是什么。

七、顶会可接受性审查

请判断：
1. 这篇论文更像哪个会议？
2. 对 CVPR/ICCV 来说，视觉实验是否够？
3. 对 NeurIPS/ICLR 来说，理论是否够？
4. 如果只做 500-1000 pairs，是否会被认为规模不足？
5. 如果只做 benchmark + representation head，是否缺方法贡献？
6. 如果加 video generation LoRA，是否资源和变量太多导致不可控？

请输出：
- CVPR/ICCV rejection reasons。
- NeurIPS/ICLR rejection reasons。
- 最可能被 reviewer 攻击的 10 句话。
- 应该删除或降调的 overclaims。

八、最终建议

最后请给出非常具体的建议：

1. 这个 idea 当前是否值得继续？
2. 如果继续，应该收缩成什么版本？
3. 最小 2 周验证实验是什么？
4. 最小 8 周 paper skeleton 是什么？
5. 哪些 claim 暂时不能写？
6. 哪些公式应该保留，哪些公式应该移到 appendix，哪些公式应该删除？
7. 你会如何重新命名这篇论文，使其更诚实、更容易被接受？

输出格式必须如下：

# Verdict

# Fatal Flaws

# Math Audit

# Novelty Audit

# Dataset Audit

# Method Audit

# Experiment Audit

# Conference Fit

# Required Fixes

# Minimal Viable Paper

# No-Go Tests

# Final Recommendation

请保持严格、具体、冷静。不要安慰作者。不要写“这个想法很有潜力”之类的空话，除非你已经明确说明它在哪些条件下才有潜力。
```

## 期待的校验结果

理想情况下，这个 prompt 应该逼出以下几类反馈：

1. MCID 是否只是已有 conditional variance / metric learning 的换名。
2. $Y_u$、$d_\mathcal{Y}$、$u$ 的定义是否过宽。
3. pair 构造是否存在选择偏差。
4. MCID 与 failure rate 的相关性是否足够支撑因果 claim。
5. 是否应该把论文收缩成 benchmark + diagnostic，而不是 full world model。
6. 最小可行实验矩阵是什么。

如果校验结果认为 idea 不成立，优先修正：

1. MCID 定义；
2. pair 构造；
3. 最小实验闭环；
4. novelty framing。
