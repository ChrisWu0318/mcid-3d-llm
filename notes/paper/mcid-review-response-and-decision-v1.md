---
title: "MCID Strict Review Response and Decision v1"
aliases:
  - "MCID review response"
  - "MCID 评审反馈处理"
created: 2026-05-28
updated: 2026-05-28
type: review-response
status: active
tags: [review-response, mcid, acps, paper-idea, decision]
review_result: "[[mcid-strict-review-result-v1]]"
revised_idea: "[[acps-mcid-revised-paper-idea-v2]]"
---

# MCID Strict Review Response and Decision v1

## 总体判断

我认同这份 strict review 的大部分结论。旧版 MCID 如果以“新理论 + world operator + 视频生成”为主线，很容易被拒。核心问题不是公式写得不够，而是 claim 的地基不够新，且估计量、数据构造和因果语言都存在可被一击打穿的漏洞。

但我不认同“方向没有价值”。可成立的版本是一个更窄的诊断型 paper：

> Action-conditioned predictive-sufficiency diagnostic for structured 3D outcomes.

也就是从“我发明了新理论量”改成“我把已有 representation difficulty / conditional risk / behavior metric 的思想落到 3D action outcome 上，并构造一个更干净的 diagnostic benchmark 和失败预测闭环”。

## 我接受的批评

### 1. Proposition 1 不是新定理

旧版把

$$
\inf_f
\mathbb{E}
\left[
d(f(Z,u),Y_u)^2
\right]
=
\mathbb{E}
\operatorname{Var}(Y_u\mid Z,u)
$$

当成核心理论贡献，这是不成立的。它只是平方损失下的条件风险恒等式。v2 会把它降级为 definition/remark，不再作为主贡献。

### 2. 经验估计量不一致

review 指出的点是硬伤。旧版使用：

$$
\frac{1}{2}
\mathbb{E}
\left[
d(Y_i,Y_j)^2
\right]
$$

去估计条件 Fréchet 方差。但若 $d^2$ 不是 Hilbert 空间中的平方距离，这个 pairwise identity 不保证成立。

v2 修正为：

$$
\phi:\mathcal{Y}\rightarrow\mathcal{H},
$$

并只使用：

$$
d_\phi(Y_i,Y_j)^2
=
\|\phi(Y_i)-\phi(Y_j)\|_{\mathcal{H}}^2.
$$

这样有：

$$
\operatorname{Var}_{\mathcal{H}}(Y)
=
\frac{1}{2}
\mathbb{E}
\|\phi(Y)-\phi(Y')\|_{\mathcal{H}}^2.
$$

这是必须修的数学地基。

### 3. $Z$ 不是完整模型的信息瓶颈

旧版说“任何下游预测器都存在不可消除误差”，这句话过强。v2 只对固定 readout family 成立：

$$
\hat Y=f(Z_\theta,u), \quad f\in\mathcal{F}.
$$

如果完整模型还能访问 pixel、early token、external depth tool，则 ACPS-Gap 不能自动作为下界。

### 4. causal 语言过强

没有 do-intervention 就不能叫 causal。v2 主名改成 action-conditioned predictive sufficiency。只有 synthetic/randomized action split 可以写：

$$
Y_u=\eta(\Phi(S,\operatorname{do}(u),\epsilon)).
$$

真实数据上只写 predictive，不写 causal。

### 5. world operator 应该砍掉

review 对这一点是对的。world operator 会把论文拖进 video/world-model 赛道，而我们现在没有足够实验规模和新方法护城河。v2 主 paper 删除 world operator，只保留诊断和轻量干预。

## 我保留的反驳

### 1. 不是“完全换名”

如果旧版继续说 MCID 是全新理论量，那确实像换名。但 v2 的贡献不是新数学对象，而是以下组合：

1. structured 3D outcome embedding；
2. action-conditioned failure setting；
3. oracle-state risk subtraction；
4. decoupled semantic-near/outcome-far benchmark；
5. cross-backbone failure prediction；
6. depth-confound-controlled intervention。

这不是纯理论 novelty，而是 diagnostic novelty。顶会能不能收，取决于实验是否强于 PVI、depth-probe-error 和 bisimulation-style baselines。

### 2. causal 可以局部保留，但不能当总标题

在 CLEVRER/Physion/Kubric/AI2-THOR 这类能控制 action、camera 或 initial state 的 split 中，可以讨论 interventional outcome。在真实数据或普通视频中，必须叫 predictive outcome。

### 3. 500 至 1000 pairs 可以做 pilot，但不能做最终 paper

review 说规模小是对的。我的修正是：

- 300 pairs：两周 No-Go；
- 2k 至 5k pairs：最小投稿版；
- 真实 split + synthetic split 分开报告；
- 每个 key claim 都需要 bootstrap CI。

## 最终决策

采用 review 的收缩建议，原方案进入 v2：

[[acps-mcid-revised-paper-idea-v2]]

旧版文档保留为历史版本，不直接删除：

[[mcid-paper-idea-full-description-v1]]

下一步不应该继续写大理论，而应该做三件事：

1. 构造 300 个解耦 pair；
2. 实现 ACPS estimator、PVI baseline、depth-probe-error baseline；
3. 跑 T1 至 T3 No-Go tests。

