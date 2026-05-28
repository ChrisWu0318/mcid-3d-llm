# MCID 3D LLM Research

This repository tracks the research notes, experiment plans, and code for the MCID direction:

> Large multimodal models may fail at 3D world understanding because token-level semantic representations are not sufficient for metric-causal state and action-relevant physical outcomes.

## Structure

- `notes/`: Obsidian-compatible research notes, paper drafts, literature maps, and review prompts.
- `experiments/`: experiment logs, protocols, and reproducible run records.
- `src/`: project code for data construction, metrics, probing, and model experiments.
- `data/`: dataset instructions and lightweight manifests only. Large data should stay out of git.
- `outputs/`: generated artifacts, figures, and model outputs. Large outputs should stay out of git.

## Current Core Documents

- `notes/paper/acps-mcid-revised-paper-idea-v2.md`
- `notes/paper/mcid-review-response-and-decision-v1.md`
- `notes/reviews/mcid-strict-review-result-v1.md`
- `notes/paper/mcid-paper-idea-full-description-v1.md`
- `notes/paper/mcid-idea-strict-review-prompt-v1.md`
- `notes/paper/metric-causal-information-defect-core-formula.md`
- `notes/experiments/mcid-scene-pair-data-sourcing.md`
- `notes/experiments/mcid-project-equipment-and-roadmap.md`

## Research Gate

The project should not be treated as valid until it passes three checks:

1. ACPS identifies failures that strong token, PVI, depth-probe, and geometry-aware baselines cannot already explain.
2. Reducing empirical ACPS improves action-relevant 3D outcomes under held-out evaluation, not only a proxy metric.
3. The method beats simpler depth/geometry baselines under the same data and compute budget.
