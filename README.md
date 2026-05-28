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

- `notes/paper/mcid-paper-idea-full-description-v1.md`
- `notes/paper/mcid-idea-strict-review-prompt-v1.md`
- `notes/paper/metric-causal-information-defect-core-formula.md`
- `notes/experiments/mcid-scene-pair-data-sourcing.md`
- `notes/experiments/mcid-project-equipment-and-roadmap.md`

## Research Gate

The project should not be treated as valid until it passes three checks:

1. MCID identifies failures that strong token or depth-token baselines cannot already explain.
2. Reducing empirical MCID improves action-relevant 3D/video outcomes, not only a proxy metric.
3. The method beats simpler geometry-aware baselines under the same data and compute budget.
