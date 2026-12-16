# RePert v1.1.0

This version accompanies the revised study *Learning reproducible cellular perturbation responses from limited independent measurements*.

## What the revision adds

- Figure 5 compares direct supervision with component-plus-residual prediction at matched replicate counts. The original prediction arm is labelled IMR + residual. The profile-calibrated and task-calibrated ReCA results are reported separately.
- The revision includes structural generalization controls, morphology measures, gene expression analyses, genetic perturbation comparisons and diagnostics for Tables S14–S16.
- The CPU workflow checks the original example, reconstructs numerical summaries from saved records and compares the rendered figures with reference images. It records numerical and rendering results separately in `report.json`.

## Getting started

Use Python 3.12. From the repository root, run `python -B revision/reproduce.py --verify-only` to check the software alone. For the full CPU workflow, obtain both [supplementary data files](revision/DATA_ACCESS.md) and follow the [reproduction guide](revision/README.md). The [Chinese guide](revision/README_zh-CN.md) includes Windows commands.

The software archive excludes the two data attachments, raw screens and large checkpoints. See the [training guide](revision/TRAINING.md) for additional inputs needed to fit models or replay checkpoints. The [figure guide](revision/plots/README.md) identifies the panels that use archived artwork.
