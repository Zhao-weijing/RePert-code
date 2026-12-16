# RePert revision — reproducibility guide

The revision adds matched prediction controls, evaluation on distinct structures, expression and morphology analyses, external and genetic comparisons, and repeat-level diagnostics. The original implementation is retained at the repository root. Start here to reproduce the revised results.

**Figure 5.** IMR + residual identifies the original single-regressor branch. Historical CFRA labels in the source files refer to that arm. The profile-calibrated ReCA and task-calibrated ReCA experiments are separate. The 12 matched improvements in ΔPCC compare decomposition with direct supervision within each estimator and replicate count. The stricter structural comparison uses Table S12.

## CPU reproduction

See [how to obtain the two data attachments](DATA_ACCESS.md). Before installing dependencies, run `python -B revision/reproduce.py --check-data` to verify the software and both ZIPs.

Use Python 3.12 in a fresh virtual environment. Extract the software and place the two **unmodified** files Supplementary Data 1.zip and Supplementary Data 2.zip next to the repository directory. The script checks their exact SHA-256 values and extracts them into a new output directory. From the repository root run

    python -m pip install -r revision/requirements.txt
    python -B revision/reproduce.py

If the data are elsewhere, supply --data followed by their directory. Use --out with a new location outside the repository on subsequent runs. An optional --no-plots flag skips PDF rendering. To verify the software inventory alone use --verify-only. Keep Python assertions enabled. A complete Windows dependency snapshot is provided in requirements-win-py312.txt. Use Arial for the matching figure layout. Rendering can differ with font availability and platform. No server or network is needed after installing packages and obtaining both archives. Allow about 1 GB of free working space.

The default output is the sibling directory replay. Open report.json for numerical completion and per-figure pixel checks. Commands stop on numerical failures. See logs/ for each step. Rendering differences appear as false under same_pixels, separately from the numerical result. Published PDF metadata are excluded from image comparisons.

| Result | Inputs and calculation | Output or source |
|---|---|---|
| Original demonstration | Fit the small synthetic example and check the original implementation files | example/outputs |
| Figs. 2–5, S1–S6 | Rebuild unit summaries, redraw Figs. 4–5 and S5–S6, and adapt the original vector panels for Figs. 2–3 and S1–S4 | plots/output/figure*.pdf |
| Fig. 1 | Copy the authors’ schematic without alteration | plots/output/figure1.pdf |
| Fig. 4 | Recompute morphology measures from three saved sets of profile estimates | morphology/ |
| Table 1, S1–S6 | Original display transcriptions and source records | analysis/Additional_Data/Tables |
| S7–S14 | Audit point estimates and generate tabular rows from source data. Re-select weights from validation records with 10,000 paired bootstrap samples | analysis/Tables_S7-S16.tex, logs/select_weights.txt |
| S15 | Check saved run averages, checkpoint identities, stopping times and squared-error decomposition | logs/verify_results.txt |
| S16 | Recalculate equal-drug and equal-cell-line means, paired bootstrap intervals and plate exclusions from 441 arm-condition rows | logs/check_s16.txt |

The LaTeX file contains tabular material for S7–S16, without the surrounding article prose. It uses booktabs. typeset_rows.txt is an independent comparison target extracted from the clean supplement. The S7–S14 functions in si_tables.py also contain historical explanatory text, which the renderer omits. The tables use the current manuscript’s numerical records. Some intervals and figure elements come from archived summaries or artwork. See [figure instructions](plots/README.md) for panel provenance.

## Fitting and checkpoint replay

See [TRAINING.md](TRAINING.md) for the experimental inputs and Linux commands, [MODEL_CARD.md](MODEL_CARD.md) for scope, and [DATA_SOURCES.md](DATA_SOURCES.md) for attribution. The CPU procedure verifies results from saved records. It does not train all models. The genetic example includes the necessary aggregate inputs. The optional S15 model replay requires the original frozen BBBC047 data and checkpoints, and the S16 fitting workflow requires external count data. Large training caches, model checkpoints and raw screens are excluded from this distribution.

Base repository commit 66ddfda6263a650c983fce1adffb6962de35687d. Root README files retain the historical descriptions below a revision notice. The two software inventories exclude Markdown files. The separate metadata/DOCUMENTS.csv records their hashes. See [maintenance instructions](MAINTENANCE.md) for strict packaging checks. The original licence and the upstream chemCPA licence are preserved. Data and third-party materials retain their source terms.
