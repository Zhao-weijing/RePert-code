# BBBC047 frozen-branch diagnostic

This retrospective analysis uses the existing Figure 5 split, the four estimates in the first panel of Table S11 and the eligibility rule of Table S12. ReCA means profile calibration throughout. The task-calibrated mixture is outside this comparison. No test outcomes were used for fitting, selection or calibration.

## Results

- results.csv contains matched estimates with pointwise percentile intervals. seeds.csv contains each training run before averaging. The seeds label runs and do not imply identical initializations across supervision schemes.
- check.csv contains the maximum absolute differences from the archived identifier-level scores by run. epochs.csv records the original zero-based best_epoch and the checkpoint and target digests. Add 1 for the training epoch.
- Use python verify_results.py to check summary consistency without a GPU.

The all and overlap samples use equal identifier weights for unswapped comparisons. Overlap means that development data contain the identical fingerprint and control pair. S12 excludes both fingerprint matches and connectivity matches to development and requires an eligible same-dose, same-plate-set donor. S12 and all swap comparisons weight connectivity groups equally. These subsets do not partition the test set. We average donors per query and predictions' scores across the five runs, then average queries within groups. Intervals use 10,000 paired resamples of the indicated units conditional on the trained models and fixed donor sets. They are omitted below 30 units. The comparisons share data.

For mean, compare the intact sum with the same first branch plus the feature-wise training residual mean. Direct and raw compare the sum with independently trained two-network averages for the estimated and measured targets, respectively. delta_pcc_gain is intact minus comparator. rmse_drop and mse_drop are comparator minus intact. RMSE is averaged after taking the square root for each identifier and run. For prediction change d from baseline a and measured response y, alignment is twice the feature mean of (y-a)d and energy is the feature mean of d squared. Their difference equals the MSE reduction. The identity does not apply to correlation or mean RMSE.

For swaps, the comparator changes one input to the residual branch alone. The component prediction, other input and evaluation target remain fixed. Fingerprint donors are selected from up to 32 other connectivity groups' observations at the same dose and identical selected plate set under the S12 ordering, excluding identical fingerprints. control_within further requires a different control profile. In S12 only 9, 1 and 4 groups qualify. As a sensitivity analysis control_across uses up to 32 same-dose donors with a different plate set, connectivity, fingerprint and control. A different set can share plates. Donors come from the test pool and need not pass the unseen-query filter. Different input changes have different magnitudes and support. Effects cannot be interpreted as causal fractions or biological residual labels.

## Replay

The aggregate checks above need only NumPy and pandas. Replaying individual networks additionally requires the original BBBC047 frozen archive and the symmetric attribution checkpoint directory, which are not included here. Use a trusted copy of the archived models in the original Python environment with PyTorch, CUDA, RDKit, h5py, NumPy, SciPy, scikit-learn and pandas. The reference run used PyTorch 2.3.0a0+6ddf5cf85e.nv24.04 and RDKit 2023.09.6. Use a new empty output directory. Set DIAG to this directory of scripts and ROOT to the parent of frozen, code and results_symmetric_20261126.

    export PYTHONPATH="$DIAG:$DIAG/modules:$PYTHONPATH"
    for k in 2 3 4
    do
      python -B "$DIAG/replay.py" "$ROOT" "$k" || exit 1
    done
    python -B "$DIAG/verify_results.py" .

The replay uses strict_fig5.py for the original donor ordering and modules/ for the archived helper code with a relative project path. Only inference is called. design.md records the analysis plan before replay. The within-set control check yielded very limited variation, so both within-set estimates and the different-set sensitivity check are included.
