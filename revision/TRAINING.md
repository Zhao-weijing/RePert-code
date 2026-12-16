# Analysis workflows and inputs

## What the package reproduces

The top-level checks work from the reported numerical records and require no fitted models. The original synthetic example fits a small estimator. The morphology example starts from saved profile estimates. The genetic example fits and scores predictors from aggregate measurements. The remaining directories document the study workflows for users with the required assay arrays, feature matrices, split locks and, for exact replays, historical intermediate files. The two data archives alone do not contain the complete training cache or the trained checkpoint collection. Individual cached files are identified in the scripts by name and, where required, by digest. The repository root includes additional input specifications in docs and analysis.

## Environments

The analysis runs used Python 3.10.12, NumPy 1.24.4, pandas 1.5.3, SciPy 1.12.0, PyTorch 2.3.0a0+6ddf5cf85e.nv24.04 on an NVIDIA H100, h5py 3.11.0 and RDKit 2023.09.6. The PyTorch version records a vendor build. It is not a PyPI requirement. Use a compatible CUDA environment for the fitting routines. Additional dependencies include requests, urllib3 and pyarrow for data access, R with Matrix for the optional extraction from the Perturb-seq RDS records, and the dependencies listed in requirements-analysis.txt for the original upstream code. Use the separate CPU environment in README.md for result verification. Random seeds and ordering constraints are retained in the scripts. Device, BLAS and package versions can affect numerical tie breaking.

## Morphology

In revision/workflows/morphology, views.npz contains LINCS raw and estimated profiles, reference profiles, acquisition indices, rotation, compound and dose for seeds 3407, 42 and 2025. The keys imr, lso, imceb and cfra identify single IMR, aggregated-target IMR, EB and ReCA, respectively. Each seed has 3,486 views from 291 compounds. features.csv maps features to groups. fit_scale.npz supplies training medians and robust scales for the dominant-feature comparison. The code shows the exact scale calculation and accepts the historical plate array with --cp if available. It checks the selected input and reference indices and re-evaluates the archived Raw and ReCA comparisons in history.csv. The replay produces morphology_compounds.csv, morphology_paired.csv and audit.json. Optional --gpu uses CUDA for bootstrap matrix multiplication.

## Independent transductions

The directory revision/workflows/genetics/inputs contains the derived pseudobulk counts from Kowalski et al., gene lists, group sizes, a target list, cross-validation folds and a precomputed annotation kernel for the 32 genes. The four count arrays use little-endian float64, 33 rows including the control and one column per transcript in the corresponding gene list. Source terms, changes and attribution are provided in DATA_SOURCES.md. Only aggregate counts are redistributed. Use an independent copy of the inputs for the CUDA example. The commands below are for a Linux shell from revision/workflows/genetics.

    cp -R inputs work
    python -B genetic_prediction.py fit work
    python -B genetic_prediction.py score work
    python -B single_genetic_holdout.py lock work
    python -B single_genetic_holdout.py fit work
    python -B single_genetic_holdout.py score work

Compare per_target.csv and summary.csv under work and work/fixed_holdout with Additional_Data/Genetics and Additional_Data/Genetics/holdout, respectively. The saved protocol checks the exact bytes of the Python script, seed folds and annotation kernel, so preserve line endings. The optional prepare phase rebuilds the target kernel from the exact GO_Biological_Process_2023 library saved as gobp_2023.gmt. The supplied kernel allows the example to run without that download. For extraction from source, extract_cpa.R expects a line-specific RDS file, cell line, LOCKED32.txt and an output directory. The two source lines are K562 and HEK293FT.

## BBBC047 prediction and weight selection

For the CPU selection replay use select_weights.py. It uses only validation records. Candidate IDs specify quarter weights in the order IMR, aggregated-target IMR and EB. At 2R we combine the first two coefficients before comparing candidates. The fixed calibration is stored under profile. At each budget the algorithm averages over identifiers and five seeds (3407, 42, 2025, 1337 and 7331), ranks by validation ΔPCC and uses lexicographic keys to resolve exact ties. The paired bootstrap samples complete rows to preserve dependence. plan_prediction.md and plan_direct.md describe the retrospective scope and comparison. Repeating the procedure can identify a different mixture under a different calibration sample.

The following model-fitting workflow requires the original BBBC047 compound split, the paired HDF5 archive, the crossmodal_cm0 plate arrays and the strict selected-repeat records used in the original analysis. It cannot run from the two score archives alone. Within revision/workflows/prediction the relative path frozen/project replaces the original workstation prefix. The project tree includes the dependency modules for the original predictor. Experiment in run_fig5.py specifies the locations of the assay inputs and split lock. Populate them in a separate working copy of this directory and use a clean results folder. The commands assume Bash with the analysis environment active and an H100 available.

    export FF="$PWD"
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
    mkdir -p code/fig5_attribution_symmetric_20261126
    cp -R support code/fig5_attribution_symmetric_20261126/
    function run_phase () {
        python -B run_fig5.py "$@" --bundle "$FF/frozen" --support "$FF/support" --output "$FF/results_symmetric_20261126"
    }
    run_phase audit
    for b in 2 3 4; do run_phase targets --budget "$b"; done
    for b in 2 3 4; do run_phase fit --budget "$b"; done
    run_phase score
    for b in 2 3 4; do python -B pred_targets.py "$FF" "$b" . all; done
    bash pred_grid.sh
    for b in 2 3 4; do python -B pred_test.py "$FF" "$b" .; done
    bash direct_grid.sh
    for b in 2 3 4; do python -B direct_test.py "$FF" "$b" .; done
    python -B export_validation.py

Each grid launcher partitions fitting across seven workers sharing one H100. The two searches were run separately. Existing matching fits are reused after identity checks. Each search runs 38 candidate and budget combinations at five seeds, including the original profile mixture. training.py contains the training order and optimization settings. The student models use AdamW, batch size 256, learning rate 0.0003, weight decay 0.00001 and at most 40 epochs. Teachers use at most 80 epochs. Scoring checks the validation lock, candidate files and checkpoint digests. strict_fig5.py provides the restricted overlap audit, same-dose and same-plate donors and swapped inputs. run_weights.py and score_weights.py implement the separate interpolation sensitivity. Earlier names in cached files are retained for compatibility. See the Figure 5 correction in README.md.

## Additional workflows

- revision/workflows/original_panels contains the plate audit, refits and rescoring routines for the original cohorts. Use the original archives named by each command and the supporting modules in analysis and revision/workflows/prediction/frozen/project. The data tables specify which panels represent the original assignments. A newly fitted model can differ from an archived checkpoint.
- revision/workflows/expression contains the BBBC047 expression analysis. The prepare.py freeze and fit phases construct the assay inputs and the fit-only arrays. run.sh expects the scripts under code in the experiment root. Fit and calibration precede reference materialization. score.py computes contrasts and hierarchical resamples. For the layout-aware analysis use layout_calibration.py with the experiment root and then plan, folds 0 through 4, freeze and score as separate phases in a new working directory.
- revision/workflows/replicates contains the joint BBBC047 comparison, replicate-count design and VCC technical-partition calculations. Include revision/workflows/expression on PYTHONPATH for the shared training functions. Define the acquisition roles before fitting, then score the frozen assignments. The external metadata scripts include eligibility checks for candidate screens.
- revision/workflows/jump contains cohort locking, quality checks, preprocessing and the formal JUMP analysis. For the original two-route design place the formal scripts in formal_20261127/src under the working root with the official transport arrays and the frozen cohort. The run_route.sh launcher fits each route. score.py requires both frozen routes before evaluating the held-out structures. The paper reports the designated primary route with structures averaged over the indicated replicate subsets. The output tables use the role labels in Supplementary Data 1.

The workflow fragments above document the original fits. See the Article, Supplementary Methods, the model card and the numerical archives for exact cohort sizes, reference roles, outcome definitions and inferential limits.

## Residual diagnostics (S15)

See workflows/diagnostic/README.md. Use PYTHONPATH with the diagnostic and modules directories as described there. The script reads project files from ROOT/frozen/project, attribution support from ROOT/code/fig5_attribution_symmetric_20261126/support and the symmetric training run from ROOT/results_symmetric_20261126. The archived helper code uses a portable project prefix. Supply a trusted local checkpoint collection. The verification step in the CPU example uses the exported CSV records only.

## Matched sci-Plex3 experiment (S16)

The sciplex directory under workflows contains the study implementation, the frozen drug assignments, a gene annotation table, and the pinned [chemCPA model](https://github.com/theislab/chemCPA/blob/43e830eb0958c54e4aa64442c17ec0fed19b3f15/chemCPA/model.py) with its MIT notice. The paths in the plan were made relative while preserving assignments. This changes the file digest. Use the new design and its freeze records together for a fresh run. The raw cell data and trained models are not included.

Use the Linux CUDA environment above. The positional arguments below are a directory of three raw inputs and a **new** experiment directory. Run from the repository root.

    bash revision/workflows/sciplex/from_counts.sh /path/to/raw /path/to/new-run

Supply GSM4150378_sciPlex3_pData.txt.gz and GSM4150378_sciPlex3_A549_MCF7_K562_hashTable_metadata.txt.gz from GEO GSM4150378, plus the scPerturb sci-Plex3 H5AD file named sciplex3.h5ad (MD5 d1f51b9f8de35ca07638132539da9a99). See DATA_SOURCES.md. The launcher constructs the plate split, prepares development cells and trains the three matched arms. It checks the model source digest before closing the training phase. Test preparation follows checkpoint freezing. run.sh uses parallel workers on one GPU. Set the working environment so python3 selects the CUDA interpreter.

To replay only a completed run in a separate directory, make the existing fit, inputs, prepared and targets folders available under a new directory without a results subfolder. The archived design, scoring script and fitted checkpoints must match their recorded digests. Then run

    python -B revision/workflows/sciplex/score.py /path/to/replay-run
    python -B revision/workflows/sciplex/diagnose.py /path/to/replay-run

## Compare model outputs with supplementary records

Run the CPU reproduction first. Use any combination of the three flags below from the repository root. The strict comparison checks numerical columns with absolute tolerance 1e-10, with labels and ordering retained. Retraining on a different platform can introduce numerical differences. Use frozen weights and the reported environment for a close checkpoint replay.

    python -B revision/compare_frozen.py ../replay/analysis --genetics /path/to/genetics/work --diagnostic /path/to/combined-s15 --sciplex /path/to/replay-run/results

The S14 smoke test covers cross-validation and the fixed HEK293FT split. The VCC technical partition and transfer diagnostics have separate workflows. S15 comparisons cover both individual seeds and the combined results. S16 compares all reported score files and the reference agreement calculated from the diagnostic audit.
