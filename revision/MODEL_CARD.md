# RePert model card

## Scope

RePert is a set of research procedures for studying the reproducibility of cellular perturbation profiles. This archive contains model definitions, analysis code and examples. It does not distribute a universal pretrained model. Models were fitted separately for the stated data, feature representation, task and development split.

## Questions and outputs

**Estimating a measured response.** The input includes one or more treated profiles. The output is a vector in the assay's feature space. Independent-measurement regression (IMR) learns to predict another replicate. Aggregated-target IMR uses an average of other replicates as the target. Empirical Bayes (EB) applies repeat-aware covariance shrinkage. ReCA combines these estimates using non-negative weights summing to one, estimated on calibration data. Cross-modal updating can use a second measurement to predict an increment conditional on the first estimate.

**Predicting a response.** For the BBBC047 experiment the inference inputs are a molecular fingerprint and a control profile. Treatment measurements appear in the training labels. The two branches predict either the same label, in which case the outputs are averaged, or a response estimate and its residual, in which case the outputs are summed. Each arm has 1,612,558 trainable parameters. The prediction-specific search calibrates the training labels by validation correlation after control subtraction. The three weights can lie on a boundary. One replicate count can select a single component while a different count selects a mixture.

**Genetic comparison.** The predictor for a held-out target uses its gene-set representation. The prediction benchmark using independent transductions is distinct from estimating a technical partition for a target with an observed profile. See Supplementary Table S14.

## Data and validation

See Article Table 1 and DATA_SOURCES.md for assays, cell lines, accessions and terms. Development and scoring units are defined within each experiment. The original estimation analyses separate the input and reference acquisitions of a compound. Other compounds on the same plates can be used in development. The additional joint analysis sets aside 36 reference plates. The original prediction split holds out compound identifiers. Supplementary Table S12 describes input sharing and an analysis restricted to previously unseen connectivity groups and fingerprints with matched alternative profiles. The JUMP evaluation fits and assesses models on separate groups in that screen. It tests a new dataset with local fitting.

## Evaluation and uncertainty

We report Pearson correlation, root mean squared error, Fisher-transformed agreement and excess agreement relative to other perturbations, with assay-specific readouts where appropriate. The prediction endpoint ΔPCC is a correlation between control-subtracted profiles. Differences between correlations are labelled separately. Point estimates use the sampling unit defined for each table. Replicate-count comparisons use the same reference where stated. The Methods describe paired resampling, gene-set aggregation, multiple comparisons and the distinction between single-seed and averaged results.

On LINCS the mean correlation across seven morphology groups at one input replicate is 0.5385 for ReCA and 0.5175 for EB. On BBBC047 the matched residual comparisons improve mean validation-selected test ΔPCC over tuned direct supervision by 0.0081, 0.0128 and 0.0180 at 2R, 3R and 4R. Effect sizes and uncertainty vary by endpoint. The direct estimator, the calibrated label and the use of a residual branch answer different questions.

## Appropriate use and limitations

The evaluated setting is retrospective analysis of high-throughput screens. The results depend on the assay, cell line, acquisition design, availability of comparable replicates and the definition of a matched alternative. Technical partitions alone cannot establish reproducibility across independent experiments. Shared fingerprints or plates can make test cases easier. The calibration comparison was designed during revision, when historical test results were known. Small differences between validation candidates provide limited evidence about any specific component weight. The results do not establish generalization to new organisms, therapeutic effects, clinical performance or a mechanistic explanation of cellular changes.

The software is for research. Review cohort definitions, overlap and missing-reference rules before comparing a score with an external analysis. Report the applicable split, number of replicates, baseline, metric and uncertainty unit.

## Additional diagnostics

S15 exchanges residual inputs under two different donor rules. The checks assess sensitivity of frozen predictors and cannot attribute a causal fraction to either input. S16 compares the same adapted ComPert backbone across training targets. Lower error in sci-Plex3 accompanied smaller prediction magnitudes and did not establish improved direction on unseen drugs. These research comparisons do not establish clinical utility.
