# RePert figure sources

The supplied input files are ready for use. Run the following commands inside this folder with Arial, Python 3.12, NumPy, pandas, Matplotlib and PyMuPDF available.

    python scripts/fig4_morphology.py
    python scripts/fig5_predictor.py
    python scripts/panels.py
    python scripts/distributions.py
    python scripts/companion.py

The PDFs named figure*.pdf in output correspond to the manuscript sources. The original directory contains intermediate inputs and earlier artwork. The first two scripts adapt the authors' plotting code at 66ddfda6263a. The original layouts and method colour families are retained. EB+Res uses the EB triangle from Figure 4. In Figure 5b the printed numbers refer to IMR+Res. The historical CFRA+Res label in predictor_main_source.csv indexes the original IMR result.

To regenerate the run and distribution summaries, extract Supplementary Data 1 and run python extract.py /path/to/Source_Data before drawing. This rebuilds seeds.csv, eb_abs.csv, eb_gain.csv, morphology.csv and distributions.csv. The S5 panels summarize identifier-level scores after averaging training runs, using the same reference and eligibility rules as the main panels. In S5d the direction of the RMSE difference is reversed to show an improvement as positive. In S5a and S5b all differences are taken on the Fisher z scale. The limits of boxes are quartiles, and whiskers represent percentiles 5 and 95.

To reconstruct the S6 observations, run python scripts/companion.py "path/to/Supplementary Data 1.zip". Rebuilding and plotting S6 needs no training. Figure 3 retains its original vector panel c. The script removes text outside the original clipping box after checking that the visible image is identical. Error bars in 2e, 3a and S1–S3 come from the original vector drawings. The Figure 4a intervals are read from the original paired compound summaries.
