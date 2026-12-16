# RePert data sources and attribution

These files contain derived measurements, annotations of the evaluation units and summary statistics. The study transformed profiles into replicate-based estimates, predictions, matched comparisons and uncertainty intervals. The underlying data and annotations retain their own licences and citation requirements. Full references appear in the Article and Supplementary Information. Links below identify the versions used where available.

## Cell Painting and L1000

- Bray et al. and Haghighi et al., BBBC047 and the Rosetta paired profiles. Cell Painting Gallery collection cpg0003-rosetta, CDRP-BBBC047-Bray-CP-GE.
- Way et al., LINCS Cell Painting in A549, cpg0004-lincs.
- JUMP Cell Painting Consortium, cpg0016-jump, source 7 U2OS profiles and associated metadata.
- These collections are available through the [Cell Painting Gallery on AWS](https://registry.opendata.aws/cellpainting-gallery/). See the [Gallery citation and CC0 guidance](https://broadinstitute.github.io/cellpainting-gallery/citing.html) and the individual studies. Refer to the Methods for dose, batch, plate and structure filters.

## Single-cell expression

- Srivatsan et al., sci-Plex3, [GSE139944, GSM4150378](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM4150378). The count release from Peidli et al., scPerturb RNA and protein h5ad files, is at [Zenodo](https://doi.org/10.5281/zenodo.7041849) under CC BY 4.0. The tables report pseudobulk evaluation statistics.
- Arc Institute, Virtual Cell Challenge 2025, H1 technical partitions. See [challenge documentation and data access](https://github.com/ArcInstitute/arc-virtual-cell-atlas/tree/main/virtual-cell-challenge) and [Roohani et al.](https://doi.org/10.1016/j.cell.2025.06.008). See the challenge data collection for its CC0 terms.
- Kowalski et al., Multiplexed single-cell characterization of alternative polyadenylation regulators. The K562 and HEK293FT Perturb-seq data are available under GSE269596 and [Zenodo](https://doi.org/10.5281/zenodo.13238298) under CC BY 4.0. The reported scores compare independent transductions or held-out targets as specified in Table S14.

## Functional annotations

- Human Hallmark gene sets, [MSigDB 2025.1.Hs](https://data.broadinstitute.org/gsea-msigdb/msigdb/release/2025.1.Hs/). Subramanian et al., PNAS (2005) and Liberzon et al., Cell Systems (2015). Copyright 2004–2025 Broad Institute, Inc., Massachusetts Institute of Technology and The Regents of the University of California. See [MSigDB licence terms](https://www.gsea-msigdb.org/gsea/msigdb_license_terms.jsp). The Hallmark results report coverage and derived agreement after intersection with the measured genes. Other MSigDB collections can have different terms.
- Gene Ontology Consortium (2023), Gene Ontology Biological Process, CC BY 4.0. [Use and citation](https://geneontology.org/docs/go-citation-policy/). We used the GO_Biological_Process_2023 library via [Enrichr](https://maayanlab.cloud/Enrichr/#libraries), Kuleshov et al. (2016), to construct a gene-set representation of targets. The library SHA-256 is 4be7e1b5ed62ab3a8a4837743fa8c9520fc572c5d28dcad8478ed136189908b9.
- Gillespie et al., Reactome (2022). [Reactome terms](https://reactome.org/license) cover the pathway data under CC0.

[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) allows reuse with appropriate credit, the licence link and an indication of changes. The derived scores and subsets here differ from the source records. [CC0](https://creativecommons.org/publicdomain/zero/1.0/) is the public domain dedication. No endorsement by the source projects is implied.
