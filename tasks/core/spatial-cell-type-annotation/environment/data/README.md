# Spatial cell-type annotation v0 public data

Each `sections/<section_id>/counts.h5ad` is an unmodified raw count matrix for one selected cortical section, with all rows and all genes retained. `X` contains source counts; `var["gene_symbol"]` gives the public gene-symbol mapping; `obsm["spatial"]` gives within-section tissue coordinates; `obs["has_spatial"]` identifies rows with coordinates.

`labels/` is present only for public train and development sections. It contains the target hierarchy for those cells and is not present for held-out sections. `labeled_examples.tsv` is a public labeled sample from development sections. The section manifest defines donor/platform groups and the split.
