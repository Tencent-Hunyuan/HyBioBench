#!/usr/bin/env Rscript

suppressPackageStartupMessages(library(SeuratObject))

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2) {
  stop("usage: extract_rds_metadata.R <integrated_data.rds.gz> <output-dir>")
}
input <- args[[1]]
out_dir <- args[[2]]
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

message("Reading ", input)
outer <- gzfile(input, open = "rb")
magic <- readBin(outer, what = "raw", n = 2)
close(outer)
outer <- gzfile(input, open = "rb")
if (identical(as.integer(magic), c(0x1fL, 0x8bL))) {
  message("Detected nested gzip stream")
  input_connection <- gzcon(outer)
} else {
  input_connection <- outer
}
obj <- readRDS(input_connection)
close(input_connection)
meta <- obj[[]]
meta$cell_barcode <- rownames(meta)
meta$active_ident <- as.character(Idents(obj))
if (!("celltype2" %in% colnames(meta))) {
  if ("celltype" %in% colnames(meta)) {
    message("celltype2 is absent; using metadata column celltype")
    meta$celltype2 <- meta$celltype
  } else {
    message("celltype2 is absent; using the saved active Seurat identity as a fallback")
    meta$celltype2 <- meta$active_ident
  }
}
metadata_connection <- gzfile(file.path(out_dir, "metadata.csv.gz"), open = "wt")
write.csv(meta, metadata_connection, row.names = FALSE)
close(metadata_connection)

assays <- attr(obj, "assays")
reductions <- attr(obj, "reductions")
summary_lines <- c(
  paste("class", paste(class(obj), collapse = ","), sep = "\t"),
  paste("cells", nrow(meta), sep = "\t"),
  paste("assays", paste(names(assays), collapse = ","), sep = "\t"),
  paste("reductions", paste(names(reductions), collapse = ","), sep = "\t"),
  paste("metadata_columns", paste(colnames(meta), collapse = ","), sep = "\t")
)
for (assay_name in names(assays)) {
  assay <- assays[[assay_name]]
  feature_map <- attr(assay, "features")
  meta_features <- attr(assay, "meta.features")
  counts <- attr(assay, "counts")
  features <- rownames(feature_map)
  if (is.null(features)) {
    features <- rownames(meta_features)
  }
  if (is.null(features)) {
    features <- rownames(counts)
  }
  if (is.null(features)) {
    stop("Unable to recover features for assay ", assay_name)
  }
  writeLines(features, file.path(out_dir, paste0("features_", assay_name, ".txt")))
  summary_lines <- c(
    summary_lines,
    paste0("assay_", assay_name, "_features\t", length(features))
  )
}
writeLines(summary_lines, file.path(out_dir, "summary.tsv"))
message(paste(summary_lines, collapse = "\n"))
