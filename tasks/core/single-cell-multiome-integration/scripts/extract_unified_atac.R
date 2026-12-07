#!/usr/bin/env Rscript

suppressPackageStartupMessages(library(Matrix))
suppressPackageStartupMessages(library(SeuratObject))

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 4) {
  stop(paste(
    "usage: extract_unified_atac.R <integrated.rds.gz> <candidate_map.tsv>",
    "<output-dir> <target-count>"
  ))
}
input <- args[[1]]
mapping_path <- args[[2]]
out_dir <- args[[3]]
target_count <- as.integer(args[[4]])
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

message("Reading ", input)
outer <- gzfile(input, open = "rb")
magic <- readBin(outer, what = "raw", n = 2)
close(outer)
outer <- gzfile(input, open = "rb")
input_connection <- if (identical(as.integer(magic), c(0x1fL, 0x8bL))) {
  message("Detected nested gzip stream")
  gzcon(outer)
} else {
  outer
}
obj <- readRDS(input_connection)
close(input_connection)

assay <- attr(obj, "assays")[["ATAC"]]
atac <- attr(assay, "counts")
if (is.null(atac)) {
  atac <- attr(assay, "layers")[["counts"]]
}
if (is.null(atac)) {
  stop("ATAC counts layer was not found")
}
meta <- attr(obj, "meta.data")
meta <- meta[colnames(atac), , drop = FALSE]
if (!identical(rownames(meta), colnames(atac))) {
  stop("ATAC columns and metadata rows are not aligned")
}

mapping <- read.delim(mapping_path, stringsAsFactors = FALSE)
mapping <- mapping[!is.na(mapping$atac_feature_index), , drop = FALSE]
mapping <- mapping[!duplicated(mapping$atac_feature_index), , drop = FALSE]
source_rows <- as.integer(mapping$atac_feature_index)
if (any(source_rows < 1L | source_rows > nrow(atac))) {
  stop("candidate map contains an out-of-range ATAC feature index")
}

control <- tolower(trimws(as.character(meta$celltype_donor0))) == "donor0"
resting <- control | tolower(trimws(as.character(meta$timepoint))) %in% c("0", "0h")
if (sum(resting) < 1000L) {
  stop("too few resting/control cells: ", sum(resting))
}
message("Computing resting accessibility for ", nrow(mapping), " candidates")
rest_counts <- Matrix::rowSums(atac[source_rows, resting, drop = FALSE] > 0)
mapping$rest_rate <- as.numeric(rest_counts) / sum(resting)

strata <- list(
  c(0, 0.01),
  c(0.01, 0.05),
  c(0.05, 0.20),
  c(0.20, Inf)
)
if (target_count %% length(strata) != 0L) {
  stop("target-count must be divisible by four")
}
set.seed(282266)
per_stratum <- target_count %/% length(strata)
selected <- integer()
for (bounds in strata) {
  candidates <- which(
    mapping$rest_rate >= bounds[[1]] & mapping$rest_rate < bounds[[2]]
  )
  if (length(candidates) < per_stratum) {
    stop(
      "rest-accessibility stratum [", bounds[[1]], ", ", bounds[[2]],
      ") has ", length(candidates), " candidates; need ", per_stratum
    )
  }
  selected <- c(selected, sample(candidates, per_stratum, replace = FALSE))
}
selected <- sample(selected, length(selected), replace = FALSE)
selected_map <- mapping[selected, , drop = FALSE]
selected_map$peak_id <- sprintf("P%05d", seq_len(nrow(selected_map)))
write.table(
  selected_map,
  file.path(out_dir, "selected_peaks.tsv"),
  sep = "\t", quote = FALSE, row.names = FALSE
)

message("Extracting ", nrow(selected_map), " target peaks across ", ncol(atac), " cells")
selected_atac <- Matrix::t(atac[
  as.integer(selected_map$atac_feature_index), , drop = FALSE
])
temporary_mtx <- file.path(out_dir, "atac_counts.mtx")
Matrix::writeMM(selected_atac, temporary_mtx)
input_mtx <- file(temporary_mtx, open = "rb")
output_mtx <- gzfile(file.path(out_dir, "atac_counts.mtx.gz"), open = "wb")
repeat {
  chunk <- readBin(input_mtx, what = "raw", n = 1024L * 1024L)
  if (!length(chunk)) break
  writeBin(chunk, output_mtx)
}
close(input_mtx)
close(output_mtx)
unlink(temporary_mtx)

cell_frame <- meta
cell_frame$rds_cell_id <- rownames(meta)
cell_connection <- gzfile(file.path(out_dir, "atac_cells.csv.gz"), open = "wt")
write.csv(cell_frame, cell_connection, row.names = FALSE)
close(cell_connection)
message("Unified ATAC extraction complete")
