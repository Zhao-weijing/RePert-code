#!/usr/bin/env Rscript
# Extract untreated and target RNA pseudobulk from the author's raw count layers.
# Matrix slot access also works when the Seurat display/analysis packages are absent.
suppressPackageStartupMessages(library(Matrix))
args <- commandArgs(trailingOnly=TRUE)
stopifnot(length(args) == 4)
input <- args[1]; line <- args[2]; targets <- readLines(args[3]); output <- args[4]
expected <- c(K562="457cf356e4828f9e7c1e7c9c9427bd3a", HEK293FT="9c6a66fbc35e08f1d9ee7662c40dbdd4")
stopifnot(unname(tools::md5sum(input)) == expected[[line]], length(unique(targets)) == 32L)
obj <- readRDS(input)
meta <- attr(obj, "meta.data")
assay <- attr(obj, "assays")[["RNA"]]
stopifnot(is.data.frame(meta), all(c("target_gene","guide","replicate","cellline") %in% names(meta)),
          !anyDuplicated(rownames(meta)), identical(sort(unique(as.character(meta$replicate))), c("R1","R2")))
expected_line <- if (line == "HEK293FT") "HEK293T" else "K562"
stopifnot(identical(unique(as.character(meta$cellline)), expected_line))
groups <- as.vector(outer(c(targets, "NT"), c("R1","R2"), paste, sep="__"))
layers <- attr(assay,"layers")
if (is.null(layers)) layers <- list(counts=attr(assay,"counts"))
layers <- layers[grepl("^counts($|[.])", names(layers))]
stopifnot(length(layers) > 0, all(vapply(layers, function(x) inherits(x, "sparseMatrix"), logical(1))))

layer_names <- function(mat, pos, layer) {
  values <- dimnames(mat)[[pos]]
  if (is.null(values)) {
    map <- attr(assay, c("features","cells")[pos])
    # Assay5 LogMap stores a base logical matrix with ordinary dimnames.
    # Reading its underlying values avoids dispatch to optional display classes.
    dn <- attr(map,"dimnames",exact=TRUE)
    stopifnot(layer %in% dn[[2]])
    flags <- matrix(as.logical(unclass(map)),nrow=length(dn[[1]]))
    values <- dn[[1]][flags[,match(layer,dn[[2]])]]
  }
  stopifnot(length(values) == dim(mat)[pos], !anyNA(values), !anyDuplicated(values))
  values
}
feature_sets <- lapply(names(layers), function(k) layer_names(layers[[k]],1L,k))
all_genes <- sort(unique(unlist(feature_sets)), method="radix")
stopifnot(length(all_genes) >= 36601)
total <- matrix(0, nrow=length(all_genes), ncol=length(groups), dimnames=list(all_genes,groups))
cells_seen <- character()
for (k in names(layers)) {
  mat <- layers[[k]]
  cells <- layer_names(mat,2L,k)
  stopifnot(!any(cells %in% cells_seen), all(cells %in% rownames(meta)))
  cells_seen <- c(cells_seen,cells)
  g <- match(paste(meta[cells,"target_gene"],meta[cells,"replicate"],sep="__"),groups)
  used <- which(!is.na(g))
  design <- sparseMatrix(i=used, j=g[used], x=1, dims=c(length(g),length(groups)))
  indices <- match(layer_names(mat,1L,k),all_genes)
  total[indices,] <- total[indices,,drop=FALSE] + as.matrix(mat %*% design)
}
key <- paste(meta$target_gene,meta$replicate,sep="__")
stopifnot(all(rownames(meta)[key %in% groups] %in% cells_seen), all(colSums(total)>0))
qc <- data.frame(group=groups, n_cells=vapply(groups,function(k) sum(key == k),integer(1)),
  n_guides=vapply(groups,function(k) length(unique(meta$guide[key == k])), integer(1)),
  UMIs=colSums(total))
stopifnot(all(qc$n_cells>0),all(qc$n_guides>0))
dir.create(output, recursive=TRUE,showWarnings=FALSE)
write.table(qc,file.path(output,paste0(line,"_groups.tsv")),sep="\t",row.names=FALSE,quote=FALSE)
writeLines(all_genes, file.path(output,paste0(line,"_genes.txt")))
for (rep in c("R1","R2")) {
  ids <- paste(c(targets,"NT"),rep,sep="__")
  f <- file(file.path(output,paste0(line,"_",rep,"_counts.f64")),"wb")
  writeBin(as.double(total[,ids]),f,size=8,endian="little")
  close(f)
}
cat(line, "features", length(all_genes), "author cells", nrow(meta), "raw layers", length(layers), "\n")
