# Optional format adapter only. SingleViper's calculations are implemented in Python.
# Usage: Rscript export_r.R INPUT.rds OUTPUT_DIRECTORY [ASSAY=counts]
args <- commandArgs(trailingOnly=TRUE)
if (length(args) < 2) stop("Expected input RDS and output directory")
if (!requireNamespace("Matrix", quietly=TRUE)) stop("Install R package Matrix")
object <- readRDS(args[1])
assay_name <- if (length(args) >= 3) args[3] else "counts"
labels <- NULL
if (inherits(object, "SummarizedExperiment")) {
  if (!requireNamespace("SummarizedExperiment", quietly=TRUE)) stop("Install SummarizedExperiment")
  available <- SummarizedExperiment::assayNames(object)
  if (!assay_name %in% available) stop("Assay absent: ", assay_name, ". Available: ", paste(available, collapse=", "))
  matrix <- SummarizedExperiment::assay(object, assay_name)
  meta <- as.data.frame(SummarizedExperiment::colData(object))
  if ("label.main" %in% names(meta)) labels <- meta$label.main
} else if (inherits(object, "Seurat")) {
  if (!requireNamespace("SeuratObject", quietly=TRUE)) stop("Install SeuratObject")
  matrix <- SeuratObject::GetAssayData(object, assay="RNA", layer=assay_name)
  meta <- object[[]]
  label_column <- intersect(c("celltype", "label.main", "mapped_idents", "blueprint_labels"), names(meta))
  if (length(label_column)) labels <- meta[[label_column[1]]]
} else if (inherits(object, "ExpressionSet")) {
  if (!requireNamespace("Biobase", quietly=TRUE)) stop("Install Biobase")
  matrix <- Biobase::exprs(object)
  meta <- Biobase::pData(object)
  if ("label.main" %in% names(meta)) labels <- meta$label.main
} else if (is.matrix(object) || is.data.frame(object) || inherits(object, "Matrix")) {
  matrix <- if (is.data.frame(object)) as.matrix(object) else object
} else stop("Unsupported R object: ", paste(class(object), collapse=", "))
if (is.null(rownames(matrix)) || is.null(colnames(matrix))) stop("Matrix needs gene and cell names")
if (anyDuplicated(rownames(matrix)) || anyDuplicated(colnames(matrix))) stop("Duplicate gene or cell names; resolve before export")
if (anyNA(matrix) || any(!is.finite(matrix))) stop("Matrix contains nonfinite values")
dir.create(args[2], recursive=TRUE, showWarnings=FALSE)
Matrix::writeMM(methods::as(matrix, "CsparseMatrix"), file.path(args[2], "matrix.mtx"))
writeLines(rownames(matrix), file.path(args[2], "features.tsv"))
writeLines(colnames(matrix), file.path(args[2], "barcodes.tsv"))
if (!is.null(labels)) {
  write.table(data.frame(sample=colnames(matrix), label=labels), file.path(args[2], "labels.tsv"),
              sep="\t", row.names=FALSE, quote=FALSE)
}
