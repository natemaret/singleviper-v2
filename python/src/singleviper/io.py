"""TSV/CSV, Matrix Market/10X, AnnData, and explicit RDS export adapters."""
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import gzip
import subprocess
import shutil
import numpy as np
import pandas as pd
from scipy import io, sparse
from .data import ExpressionMatrix, as_expression


def read_matrix(path, *, assay="counts", gene_column=None):
    """Read named gene rows and cell columns; .h5ad is transposed from AnnData.

    For 10X, the default selects gene symbols (0 selects feature IDs).
    Only Gene Expression features are read. Duplicate names are rejected.
    RDS uses an optional Rscript export adapter, not a Python pickle reader.
    """
    path = Path(path)
    if path.is_dir():
        def find(names):
            for name in names:
                for suffix in ("", ".gz"):
                    candidate = path / (name + suffix)
                    if candidate.exists():
                        return candidate
            raise FileNotFoundError(f"Missing {names} in {path}")
        matrix = sparse.csc_matrix(io.mmread(find(["matrix.mtx"])))
        features = pd.read_csv(find(["features.tsv", "genes.tsv"]), sep="\t", header=None, dtype=str, keep_default_na=False)
        cells = pd.read_csv(find(["barcodes.tsv"]), sep="\t", header=None, dtype=str, keep_default_na=False).iloc[:, 0]
        if gene_column is None:
            gene_column = 1 if features.shape[1] >= 2 else 0
        if gene_column < 0 or gene_column >= features.shape[1]:
            raise ValueError("Requested feature name column is absent")
        if features.shape[1] >= 3:
            keep = features.iloc[:, 2] == "Gene Expression"
            matrix = matrix[keep.to_numpy(), :]
            features = features.loc[keep]
        return ExpressionMatrix(matrix, features.iloc[:, gene_column], cells)
    if path.suffix.lower() == ".rds":
        if shutil.which("Rscript") is None:
            raise RuntimeError("Reading RDS needs Rscript; export your matrix to TSV or Matrix Market instead")
        script = Path(__file__).with_name("export_r.R")
        with TemporaryDirectory(prefix="singleviper-rds-") as temporary:
            command = ["Rscript", str(script), str(path.resolve()), temporary, assay]
            proc = subprocess.run(command, capture_output=True, text=True)
            if proc.returncode:
                raise RuntimeError(f"RDS export failed: {proc.stderr.strip()}")
            return read_matrix(temporary, gene_column=0)
    if path.suffix == ".h5ad":
        try:
            import anndata
        except ImportError as error:
            raise ImportError("Install singleviper[anndata] to read .h5ad") from error
        data = anndata.read_h5ad(path)
        if assay == "X":
            matrix = data.X
        elif assay in data.layers:
            matrix = data.layers[assay]
        else:
            raise ValueError(f"AnnData has no {assay!r} layer; use assay='X' explicitly for .X")
        return ExpressionMatrix(matrix.T, data.var_names, data.obs_names)
    sep = "," if ".csv" in path.suffixes else "\t"
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as stream:
        header = next(csv.reader(stream, delimiter=sep), [])
    if len(header) < 2 or len(set(header[1:])) != len(header[1:]) or any(not cell for cell in header[1:]):
        raise ValueError("Matrix header needs nonempty, unique cell names")
    frame = pd.read_csv(path, sep=sep, index_col=0, keep_default_na=False, converters={0: str})
    return as_expression(frame)


def write_matrix(data, path):
    """Write a gene-by-cell TSV, with the extra leading header ARACNe requires."""
    data = as_expression(data)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data.to_frame().to_csv(path, sep="\t", index_label="gene")


def write_matrix_market(data, directory):
    data = as_expression(data)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    io.mmwrite(directory / "matrix.mtx", sparse.coo_matrix(data.values))
    pd.Series(data.genes).to_csv(directory / "features.tsv", index=False, header=False)
    pd.Series(data.cells).to_csv(directory / "barcodes.tsv", index=False, header=False)


def read_labels(path, *, column="label"):
    sep = "," if ".csv" in Path(path).suffixes else "\t"
    frame = pd.read_csv(path, sep=sep, index_col=0, dtype=str, keep_default_na=False)
    if column not in frame.columns:
        raise ValueError(f"Labels file needs a {column!r} column and sample IDs in its first column")
    labels = frame[column]
    if (labels == "").any():
        raise ValueError("Labels cannot be empty")
    return labels
