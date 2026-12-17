"""Named genes-by-cells matrices; count data can stay sparse."""
from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Sequence
import numpy as np
import pandas as pd
from scipy import sparse


def _names(items, kind):
    original = pd.Index(items)
    if original.hasnans:
        raise ValueError(f"{kind} names contain missing values")
    names = original.astype(str)
    if not names.is_unique or (names == "").any():
        raise ValueError(f"{kind} names must be nonempty and unique")
    return names


@dataclass
class ExpressionMatrix:
    """Expression values, with genes on rows and samples/cells on columns."""

    values: np.ndarray | sparse.spmatrix
    genes: pd.Index
    cells: pd.Index

    def __post_init__(self):
        self.genes = _names(self.genes, "Gene")
        self.cells = _names(self.cells, "Cell")
        if sparse.issparse(self.values):
            self.values = sparse.csc_matrix(self.values, dtype=float, copy=True)
            self.values.sum_duplicates()
            self.values.eliminate_zeros()
            check = self.values.data
        else:
            self.values = np.asarray(self.values, dtype=float)
            check = self.values
        if self.values.ndim != 2 or self.values.shape != (len(self.genes), len(self.cells)):
            raise ValueError("Matrix shape must match gene and cell names")
        if min(self.values.shape) == 0:
            raise ValueError("Expression matrix is empty")
        if not np.isfinite(check).all():
            raise ValueError("Expression matrix contains NaN or infinity")

    @property
    def shape(self):
        return self.values.shape

    def dense(self):
        return self.values.toarray() if sparse.issparse(self.values) else self.values.copy()

    def to_frame(self):
        return pd.DataFrame(self.dense(), index=self.genes, columns=self.cells)

    def subset(self, *, genes: Sequence[str] | None = None, cells: Sequence[str] | None = None):
        g = self.genes if genes is None else pd.Index(genes).astype(str)
        c = self.cells if cells is None else pd.Index(cells).astype(str)
        gi, ci = self.genes.get_indexer(g), self.cells.get_indexer(c)
        if (gi < 0).any() or (ci < 0).any():
            raise ValueError("Requested genes or cells are absent from the matrix")
        return ExpressionMatrix(self.values[gi, :][:, ci], g, c)


def as_expression(data: ExpressionMatrix | pd.DataFrame) -> ExpressionMatrix:
    if isinstance(data, ExpressionMatrix):
        return data
    if isinstance(data, pd.DataFrame):
        values = data.sparse.to_coo() if all(isinstance(t, pd.SparseDtype) for t in data.dtypes) else data.to_numpy()
        return ExpressionMatrix(values, data.index, data.columns)
    raise TypeError("Use a genes-by-cells pandas DataFrame or ExpressionMatrix")


def require_counts(data, *, integer=False):
    data = as_expression(data)
    values = data.values.data if sparse.issparse(data.values) else data.values
    if (values < 0).any() or (integer and not np.equal(values, np.floor(values)).all()):
        raise ValueError("Expected nonnegative integer counts" if integer else "Expected nonnegative expression")
    return data


def aligned_series(labels, cells, name="labels"):
    cells = pd.Index(cells)
    if isinstance(labels, pd.Series):
        labels = labels.copy()
        labels.index = _names(labels.index, name)
        labels = labels.reindex(cells)
    else:
        if len(labels) != len(cells):
            raise ValueError(f"{name} must have one value per reference sample/cell")
        labels = pd.Series(list(labels), index=cells)
    if labels.isna().any():
        raise ValueError(f"{name} are missing for one or more samples/cells")
    return labels.astype(str)
