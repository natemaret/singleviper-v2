"""Normalization and reference-anchored signatures used by the R experiments."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy import sparse
from .data import ExpressionMatrix, as_expression, require_counts


def normalize(data, *, scale_factor=1e6, log=True):
    """Column library-size normalization, optionally followed by natural log1p."""
    data = require_counts(data)
    if not np.isfinite(scale_factor) or scale_factor <= 0:
        raise ValueError("scale_factor must be positive")
    totals = np.asarray(data.values.sum(axis=0)).ravel()
    if (totals <= 0).any():
        raise ValueError("Zero-library cells must be removed before normalization")
    if sparse.issparse(data.values):
        values = (data.values @ sparse.diags(scale_factor / totals)).tocsc()
        if log:
            values.data = np.log1p(values.data)
    else:
        values = data.values * (scale_factor / totals)[None, :]
        if log:
            values = np.log1p(values)
    return ExpressionMatrix(values, data.genes, data.cells)


def log_expression(data):
    data = require_counts(data)
    values = data.values.copy()
    if sparse.issparse(values):
        values.data = np.log1p(values.data)
    else:
        values = np.log1p(values)
    return ExpressionMatrix(values, data.genes, data.cells)


def qc_metrics(data, *, mitochondrial_prefix="MT-"):
    data = require_counts(data)
    totals = np.asarray(data.values.sum(axis=0)).ravel()
    detected = np.asarray((data.values > 0).sum(axis=0)).ravel()
    mt = np.asarray(data.values[data.genes.str.startswith(mitochondrial_prefix), :].sum(axis=0)).ravel()
    percent = np.divide(mt * 100, totals, out=np.zeros_like(totals), where=totals > 0)
    return pd.DataFrame({"nCount_RNA": totals, "nFeature_RNA": detected, "percent.mt": percent}, index=data.cells)


def filter_counts(data, *, min_features=0, min_cells=0, min_rna=0, max_rna=np.inf, mt_threshold=100):
    """Use the R workflow's strict count and mitochondrial threshold inequalities."""
    data = require_counts(data)
    metrics = qc_metrics(data)
    keep = ((metrics.nCount_RNA > min_rna) & (metrics.nCount_RNA < max_rna)
            & (metrics.nFeature_RNA >= min_features) & (metrics["percent.mt"] < mt_threshold))
    filtered = data.subset(cells=data.cells[keep])
    genes = np.asarray((filtered.values > 0).sum(axis=1)).ravel() >= min_cells
    return filtered.subset(genes=filtered.genes[genes]), metrics.loc[keep]


def variable_genes(data, n=3000):
    """Rank by variance/mean dispersion of input expression (not Seurat VST)."""
    data = as_expression(data)
    if n < 2:
        raise ValueError("n must be at least 2")
    mean = np.asarray(data.values.mean(axis=1)).ravel()
    second = np.asarray(data.values.power(2).mean(axis=1)).ravel() if sparse.issparse(data.values) else (data.values ** 2).mean(axis=1)
    variance = np.maximum(second - mean ** 2, 0)
    dispersion = np.divide(variance, np.maximum(np.abs(mean), 1e-12))
    eligible = np.flatnonzero(variance > 1e-12)
    pos = eligible[np.argsort(-dispersion[eligible], kind="stable")[:n]]
    if len(pos) < 2:
        raise ValueError("At least two variable genes are required")
    return data.genes[pos]


@dataclass
class ReferenceScaler:
    mean: pd.Series
    sd: pd.Series
    raw_sd: pd.Series

    @classmethod
    def fit(cls, reference, *, epsilon=1e-6):
        frame = as_expression(reference).to_frame()
        if frame.shape[1] < 2 or epsilon <= 0:
            raise ValueError("Reference scaling requires two samples and positive epsilon")
        sd = frame.std(axis=1, ddof=1)
        return cls(frame.mean(axis=1), sd.clip(lower=epsilon), sd)

    def transform(self, data):
        frame = as_expression(data).subset(genes=self.mean.index).to_frame()
        return frame.sub(self.mean, axis=0).div(self.sd, axis=0)


def reference_zscore(reference, query, *, epsilon=1e-6):
    reference, query = as_expression(reference), as_expression(query)
    common = reference.genes.intersection(query.genes).sort_values()
    if len(common) < 2:
        raise ValueError("Reference and query need at least two common genes")
    scaler = ReferenceScaler.fit(reference.subset(genes=common), epsilon=epsilon)
    return scaler.transform(reference), scaler.transform(query), scaler
