"""The repository's SingleR_custom nearest-reference correlation classifier."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from .data import as_expression, aligned_series


@dataclass
class AnnotationResult:
    predictions: pd.DataFrame
    scores: pd.DataFrame | None

    @property
    def labels(self):
        return self.predictions["label"]


def annotate(query, reference, labels, *, metric="pearson", drop_constant_rows=False,
             variance_threshold=1e-6, batch_size=256, return_scores=True):
    """Correlate feature profiles, choose the first maximum, retain sample IDs.

    Named labels are aligned to reference columns. Positional labels must have
    exactly one entry per reference column. Undefined query correlations return
    an unassigned label, while undefined reference profiles cannot win.
    """
    query, reference = as_expression(query), as_expression(reference)
    labels = aligned_series(labels, reference.cells, "Reference labels")
    common = query.genes.intersection(reference.genes).sort_values()
    if len(common) < 2:
        raise ValueError("At least two common features are needed for annotation")
    if metric not in {"pearson", "spearman"} or batch_size < 1:
        raise ValueError("Use pearson or spearman and a positive batch size")
    q, r = query.subset(genes=common), reference.subset(genes=common)
    if drop_constant_rows:
        if min(q.shape[1], r.shape[1]) < 2:
            raise ValueError("Row-variance filtering requires at least two cells in each matrix")
        qv, rv = q.dense(), r.dense()
        common = common[(qv.std(axis=1, ddof=1) > variance_threshold) & (rv.std(axis=1, ddof=1) > variance_threshold)]
        q, r = q.subset(genes=common), r.subset(genes=common)
    if len(common) < 2:
        raise ValueError("At least two common variable features are needed for annotation")

    def unit_columns(values):
        if metric == "spearman":
            values = rankdata(values, axis=0)
        values -= values.mean(axis=0, keepdims=True)
        norms = np.linalg.norm(values, axis=0)
        return np.divide(values, norms, out=np.zeros_like(values), where=norms > 0), norms > 0

    ref, valid_ref = unit_columns(r.dense())
    if not valid_ref.any():
        raise ValueError("All reference profiles have undefined correlations")
    scores = np.empty((q.shape[1], r.shape[1])) if return_scores else None
    rows = []
    for start in range(0, q.shape[1], batch_size):
        batch = q.subset(cells=q.cells[start:start + batch_size])
        test, valid_query = unit_columns(batch.dense())
        corr = np.clip(test.T @ ref, -1, 1)
        corr[:, ~valid_ref] = np.nan
        corr[~valid_query, :] = np.nan
        if scores is not None:
            scores[start:start + len(batch.cells)] = corr
        for i, cell in enumerate(batch.cells):
            if not valid_query[i]:
                rows.append((cell, None, np.nan, None, np.nan))
                continue
            best = np.nanargmax(corr[i])
            # Margin to the best DIFFERENT label, not another replicate of the winner.
            alternatives = corr[i, labels.to_numpy() != labels.iloc[best]]
            finite = alternatives[np.isfinite(alternatives)]
            margin = corr[i, best] - finite.max() if len(finite) else np.nan
            rows.append((cell, labels.iloc[best], corr[i, best], r.cells[best], margin))
    predictions = pd.DataFrame(rows, columns=["cell", "label", "correlation", "reference_sample", "margin"]).set_index("cell")
    return AnnotationResult(predictions, None if scores is None else pd.DataFrame(scores, index=q.cells, columns=r.cells))


def recode_labels(labels, mapping, *, default="T Cell/Myeloid Doublet?"):
    """Use an explicit canonical-label -> original-labels mapping."""
    reverse = {}
    for canonical, originals in mapping.items():
        for original in originals:
            if original in reverse:
                raise ValueError(f"Label occurs in multiple groups: {original}")
            reverse[original] = canonical
    series = labels if isinstance(labels, pd.Series) else pd.Series(labels)
    return series.map(reverse).fillna(default)
