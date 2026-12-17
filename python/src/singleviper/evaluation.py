"""Read-depth experiments, accuracy, purity, and matched-cell fidelity."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy import sparse
from .data import ExpressionMatrix, as_expression, require_counts


def thin_to_depth(counts, depth, *, seed=1, exact=False):
    """Binomial thinning keeps shallow cells; exact sampling drops shallow cells.

    Exact mode uses a multivariate hypergeometric draw, avoiding R's expanded
    vector with one entry per molecule. Values must be integer counts.
    """
    counts = require_counts(counts, integer=True)
    if not np.isfinite(depth) or depth < 1 or int(depth) != depth:
        raise ValueError("depth must be a positive integer")
    depth = int(depth)
    rng = np.random.default_rng(seed)
    matrix = sparse.csc_matrix(counts.values, dtype=np.int64, copy=True)
    totals = np.asarray(matrix.sum(axis=0)).ravel()
    if exact:
        keep = totals >= depth
        if not keep.any():
            raise ValueError("No cells have enough molecules for the requested exact depth")
        matrix = matrix[:, keep]
        cells = counts.cells[keep]
    else:
        cells = counts.cells
    for j in range(matrix.shape[1]):
        start, end = matrix.indptr[j:j + 2]
        values = matrix.data[start:end]
        total = values.sum()
        if exact:
            matrix.data[start:end] = rng.multivariate_hypergeometric(values, depth)
        elif total > depth:
            matrix.data[start:end] = rng.binomial(values, depth / total)
    matrix.eliminate_zeros()
    return ExpressionMatrix(matrix, counts.genes, cells)


@dataclass
class EvaluationResult:
    accuracy: float
    purity: float
    per_label: pd.DataFrame
    confusion: pd.DataFrame
    n_cells: int


def evaluate(predicted, truth):
    """Align named labels by cell ID, then calculate R-style accuracy and purity."""
    if isinstance(predicted, pd.Series) and isinstance(truth, pd.Series):
        if not predicted.index.is_unique or not truth.index.is_unique:
            raise ValueError("Evaluation cell IDs must be unique")
        common = predicted.index.intersection(truth.index)
        predicted, truth = predicted.loc[common], truth.loc[common]
    else:
        if len(predicted) != len(truth):
            raise ValueError("Prediction and truth lengths differ")
        predicted, truth = pd.Series(list(predicted)), pd.Series(list(truth))
    if len(predicted) == 0 or predicted.isna().any() or truth.isna().any():
        raise ValueError("Evaluation needs nonmissing labels on overlapping cells")
    frame = pd.DataFrame({"predicted": predicted, "truth": truth})
    frame["correct"] = frame.predicted == frame.truth
    confusion = pd.crosstab(frame.predicted, frame.truth)
    per_label = frame.groupby("truth").correct.agg(accuracy="mean", n_cells="size")
    return EvaluationResult(float(frame.correct.mean()), float(confusion.max(axis=1).sum() / len(frame)),
                            per_label, confusion, len(frame))


def matched_fidelity(baseline, alternative, *, metric="pearson"):
    """Correlation of each cell with itself across depths, never all-pairs means."""
    from scipy.stats import rankdata
    a, b = as_expression(baseline), as_expression(alternative)
    genes = a.genes.intersection(b.genes)
    cells = a.cells.intersection(b.cells)
    if len(genes) < 2 or len(cells) == 0 or metric not in {"pearson", "spearman"}:
        raise ValueError("Fidelity needs two common features, common cells, and pearson or spearman")
    x, y = a.subset(genes=genes, cells=cells).dense(), b.subset(genes=genes, cells=cells).dense()
    if metric == "spearman":
        x, y = rankdata(x, axis=0), rankdata(y, axis=0)
    x -= x.mean(axis=0)
    y -= y.mean(axis=0)
    denominator = np.linalg.norm(x, axis=0) * np.linalg.norm(y, axis=0)
    corr = np.divide((x * y).sum(axis=0), denominator, out=np.full(len(cells), np.nan), where=denominator > 0)
    return pd.Series(np.clip(corr, -1, 1), index=cells, name="correlation")
