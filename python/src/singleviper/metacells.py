"""Cluster-restricted correlation neighbors, summed with the center cell."""
from dataclasses import dataclass
import warnings
import numpy as np
import pandas as pd
from scipy import sparse
from .data import ExpressionMatrix, require_counts, aligned_series
from .preprocessing import normalize


@dataclass
class MetacellResult:
    raw: dict[str, ExpressionMatrix]
    normalized: dict[str, ExpressionMatrix]
    skipped: dict[str, str]


def generate_metacells(counts, clusters, *, size_threshold=50, n_neighbors=5, sub_size=200,
                       seed=42, batch_size=256):
    """Return all raw metacells and a seeded CPM subset for each eligible cluster.

    Eligibility is strictly cluster_size > size_threshold, matching the R code.
    Self is excluded explicitly; identical profiles cannot duplicate the center.
    Undefined correlations (constant profiles) fail clearly.
    """
    counts = require_counts(counts)
    labels = aligned_series(clusters, counts.cells, "Cluster labels")
    if n_neighbors < 1 or size_threshold < 0 or sub_size < 1 or batch_size < 1:
        raise ValueError("Invalid metacell size, neighbors, or batch size")
    rng = np.random.default_rng(seed)
    raw, normalized, skipped = {}, {}, {}
    for label in sorted(labels.unique()):
        cells = counts.cells[labels.to_numpy() == label]
        if len(cells) <= size_threshold:
            skipped[label] = f"size {len(cells)} <= threshold {size_threshold}"
            continue
        if n_neighbors >= len(cells):
            raise ValueError(f"Cluster {label}: n_neighbors must be less than cluster size")
        current = counts.subset(cells=cells)
        genes = np.asarray(current.values.sum(axis=1)).ravel() >= 1
        current = current.subset(genes=current.genes[genes])
        values = current.dense()
        profiles = values - values.mean(axis=0, keepdims=True)
        norms = np.linalg.norm(profiles, axis=0)
        if (norms <= 0).any():
            raise ValueError(f"Cluster {label} has constant cell profiles; correlation distance is undefined")
        profiles /= norms[None, :]
        neighbors = np.empty((len(cells), n_neighbors), dtype=int)
        for start in range(0, len(cells), batch_size):
            stop = min(start + batch_size, len(cells))
            distances = 1 - profiles[:, start:stop].T @ profiles
            distances[np.arange(stop - start), np.arange(start, stop)] = np.inf
            neighbors[start:stop] = np.argsort(distances, axis=1, kind="stable")[:, :n_neighbors]
        row = np.concatenate([np.arange(len(cells)), neighbors.ravel()])
        col = np.concatenate([np.arange(len(cells)), np.repeat(np.arange(len(cells)), n_neighbors)])
        aggregation = sparse.csc_matrix((np.ones(len(row)), (row, col)), shape=(len(cells), len(cells)))
        aggregated = current.values @ aggregation
        all_cells = ExpressionMatrix(aggregated, current.genes, current.cells)
        raw[label] = all_cells
        chosen = all_cells if len(cells) <= sub_size else all_cells.subset(cells=cells[rng.choice(len(cells), sub_size, replace=False)])
        normalized[label] = normalize(chosen, log=False)
    if not raw:
        raise ValueError("No clusters passed the metacell size threshold")
    if skipped:
        warnings.warn(f"Skipped {len(skipped)} small clusters: {skipped}", RuntimeWarning, stacklevel=2)
    return MetacellResult(raw, normalized, skipped)
