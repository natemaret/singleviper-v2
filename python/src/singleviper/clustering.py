"""PCA/SNN/Louvain clustering and silhouette selection in the R workflow's style."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import pairwise_distances, silhouette_samples
import networkx as nx
from .data import as_expression
from .preprocessing import normalize, variable_genes


@dataclass
class ClusteringResult:
    labels: pd.Series
    pca: pd.DataFrame
    resolutions: pd.DataFrame
    silhouette: pd.DataFrame
    best_resolution: float
    features: pd.Index


def cluster_cells(counts, *, n_features=2000, n_pcs=50, n_neighbors=20,
                  resolutions=tuple(np.arange(0.1, 1.01, 0.1)), silhouette_repeats=100,
                  silhouette_sample_size=1000, prune_snn=1/15, seed=42, normalized=False):
    """Choose the highest resolution on an exact silhouette-mean tie.

    This is a Python analogue of the Seurat step, not bitwise Seurat parity:
    feature selection uses dispersion and communities use NetworkX Louvain.
    Counts should be nonnegative; use normalized=True for existing signatures.
    """
    data = as_expression(counts) if normalized else normalize(counts, scale_factor=1e4)
    if data.shape[1] < 3 or n_pcs < 1 or n_neighbors < 1 or silhouette_repeats < 1 or silhouette_sample_size < 3:
        raise ValueError("Clustering needs three cells and positive dimensions/neighbors/repeats")
    resolutions = sorted(set(float(x) for x in resolutions))
    if not resolutions or not np.isfinite(resolutions).all() or min(resolutions) <= 0 or not 0 <= prune_snn < 1:
        raise ValueError("Resolutions must be positive; prune_snn must lie in [0,1)")
    features = variable_genes(data, n_features)
    matrix = data.subset(genes=features).dense().T
    sd = matrix.std(axis=0, ddof=1)
    matrix = (matrix - matrix.mean(axis=0)) / np.maximum(sd, 1e-6)
    # Seurat ScaleData caps only the upper tail by default.
    matrix = np.minimum(matrix, 10)
    pcs = PCA(n_components=min(n_pcs, min(matrix.shape) - 1), svd_solver="auto", random_state=seed).fit_transform(matrix)
    k = min(n_neighbors, len(pcs))
    knn = NearestNeighbors(n_neighbors=k, metric="euclidean").fit(pcs).kneighbors(pcs, return_distance=False)
    membership = sparse.csr_matrix((np.ones(knn.size), (np.repeat(np.arange(len(pcs)), k), knn.ravel())), shape=(len(pcs), len(pcs)))
    shared = (membership @ membership.T).tocoo()
    weights = shared.data / (2 * k - shared.data)
    keep = (shared.row != shared.col) & (weights > prune_snn)
    adjacency = sparse.csr_matrix((weights[keep], (shared.row[keep], shared.col[keep])), shape=shared.shape)
    graph = nx.from_scipy_sparse_array(adjacency)
    all_labels = {}
    for resolution in resolutions:
        communities = (nx.community.louvain_communities(graph, weight="weight", resolution=resolution, seed=seed)
                       if graph.number_of_edges() else [{i} for i in range(len(pcs))])
        labels = np.empty(len(pcs), dtype=int)
        for number, community in enumerate(sorted(communities, key=min)):
            labels[list(community)] = number
        all_labels[resolution] = labels
    clustering = pd.DataFrame(all_labels, index=data.cells)
    samples = np.full((silhouette_repeats, len(resolutions)), np.nan)
    sample_size = min(silhouette_sample_size, len(pcs))
    repeats = 1 if sample_size == len(pcs) else silhouette_repeats
    for iteration in range(repeats):
        pos = np.arange(len(pcs)) if repeats == 1 else np.random.default_rng(iteration + 1).choice(len(pcs), sample_size, replace=False)
        distances = pairwise_distances(pcs[pos], metric="euclidean")
        np.fill_diagonal(distances, 0)
        for j, resolution in enumerate(resolutions):
            labels = all_labels[resolution][pos]
            if 1 < len(np.unique(labels)) < len(pos):
                samples[iteration, j] = silhouette_samples(distances, labels, metric="precomputed").mean()
    if repeats == 1:
        samples[:] = samples[0]
    means = np.array([np.nanmean(x) if np.isfinite(x).any() else np.nan for x in samples.T])
    sd = np.array([np.nanstd(x, ddof=1) if np.isfinite(x).sum() > 1 else 0 for x in samples.T])
    if np.isfinite(means).any():
        best = max(res for res, mean in zip(resolutions, means) if mean == np.nanmax(means))
    else:
        raise ValueError("No resolution produced a valid multi-cluster partition; supply cluster labels or adjust resolutions")
    summary = pd.DataFrame({"mean": means, "sd": sd, "n_clusters": clustering.nunique().to_numpy()}, index=resolutions)
    return ClusteringResult(clustering[best].rename("cluster"), pd.DataFrame(pcs, index=data.cells), clustering, summary, best, features)


def top_markers(expression, labels, *, n=5, threshold=0.25):
    """R marker rule: difference in mean scaled expression, retaining cutoff ties."""
    from .data import aligned_series
    frame = as_expression(expression).to_frame()
    labels = aligned_series(labels, frame.columns, "Cluster labels")
    records = []
    for label in labels.unique():
        chosen = labels == label
        if chosen.all():
            continue
        difference = frame.loc[:, chosen].mean(axis=1) - frame.loc[:, ~chosen].mean(axis=1)
        top = difference[difference > threshold].nlargest(n, keep="all")
        records.extend((gene, label, score) for gene, score in top.items())
    return pd.DataFrame(records, columns=["gene", "cluster", "mean_difference"])
