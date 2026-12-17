"""RNA-only SingleViper fitting and held-out prediction of paired ATAC motifs.

Embedded in the standalone notebook. Matrices are cells x features except where
the existing SingleViper API explicitly expects genes x cells.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.stats import rankdata
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from singleviper import ExpressionMatrix, normalize, aracne_to_regulon, viper
from singleviper.preprocessing import ReferenceScaler


SEED = 42
N_GENES = 3000
MIN_TARGETS = 25
N_CLUSTERS = 8
N_PCS = 20


def split_cells(n_cells, seed=SEED):
    train, test = train_test_split(np.arange(n_cells), test_size=.25, random_state=seed)
    return np.sort(train), np.sort(test)


def matrix_hash(counts, genes, cells):
    x = sparse.csc_matrix(counts, dtype=np.int32, copy=True)
    x.sum_duplicates()
    x.sort_indices()
    h = hashlib.sha256()
    for a in [np.asarray(x.shape, dtype=np.int64), x.indptr.astype(np.int64),
              x.indices.astype(np.int64), x.data]:
        h.update(a.tobytes())
    h.update(json.dumps(list(genes)).encode())
    h.update(json.dumps(list(cells)).encode())
    return h.hexdigest()


def rna_preprocessing(counts, genes, cells, train):
    full = normalize(ExpressionMatrix(counts, genes, cells), scale_factor=1e6, log=True).to_frame()
    variance = full.iloc[:, train].var(axis=1, ddof=1)
    selected = variance[variance > 1e-12].nlargest(N_GENES, keep="first").index
    log = full.loc[selected].copy()
    # Cell-state covariates and groups are learned entirely from training RNA.
    scale = StandardScaler().fit(log.iloc[:, train].T)
    z = np.clip(scale.transform(log.T), -10, 10)
    pca = PCA(n_components=N_PCS, svd_solver="randomized", random_state=SEED).fit(z[train])
    pcs = pca.transform(z)
    km = KMeans(n_clusters=N_CLUSTERS, n_init=20, random_state=SEED).fit(pcs[train])
    groups = km.predict(pcs)
    return full, log, pcs, groups, pca.explained_variance_ratio_


def matched_backgrounds(peak_counts, gc, train, n_iterations=100, n_neighbors=200, seed=SEED):
    """User-supplied chromVAR backgrounds matched on GC and training accessibility.

    Random draws from 200 nearest peaks in covariance-whitened two-dimensional
    space, excluding the peak itself. This is a custom background sampler, not
    a reimplementation of chromVAR's default bin/density sampler.
    """
    total = np.asarray(peak_counts[train].sum(axis=0)).ravel().astype(float)
    if (total <= 0).any():
        raise ValueError("Background universe includes a peak unmeasured in training")
    features = np.column_stack([np.log10(total), gc])
    white = np.linalg.solve(np.linalg.cholesky(np.cov(features.T)), features.T).T
    k = min(n_neighbors, len(gc) - 1)
    _, neighbors = cKDTree(white).query(white, k=k + 1, workers=4)
    # Exact duplicates can tie ahead of self, so remove self explicitly.
    candidates = np.stack([row[row != i][:k] for i, row in enumerate(neighbors)])
    rng = np.random.default_rng(seed)
    draw = rng.integers(0, k, size=(len(gc), n_iterations))
    background = candidates[np.arange(len(gc))[:, None], draw].astype(np.int32)
    expected = total / total.sum()
    diagnostics = {
        "gc_abs_difference_median": float(np.median(np.abs(gc[background] - gc[:, None]))),
        "gc_abs_difference_q95": float(np.quantile(np.abs(gc[background] - gc[:, None]), .95)),
        "log10_accessibility_abs_difference_median": float(np.median(
            np.abs(features[background, 0] - features[:, 0, None]))),
        "n_iterations": n_iterations, "n_neighbor_candidates": k,
        "self_matches": int((background == np.arange(len(gc))[:, None]).sum()),
    }
    return background, expected, diagnostics


def chromvar_scores(peak_counts, motif_match, background, expected, threshold=1):
    """chromVAR deviation and Z equations with supplied backgrounds/expectations.

    Uses the forward mapping of each motif-containing peak to its background
    peak; repeated sampled peaks retain multiplicity. SD uses ddof=1, as in R.
    Returns cells x motifs. Undefined/low-expected-count scores stay NaN.
    """
    counts = sparse.csr_matrix(peak_counts, dtype=np.float64)
    annotation = sparse.csc_matrix(motif_match, dtype=np.float64)
    depths = np.asarray(counts.sum(axis=1)).ravel()
    expected_obs = depths[:, None] * np.asarray(expected @ annotation).ravel()[None, :]
    observed = (counts @ annotation).toarray()
    deviation = (observed - expected_obs) / expected_obs
    mean = np.zeros_like(deviation)
    m2 = np.zeros_like(deviation)
    rows, cols = annotation.nonzero()
    for b in range(background.shape[1]):
        # A motif's background is the mapped set of its own peaks.
        bg_annotation = sparse.csc_matrix(
            (np.ones(len(rows)), (background[rows, b], cols)), shape=annotation.shape)
        expected_bg = depths[:, None] * np.asarray(expected @ bg_annotation).ravel()[None, :]
        bg_dev = ((counts @ bg_annotation).toarray() - expected_bg) / expected_bg
        change = bg_dev - mean
        mean += change / (b + 1)
        m2 += change * (bg_dev - mean)
    corrected = deviation - mean
    sd = np.sqrt(m2 / (background.shape[1] - 1))
    z = np.divide(corrected, sd, out=np.full_like(corrected, np.nan), where=sd > 0)
    invalid = (expected_obs < threshold) | ~np.isfinite(z)
    z[invalid] = np.nan
    corrected[invalid] = np.nan
    return z, corrected


def activity_scores(log, train, edges, mode="positive"):
    reference = log.iloc[:, train]
    network = aracne_to_regulon(edges, reference, mode=mode)
    scaler = ReferenceScaler.fit(reference)
    # Each cell is ranked independently; held-out cells never set row moments.
    return viper(scaler.transform(log), network, minsize=MIN_TARGETS, eset_filter=True).T


def nuisance_matrix(qc, groups, pcs=None):
    numeric = np.column_stack([
        np.log1p(qc.rna_umi), np.log1p(qc.atac_peak_counts),
        np.log1p(qc.rna_genes), np.log1p(qc.atac_detected_peaks), qc.rna_mito_fraction,
    ])
    onehot = np.eye(N_CLUSTERS)[np.asarray(groups, dtype=int)][:, 1:]
    x = np.column_stack([numeric, onehot])
    return x if pcs is None else np.column_stack([x, pcs])


def fit_predict(x, y, train, test, alpha=10.):
    scaler = StandardScaler().fit(x[train])
    model = Ridge(alpha=alpha).fit(scaler.transform(x[train]), y[train])
    return model.predict(scaler.transform(x[test])), scaler, model


def corr(x, y, method="pearson"):
    valid = np.isfinite(x) & np.isfinite(y)
    a, b = np.asarray(x)[valid], np.asarray(y)[valid]
    if len(a) < 4 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return np.nan
    if method == "spearman":
        a, b = rankdata(a), rankdata(b)
    return float(np.corrcoef(a, b)[0, 1])


def group_permutation(groups, rng):
    index = np.arange(len(groups))
    for group in np.unique(groups):
        positions = np.flatnonzero(groups == group)
        index[positions] = rng.permutation(positions)
    return index


def bh_adjust(p):
    p = np.asarray(p, dtype=float)
    out = np.full(len(p), np.nan)
    valid = np.flatnonzero(np.isfinite(p))
    order = valid[np.argsort(p[valid])]
    q = p[order] * len(order) / np.arange(1, len(order) + 1)
    out[order] = np.minimum(1, np.minimum.accumulate(q[::-1])[::-1])
    return out


def evaluate(activity, expression, motif_z, motif_info, qc, groups, pcs, train, test,
             permutations=499, bootstraps=1000, seed=SEED, outcome="motif_Z", variant="positive"):
    """Frozen train/test evaluation; no test-based model or feature selection.

    Primary contrast: QC + RNA group + TF expression + activity versus the same
    baseline without activity. A stricter contrast also includes 20 RNA PCs.
    Permutations shuffle residual RNA activity within test RNA groups;
    this is a diagnostic of within-group pairing, not a conditional p-value for
    an individual feature. Cell bootstrap intervals are descriptive, not donor CIs.
    """
    rng = np.random.default_rng(seed)
    nuisance = nuisance_matrix(qc, groups)
    state = nuisance_matrix(qc, groups, pcs)
    rows, prediction_rows = [], []
    shuffle_indices = [group_permutation(np.asarray(groups)[test], rng) for _ in range(permutations)]
    # Stratified bootstrap retains each test RNA group's size.
    strata = [np.flatnonzero(np.asarray(groups)[test] == g) for g in np.unique(np.asarray(groups)[test])]
    boots = np.stack([np.concatenate([rng.choice(s, len(s), replace=True) for s in strata])
                      for _ in range(bootstraps)])
    for tf in sorted(set(activity.columns) & set(motif_z.columns) & set(expression.index)):
        y = motif_z[tf].to_numpy(dtype=float)
        a = activity[tf].to_numpy(dtype=float)
        e = expression.loc[tf].to_numpy(dtype=float)
        if not np.isfinite(y).all() or np.std(y[train]) < 1e-6 or np.std(a[train]) < 1e-6:
            # Exclusions are explicit; no artificial zero scores or predictions.
            rows.append({"tf": tf, "variant": variant, "outcome": outcome,
                         "status": "undefined outcome or constant training feature"})
            continue
        designs = {
            "TF_expression_only": e[:, None],
            "TF_activity_only": a[:, None],
            "QC+RNAgroup": nuisance,
            "expression": np.column_stack([nuisance, e]),
            "activity": np.column_stack([nuisance, a]),
            "expression+activity": np.column_stack([nuisance, e, a]),
            "RNAstate+expression": np.column_stack([state, e]),
            "RNAstate+expression+activity": np.column_stack([state, e, a]),
        }
        predictions = {name: fit_predict(x, y, train, test)[0] for name, x in designs.items()}
        truth = y[test]
        denominator = float(np.sum((truth - truth.mean()) ** 2))
        errors = {name: (truth - p) ** 2 for name, p in predictions.items()}
        delta = (errors["expression"] - errors["expression+activity"]).sum() / denominator
        differences = errors["expression"] - errors["expression+activity"]
        boot_y = truth[boots]
        boot_den = ((boot_y - boot_y.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
        boot_delta = differences[boots].sum(axis=1) / boot_den
        # Train-only residualization for direct within-state associations.
        a_hat = fit_predict(designs["expression"], a, train, test)[0]
        y_hat = predictions["expression"]
        a_resid, y_resid = a[test] - a_hat, truth - y_hat
        pairing_r = corr(a_resid, y_resid)
        # Two-sided within-group pairing null; direction need not be positive.
        null_r = np.asarray([corr(a_resid[ix], y_resid) for ix in shuffle_indices])
        p = (1 + np.sum(np.abs(null_r) >= abs(pairing_r))) / (permutations + 1)
        row = {"tf": tf, "variant": variant, "outcome": outcome, "status": "ok",
               "n_train": len(train), "n_test": len(test),
               "raw_activity_spearman": corr(a[test], truth, "spearman"),
               "raw_expression_spearman": corr(e[test], truth, "spearman"),
               "adjusted_activity_pearson": pairing_r,
               "pairing_permutation_p": p,
               "pairing_null_abs_r_q95": float(np.quantile(np.abs(null_r), .95)),
               "delta_R2_over_expression": float(delta),
               "delta_R2_cell_CI_low": float(np.quantile(boot_delta, .025)),
               "delta_R2_cell_CI_high": float(np.quantile(boot_delta, .975)),
               "delta_R2_over_RNAstate": float((errors["RNAstate+expression"] -
                   errors["RNAstate+expression+activity"]).sum() / denominator),
               "motif_id": str(motif_info.loc[tf, "motif_id"]),
               "n_motif_peaks": int(motif_info.loc[tf, "n_motif_peaks"]),
        }
        for name, error in errors.items():
            row["R2_" + name] = float(1 - error.sum() / denominator)
        rows.append(row)
        prediction_rows.append(pd.DataFrame({"cell": qc.index[test], "tf": tf,
            "variant": variant, "outcome": outcome, "RNA_group": np.asarray(groups)[test],
            "observed": truth, "activity": a[test], "TF_expression": e[test],
            "activity_residual": a_resid, "outcome_residual": y_resid,
            **{"pred_" + name: p for name, p in predictions.items()}}))
    result = pd.DataFrame(rows)
    if len(result) and "pairing_permutation_p" in result:
        result["pairing_permutation_q"] = bh_adjust(result.pairing_permutation_p)
    predictions = pd.concat(prediction_rows, ignore_index=True) if prediction_rows else pd.DataFrame()
    return result, predictions


def motif_specificity(predictions):
    """Matched TF/motif adjusted correlations versus every mismatched motif.

    A rank diagnostic only: similar motifs and coordinated regulators are not
    exchangeable, so ranks must not be interpreted as calibrated p-values.
    """
    a = predictions.pivot(index="cell", columns="tf", values="activity_residual")
    y = predictions.pivot(index="cell", columns="tf", values="outcome_residual").reindex(a.index)
    labels = a.columns.intersection(y.columns)
    a, y = a[labels].to_numpy(), y[labels].to_numpy()
    a = (a - a.mean(axis=0)) / a.std(axis=0)
    y = (y - y.mean(axis=0)) / y.std(axis=0)
    c = a.T @ y / len(a)
    rows = []
    for i, tf in enumerate(labels):
        matched = abs(c[i, i])
        off = np.delete(np.abs(c[i]), i)
        rows.append({"tf": tf, "matched_adjusted_r": c[i, i],
                     "matched_percentile_vs_mismatched": float(np.mean(matched > off)),
                     "largest_mismatched_motif": labels[np.argmax(np.where(np.arange(len(labels)) == i, -1, np.abs(c[i])))],
                     "n_mismatched": len(off)})
    return pd.DataFrame(rows), pd.DataFrame(c, index=labels, columns=labels)
