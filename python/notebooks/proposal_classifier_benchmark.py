"""Proposal experiments: identical logistic classifiers across RNA representations.

Feature maps accept training RNA only. Hyperparameter selection accepts labeled
training features only. Test labels are used by the separate evaluation layer.
"""
from dataclasses import dataclass
import hashlib
import json
import warnings
from time import perf_counter
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (accuracy_score, f1_score, precision_recall_fscore_support,
    average_precision_score, precision_recall_curve, auc)
from sklearn.exceptions import ConvergenceWarning
import singler
from singleviper import ExpressionMatrix, normalize, thin_to_depth, aracne_to_regulon, viper, annotate
from singleviper.preprocessing import ReferenceScaler

SEED = 42
N_GENES = 3000
MIN_TARGETS = 25
C_GRID = [.01, .1, 1., 10., 100.]
LABEL_SIZES = [5, 10, 20, 40, 60]
DEPTHS = [2000, 1500, 1000, 750, 500, 250, 100, 50, 20]
LR_METHODS = ["Expression LR", "Expression matched LR", "Activity LR", "Combined LR",
              "Activity signed LR", "Combined signed LR"]
METHODS = LR_METHODS + ["SingleR", "SingleViper correlation"]
PRIMARY_METHODS = ["Expression LR", "Expression matched LR", "Activity LR", "Combined LR", "SingleR"]


class Infeasible(ValueError):
    pass


def matrix_hash(data):
    m = sparse.csc_matrix(data.values, dtype=np.float64, copy=True)
    m.sum_duplicates()
    m.sort_indices()
    h = hashlib.sha256()
    for a in [np.asarray(m.shape, dtype=np.int64), m.indptr.astype(np.int64), m.indices.astype(np.int64), m.data]:
        h.update(a.tobytes())
    h.update(json.dumps(list(data.genes)).encode())
    h.update(json.dumps(list(data.cells)).encode())
    return h.hexdigest()


def feature_hash(genes):
    return hashlib.sha256("\n".join(genes).encode()).hexdigest()


def sampling_seed(role, depth, repeat, seed=SEED):
    return int(np.random.SeedSequence([seed, role, depth, repeat]).generate_state(1)[0])


def sample_counts(counts, depth, repeat, role):
    sampled = thin_to_depth(counts, depth, exact=True, seed=sampling_seed(role, depth, repeat))
    if not sampled.cells.equals(counts.cells):
        raise AssertionError("Exact UMI sampling changed the fixed cohort")
    np.testing.assert_array_equal(np.asarray(sampled.values.sum(axis=0)).ravel(),
                                  np.full(len(counts.cells), depth))
    difference = sparse.csc_matrix(sampled.values) - sparse.csc_matrix(counts.values)
    if difference.nnz and difference.data.max() > 0:
        raise AssertionError("Sampling added molecules")
    return sampled


def labeled_subset(labels, n_per_class, repeat, seed=SEED):
    """Nested within a repeat; identical selected cells for every representation."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, 2, repeat]))
    chosen = []
    for group in sorted(labels.unique()):
        positions = np.flatnonzero(labels.to_numpy() == group)
        if n_per_class > len(positions):
            raise ValueError("Insufficient labeled training cells")
        chosen.extend(rng.permutation(positions)[:n_per_class])
    return np.sort(chosen)


def training_log(counts):
    full = normalize(counts, scale_factor=1e6, log=True).to_frame()
    variance = full.var(axis=1, ddof=1)
    genes = variance[variance > 1e-12].nlargest(N_GENES, keep="first").index
    if len(genes) < 2:
        raise Infeasible("Fewer than two variable training genes")
    return full.loc[genes], genes


class FeatureMap:
    def __init__(self, counts, edges, cache_record):
        self.log, self.genes = training_log(counts)
        if matrix_hash(counts) != cache_record["reference_hash"]:
            raise AssertionError("Cached network was trained on a different count matrix")
        if feature_hash(self.genes) != cache_record["feature_hash"]:
            raise AssertionError("Cached network has a different training feature universe")
        self.scaler = ReferenceScaler.fit(self.log)
        self.networks, self.activity, self.reasons = {}, {}, {}
        self.reference_hash = cache_record["reference_hash"]
        self.cache_record = cache_record
        for mode in ["positive", "spearman"]:
            try:
                if edges.empty:
                    raise Infeasible(cache_record.get("network_reason") or "No network edges")
                network = aracne_to_regulon(edges, self.log, mode=mode)
                a = viper(self.scaler.transform(self.log), network, minsize=MIN_TARGETS,
                          eset_filter=True)
                keep = a.index[a.std(axis=1, ddof=1) > 1e-6]
                if len(keep) < 2:
                    raise Infeasible("Fewer than two variable activity features")
                self.networks[mode], self.activity[mode] = network, a.loc[keep].T
            except (Infeasible, ValueError) as error:
                # Only known regulon/data constraints are legitimate infeasibility.
                if not isinstance(error, Infeasible) and "No regulons" not in str(error):
                    raise
                self.reasons[mode] = str(error)
        self.n_activity = len(self.activity["positive"].columns) if "positive" in self.activity else 0

    def train_features(self):
        return self._assemble(self.log, self.activity)

    def _assemble(self, log, activity):
        expr = np.ascontiguousarray(log.to_numpy().T)
        features = {"Expression LR": (expr, None)}
        if self.n_activity >= 2:
            features["Expression matched LR"] = (expr[:, :self.n_activity], None)
        for mode, suffix in [("positive", ""), ("spearman", " signed")]:
            if mode in activity:
                a = np.ascontiguousarray(activity[mode].to_numpy())
                features[f"Activity{suffix} LR"] = (a, None)
                features[f"Combined{suffix} LR"] = (np.column_stack([expr, a]), expr.shape[1])
        return features

    def transform(self, counts):
        log = normalize(counts, scale_factor=1e6, log=True).to_frame().loc[self.genes]
        activities = {}
        for mode, network in self.networks.items():
            a = viper(self.scaler.transform(log), network, minsize=MIN_TARGETS, eset_filter=True)
            activities[mode] = a.loc[self.activity[mode].columns].T
        return self._assemble(log, activities), log, activities


@dataclass
class LogisticFit:
    scaler: object
    factors: np.ndarray
    classifier: object
    details: dict

    def predict(self, x, classes):
        z = self.scaler.transform(x) * self.factors
        probs = self.classifier.predict_proba(z)
        order = pd.Index(self.classifier.classes_).get_indexer(classes)
        if (order < 0).any():
            raise AssertionError("Logistic class order mismatch")
        return self.classifier.predict(z), probs[:, order]


def block_factors(n_features, expression_split=None):
    if expression_split is None:
        return np.full(n_features, 1 / np.sqrt(n_features))
    if not 0 < expression_split < n_features:
        raise ValueError("Invalid expression/activity split")
    return np.r_[np.full(expression_split, 1 / np.sqrt(expression_split)),
                 np.full(n_features-expression_split, 1 / np.sqrt(n_features-expression_split))]


def fit_logistic(x, labels, *, expression_split=None, seed=SEED, c_grid=C_GRID):
    """Tune C by 3-fold training-only macro F1; standardize inside each fold.

    Each feature block gets unit per-feature variance and 1/sqrt(block dimension)
    scaling. This gives the two combined blocks equal total variance, and keeps
    the regularization grid comparable for different representation dimensions.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(labels, dtype=str)
    if x.shape[0] != len(y) or x.shape[1] < 2 or not np.isfinite(x).all():
        raise Infeasible("Invalid or insufficient classifier features")
    classes, counts = np.unique(y, return_counts=True)
    folds = min(3, int(counts.min()))
    if len(classes) < 2 or folds < 2:
        raise Infeasible("Insufficient labeled training cells for inner CV")
    factors = block_factors(x.shape[1], expression_split)
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    cv_scores = {float(c): [] for c in c_grid}
    warning_count = 0
    for tr, va in splitter.split(x, y):
        scaler = StandardScaler().fit(x[tr])
        ztr, zva = scaler.transform(x[tr]) * factors, scaler.transform(x[va]) * factors
        for c in c_grid:
            model = LogisticRegression(C=c, solver="lbfgs", max_iter=1500, tol=1e-4)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                model.fit(ztr, y[tr])
            warning_count += sum(issubclass(w.category, ConvergenceWarning) for w in caught)
            pred = model.predict(zva)
            cv_scores[float(c)].append(f1_score(y[va], pred, labels=classes, average="macro", zero_division=0))
    best_c = max(sorted(cv_scores), key=lambda c: (np.mean(cv_scores[c]), -c))
    scaler = StandardScaler().fit(x)
    final = LogisticRegression(C=best_c, solver="lbfgs", max_iter=1500, tol=1e-4)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        final.fit(scaler.transform(x) * factors, y)
    warning_count += sum(issubclass(w.category, ConvergenceWarning) for w in caught)
    details = {"selected_C": best_c, "inner_cv_macro_f1": float(np.mean(cv_scores[best_c])),
               "n_features": x.shape[1], "n_inner_folds": folds,
               "convergence_warnings": warning_count, "final_iterations": int(final.n_iter_.max()),
               "cv_grid_scores": json.dumps({str(c): scores for c, scores in cv_scores.items()})}
    return LogisticFit(scaler, factors, final, details)


def fit_classifiers(feature_map, labels, chosen, *, seed=SEED):
    features = feature_map.train_features()
    y = labels.iloc[chosen]
    models, detail = {}, {}
    for method in METHODS:
        start = perf_counter()
        try:
            if method in LR_METHODS:
                if method not in features:
                    mode = "spearman" if "signed" in method else "positive"
                    raise Infeasible(feature_map.reasons.get(mode, "No activity dimensions for matched control"))
                x, split = features[method]
                models[method] = fit_logistic(x[chosen], y, expression_split=split, seed=seed)
                detail[method] = {"fit_success": True, "reason": "", **models[method].details}
            elif method == "SingleR":
                model = singler.train_single(
                    np.ascontiguousarray(feature_map.log.iloc[:, chosen].to_numpy()), y.tolist(),
                    feature_map.genes.tolist(), test_features=feature_map.genes.tolist(),
                    marker_method="classic", aggregate=False, num_threads=2)
                if model.num_markers() < 2:
                    raise Infeasible("SingleR selected fewer than two markers")
                models[method] = model
                detail[method] = {"fit_success": True, "reason": "", "n_features": model.num_markers()}
            else:
                if "positive" not in feature_map.activity:
                    raise Infeasible(feature_map.reasons.get("positive", "No activity features"))
                models[method] = (feature_map.activity["positive"].iloc[chosen].T, y)
                detail[method] = {"fit_success": True, "reason": "", "n_features": feature_map.n_activity}
        except Infeasible as error:
            models[method] = None
            detail[method] = {"fit_success": False, "reason": str(error), "n_features": 0}
        detail[method]["classifier_fit_seconds"] = perf_counter() - start
    return models, detail


def predict_classifiers(feature_map, models, transformed, classes):
    features, log, activity = transformed
    n = log.shape[1]
    output = {}
    for method in METHODS:
        if models[method] is None:
            output[method] = (np.full(n, "Unassigned", dtype=object), None)
        elif method in LR_METHODS:
            output[method] = models[method].predict(features[method][0], classes)
        elif method == "SingleR":
            prediction = singler.classify_single(np.ascontiguousarray(log.to_numpy()), models[method],
                quantile=.8, use_fine_tune=True, fine_tune_threshold=.05, num_threads=2)
            scores = np.column_stack([np.asarray(prediction["scores"][label]) for label in classes])
            output[method] = (np.asarray(prediction["best"], dtype=str), scores)
        else:
            ref, labels = models[method]
            result = annotate(activity["positive"].T, ref, labels, metric="pearson",
                              drop_constant_rows=False, return_scores=True)
            scores = np.column_stack([np.nanmax(result.scores.loc[:, labels.index[labels == label]], axis=1)
                                      for label in classes])
            output[method] = (result.labels.fillna("Unassigned").to_numpy(), scores)
    return output


def classification_metrics(truth, predicted, scores, classes):
    y = np.asarray(truth)
    pred = np.asarray(predicted)
    precision, recall, f1, support = precision_recall_fscore_support(
        y, pred, labels=classes, average=None, zero_division=0)
    valid_scores = scores is not None and np.asarray(scores).shape == (len(y), len(classes)) and np.isfinite(scores).all()
    ap, prauc = [], []
    for i, label in enumerate(classes):
        if valid_scores:
            binary = (y == label).astype(int)
            ap.append(average_precision_score(binary, scores[:, i]))
            p, r, _ = precision_recall_curve(binary, scores[:, i])
            prauc.append(auc(r, p))
        else:
            ap.append(np.nan)
            prauc.append(np.nan)
    summary = {"accuracy": accuracy_score(y, pred), "macro_f1": float(f1.mean()),
        "macro_precision": float(precision.mean()), "macro_recall": float(recall.mean()),
        "macro_ap": float(np.mean(ap)), "macro_pr_auc": float(np.mean(prauc)),
        "effective_macro_ap": float(np.mean(ap)) if valid_scores else 0.,
        "effective_macro_pr_auc": float(np.mean(prauc)) if valid_scores else 0.,
        "assignment_coverage": float(np.mean(pred != "Unassigned")), "valid_class_scores": valid_scores}
    per_class = pd.DataFrame({"class": classes, "precision": precision, "recall": recall,
                             "f1": f1, "support": support, "average_precision": ap, "pr_auc": prauc})
    return summary, per_class


def load_cache_record(cache, key):
    record = cache["records"][key]
    raw = cache["edge_text"].get(key)
    if raw is None:
        edges = pd.DataFrame(columns=["regulator", "target", "mi"])
    else:
        import io
        encoded = raw.encode()
        if hashlib.sha256(encoded).hexdigest() != record["embedded_edges_sha256"]:
            raise AssertionError("Embedded network checksum mismatch")
        edges = pd.read_csv(io.StringIO(raw), sep="\t")
    return record, edges


def bootstrap_advantages(predictions, repeats=1000, seed=SEED):
    """Paired resampling of draw IDs and cells within class, conditional on fits.

    Exploratory pointwise intervals; no donor inference or correction for testing
    many conditions. Repeated UMI draws share the same test cells.
    """
    rng = np.random.default_rng(seed)
    comparisons = [("Activity LR", "Expression LR"), ("Combined LR", "Expression LR"),
                   ("Activity LR", "Expression matched LR"), ("Combined LR", "SingleR"),
                   ("Activity signed LR", "Expression LR"), ("Combined signed LR", "Expression LR"),
                   ("Activity signed LR", "Expression matched LR"), ("Activity LR", "SingleR"),
                   ("Activity signed LR", "SingleR"), ("Combined signed LR", "SingleR")]
    rows = []
    groupcols = ["experiment", "depth", "n_labels_per_class"]
    for condition, frame in predictions.groupby(groupcols, dropna=False, sort=False):
        identifiers = ["repeat", "cell"]
        all_methods = set(frame.method)
        for candidate, baseline in comparisons:
            if not {candidate, baseline}.issubset(all_methods):
                continue
            a = frame[frame.method == candidate].set_index(identifiers)
            b = frame[frame.method == baseline].set_index(identifiers).reindex(a.index)
            if b.truth.isna().any() or not np.array_equal(a.truth.to_numpy(), b.truth.to_numpy()):
                raise AssertionError("Unpaired comparison")
            draws = sorted(a.index.get_level_values("repeat").unique())
            cells = a.xs(draws[0], level="repeat").index
            y = a.xs(draws[0], level="repeat").truth.reindex(cells).to_numpy()
            classes = sorted(np.unique(y))
            encoded = {label: i for i, label in enumerate(classes)}
            yy = np.asarray([encoded[label] for label in y])
            aa = np.stack([a.xs(d, level="repeat").prediction.reindex(cells).map(encoded).fillna(-1).to_numpy(dtype=int) for d in draws])
            bb = np.stack([b.xs(d, level="repeat").prediction.reindex(cells).map(encoded).fillna(-1).to_numpy(dtype=int) for d in draws])
            def macro(values, truth):
                # rows are independent bootstrap samples, columns sampled cells/draws
                output = np.zeros(values.shape[0])
                for k in range(len(classes)):
                    tp = ((values == k) & (truth == k)).sum(axis=1)
                    fp = ((values == k) & (truth != k)).sum(axis=1)
                    fn = ((values != k) & (truth == k)).sum(axis=1)
                    output += np.divide(2*tp, 2*tp+fp+fn, out=np.zeros_like(tp,dtype=float), where=(2*tp+fp+fn)>0)
                return output / len(classes)
            # Point estimate is the mean of per-draw paired macro-F1 differences.
            observed = np.mean(macro(aa, yy[None, :]) - macro(bb, yy[None, :]))
            strata = [np.flatnonzero(yy == k) for k in range(len(classes))]
            boot = []
            for start in range(0, repeats, 100):
                size = min(100, repeats-start)
                draw_ix = rng.integers(0, len(draws), size=(size, len(draws)))
                cell_ix = np.stack([np.concatenate([rng.choice(s, len(s), replace=True) for s in strata])
                                    for _ in range(size)])
                av = aa[draw_ix[:, :, None], cell_ix[:, None, :]].reshape(size*len(draws), len(cells))
                bv = bb[draw_ix[:, :, None], cell_ix[:, None, :]].reshape(size*len(draws), len(cells))
                truth = np.broadcast_to(yy[cell_ix][:, None, :], (size, len(draws), len(cells))).reshape(size*len(draws), len(cells))
                differences = (macro(av, truth) - macro(bv, truth)).reshape(size, len(draws)).mean(axis=1)
                boot.extend(differences)
            rows.append({**dict(zip(groupcols, condition)), "candidate": candidate, "baseline": baseline,
                         "delta_macro_f1": observed, "CI_low": float(np.quantile(boot, .025)),
                         "CI_high": float(np.quantile(boot, .975)), "n_draws": len(draws), "n_test_cells": len(cells)})
    return pd.DataFrame(rows)


def run_experiments(counts, metadata, cache, output_dir, *, progress=None,
                    label_repeats=10, umi_repeats=5, strict_repeats=5, bootstraps=1000):
    """All proposed exploratory comparisons on one frozen outer split."""
    from pathlib import Path
    from importlib.metadata import version
    import sys
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    reference_ids = metadata.index[metadata.split == "reference"]
    query_ids = metadata.index[metadata.split == "query"]
    if not reference_ids.intersection(query_ids).empty:
        raise AssertionError("Training/test overlap")
    ref, query = counts.subset(cells=reference_ids), counts.subset(cells=query_ids)
    labels, truth = metadata.loc[reference_ids, "label"], metadata.loc[query_ids, "label"]
    classes = sorted(labels.unique())
    original_query_hash = matrix_hash(query)
    metric_rows, prediction_rows, class_rows, fit_rows, audits = [], [], [], [], []
    labels_used = []
    fit_counter = 0

    def update(message):
        state = {"message": message, "classifier_contexts": fit_counter,
                 "evaluated_method_conditions": len(metric_rows)}
        (output_dir / "progress.json").write_text(json.dumps(state, indent=2) + "\n")
        if progress is not None:
            progress(state)

    def mapping(data, key):
        record, edges = load_cache_record(cache, key)
        return FeatureMap(data, edges, record)

    def fit(context, y, chosen, key, seed=SEED):
        nonlocal fit_counter
        fit_counter += 1
        update(f"Fitting {key}")
        models, details = fit_classifiers(context, y, chosen, seed=seed)
        train_ids = context.log.columns[chosen]
        if not train_ids.intersection(query_ids).empty:
            raise AssertionError("Test cells reached classifier training")
        for method in METHODS:
            fit_rows.append({"fit_id": key, "method": method, "n_labeled_cells": len(chosen),
                "n_training_RNA_cells": context.log.shape[1], "RNA_reference_hash": context.reference_hash,
                "training_gene_hash": feature_hash(context.genes),
                "n_activity_features": context.n_activity, **details[method]})
        labels_used.append({"fit_id": key, "cells": train_ids.tolist(),
                            "labels": y.iloc[chosen].tolist(), "RNA_pool_size": context.log.shape[1]})
        return models, details

    def record(context, models, details, data, *, experiment, depth, size, repeat, fit_id, transformed=None):
        if transformed is None:
            transformed = context.transform(data)
        outputs = predict_classifiers(context, models, transformed, classes)
        common = {"experiment": experiment, "depth": depth, "n_labels_per_class": size,
                  "repeat": repeat, "fit_id": fit_id, "n_training_RNA_cells": context.log.shape[1]}
        for method, (pred, scores) in outputs.items():
            metrics, per_class = classification_metrics(truth.to_numpy(), pred, scores, classes)
            if details[method]["fit_success"] and not metrics["valid_class_scores"]:
                raise AssertionError(f"Undefined class scores for a successful model: {common}, {method}")
            metric_rows.append({**common, "method": method, **metrics,
                "fit_success": details[method]["fit_success"], "reason": details[method]["reason"],
                "selected_C": details[method].get("selected_C", np.nan),
                "n_features": details[method]["n_features"]})
            for name, value in {**common, "method": method}.items():
                per_class[name] = value
            class_rows.append(per_class)
            frame = pd.DataFrame({**common, "method": method, "cell": query_ids,
                                  "truth": truth.to_numpy(), "prediction": pred})
            for i, label in enumerate(classes):
                frame["score_" + label] = scores[:, i] if scores is not None else np.nan
            prediction_rows.append(frame)
        hash_now = matrix_hash(query)
        if hash_now != original_query_hash:
            raise AssertionError("Experiment modified original test counts")
        audits.append({**common, "original_query_hash": hash_now,
                       "evaluated_query_hash": matrix_hash(data),
                       "query_intentionally_thinned": depth > 0 and experiment in ["query_depth", "label_query_depth", "matched_depth"],
                       "query_cell_ids_unchanged": data.cells.equals(query_ids),
                       "n_query_cells": len(data.cells)})

    base = mapping(ref, "original")
    full_chosen = np.arange(len(labels))
    base_models, base_details = fit(base, labels, full_chosen, "original")
    original_transform = base.transform(query)
    record(base, base_models, base_details, query, experiment="baseline", depth=0, size=60,
           repeat=0, fit_id="original", transformed=original_transform)
    # All representations and the SingleR reference stay fixed while test UMIs vary.
    for depth in DEPTHS:
        for repeat in range(umi_repeats):
            data = sample_counts(query, depth, repeat, role=0)
            record(base, base_models, base_details, data, experiment="query_depth", depth=depth,
                   size=60, repeat=repeat, fit_id="original")
        update(f"Completed test UMI depth {depth}")

    # Label efficiency: a fixed unlabeled RNA pool from the outer training partition.
    # Inner classifier scalers are still refitted within the labeled CV folds.
    for repeat in range(label_repeats):
        shallow = {d: sample_counts(query, d, repeat, role=0) for d in [500, 100]}
        shallow_transform = {d: base.transform(data) for d, data in shallow.items()}
        for size in LABEL_SIZES:
            chosen = labeled_subset(labels, size, repeat)
            key = "original" if size == 60 else f"labels_{size}_{repeat}"
            if size == 60:
                models, details = base_models, base_details
            else:
                models, details = fit(base, labels, chosen, key,
                                      seed=sampling_seed(3, size, repeat))
            record(base, models, details, query, experiment="label_efficiency", depth=0, size=size,
                   repeat=repeat, fit_id=key, transformed=original_transform)
            for depth, data in shallow.items():
                record(base, models, details, data, experiment="label_query_depth", depth=depth,
                       size=size, repeat=repeat, fit_id=key, transformed=shallow_transform[depth])
        update(f"Completed nested labeled-cell repeat {repeat+1}/{label_repeats}")

    # Reference UMI changes: verify the exact per-draw network, recompute activities,
    # and freshly tune/refit every classifier. Test RNA stays at original counts.
    for depth in DEPTHS:
        for repeat in range(umi_repeats):
            data = sample_counts(ref, depth, repeat, role=1)
            key = f"reference_{depth}_{repeat}"
            context = mapping(data, key)
            models, details = fit(context, labels, full_chosen, key)
            record(context, models, details, query, experiment="reference_depth", depth=depth,
                   size=60, repeat=repeat, fit_id=key)
            # Same fitted low-depth model, with test RNA at the matching UMI depth.
            # This separates clean-training/sparse-test shift from matched-depth learning.
            matched_query = sample_counts(query, depth, repeat, role=0)
            record(context, models, details, matched_query, experiment="matched_depth", depth=depth,
                   size=60, repeat=repeat, fit_id=key)
        update(f"Completed reference UMI depth {depth}")

    # Total-data efficiency sensitivity: no unlabeled RNA outside the chosen subset.
    for repeat in range(strict_repeats):
        for size in LABEL_SIZES:
            chosen = labeled_subset(labels, size, repeat)
            if size == 60:
                context, models, details, key = base, base_models, base_details, "original"
            else:
                key = f"strict_{size}_{repeat}"
                data = ref.subset(cells=reference_ids[chosen])
                context = mapping(data, key)
                local_labels = labels.loc[data.cells]
                models, details = fit(context, local_labels, np.arange(len(data.cells)), key,
                                      seed=sampling_seed(3, size, repeat))
            record(context, models, details, query, experiment="strict_data_efficiency", depth=0,
                   size=size, repeat=repeat, fit_id=key)
        update(f"Completed strict RNA-pool repeat {repeat+1}/{strict_repeats}")

    metrics = pd.DataFrame(metric_rows)
    predictions = pd.concat(prediction_rows, ignore_index=True)
    per_class = pd.concat(class_rows, ignore_index=True)
    fits = pd.DataFrame(fit_rows)
    audits = pd.DataFrame(audits)
    metrics.to_csv(output_dir / "all_metrics.csv", index=False)
    predictions.to_csv(output_dir / "all_test_predictions.csv.gz", index=False)
    per_class.to_csv(output_dir / "per_class_metrics.csv", index=False)
    fits.to_csv(output_dir / "classifier_fits_and_CV.csv", index=False)
    audits.to_csv(output_dir / "query_integrity_audit.csv", index=False)
    (output_dir / "labeled_training_cells.json").write_text(json.dumps(labels_used, indent=2) + "\n")
    columns = ["experiment", "depth", "n_labels_per_class", "method"]
    summary = metrics.groupby(columns, as_index=False).agg(
        macro_f1_mean=("macro_f1", "mean"), macro_f1_sd=("macro_f1", "std"),
        macro_ap_mean=("macro_ap", "mean"), macro_pr_auc_mean=("macro_pr_auc", "mean"),
        effective_macro_ap_mean=("effective_macro_ap", "mean"),
        effective_macro_pr_auc_mean=("effective_macro_pr_auc", "mean"),
        accuracy_mean=("accuracy", "mean"), fit_success_rate=("fit_success", "mean"),
        assignment_coverage=("assignment_coverage", "mean"), n_draws=("repeat", "size"),
        n_features_mean=("n_features", "mean"))
    summary.to_csv(output_dir / "summary_by_condition.csv", index=False)
    update("Computing paired exploratory intervals")
    intervals = bootstrap_advantages(predictions, repeats=bootstraps)
    intervals.to_csv(output_dir / "paired_macro_F1_advantages.csv", index=False)
    thresholds = []
    for (experiment, depth, method), group in summary.query(
            "experiment in ['label_efficiency', 'label_query_depth', 'strict_data_efficiency']").groupby(["experiment", "depth", "method"]):
        reached = group[(group.macro_f1_mean >= .9) & (group.fit_success_rate == 1)]
        thresholds.append({"experiment": experiment, "depth": depth, "method": method,
                           "target_macro_f1": .9, "minimum_tested_labels_per_class":
                           int(reached.n_labels_per_class.min()) if len(reached) else np.nan,
                           "target_reached": bool(len(reached))})
    threshold_table = pd.DataFrame(thresholds)
    threshold_table.to_csv(output_dir / "minimum_labels_for_macro_F1_0_9.csv", index=False)
    curve = summary[summary.experiment != "baseline"].groupby(["experiment", "method"], as_index=False).agg(
        mean_macro_f1_across_tested_conditions=("macro_f1_mean", "mean"),
        mean_effective_macro_ap=("effective_macro_ap_mean", "mean"),
        mean_fit_success_rate=("fit_success_rate", "mean"))
    curve.to_csv(output_dir / "curve_average_summary.csv", index=False)
    manifest = {"seed": SEED, "C_grid": C_GRID, "C_selection": "3-fold training-only macro F1; smallest C breaks ties",
        "feature_scaling": "Inner-fold StandardScaler; each block divided by sqrt(block feature count)",
        "depths": DEPTHS, "label_sizes": LABEL_SIZES, "label_repeats": label_repeats,
        "UMI_repeats": umi_repeats, "strict_repeats": strict_repeats, "cell_bootstraps": bootstraps,
        "classes": classes, "n_train": len(reference_ids), "n_test": len(query_ids),
        "baseline_activity_features": base.n_activity,
        "RNA_network_policy": cache["policy"], "unlabeled_training_pool_in_label_experiment": len(reference_ids),
        "inner_CV_policy": "RNA feature map is fixed using outer-training unlabeled RNA; supervised scaler/CV uses only current labeled training folds",
        "test_hash_unchanged": bool((audits.original_query_hash == original_query_hash).all()),
        "original_test_hash": original_query_hash, "test_ids_unchanged": bool(audits.query_cell_ids_unchanged.all()),
        "n_classifier_contexts": fit_counter, "n_method_fit_attempts": len(fits),
        "n_evaluated_method_conditions": len(metrics), "n_test_prediction_rows": len(predictions),
        "convergence_warning_count": int(fits.convergence_warnings.fillna(0).sum()),
        "failure_policy": "No fallback; unassigned predictions score zero F1/accuracy. AP/PR-AUC undefined on failure; effective summaries assign operational utility zero.",
        "SingleR_score_policy": "Returned per-class correlation scores for AP/PR-AUC; fine-tuned labels for F1/accuracy. Scores are not probabilities.",
        "versions": {name: version(name) for name in ["numpy", "pandas", "scipy", "scikit-learn", "singler", "networkx"]},
        "python": sys.version,
        "scope": "One previously explored 360-cell, four-ADT-phenotype cohort; exploratory pointwise comparisons, no independent donor replication"}
    (output_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    update("All experiments and intervals completed")
    return {"metrics": metrics, "summary": summary, "predictions": predictions, "per_class": per_class,
            "fits": fits, "audit": audits, "intervals": intervals, "thresholds": threshold_table,
            "curve_summary": curve, "manifest": manifest}
