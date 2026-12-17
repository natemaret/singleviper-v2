"""Training-only UMI perturbations, with independently retrained SV and SingleR.

This module is embedded into the reference-depth notebook. Fitting functions
accept reference data only; query counts and labels never enter model training.
"""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
from time import perf_counter
import numpy as np
import pandas as pd
from scipy import sparse
import singler
from sklearn.metrics import accuracy_score, f1_score
from singleviper import (
    ExpressionMatrix, normalize, thin_to_depth, generate_metacells, ARACNeRunner,
    aracne_to_regulon, viper, annotate,
)
from singleviper.preprocessing import ReferenceScaler


class TrainingInfeasible(ValueError):
    """A sampled reference cannot support the configured model requirements."""


def matrix_hash(data):
    matrix = sparse.csc_matrix(data.values, dtype=np.float64, copy=True)
    matrix.sum_duplicates()
    matrix.sort_indices()
    digest = hashlib.sha256()
    for array in (np.asarray(matrix.shape, dtype=np.int64), matrix.indptr.astype(np.int64),
                  matrix.indices.astype(np.int64), matrix.data):
        digest.update(array.tobytes())
    digest.update(json.dumps(list(data.genes)).encode())
    digest.update(json.dumps(list(data.cells)).encode())
    return digest.hexdigest()


def sampling_seed(seed, depth, repeat):
    return int(np.random.SeedSequence([seed, 1, depth, repeat]).generate_state(1)[0])


def downsample_reference(original, depth, repeat, seed):
    sampled = thin_to_depth(original, depth, exact=True, seed=sampling_seed(seed, depth, repeat))
    if not sampled.cells.equals(original.cells):
        raise AssertionError("Reference cell IDs changed during thinning")
    totals = np.asarray(sampled.values.sum(axis=0)).ravel()
    np.testing.assert_array_equal(totals, np.full(len(original.cells), depth))
    difference = sparse.csc_matrix(sampled.values) - sparse.csc_matrix(original.values)
    if difference.nnz and difference.data.max() > 0:
        raise AssertionError("Thinning added molecules")
    return sampled


@dataclass
class TrainingSettings:
    n_genes: int = 3000
    min_regulon_targets: int = 25
    min_tf_detection: float = .10
    n_neighbors: int = 5
    threads: int = 4
    seed: int = 42


def reference_features(reference_counts, n_genes):
    # All library molecules contribute to normalization before feature selection.
    full_log = normalize(reference_counts, scale_factor=1e6, log=True).to_frame()
    variance = full_log.var(axis=1, ddof=1)
    selected = variance[variance > 1e-12].nlargest(n_genes, keep="first").index
    if len(selected) < 2:
        raise TrainingInfeasible("Fewer than two variable reference genes")
    return full_log.loc[selected].copy(), selected


def fit_singler(reference_log, reference_labels, settings):
    """Retrain classic markers and the SingleR reference index from this draw."""
    trained = singler.train_single(
        np.ascontiguousarray(reference_log.to_numpy()), reference_labels.tolist(),
        reference_log.index.tolist(), test_features=reference_log.index.tolist(),
        marker_method="classic", num_de=None, aggregate=False, num_threads=settings.threads)
    if trained.num_markers() < 2:
        raise TrainingInfeasible("SingleR selected fewer than two reference marker genes")
    return trained


def fit_singleviper(reference_counts, reference_log, labels, genes, all_tfs, executable, run_dir, settings):
    """Rebuild neighbors, metacells, TF eligibility, ARACNe, scaler and activities."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=False)
    detection = np.asarray((reference_counts.values > 0).mean(axis=1)).ravel()
    detected = set(reference_counts.genes[detection >= settings.min_tf_detection])
    regulators = sorted(set(all_tfs).intersection(genes).intersection(detected))
    details = {"n_candidate_tfs": len(regulators), "n_edges": 0, "n_activity_features": 0,
               "network_rebuilt": False, "network_sha256": None, "network_path": None}
    if not regulators:
        raise TrainingInfeasible("No curated TFs pass current-reference feature/detection filters")
    regulator_file = run_dir / "detected_reference_tfs.txt"
    regulator_file.write_text("\n".join(regulators) + "\n")
    metacells = generate_metacells(
        reference_counts, ["reference"] * len(reference_counts.cells),
        n_neighbors=settings.n_neighbors, size_threshold=50, sub_size=200, seed=settings.seed)
    # Low-depth references can lose genes entirely. ARACNe uses the measured
    # reference metacell rows, while the analysis gene universe is already ref-only.
    raw_metacells = metacells.raw["reference"]
    measured_genes = genes.intersection(raw_metacells.genes, sort=False)
    expression = raw_metacells.subset(genes=measured_genes)
    runner = ARACNeRunner(executable, {"tfs": regulator_file}, threads=settings.threads, seed=settings.seed)
    network_path = runner.run({"reference": expression}, run_dir / "aracne")[0]
    details.update({"network_rebuilt": True, "network_path": str(network_path),
                    "network_sha256": hashlib.sha256(network_path.read_bytes()).hexdigest()})
    edges = pd.read_csv(network_path, sep="\t").iloc[:, :3]
    edges.columns = ["regulator", "target", "mi"]
    details["n_edges"] = len(edges)
    (run_dir / "network_diagnostics.json").write_text(json.dumps(details, indent=2) + "\n")
    if edges.empty:
        raise TrainingInfeasible("Fresh ARACNe run produced no significant network edges")
    regulons = aracne_to_regulon(edges, reference_log, mode="positive")
    scaler = ReferenceScaler.fit(reference_log)
    try:
        activity = viper(scaler.transform(reference_log), regulons,
                         minsize=settings.min_regulon_targets, eset_filter=True)
    except ValueError as error:
        if "No regulons" in str(error):
            raise TrainingInfeasible(str(error)) from error
        raise
    variable = activity.index[activity.std(axis=1, ddof=1) > 1e-6]
    details["n_activity_features"] = len(variable)
    (run_dir / "network_diagnostics.json").write_text(json.dumps(details, indent=2) + "\n")
    if len(variable) < 2:
        raise TrainingInfeasible("Fewer than two variable activity features survive the freshly trained network")
    return {"regulons": regulons, "scaler": scaler, "activity": activity.loc[variable],
            "genes": genes, "labels": labels, "settings": settings}, details


def fit_models(reference_counts, reference_labels, all_tfs, executable, run_dir, settings):
    """Return fresh models and explicit failure statuses. No query argument exists."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=False)
    original_hash = matrix_hash(reference_counts)
    started = perf_counter()
    reference_log, genes = reference_features(reference_counts, settings.n_genes)
    preprocessing_seconds = perf_counter() - started
    reference_log.index.to_series().to_csv(run_dir / "analysis_genes.txt", index=False, header=False)
    rows, models = {}, {}
    started = perf_counter()
    try:
        models["SingleR"] = fit_singler(reference_log, reference_labels, settings)
        rows["SingleR"] = {"fit_success": True, "reason": "", "n_markers": models["SingleR"].num_markers()}
    except (ValueError, RuntimeError) as error:
        models["SingleR"] = None
        rows["SingleR"] = {"fit_success": False, "reason": f"{type(error).__name__}: {error}", "n_markers": 0}
    rows["SingleR"]["fit_seconds"] = perf_counter() - started + preprocessing_seconds
    started = perf_counter()
    sv_dir = run_dir / "singleviper"
    try:
        models["SingleViper"], detail = fit_singleviper(
            reference_counts, reference_log, reference_labels, genes, all_tfs, executable, sv_dir, settings)
        rows["SingleViper"] = {"fit_success": True, "reason": "", **detail}
    except TrainingInfeasible as error:
        models["SingleViper"] = None
        details_path = sv_dir / "network_diagnostics.json"
        details = json.loads(details_path.read_text()) if details_path.exists() else {
            "n_candidate_tfs": 0, "n_edges": 0, "n_activity_features": 0, "network_rebuilt": False,
            "network_sha256": None, "network_path": None}
        rows["SingleViper"] = {"fit_success": False, "reason": str(error), **details}
    rows["SingleViper"]["fit_seconds"] = perf_counter() - started + preprocessing_seconds
    # Subprocess/ARACNe execution errors are deliberately not caught as biological
    # failures: missing binaries or crashes must stop execution and show their log.
    for method, row in rows.items():
        row.update({"n_selected_genes": len(genes), "reference_hash": original_hash,
                    "feature_hash": hashlib.sha256("\n".join(genes).encode()).hexdigest()})
    if matrix_hash(reference_counts) != original_hash:
        raise AssertionError("Model fitting modified reference counts")
    (run_dir / "fit_status.json").write_text(json.dumps(rows, indent=2) + "\n")
    return models, rows, genes


def predict_models(models, fit_rows, genes, query_log_all, reference_labels, query_ids, settings):
    """Apply each freshly fitted model to the same unperturbed query expression."""
    test = query_log_all.loc[genes, query_ids].copy()
    predictions, records = {}, {}
    for method in ["SingleViper", "SingleR"]:
        started = perf_counter()
        if models[method] is None:
            predictions[method] = pd.Series("Unassigned", index=query_ids)
            records[method] = {"prediction_success": False, "prediction_reason": fit_rows[method]["reason"]}
            records[method]["prediction_seconds"] = perf_counter() - started
            continue
        try:
            if method == "SingleViper":
                model = models[method]
                activity = viper(model["scaler"].transform(test), model["regulons"],
                                 minsize=settings.min_regulon_targets, eset_filter=True).loc[model["activity"].index]
                labels = annotate(activity, model["activity"], reference_labels,
                                  metric="pearson", drop_constant_rows=False, return_scores=False).labels
                predictions[method] = labels.reindex(query_ids).fillna("Unassigned")
            else:
                output = singler.classify_single(
                    np.ascontiguousarray(test.to_numpy()), models[method], quantile=.8,
                    use_fine_tune=True, fine_tune_threshold=.05, num_threads=settings.threads)
                predictions[method] = pd.Series(list(output["best"]), index=query_ids).fillna("Unassigned")
            records[method] = {"prediction_success": True, "prediction_reason": ""}
        except (ValueError, RuntimeError) as error:
            predictions[method] = pd.Series("Unassigned", index=query_ids)
            records[method] = {"prediction_success": False, "prediction_reason": f"{type(error).__name__}: {error}"}
        records[method]["prediction_seconds"] = perf_counter() - started
    return predictions, records


def metrics_for(predictions, truth, classes, successful):
    labels = predictions.reindex(truth.index)
    if labels.isna().any():
        raise AssertionError("Query predictions are not aligned")
    accuracy = accuracy_score(truth, labels)
    return {"effective_accuracy": accuracy,
            "accuracy_successful_fit": accuracy if successful else np.nan,
            "balanced_accuracy": float(np.mean([(labels.loc[truth == label] == label).mean() for label in classes])),
            "macro_f1": f1_score(truth, labels, labels=classes, average="macro", zero_division=0),
            "assignment_coverage": float((labels != "Unassigned").mean()),
            "n_unassigned": int((labels == "Unassigned").sum())}
