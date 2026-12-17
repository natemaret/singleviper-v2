"""Build a notebook that thins reference UMIs, retrains both models, and keeps query RNA clean."""
from pathlib import Path
import base64
import hashlib
import io
import json
import textwrap
import zipfile
import numpy as np
import pandas as pd
from scipy import sparse
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


def build():
    prepared = HERE / ".umi_build"
    cohort = pd.read_csv(prepared / "cells.tsv", sep="\t", index_col=0)
    genes = pd.Index((prepared / "genes.txt").read_text().splitlines())
    counts = sparse.load_npz(prepared / "human_umi_counts.npz").tocsc()
    tfs = (ROOT / "sv/human_hugo/tfs-hugo.txt").read_text().splitlines()
    adt = pd.read_csv(prepared / "adt_counts.tsv", sep="\t", index_col=0)
    buffer = io.BytesIO()
    np.savez_compressed(buffer, count_data=counts.data.astype(np.int32),
                        count_indices=counts.indices.astype(np.int32), count_indptr=counts.indptr.astype(np.int32),
                        count_shape=np.asarray(counts.shape), genes=genes.to_numpy(dtype=str),
                        cells=cohort.index.to_numpy(dtype=str), labels=cohort.label.to_numpy(dtype=str),
                        split=cohort.split.to_numpy(dtype=str), human_umi=cohort.human_umi.to_numpy(dtype=np.int64),
                        adt_counts=adt.loc[:, cohort.index].to_numpy(dtype=np.int32),
                        proteins=adt.index.to_numpy(dtype=str), curated_tfs=np.asarray(tfs, dtype=str))
    data_bytes = buffer.getvalue()
    code_buffer = io.BytesIO()
    sources = {}
    with zipfile.ZipFile(code_buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        inputs = [(p, "singleviper/" + p.name) for p in sorted((ROOT / "python/src/singleviper").iterdir())
                  if p.suffix in {".py", ".R"}]
        inputs.append((HERE / "reference_training_benchmark.py", "reference_training_benchmark.py"))
        for path, name in inputs:
            content = path.read_bytes()
            archive.writestr(zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0)), content,
                             compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
            sources[name] = hashlib.sha256(content).hexdigest()
    code_bytes = code_buffer.getvalue()
    previous = json.loads((prepared / "preparation_manifest.json").read_text())
    manifest = {key: previous[key] for key in ["dataset", "source_rna", "source_rna_sha256", "source_adt", "source_adt_sha256",
                                                 "counts_shape", "n_reference", "n_query", "classes", "gating", "cohort_rule", "split_seed"]}
    manifest.update({"experiment": "Train/reference UMI thinning with full retraining and unchanged original-count query cells",
                     "data_sha256": hashlib.sha256(data_bytes).hexdigest(),
                     "code_sha256": hashlib.sha256(code_bytes).hexdigest(), "source_hashes": sources,
                     "curated_tf_source": "sv/human_hugo/tfs-hugo.txt",
                     "curated_tf_sha256": hashlib.sha256((ROOT / "sv/human_hugo/tfs-hugo.txt").read_bytes()).hexdigest(),
                     "pretrained_networks_included": False,
                     "depths": [2000, 1500, 1000, 750, 500, 250, 100, 50, 20], "repeats": 5})
    cells = []
    def md(source):
        cells.append(nbf.v4.new_markdown_cell(textwrap.dedent(source).strip()))
    def code(source, **metadata):
        cells.append(nbf.v4.new_code_cell(textwrap.dedent(source).strip(), metadata=metadata))

    md('''
    # Does SingleViper tolerate noisy training references better than SingleR?

    **Experiment:** downsample only the **240 training/reference cells**, retrain both
    methods from scratch at every depth and repeat, and predict the **same 120 query cells
    at their unchanged original RNA counts**. This isolates training-induced estimation
    noise from low-depth query measurements.

    The CITE-seq CBMC dataset and four ADT-derived phenotype labels match the previous UMI
    notebook. Counts and Python code are embedded; no external dataset download is needed.
    **ARACNe3 is required to rerun this notebook**, because regulatory networks are genuinely
    rebuilt rather than supplied from a full-depth fit. Set the executable below or let the
    notebook find the workspace installation. Saved outputs can be read without running it.

    **Prespecified comparisons:**

    1. Absolute effective accuracy: does SV outperform SR on the clean query cells?
    2. Degradation from each method's original-reference baseline: does SV lose fewer
       accuracy points, even if its absolute accuracy is lower?
    3. Training success, assignment coverage, and agreement with original-reference
       predictions: is either classifier more stable or feasible to train?

    Nine exact reference UMI depths from **2,000 to 20**, with **five independent training
    thinning repeats** per depth. Test/query RNA is never thinned, masked, or used to choose
    settings. The dataset is one fixed, protein-gated cohort; ADT phenotypes are an operational
    evaluation standard rather than expert-validated cell annotations.
    ''')
    md('''
    ## 1. Dependencies, ARACNe3, and settings

    Missing Python packages can be installed by the first cell. ARACNe3 must already be
    executable on this machine with its runtime dependencies. It is a separate native
    program. A missing executable or subprocess crash stops execution rather than being
    counted as a statistical training failure.
    ''')
    original = nbf.read(HERE / "SingleViper_vs_SingleR.ipynb", as_version=4)
    cells.append(nbf.v4.new_code_cell(original.cells[2].source))
    code('''
    import os, shutil, base64, hashlib, io, json, tempfile, uuid
    from pathlib import Path
    from datetime import datetime, timezone
    from importlib.metadata import version
    import numpy as np
    import pandas as pd
    from scipy import sparse
    import matplotlib.pyplot as plt
    from IPython.display import display, Markdown

    DEPTHS = [2000, 1500, 1000, 750, 500, 250, 100, 50, 20]
    REPEATS = 5
    SEED = 42
    THREADS = 4
    N_GENES = 3000
    MIN_REGULON_TARGETS = 25
    MIN_TF_DETECTION = 0.10
    BOOTSTRAPS = 2000
    EXAMPLE_DEPTH = 100
    ARACNE3_EXECUTABLE = None       # Set an absolute executable path if auto-discovery fails.
    OUTPUT_DIR = Path.cwd() / "SingleViper_vs_SingleR_reference_depth_results"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    RUN_ID = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid.uuid4().hex[:8]
    TRAINING_DIR = OUTPUT_DIR / "training_runs" / RUN_ID
    TRAINING_DIR.mkdir(parents=True, exist_ok=False)
    METHODS = ["SingleViper", "SingleR"]
    COLORS = {"SingleViper": "#6654C0", "SingleR": "#168A88"}

    candidates = [ARACNE3_EXECUTABLE, os.environ.get("ARACNE3_EXECUTABLE")]
    candidates += [shutil.which(name) for name in ["ARACNe3_app", "ARACNe3_app_release", "ARACNe3"]]
    for parent in [Path.cwd(), *Path.cwd().parents]:
        candidates.extend([parent / "ARACNe3/build/src/app/ARACNe3_app",
                           parent / "ARACNe3/build/src/app/ARACNe3_app_release"])
    executable = next((Path(path).expanduser().resolve() for path in candidates
                       if path and Path(path).expanduser().is_file() and os.access(Path(path).expanduser(), os.X_OK)), None)
    if executable is None:
        raise FileNotFoundError("Set ARACNE3_EXECUTABLE to a working ARACNe3 binary, or set the environment variable of that name.")
    executable_hash = hashlib.sha256(executable.read_bytes()).hexdigest()
    plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 180,
                         "axes.spines.top": False, "axes.spines.right": False})
    print("ARACNe3:", executable)
    print("Fresh training directory:", TRAINING_DIR)
    print("Each execution rebuilds models and writes fresh network logs.")
    ''', tags=["parameters"])
    md('''
    ## 2. Load the frozen reference/query split and seal the clean query matrix

    Same cohort as the test-depth notebook: 60 reference and 30 query cells per phenotype
    (B, CD4 T, CD8 T, monocyte), selected independently of RNA predictions. All starting
    libraries have at least 2,000 human RNA UMIs. Each training draw samples across all
    human genes before normalization/feature selection. No pretrained networks or trained
    classifiers are embedded in this notebook.
    ''')
    code("MANIFEST = " + repr(manifest) + "\n\nDATA_B64 = " + repr(base64.b64encode(data_bytes).decode())
         + "\n\nCODE_B64 = " + repr(base64.b64encode(code_bytes).decode()),
         jupyter={"source_hidden": True}, tags=["embedded-payload"])
    code('''
    data_bytes, code_bytes = base64.b64decode(DATA_B64), base64.b64decode(CODE_B64)
    assert hashlib.sha256(data_bytes).hexdigest() == MANIFEST["data_sha256"]
    assert hashlib.sha256(code_bytes).hexdigest() == MANIFEST["code_sha256"]
    _source_directory = tempfile.TemporaryDirectory(prefix="singleviper-reference-study-")
    embedded = Path(_source_directory.name) / "benchmark_source.zip"
    embedded.write_bytes(code_bytes)
    sys.path.insert(0, str(embedded))
    for name in list(sys.modules):
        if name == "singleviper" or name.startswith("singleviper.") or name == "reference_training_benchmark":
            del sys.modules[name]
    from singleviper import ExpressionMatrix, normalize
    from reference_training_benchmark import (
        TrainingSettings, matrix_hash, downsample_reference, fit_models, predict_models, metrics_for,
    )
    with np.load(io.BytesIO(data_bytes), allow_pickle=False) as payload:
        raw = sparse.csc_matrix((payload["count_data"], payload["count_indices"], payload["count_indptr"]),
                                shape=tuple(payload["count_shape"]))
        genes = pd.Index(payload["genes"])
        ids = pd.Index(payload["cells"])
        metadata = pd.DataFrame({"label": payload["labels"], "split": payload["split"],
                                 "original_umi": payload["human_umi"]}, index=ids)
        adt = pd.DataFrame(payload["adt_counts"], index=payload["proteins"], columns=ids)
        curated_tfs = payload["curated_tfs"].tolist()
    counts = ExpressionMatrix(raw, genes, ids)
    reference_ids = metadata.index[metadata.split == "reference"]
    query_ids = metadata.index[metadata.split == "query"]
    original_reference = counts.subset(cells=reference_ids)
    clean_query = counts.subset(cells=query_ids)
    reference_labels = metadata.loc[reference_ids, "label"].copy()
    truth = metadata.loc[query_ids, "label"].copy()
    classes = sorted(reference_labels.unique())
    assert reference_ids.intersection(query_ids).empty
    assert REPEATS >= 2 and all(isinstance(depth, int) and depth > 0 for depth in DEPTHS)
    assert len(set(DEPTHS)) == len(DEPTHS)
    assert max(DEPTHS) <= int(metadata.loc[reference_ids, "original_umi"].min())
    query_hash = matrix_hash(clean_query)
    reference_original_hash = matrix_hash(original_reference)
    clean_query_log = normalize(clean_query, scale_factor=1e6, log=True).to_frame()
    query_log_hash = hashlib.sha256(np.ascontiguousarray(clean_query_log.to_numpy()).tobytes()).hexdigest()
    settings = TrainingSettings(n_genes=N_GENES, min_regulon_targets=MIN_REGULON_TARGETS,
                                min_tf_detection=MIN_TF_DETECTION, threads=THREADS, seed=SEED)
    display(pd.crosstab(metadata.label, metadata.split))
    display(metadata.groupby("split").original_umi.agg(["min", "median", "max"]))
    print("Clean query SHA-256:", query_hash)
    print("Query normalization is computed once from original counts and remains unchanged.")
    ''')
    md('''
    ## 3. Protocol: what gets relearned at every training depth?

    | Stage | SingleViper | SingleR |
    |---|---|---|
    | Training counts | Exact UMI thinning without replacement | Identical thinned reference |
    | Normalization/features | Recompute log1p(CPM); select up to 3,000 positive-variance genes from this reference | Same newly selected genes |
    | Reference fitting | Refit gene means/SDs and TF detection filter | Rediscover classic markers and rebuild reference index |
    | Network | Recompute nearest neighbors/metacells and rerun ARACNe3 | No regulatory network |
    | Final reference | Recompute VIPER activities and reference-variable activity rows | Refit label-scoring reference |
    | Query input | Original RNA counts/log-expression, projected through the newly fitted model | Same original RNA counts/log-expression |

    SV uses positive modes, no extra regulon pruning, at least 25 measured targets, and
    nearest-reference Pearson annotation. One pooled reference network uses center-plus-five
    neighbor raw metacells and curated TFs detected in ≥10% of the current reference cells.
    ARACNe seeds and settings remain constant to focus on UMI-induced training changes.
    SR uses classic markers, 0.8-quantile Spearman scoring, fine-tuning, and unpruned best
    labels, matching the previous baseline. The classic-marker policy is held constant;
    this does not benchmark alternative sparse-reference marker methods.

    **Failures are results:** insufficient TFs, empty new networks, inadequate regulons,
    or marker/classification failures are recorded. There is no fallback to the original
    network or classifier. A failed attempt assigns `Unassigned` to all 120 query cells,
    giving zero **effective accuracy** and coverage. Accuracy conditional on successful
    fits and the operational success rate are also reported. ARACNe subprocess errors
    stop the notebook so infrastructure problems cannot silently become statistical evidence.
    ''')
    md('''
    ## 4. Fit the original-reference baselines from scratch

    Baseline fitting uses the original counts of the 240 reference cells. Its predictions
    on the clean query cells provide the baseline accuracy and labels for subsequent
    degradation/stability comparisons. Query labels are passed only to the metric function.
    ''')
    code('''
    baseline_models, baseline_fit, baseline_genes = fit_models(
        original_reference, reference_labels, curated_tfs, executable,
        TRAINING_DIR / "original_reference", settings)
    baseline_predictions, baseline_predict_status = predict_models(
        baseline_models, baseline_fit, baseline_genes, clean_query_log,
        reference_labels, query_ids, settings)
    baseline_rows = []
    for method in METHODS:
        success = baseline_fit[method]["fit_success"] and baseline_predict_status[method]["prediction_success"]
        assert success, f"Original-reference {method} baseline failed: {baseline_fit[method]}"
        baseline_rows.append({"method": method,
                              **metrics_for(baseline_predictions[method], truth, classes, success),
                              **baseline_fit[method], **baseline_predict_status[method]})
    baseline_summary = pd.DataFrame(baseline_rows).set_index("method")
    assert matrix_hash(clean_query) == query_hash
    display(baseline_summary[["effective_accuracy", "macro_f1", "fit_seconds", "n_selected_genes"]].round(4))
    print("Original-reference ARACNe edges:", baseline_fit["SingleViper"]["n_edges"])
    print("Baseline models were trained anew; no old network was loaded.")
    ''')
    md('''
    ## 5. Thin the reference, retrain both classifiers, predict the unchanged test cells

    Every depth/repeat is sampled independently from the original reference. Sampling keeps
    exactly the same 240 training cells and the same labels; it never adds molecules.
    Fresh output directories and manifests prevent reuse of prior networks. ARACNe needs
    several seconds per successful training attempt; the full sweep may take a few minutes.
    ''')
    code('''
    # Unit-level checks on the real sampling operation, before fitting any thinned model.
    check_a = downsample_reference(original_reference, min(DEPTHS), 0, SEED)
    check_b = downsample_reference(original_reference, min(DEPTHS), 0, SEED)
    assert matrix_hash(check_a) == matrix_hash(check_b)
    assert matrix_hash(clean_query) == query_hash
    assert matrix_hash(original_reference) == reference_original_hash
    print("Reference thinning is reproducible; original reference and clean query are unchanged.")

    metric_rows, prediction_rows, budget_rows, diagnostic_rows, audit_rows = [], [], [], [], []
    for depth in DEPTHS:
        for repeat in range(REPEATS):
            sampled_reference = downsample_reference(original_reference, depth, repeat, SEED)
            totals = np.asarray(sampled_reference.values.sum(axis=0)).ravel()
            for cell, total in zip(reference_ids, totals):
                budget_rows.append({"depth": depth, "repeat": repeat, "reference_cell": cell, "realized_umi": int(total)})
            condition = TRAINING_DIR / f"reference_{depth}_repeat_{repeat}"
            models, fit_rows, current_genes = fit_models(
                sampled_reference, reference_labels, curated_tfs, executable, condition, settings)
            predicted, predict_rows = predict_models(
                models, fit_rows, current_genes, clean_query_log, reference_labels, query_ids, settings)
            current_query_hash = matrix_hash(clean_query)
            current_log_hash = hashlib.sha256(np.ascontiguousarray(clean_query_log.to_numpy()).tobytes()).hexdigest()
            assert current_query_hash == query_hash and current_log_hash == query_log_hash
            assert matrix_hash(original_reference) == reference_original_hash
            audit_rows.append({"depth": depth, "repeat": repeat, "query_hash": current_query_hash,
                               "query_log_hash": current_log_hash, "query_unchanged": True,
                               "training_reference_hash": matrix_hash(sampled_reference), "n_query": len(query_ids)})
            selected = set(current_genes)
            feature_jaccard = len(selected & set(baseline_genes)) / len(selected | set(baseline_genes))
            for method in METHODS:
                successful = fit_rows[method]["fit_success"] and predict_rows[method]["prediction_success"]
                outcome = metrics_for(predicted[method], truth, classes, successful)
                metric_rows.append({"depth": depth, "repeat": repeat, "method": method,
                                    **outcome, **fit_rows[method], **predict_rows[method],
                                    "operational_success": bool(successful),
                                    "prediction_retention": float((predicted[method] == baseline_predictions[method]).mean()),
                                    "accuracy_change_from_baseline": outcome["effective_accuracy"] - baseline_summary.loc[method, "effective_accuracy"],
                                    "relative_accuracy": outcome["effective_accuracy"] / baseline_summary.loc[method, "effective_accuracy"],
                                    "feature_jaccard_to_baseline": feature_jaccard})
                diagnostic_rows.append({"depth": depth, "repeat": repeat, "method": method,
                                        "condition_directory": str(condition), **fit_rows[method], **predict_rows[method]})
                for cell in query_ids:
                    prediction_rows.append({"depth": depth, "repeat": repeat, "method": method, "cell": cell,
                                            "truth": truth[cell], "prediction": predicted[method][cell],
                                            "baseline_prediction": baseline_predictions[method][cell],
                                            "correct": bool(predicted[method][cell] == truth[cell]),
                                            "operational_success": bool(successful)})
            # Save progress during long network-training sweeps, without caching fitted models.
            pd.DataFrame(metric_rows).to_csv(OUTPUT_DIR / "training_depth_metrics.csv", index=False)
            (OUTPUT_DIR / "progress.json").write_text(json.dumps({"last_depth": depth, "last_repeat": repeat,
                "completed_training_draws": len(audit_rows), "total_training_draws": len(DEPTHS) * REPEATS,
                "query_unchanged": True, "run_id": RUN_ID}, indent=2))
            print(f"Reference {depth:4d} UMIs · repeat {repeat + 1}/{REPEATS}: "
                  f"SV {metric_rows[-2]['effective_accuracy']:.1%} "
                  f"({'fit' if metric_rows[-2]['operational_success'] else 'FAILED'}); "
                  f"SR {metric_rows[-1]['effective_accuracy']:.1%} "
                  f"({'fit' if metric_rows[-1]['operational_success'] else 'FAILED'})")
    metrics = pd.DataFrame(metric_rows)
    predictions = pd.DataFrame(prediction_rows)
    budgets = pd.DataFrame(budget_rows)
    diagnostics = pd.DataFrame(diagnostic_rows)
    audits = pd.DataFrame(audit_rows)
    assert (budgets.depth == budgets.realized_umi).all()
    assert audits.query_hash.nunique() == 1 and audits.query_unchanged.all()
    assert len(predictions) == len(DEPTHS) * REPEATS * len(query_ids) * 2
    assert len(metrics) == len(DEPTHS) * REPEATS * 2
    print("All reference budgets and unchanged-query hashes passed.")
    ''')
    md('''
    ## 6. Accuracy and model feasibility at each reference depth

    Effective accuracy includes every attempted fit and all 120 clean query cells. Failed
    classifiers contribute zero rather than disappearing from the comparison. The separate
    successful-fit accuracy column is conditional and should be read alongside success rates.
    ''')
    code('''
    summary = metrics.groupby(["depth", "method"]).agg(
        effective_accuracy_mean=("effective_accuracy", "mean"), effective_accuracy_sd=("effective_accuracy", "std"),
        conditional_accuracy_mean=("accuracy_successful_fit", "mean"),
        macro_f1_mean=("macro_f1", "mean"), macro_f1_sd=("macro_f1", "std"),
        fit_success_rate=("fit_success", "mean"), operational_success_rate=("operational_success", "mean"),
        mean_coverage=("assignment_coverage", "mean"), prediction_retention_mean=("prediction_retention", "mean"),
        accuracy_change_mean=("accuracy_change_from_baseline", "mean"), accuracy_change_sd=("accuracy_change_from_baseline", "std"),
        relative_accuracy_mean=("relative_accuracy", "mean"), n_training_draws=("repeat", "size"),
        mean_selected_genes=("n_selected_genes", "mean"), mean_training_seconds=("fit_seconds", "mean"))
    summary = summary.sort_index(level="depth", ascending=False)
    accuracy_table = summary.effective_accuracy_mean.unstack("method").reindex(columns=METHODS)
    success_table = summary.operational_success_rate.unstack("method").reindex(columns=METHODS)
    display(accuracy_table.round(4))
    display(success_table)
    display(summary[["conditional_accuracy_mean", "mean_coverage", "mean_selected_genes"]].round(4))
    failures = diagnostics.loc[~diagnostics.fit_success | ~diagnostics.prediction_success]
    if len(failures):
        display(failures[["depth", "repeat", "method", "reason", "prediction_reason"]])
    else:
        print("Both methods produced operational models in every training draw.")
    ''')
    code('''
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharex=True)
    for method in METHODS:
        grouped = metrics.loc[metrics.method == method].groupby("depth")
        accuracy = grouped.effective_accuracy.agg(["mean", "std"]).sort_index()
        change = grouped.accuracy_change_from_baseline.agg(["mean", "std"]).sort_index()
        success = grouped.operational_success.mean().sort_index()
        axes[0].errorbar(accuracy.index, accuracy["mean"], yerr=accuracy["std"].fillna(0),
                         marker="o", capsize=3, color=COLORS[method], label=method)
        axes[0].axhline(baseline_summary.loc[method, "effective_accuracy"], linestyle="--", alpha=.5, color=COLORS[method])
        axes[1].errorbar(change.index, change["mean"] * 100, yerr=change["std"].fillna(0) * 100,
                         marker="o", capsize=3, color=COLORS[method], label=method)
        axes[2].plot(success.index, success, marker="o", color=COLORS[method], label=method)
    axes[0].set(title="Accuracy on unchanged query cells", ylabel="Effective accuracy", ylim=(-.03, 1.03))
    axes[1].set(title="Change from own original-reference model", ylabel="Accuracy change (percentage points)")
    axes[1].axhline(0, color=".6", linestyle=":")
    axes[2].set(title="Operational model success", ylabel="Fraction of training draws", ylim=(-.03, 1.03))
    for ax in axes:
        ax.set(xscale="log", xlabel="Exact training/reference UMIs per cell")
        ax.set_xticks(sorted(DEPTHS)); ax.set_xticklabels(sorted(DEPTHS), rotation=45, ha="right", fontsize=8)
        ax.grid(axis="y", color=".92")
    axes[0].legend(frameon=False)
    fig.suptitle("Training-depth robustness · retrain both models, keep the test data clean")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "reference_depth_accuracy_degradation_success.png", bbox_inches="tight")
    fig.savefig(OUTPUT_DIR / "reference_depth_accuracy_degradation_success.svg", bbox_inches="tight")
    plt.show()
    ''')
    md('''
    ## 7. Does SV show an absolute advantage or a smaller degradation?

    **Absolute advantage:** SV accuracy minus SR accuracy. **Degradation advantage:** that
    difference minus the corresponding original-reference difference. A positive degradation
    advantage means a smaller drop from SV's own baseline, which can coexist with lower
    absolute accuracy. A lower starting accuracy leaves less room to deteriorate.

    Pointwise paired two-way bootstrap intervals resample training-thinning repeats and query cells,
    keeping the two methods paired. This affects statistical summaries only: no bootstrap
    operation modifies the test count matrix used for fitting/prediction. Intervals are
    conditional on these fixed cohorts, not independent-donor confidence intervals. They are exploratory and not multiplicity-adjusted.
    ''')
    code('''
    comparison_rows = []
    base_delta = ((baseline_predictions["SingleViper"] == truth).astype(float)
                  - (baseline_predictions["SingleR"] == truth).astype(float)).to_numpy()
    rng = np.random.default_rng(SEED)
    for depth in sorted(DEPTHS):
        block = predictions.loc[predictions.depth == depth].pivot(
            index=["repeat", "cell"], columns="method", values="correct")
        index = pd.MultiIndex.from_product([range(REPEATS), query_ids], names=["repeat", "cell"])
        block = block.reindex(index)
        difference = (block.SingleViper.astype(float) - block.SingleR.astype(float)).to_numpy().reshape(REPEATS, len(query_ids))
        degradation_difference = difference - base_delta[None, :]
        repeat_indices = rng.integers(0, REPEATS, size=(BOOTSTRAPS, REPEATS))
        cell_indices = rng.integers(0, len(query_ids), size=(BOOTSTRAPS, len(query_ids)))
        absolute_boot = difference[repeat_indices[:, :, None], cell_indices[:, None, :]].mean(axis=(1, 2))
        degradation_boot = degradation_difference[repeat_indices[:, :, None], cell_indices[:, None, :]].mean(axis=(1, 2))
        absolute_interval = np.quantile(absolute_boot, [.025, .975])
        degradation_interval = np.quantile(degradation_boot, [.025, .975])
        comparison_rows.append({"depth": depth, "SV_minus_SR_accuracy": difference.mean(),
                                "absolute_ci_low": absolute_interval[0], "absolute_ci_high": absolute_interval[1],
                                "SV_smaller_drop_advantage": degradation_difference.mean(),
                                "drop_ci_low": degradation_interval[0], "drop_ci_high": degradation_interval[1],
                                "SV_success_rate": success_table.loc[depth, "SingleViper"],
                                "SR_success_rate": success_table.loc[depth, "SingleR"]})
    paired = pd.DataFrame(comparison_rows).set_index("depth")
    display(paired.round(4))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True)
    for ax, mean_col, lo_col, hi_col, title in [
        (axes[0], "SV_minus_SR_accuracy", "absolute_ci_low", "absolute_ci_high", "Absolute accuracy advantage: SV − SR"),
        (axes[1], "SV_smaller_drop_advantage", "drop_ci_low", "drop_ci_high", "Smaller loss from own baseline: SV advantage")]:
        ax.errorbar(paired.index, paired[mean_col] * 100,
                    yerr=np.maximum(0, np.vstack([(paired[mean_col] - paired[lo_col]) * 100,
                                                 (paired[hi_col] - paired[mean_col]) * 100])),
                    marker="o", capsize=4, color=COLORS["SingleViper"])
        ax.axhline(0, color=".5", linewidth=1)
        ax.set(xscale="log", xlabel="Training/reference UMIs per cell", ylabel="Percentage points", title=title)
        ax.set_xticks(sorted(DEPTHS)); ax.set_xticklabels(sorted(DEPTHS), rotation=45, ha="right", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "paired_absolute_and_degradation_advantage.png", bbox_inches="tight")
    fig.savefig(OUTPUT_DIR / "paired_absolute_and_degradation_advantage.svg", bbox_inches="tight")
    plt.show()
    ''')
    md('''
    ## 8. Training noise: prediction stability and network feasibility

    Agreement with each method's original-reference predictions measures model sensitivity
    on the same clean queries. The repeat-disagreement statistic uses successful models
    only and is undefined with fewer than two successes. An all-failure result cannot
    masquerade as perfect stability because all failures say `Unassigned`.
    ''')
    code('''
    stability_rows = []
    for (depth, method), group in predictions.groupby(["depth", "method"]):
        successful = group.loc[group.operational_success]
        n_successes = successful["repeat"].nunique()
        if n_successes >= 2:
            dominant = successful.groupby("cell").prediction.agg(lambda labels: labels.value_counts().iloc[0] / len(labels))
            instability = float(1 - dominant.mean())
        else:
            instability = np.nan
        stability_rows.append({"depth": depth, "method": method, "successful_training_draws": n_successes,
                               "conditional_prediction_instability": instability})
    stability = pd.DataFrame(stability_rows)
    sv_diagnostics = diagnostics.loc[diagnostics.method == "SingleViper"]
    display(sv_diagnostics.groupby("depth")[["n_candidate_tfs", "n_edges", "n_activity_features", "network_rebuilt"]].mean().sort_index(ascending=False))
    display(stability.sort_values(["depth", "method"], ascending=[False, True]).round(4))
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for method in METHODS:
        grouped = metrics.loc[metrics.method == method].groupby("depth").prediction_retention.agg(["mean", "std"]).sort_index()
        axes[0].errorbar(grouped.index, grouped["mean"], yerr=grouped["std"].fillna(0), marker="o", capsize=3,
                         color=COLORS[method], label=method)
    axes[0].set(title="Agreement with original-reference labels", ylabel="Fraction of clean query cells", ylim=(-.03, 1.03))
    axes[0].legend(frameon=False)
    for ax, field, title in [(axes[1], "n_edges", "New ARACNe network edges"),
                              (axes[2], "n_activity_features", "Usable reference activity features")]:
        table = sv_diagnostics.groupby("depth")[field].agg(["mean", "std"]).sort_index()
        ax.errorbar(table.index, table["mean"], yerr=table["std"].fillna(0), marker="o", capsize=3, color=COLORS["SingleViper"])
        ax.set(title=title, ylabel="Count", ylim=(0, None))
    for ax in axes:
        ax.set(xscale="log", xlabel="Training/reference UMIs per cell")
        ax.set_xticks(sorted(DEPTHS)); ax.set_xticklabels(sorted(DEPTHS), rotation=45, ha="right", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "reference_training_stability_networks.png", bbox_inches="tight")
    fig.savefig(OUTPUT_DIR / "reference_training_stability_networks.svg", bbox_inches="tight")
    plt.show()
    ''')
    md('''
    ## 9. Per-phenotype performance and observed answer

    Recall is averaged over all attempted training draws, including failed fits. The
    automated answer distinguishes absolute performance from smaller baseline-relative
    degradation. A supported absolute advantage requires a positive bootstrap lower bound
    and at least 80% operational fits for both methods. A supported smaller-drop statement
    additionally requires every fit to be operational; this avoids declaring failure-induced
    floor effects to be evidence of robustness.
    ''')
    code('''
    phenotype = predictions.groupby(["method", "depth", "truth"]).correct.mean().rename("recall").reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.5), constrained_layout=True)
    for ax, method in zip(axes, METHODS):
        table = phenotype.loc[phenotype.method == method].pivot(index="truth", columns="depth", values="recall")
        table = table.reindex(index=classes, columns=sorted(DEPTHS, reverse=True))
        image = ax.imshow(table, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for row in range(len(table)):
            for column in range(table.shape[1]):
                value = table.iloc[row, column]
                ax.text(column, row, f"{value:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if value > .55 else "#30343B")
        ax.set(xticks=np.arange(table.shape[1]), xticklabels=table.columns,
               yticks=np.arange(len(table)), yticklabels=table.index, xlabel="Reference UMIs per cell", title=method)
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=8)
    fig.colorbar(image, ax=list(axes), label="Recall on clean query cells", shrink=.8)
    fig.savefig(OUTPUT_DIR / "reference_depth_phenotype_recall.png", bbox_inches="tight")
    fig.savefig(OUTPUT_DIR / "reference_depth_phenotype_recall.svg", bbox_inches="tight")
    plt.show()

    absolute_supported = paired.index[(paired.absolute_ci_low > 0) & (paired.SV_success_rate >= .8) & (paired.SR_success_rate >= .8)].tolist()
    smaller_drop_supported = paired.index[(paired.drop_ci_low > 0) & (paired.SV_success_rate == 1) & (paired.SR_success_rate == 1)].tolist()
    absolute_answer = ("SV has a supported absolute accuracy advantage at reference depths " + str(absolute_supported)
                       if absolute_supported else "No tested reference depth meets the stated criterion for an SV absolute accuracy advantage")
    relative_answer = ("SV has a supported smaller baseline-relative accuracy drop at depths " + str(smaller_drop_supported)
                       if smaller_drop_supported else "No tested reference depth meets the stated criterion for an SV smaller-drop advantage")
    display(Markdown("**Observed answer:** " + absolute_answer + ". " + relative_answer + "."))
    print("Original-reference accuracies:", baseline_summary.effective_accuracy.to_dict())
    print("The answer applies to these cohorts, positive-mode SV, and classic-marker SingleR; it is not a universal model ranking.")
    ''')
    md('''
    ## 10. Export results and integrity evidence

    All 45 training draws, all paired predictions, exact reference molecule budgets, failed
    fits, and clean-query hashes are retained. Each successful network attempt has its own
    ARACNe command, feature/TF files, logs, and freshly generated edge table. No fitted models
    are reloaded during the sweep.
    ''')
    code('''
    metrics.to_csv(OUTPUT_DIR / "training_depth_metrics.csv", index=False)
    summary.to_csv(OUTPUT_DIR / "training_depth_summary.csv")
    accuracy_table.to_csv(OUTPUT_DIR / "accuracy_by_reference_depth.csv")
    success_table.to_csv(OUTPUT_DIR / "success_by_reference_depth.csv")
    baseline_summary.to_csv(OUTPUT_DIR / "original_reference_metrics.csv")
    predictions.to_csv(OUTPUT_DIR / "clean_query_predictions_all_training_draws.csv.gz", index=False)
    budgets.to_csv(OUTPUT_DIR / "reference_umi_budgets.csv.gz", index=False)
    audits.to_csv(OUTPUT_DIR / "unchanged_query_audit.csv", index=False)
    diagnostics.to_csv(OUTPUT_DIR / "fit_diagnostics.csv", index=False)
    failures.to_csv(OUTPUT_DIR / "failed_attempts.csv", index=False)
    paired.to_csv(OUTPUT_DIR / "paired_advantage_intervals.csv")
    stability.to_csv(OUTPUT_DIR / "retraining_prediction_stability.csv", index=False)
    phenotype.to_csv(OUTPUT_DIR / "phenotype_recall.csv", index=False)
    metadata.to_csv(OUTPUT_DIR / "cohort_metadata.csv", index_label="cell")
    pd.DataFrame({"truth": truth, **baseline_predictions}).to_csv(OUTPUT_DIR / "original_reference_predictions.csv", index_label="cell")
    report = {"data_manifest": MANIFEST, "depths": DEPTHS, "repeats": REPEATS, "seed": SEED,
              "n_reference": len(reference_ids), "n_clean_query": len(query_ids),
              "query_original_hash": query_hash, "query_log_hash": query_log_hash,
              "query_downsampled": False, "query_hash_identical_in_all_draws": bool(audits.query_unchanged.all() and audits.query_hash.nunique() == 1),
              "reference_exact_budgets_verified": bool((budgets.depth == budgets.realized_umi).all()),
              "feature_selection_refit_each_draw": True, "sv_network_refit_each_draw_or_reported_infeasible": True,
              "singleR_markers_refit_each_draw": True, "pretrained_model_fallback": False,
              "failure_policy": "failed fits/predictions are Unassigned and count as incorrect; conditional accuracy reported separately",
              "settings": {"n_genes": N_GENES, "min_regulon_targets": MIN_REGULON_TARGETS, "min_tf_detection": MIN_TF_DETECTION,
                           "neighbors": 5, "positive_modes": True, "additional_regulon_pruning": False,
                           "SingleR_marker_method": "classic", "SingleR_fine_tune": True, "threads": THREADS},
              "aracne_executable": str(executable), "aracne_executable_sha256": executable_hash,
              "training_directory": str(TRAINING_DIR), "run_id": RUN_ID,
              "absolute_advantage_supported_depths": absolute_supported,
              "smaller_drop_supported_depths": smaller_drop_supported,
              "versions": {name: version(name) for name in ["numpy", "pandas", "scipy", "scikit-learn", "networkx", "matplotlib", "singler"]},
              "python": sys.version}
    (OUTPUT_DIR / "run_manifest.json").write_text(json.dumps(report, indent=2) + "\\n")
    display(accuracy_table.round(4))
    print("All test data stayed at original counts. Results:", OUTPUT_DIR)
    ''')
    md('''
    ## Interpretation limits

    Training-depth robustness and query-depth robustness answer different questions. Here
    a poor result can arise from noisy training features, reference scaling, markers, or
    newly inferred networks; those are intentionally allowed to vary with training depth.
    The test data are clean relative to this perturbation, not biologically noise-free.

    One pooled-network SV configuration and one SingleR classic-marker policy are tested.
    A baseline-relative advantage is not an absolute accuracy advantage, especially when
    baseline accuracies differ. Failure rates and coverage are part of feasibility. The
    fixed high-starting-depth, ADT-gated cohort shares study and preparation; conclusions
    do not establish independent-donor generalization or a universal benefit for SV.

    Data: [GSE100866 CITE-seq](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE100866).
    Methods: [SingleR Python](https://github.com/SingleR-inc/singler-py),
    [VIPER](https://doi.org/10.1038/ng.3593), [ARACNe3](https://github.com/califano-lab/ARACNe3).
    ''')
    notebook = nbf.v4.new_notebook(cells=cells)
    notebook.metadata.update({"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                              "language_info": {"name": "python", "version": "3.10"},
                              "title": "SingleViper vs SingleR: reference-depth retraining with clean test data"})
    nbf.validate(notebook)
    for index, cell in enumerate(cells):
        if cell.cell_type == "code":
            compile(cell.source, f"notebook-cell-{index}", "exec")
    destination = HERE / "SingleViper_vs_SingleR_reference_depth.ipynb"
    nbf.write(notebook, destination)
    (HERE / "reference_depth_dataset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Built {destination} ({destination.stat().st_size / 1e6:.2f} MB), {sum(c.cell_type == 'code' for c in cells)} code cells")


if __name__ == "__main__":
    build()
