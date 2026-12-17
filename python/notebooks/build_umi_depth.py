"""Build a standalone molecule-downsampling SingleViper/SingleR comparison."""
from pathlib import Path
import argparse
import base64
import hashlib
import io
import json
import textwrap
import zipfile
import nbformat as nbf
import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


def build(prepared):
    metadata = pd.read_csv(prepared / "cells.tsv", sep="\t", index_col=0)
    genes = pd.Index((prepared / "genes.txt").read_text().splitlines())
    counts = sparse.load_npz(prepared / "human_umi_counts.npz").tocsc()
    analysis_genes = (prepared / "analysis_genes.txt").read_text().splitlines()
    adt = pd.read_csv(prepared / "adt_counts.tsv", sep="\t", index_col=0)
    preparation = json.loads((prepared / "preparation_manifest.json").read_text())
    edges = pd.read_csv(preparation["network_file"], sep="\t").iloc[:, :3]
    edges.columns = ["regulator", "target", "mi"]
    buffer = io.BytesIO()
    np.savez_compressed(buffer,
        count_data=counts.data.astype(np.int32), count_indices=counts.indices.astype(np.int32),
        count_indptr=counts.indptr.astype(np.int32), count_shape=np.array(counts.shape),
        genes=genes.to_numpy(dtype=str), cells=metadata.index.to_numpy(dtype=str),
        labels=metadata.label.to_numpy(dtype=str), split=metadata.split.to_numpy(dtype=str),
        human_umi=metadata.human_umi.to_numpy(dtype=np.int64),
        other_umi=metadata.other_umi.to_numpy(dtype=np.int64),
        human_fraction=metadata.human_fraction.to_numpy(dtype=float),
        analysis_genes=np.asarray(analysis_genes, dtype=str),
        adt_counts=adt.loc[:, metadata.index].to_numpy(dtype=np.int32), proteins=adt.index.to_numpy(dtype=str),
        edge_regulator=edges.regulator.to_numpy(dtype=str), edge_target=edges.target.to_numpy(dtype=str),
        edge_mi=edges.mi.to_numpy(dtype=float))
    data_bytes = buffer.getvalue()
    code_buffer = io.BytesIO()
    with zipfile.ZipFile(code_buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for source in sorted((ROOT / "python/src/singleviper").iterdir()):
            if source.suffix in {".py", ".R"}:
                info = zipfile.ZipInfo("singleviper/" + source.name, date_time=(2026, 1, 1, 0, 0, 0))
                archive.writestr(info, source.read_bytes(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    code_bytes = code_buffer.getvalue()
    manifest = {**preparation, "data_sha256": hashlib.sha256(data_bytes).hexdigest(),
                "code_sha256": hashlib.sha256(code_bytes).hexdigest(), "n_network_edges": len(edges),
                "sampling": "Exact multivariate-hypergeometric UMI sampling without replacement from all human RNA genes",
                "default_depths": [2000, 1500, 1000, 750, 500, 250, 100, 50, 20], "default_repeats": 5}
    cells = []
    def md(source):
        cells.append(nbf.v4.new_markdown_cell(textwrap.dedent(source).strip()))
    def code(source, **metadata):
        cells.append(nbf.v4.new_code_cell(textwrap.dedent(source).strip(), metadata=metadata))

    md('''
    # SingleViper versus SingleR across exact UMI depths

    **This notebook downsamples actual RNA UMI molecules.** It does not mask logged
    expression entries or manufacture counts from bulk expression.

    Choose **Run All**. Raw sparse RNA counts, paired antibody measurements, a fixed
    reference-only ARACNe network, and the Python SingleViper source are embedded. The
    notebook runs without this repository, R, ARACNe, or an external dataset download.
    Missing Python dependencies can be installed in the first cell.

    The dataset is the CITE-seq CBMC experiment **GSE100866**, already present in this
    workspace. We use conservative antibody-marker gates as operational evaluation
    labels, with **240 reference and 120 held-out query cells across four phenotypes**.
    These are ADT-derived labels, not expert-validated ground truth. Both RNA methods
    receive exactly the same thinned query matrix at every depth.

    **Default experiment:** original observed counts, then **2,000, 1,500, 1,000, 750, 500,
    250, 100, 50, and 20 human RNA UMIs per cell**, each with **five sampling repeats**.
    The same 120 cells are evaluated at every depth. Reference data, feature selection,
    normalization statistics, SingleR markers, and the regulatory network remain fixed.
    ''')
    md('''
    ## 1. Dependencies and settings

    Only missing packages are installed into the current kernel when `AUTO_INSTALL=True`.
    The maintained Python SingleR implementation is the baseline; a simple Pearson
    expression classifier is not substituted for it.
    ''')
    original = nbf.read(HERE / "SingleViper_vs_SingleR.ipynb", as_version=4)
    cells.append(nbf.v4.new_code_cell(original.cells[2].source))
    code('''
    from pathlib import Path
    from time import perf_counter
    from importlib.metadata import version
    import base64, hashlib, io, json, tempfile
    import numpy as np
    import pandas as pd
    from scipy import sparse
    import matplotlib.pyplot as plt
    import singler
    from IPython.display import display, Markdown
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix

    DEPTHS = [2000, 1500, 1000, 750, 500, 250, 100, 50, 20]
    REPEATS = 5
    SEED = 42
    THREADS = 2
    MIN_REGULON_TARGETS = 25
    ACCURACY_TARGET = 0.90
    RELATIVE_ACCURACY_FRACTION = 0.90
    CONFUSION_DEPTH = 100
    BOOTSTRAPS = 2000
    OUTPUT_DIR = Path.cwd() / "SingleViper_vs_SingleR_UMI_depth_results"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    METHODS = ["SingleViper", "SingleR"]
    COLORS = {"SingleViper": "#6654C0", "SingleR": "#168A88"}
    plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 180,
                         "axes.spines.top": False, "axes.spines.right": False})
    print("Python:", sys.version.split()[0], "| SingleR:", version("singler"))
    print("Outputs:", OUTPUT_DIR)
    ''', tags=["parameters"])
    md('''
    ## 2. Load embedded counts, labels, network, and code

    The collapsed cell contains payloads and provenance hashes. Its file paths describe
    where the data were prepared; the notebook does not read those original paths.
    All RNA counts are integer molecules. Every expressed human gene is retained for
    sampling and library totals; feature selection is applied only after thinning and
    normalization. Mouse/spike-in counts are excluded from the human RNA UMI budget.
    ''')
    code("MANIFEST = " + repr(manifest)
         + "\n\nDATA_B64 = " + repr(base64.b64encode(data_bytes).decode())
         + "\n\nCODE_B64 = " + repr(base64.b64encode(code_bytes).decode()),
         jupyter={"source_hidden": True}, tags=["embedded-payload"])
    code('''
    data_bytes, code_bytes = base64.b64decode(DATA_B64), base64.b64decode(CODE_B64)
    assert hashlib.sha256(data_bytes).hexdigest() == MANIFEST["data_sha256"]
    assert hashlib.sha256(code_bytes).hexdigest() == MANIFEST["code_sha256"]
    _embedded_directory = tempfile.TemporaryDirectory(prefix="singleviper-umi-notebook-")
    embedded_package = Path(_embedded_directory.name) / "singleviper_embedded.zip"
    embedded_package.write_bytes(code_bytes)
    sys.path.insert(0, str(embedded_package))
    for module_name in list(sys.modules):
        if module_name == "singleviper" or module_name.startswith("singleviper."):
            del sys.modules[module_name]
    from singleviper import (
        ExpressionMatrix, normalize, viper, annotate, thin_to_depth,
        aracne_to_regulon, matched_fidelity,
    )
    from singleviper.preprocessing import ReferenceScaler
    import singleviper
    assert str(embedded_package) in singleviper.__file__
    with np.load(io.BytesIO(data_bytes), allow_pickle=False) as payload:
        raw = sparse.csc_matrix((payload["count_data"], payload["count_indices"], payload["count_indptr"]),
                                shape=tuple(payload["count_shape"]))
        genes = pd.Index(payload["genes"])
        cell_ids = pd.Index(payload["cells"])
        metadata = pd.DataFrame({"label": payload["labels"], "split": payload["split"],
                                 "original_human_umi": payload["human_umi"],
                                 "other_umi": payload["other_umi"], "human_fraction": payload["human_fraction"]}, index=cell_ids)
        analysis_genes = pd.Index(payload["analysis_genes"])
        adt = pd.DataFrame(payload["adt_counts"], index=payload["proteins"], columns=cell_ids)
        network_edges = pd.DataFrame({"regulator": payload["edge_regulator"],
                                       "target": payload["edge_target"], "mi": payload["edge_mi"]})
    assert np.issubdtype(raw.dtype, np.integer) and (raw.data >= 0).all()
    np.testing.assert_array_equal(np.asarray(raw.sum(axis=0)).ravel(), metadata.original_human_umi)
    counts = ExpressionMatrix(raw, genes, cell_ids)
    reference_ids = metadata.index[metadata.split == "reference"]
    query_ids = metadata.index[metadata.split == "query"]
    reference_counts = counts.subset(cells=reference_ids)
    query_counts = counts.subset(cells=query_ids)
    reference_labels = metadata.loc[reference_ids, "label"].copy()
    truth = metadata.loc[query_ids, "label"].copy()
    classes = sorted(reference_labels.unique())
    assert reference_ids.intersection(query_ids).empty
    assert REPEATS >= 2 and BOOTSTRAPS >= 100
    assert all(isinstance(depth, int) and depth > 0 for depth in DEPTHS)
    assert len(set(DEPTHS)) == len(DEPTHS)
    assert max(DEPTHS) <= int(metadata.loc[query_ids, "original_human_umi"].min()), (
        "A requested depth exceeds the starting budget of some query cells; "
        "use smaller depths or rebuild a fixed cohort with enough molecules.")
    print(f"Loaded {len(genes):,} human genes, {len(reference_ids)} reference cells, {len(query_ids)} query cells")
    print(f"Reference-only fixed network: {len(network_edges):,} edges")
    display(pd.crosstab(metadata.label, metadata.split))
    display(metadata.groupby("split").original_human_umi.agg(["min", "median", "max"]))
    ''')
    md('''
    ## 3. Audit the independent protein-marker labels

    For each cell, protein CLR is `ln(1 + ADT count)` minus the mean of that quantity
    across all 13 proteins. The exact gate rules are printed below and checked against
    the embedded labels. Borderline/mixed cells are omitted. Each retained phenotype
    had at least 90 cells with **≥2,000 human RNA UMIs and >90% human molecules**; a seeded
    random selection supplied 60 reference and 30 query cells per phenotype. NK cells
    lacked enough eligible cells and are not part of this closed-set comparison.

    Thresholds were chosen from protein distributions, before evaluating RNA predictions.
    Gate-defined performance describes these selected phenotypes, not annotation accuracy
    for all CBMC populations or for ambiguous/doublet cells.
    ''')
    code('''
    transformed = np.log1p(adt.T.astype(float))
    adt_clr = transformed.sub(transformed.mean(axis=1), axis=0)
    non_t = (adt_clr.CD19 < .5) & (adt_clr.CD14 < 1.5) & (adt_clr.CD56 < 1.5)
    gates = {
        "CD4 T": (adt_clr.CD3 > 1.5) & (adt_clr.CD4 > 1.5) & (adt_clr.CD8 < .5) & non_t,
        "CD8 T": (adt_clr.CD3 > 1.5) & (adt_clr.CD8 > 1.5) & (adt_clr.CD4 < .5) & non_t,
        "B": (adt_clr.CD19 > 1.5) & (adt_clr.CD3 < .5) & (adt_clr.CD14 < 1.5) & (adt_clr.CD56 < 1.5),
        "Monocyte": (adt_clr.CD14 > 1.5) & (adt_clr.CD3 < .5) & (adt_clr.CD19 < .5) & (adt_clr.CD56 < 1.5),
    }
    membership = pd.DataFrame(gates)
    assert (membership.sum(axis=1) == 1).all()
    derived_labels = membership.idxmax(axis=1)
    assert (derived_labels.reindex(metadata.index) == metadata.label).all()
    display(pd.Series(MANIFEST["gating"]["rules"], name="CLR rule").to_frame())
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    class_colors = dict(zip(classes, ["#B66A22", "#6654C0", "#168A88", "#D84B62"]))
    for ax, x_marker, y_marker in [(axes[0], "CD3", "CD19"), (axes[1], "CD4", "CD8")]:
        for label in classes:
            selected = metadata.index[metadata.label == label]
            ax.scatter(adt_clr.loc[selected, x_marker], adt_clr.loc[selected, y_marker],
                       s=12, alpha=.65, label=label, color=class_colors[label])
        ax.set(xlabel=x_marker + " protein CLR", ylabel=y_marker + " protein CLR")
        ax.axhline(1.5, color="0.7", linestyle=":", linewidth=1)
        ax.axvline(1.5, color="0.7", linestyle=":", linewidth=1)
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("Protein-marker phenotypes used for RNA evaluation")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "protein_label_audit.png", bbox_inches="tight")
    fig.savefig(OUTPUT_DIR / "protein_label_audit.svg", bbox_inches="tight")
    plt.show()
    ''')
    md('''
    ## 4. Freeze the reference, features, and both models

    The 3,000 analysis genes were selected by **reference-only variance of log1p(CPM)**.
    Both methods use that same fixed gene universe. Variance is explicit here because
    dispersion of sparse log-expression can prioritize very rare genes.

    The supplied ARACNe3 network was inferred once from the **240 reference cells only**:
    sum each reference cell with its five nearest reference neighbors, retain the selected
    genes, use curated TFs detected in at least 10% of reference cells, and run ARACNe3
    with its default statistical pruning. No query RNA, query labels, or low-depth samples
    were used for feature selection or network inference. Network learning is not repeated
    at low depth; this tests fixed-network annotation feasibility.

    SingleViper uses positive modes, no additional regulon pruning, reference-anchored
    gene z-scores, native VIPER, and nearest-reference Pearson annotation. Activity rows
    with zero reference variance are removed once and frozen. SingleR learns classic
    markers from reference log-expression, then uses 0.8-quantile Spearman scoring and
    fine-tuning. Both return unpruned best assignments.
    ''')
    code('''
    reference_all_log = normalize(reference_counts, scale_factor=1e6, log=True).to_frame()
    recomputed_genes = reference_all_log.var(axis=1, ddof=1).nlargest(3000, keep="first").index
    assert recomputed_genes.equals(analysis_genes), "Feature selection must reproduce from reference cells alone"
    reference_log = reference_all_log.loc[analysis_genes]
    del reference_all_log
    reference_scaler = ReferenceScaler.fit(reference_log)
    started = perf_counter()
    regulons = aracne_to_regulon(network_edges, reference_log, mode="positive")
    reference_activity = viper(reference_scaler.transform(reference_log), regulons,
                               minsize=MIN_REGULON_TARGETS, eset_filter=True)
    frozen_activity_rows = reference_activity.index[reference_activity.std(axis=1, ddof=1) > 1e-6]
    reference_activity = reference_activity.loc[frozen_activity_rows]
    assert len(frozen_activity_rows) >= 2, "At least two variable reference activity profiles are required"
    sv_reference_seconds = perf_counter() - started

    started = perf_counter()
    sr_trained = singler.train_single(
        np.ascontiguousarray(reference_log.to_numpy()), reference_labels.tolist(),
        reference_log.index.tolist(), test_features=reference_log.index.tolist(),
        marker_method="classic", num_de=None, aggregate=False, num_threads=THREADS)
    sr_reference_seconds = perf_counter() - started
    print(f"SingleViper: {len(frozen_activity_rows)} fixed activity features; reference setup {sv_reference_seconds:.3f} s")
    print(f"SingleR: {sr_trained.num_markers()} markers; reference training {sr_reference_seconds:.3f} s")
    print("ARACNe construction was performed during preparation and is excluded from these times.")
    ''')
    md('''
    ## 5. Exact UMI sampling without replacement

    At depth **D**, sample exactly D molecules per query cell from the original human
    RNA UMI counts using a multivariate hypergeometric distribution. Sampling operates
    over **all 14,342 expressed human genes**, before selecting analysis features. Zeros
    shared across the whole fixed cohort can be omitted without changing sampling.

    Every query cell starts above the maximum requested depth, so no cells are dropped
    and no extra molecules are generated. Each depth/repeat is drawn independently from
    the original matrix; draws are paired between methods but are not nested across
    depths. This models captured-molecule loss, not FASTQ/read-level resequencing or
    capture of previously unobserved molecules.
    ''')
    code('''
    def sample_seed(depth, repeat):
        return int(np.random.SeedSequence([SEED, int(depth), int(repeat)]).generate_state(1)[0])

    def exact_downsample(depth, repeat):
        sampled = thin_to_depth(query_counts, depth, exact=True, seed=sample_seed(depth, repeat))
        assert sampled.cells.equals(query_ids), "The cohort must remain identical at every depth"
        totals = np.asarray(sampled.values.sum(axis=0)).ravel()
        np.testing.assert_array_equal(totals, np.full(len(query_ids), depth))
        difference = sparse.csc_matrix(sampled.values) - sparse.csc_matrix(query_counts.values)
        assert not difference.nnz or difference.data.max() <= 0, "Sampling cannot add molecules"
        return sampled

    # Check exact molecule totals, integer counts, reproducibility, and unchanged cell IDs.
    check_depth = min(DEPTHS)
    check_a, check_b = exact_downsample(check_depth, 0), exact_downsample(check_depth, 0)
    assert (sparse.csc_matrix(check_a.values) != sparse.csc_matrix(check_b.values)).nnz == 0
    assert np.equal(check_a.values.data, np.floor(check_a.values.data)).all()
    print(f"Sampling checks passed: all {len(query_ids)} cells have exactly {check_depth} UMIs.")
    ''')
    md('''
    ## 6. Establish the original-count baseline

    Counts are normalized over each complete sampled human library, then log1p transformed
    and restricted to the frozen analysis genes. The reference remains at its original
    counts throughout. Undefined predictions, if any, count as incorrect; low-depth cells
    are never silently removed from metrics.
    ''')
    code('''
    def predict_both(sampled_counts):
        log_expression = normalize(sampled_counts, scale_factor=1e6, log=True).subset(genes=analysis_genes).to_frame()
        started = perf_counter()
        signature = reference_scaler.transform(log_expression)
        activity = viper(signature, regulons, minsize=MIN_REGULON_TARGETS, eset_filter=True).loc[frozen_activity_rows]
        sv = annotate(activity, reference_activity, reference_labels, metric="pearson",
                      drop_constant_rows=False, return_scores=False)
        sv_seconds = perf_counter() - started
        started = perf_counter()
        sr = singler.classify_single(np.ascontiguousarray(log_expression.to_numpy()), sr_trained,
                                     quantile=.8, use_fine_tune=True, fine_tune_threshold=.05, num_threads=THREADS)
        sr_seconds = perf_counter() - started
        predictions = {"SingleViper": sv.labels.reindex(query_ids).fillna("Unassigned"),
                       "SingleR": pd.Series(list(sr["best"]), index=query_ids).fillna("Unassigned")}
        return predictions, {"SingleViper": sv_seconds, "SingleR": sr_seconds}, activity, log_expression

    full_predictions, full_seconds, full_activity, full_log = predict_both(query_counts)

    def score(prediction):
        prediction = prediction.reindex(truth.index)
        assert prediction.notna().all()
        return {"accuracy": accuracy_score(truth, prediction),
                "balanced_accuracy": balanced_accuracy_score(truth, prediction),
                "macro_f1": f1_score(truth, prediction, labels=classes, average="macro", zero_division=0),
                "n_unassigned": int((prediction == "Unassigned").sum())}

    full_summary = pd.DataFrame({method: {**score(full_predictions[method]), "prediction_seconds": full_seconds[method]}
                                 for method in METHODS}).T
    display(full_summary.round(4))
    print("Full observed query UMI range:", int(metadata.loc[query_ids, "original_human_umi"].min()),
          "to", int(metadata.loc[query_ids, "original_human_umi"].max()))
    ''')
    md('''
    ## 7. Run both methods across all UMI depths

    Accuracy/F1 use the independent ADT phenotype labels. **Prediction retention** measures
    agreement with each method's own original-count assignments; it can be high even when
    those assignments are wrong. Fidelity compares each cell with itself at original
    counts. Activity and expression correlations describe different representations and
    should not be interpreted as calibrated, interchangeable quality scores.
    ''')
    code('''
    metric_rows, prediction_rows, per_label_rows, budget_rows = [], [], [], []
    for depth in DEPTHS:
        for repeat in range(REPEATS):
            sampled = exact_downsample(depth, repeat)
            predicted, elapsed, activity, log_expression = predict_both(sampled)
            detected = np.asarray((sampled.values > 0).sum(axis=0)).ravel()
            sampled_totals = np.asarray(sampled.values.sum(axis=0)).ravel()
            sv_fidelity = matched_fidelity(full_activity, activity).reindex(query_ids)
            expression_fidelity = matched_fidelity(full_log, log_expression).reindex(query_ids)
            for index, cell in enumerate(query_ids):
                budget_rows.append({"depth": depth, "repeat": repeat, "cell": cell,
                                    "realized_umi": int(sampled_totals[index]), "detected_genes": int(detected[index])})
            for method in METHODS:
                prediction = predicted[method]
                metric_rows.append({"method": method, "depth": depth, "repeat": repeat,
                                    **score(prediction), "prediction_retention": float((prediction == full_predictions[method]).mean()),
                                    "median_detected_genes": float(np.median(detected)),
                                    "mean_realized_umi": float(sampled_totals.mean()), "prediction_seconds": elapsed[method],
                                    "mean_representation_fidelity": float((sv_fidelity if method == "SingleViper" else expression_fidelity).mean())})
                for cell in query_ids:
                    prediction_rows.append({"depth": depth, "repeat": repeat, "method": method, "cell": cell,
                                            "truth": truth[cell], "prediction": prediction[cell],
                                            "full_prediction": full_predictions[method][cell],
                                            "correct": bool(prediction[cell] == truth[cell])})
                for label in classes:
                    selected = truth.index[truth == label]
                    per_label_rows.append({"method": method, "depth": depth, "repeat": repeat, "label": label,
                                           "recall": float((prediction.loc[selected] == label).mean()), "n_cells": len(selected)})
        print(f"Completed {depth:,} UMIs per cell × {REPEATS} repeats")
    metrics = pd.DataFrame(metric_rows)
    all_predictions = pd.DataFrame(prediction_rows)
    per_label = pd.DataFrame(per_label_rows)
    budgets = pd.DataFrame(budget_rows)
    assert (budgets.realized_umi == budgets.depth).all()
    assert budgets.groupby(["depth", "repeat"]).cell.nunique().eq(len(query_ids)).all()
    assert len(all_predictions) == len(DEPTHS) * REPEATS * len(query_ids) * 2
    summary = metrics.groupby(["method", "depth"])[
        ["accuracy", "balanced_accuracy", "macro_f1", "prediction_retention", "mean_representation_fidelity"]].agg(["mean", "std"])
    accuracy_table = metrics.groupby(["depth", "method"]).accuracy.agg(["mean", "std"]).unstack("method").sort_index(ascending=False)
    display(accuracy_table.round(4))
    ''')
    md('''
    ## 8. Performance and prediction stability versus depth

    Error bars are the standard deviation across the five independent UMI sampling repeats.
    They quantify thinning variability, not donor/population uncertainty. Dashed lines show
    original-count performance, where each query cell has its own observed library size.
    ''')
    code('''
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), sharex=True)
    settings = [("accuracy", "Accuracy against ADT labels"), ("macro_f1", "Macro F1"),
                ("prediction_retention", "Agreement with own original labels")]
    for ax, (measure, title) in zip(axes, settings):
        for method in METHODS:
            grouped = metrics.loc[metrics.method == method].groupby("depth")[measure].agg(["mean", "std"]).sort_index()
            ax.errorbar(grouped.index, grouped["mean"], yerr=grouped["std"].fillna(0),
                        marker="o", markersize=4, capsize=3, linewidth=1.8, color=COLORS[method], label=method)
            baseline = 1 if measure == "prediction_retention" else full_summary.loc[method, measure]
            ax.axhline(baseline, color=COLORS[method], linestyle="--", alpha=.55, linewidth=1)
        ax.set(xscale="log", ylim=(-.02, 1.04), xlabel="Exact human RNA UMIs per cell", ylabel="Score", title=title)
        ax.set_xticks(sorted(DEPTHS))
        ax.set_xticklabels([str(depth) for depth in sorted(DEPTHS)], rotation=45, ha="right", fontsize=8)
        ax.grid(axis="y", color=".92")
    axes[0].axhline(ACCURACY_TARGET, color=".65", linestyle=":", linewidth=1)
    axes[0].legend(frameon=False, loc="lower right")
    fig.suptitle("UMI downsampling · identical cells, fixed reference and network", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "accuracy_f1_retention_by_umi.png", bbox_inches="tight")
    fig.savefig(OUTPUT_DIR / "accuracy_f1_retention_by_umi.svg", bbox_inches="tight")
    plt.show()
    ''')
    md('''
    ## 9. Paired accuracy differences and minimum tested depth

    The difference is SingleViper accuracy minus SingleR accuracy. We first average each
    cell's correctness across thinning repeats, then bootstrap paired **query cells**.
    This interval describes this fixed cohort and its sampled perturbations; all cells
    come from one dataset, so it is not an independent-donor confidence interval.

    The minimum-depth table uses the configurable mean-accuracy target. A threshold crossing
    is descriptive, not a guarantee about another dataset or a claim that lower untested
    depths are infeasible. A separate relative threshold asks how many UMIs retain 90% of
    that method's own original-count accuracy. Relative preservation does not mean the two
    methods have the same absolute accuracy.
    ''')
    code('''
    paired_rows = []
    rng = np.random.default_rng(SEED)
    for depth in sorted(DEPTHS):
        subset = all_predictions.loc[all_predictions.depth == depth]
        correctness = subset.groupby(["cell", "method"]).correct.mean().unstack("method").reindex(query_ids)
        differences = (correctness.SingleViper - correctness.SingleR).to_numpy()
        boot = rng.choice(differences, size=(BOOTSTRAPS, len(differences)), replace=True).mean(axis=1)
        lo, hi = np.quantile(boot, [.025, .975])
        paired_rows.append({"depth": depth, "accuracy_difference_SV_minus_SR": float(differences.mean()),
                            "paired_bootstrap_low": float(lo), "paired_bootstrap_high": float(hi)})
    paired = pd.DataFrame(paired_rows).set_index("depth")
    display(paired.round(4))
    feasibility_rows = []
    for method in METHODS:
        by_depth = metrics.loc[metrics.method == method].groupby("depth").accuracy.mean()
        meeting = by_depth.index[by_depth >= ACCURACY_TARGET]
        relative_target = RELATIVE_ACCURACY_FRACTION * full_summary.loc[method, "accuracy"]
        meeting_relative = by_depth.index[by_depth >= relative_target]
        feasibility_rows.append({"method": method, "original_count_accuracy": full_summary.loc[method, "accuracy"],
                                  "accuracy_target": ACCURACY_TARGET,
                                  "lowest_tested_umi_meeting_mean_target": int(meeting.min()) if len(meeting) else None,
                                  "relative_accuracy_target": relative_target,
                                  "lowest_tested_umi_meeting_relative_target": int(meeting_relative.min()) if len(meeting_relative) else None})
    feasibility = pd.DataFrame(feasibility_rows).set_index("method")
    display(feasibility)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.errorbar(paired.index, paired.accuracy_difference_SV_minus_SR * 100,
                yerr=np.vstack([(paired.accuracy_difference_SV_minus_SR - paired.paired_bootstrap_low) * 100,
                                (paired.paired_bootstrap_high - paired.accuracy_difference_SV_minus_SR) * 100]),
                color="#6654C0", marker="o", capsize=4)
    ax.axhline(0, color=".45", linewidth=1)
    ax.set(xscale="log", xlabel="Exact human RNA UMIs per cell", ylabel="Accuracy difference (percentage points)",
           title="SingleViper − SingleR · paired cell-bootstrap 95% intervals")
    ax.set_xticks(sorted(DEPTHS)); ax.set_xticklabels([str(depth) for depth in sorted(DEPTHS)], rotation=45)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "paired_accuracy_difference.png", bbox_inches="tight")
    fig.savefig(OUTPUT_DIR / "paired_accuracy_difference.svg", bbox_inches="tight")
    plt.show()
    ''')
    md('''
    ## 10. Which phenotypes fail first?

    Each entry below averages recall across thinning repeats. The query cohort is balanced
    by ADT phenotype, so overall accuracy and balanced accuracy coincide for this design.
    ''')
    code('''
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.4), constrained_layout=True)
    for ax, method in zip(axes, METHODS):
        table = per_label.loc[per_label.method == method].groupby(["label", "depth"]).recall.mean().unstack("depth")
        table = table.reindex(index=classes, columns=sorted(DEPTHS, reverse=True))
        image = ax.imshow(table.to_numpy(), vmin=0, vmax=1, cmap="Blues", aspect="auto")
        for row in range(len(table)):
            for column in range(table.shape[1]):
                value = table.iloc[row, column]
                ax.text(column, row, f"{value:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if value > .55 else "#30343B")
        ax.set(xticks=np.arange(table.shape[1]), xticklabels=table.columns,
               yticks=np.arange(len(table)), yticklabels=table.index,
               xlabel="Exact UMIs per cell", title=method)
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=8)
    fig.colorbar(image, ax=list(axes), label="Recall against ADT phenotype", shrink=.8)
    fig.savefig(OUTPUT_DIR / "per_phenotype_recall_by_umi.png", bbox_inches="tight")
    fig.savefig(OUTPUT_DIR / "per_phenotype_recall_by_umi.svg", bbox_inches="tight")
    plt.show()
    ''')
    md('''
    ## 11. Original-count and low-depth confusion matrices

    The low-depth example uses repeat 0 at `CONFUSION_DEPTH`, selected in the settings
    before running the analysis. All per-cell predictions for every depth/repeat are also
    saved; the example is not selected for either method's best performance.
    ''')
    code('''
    confusion_tables = {}
    if CONFUSION_DEPTH in DEPTHS:
        fig, axes = plt.subplots(2, 2, figsize=(10, 8), constrained_layout=True)
        for column, method in enumerate(METHODS):
            low = all_predictions.loc[(all_predictions.method == method) & (all_predictions.depth == CONFUSION_DEPTH)
                                       & (all_predictions["repeat"] == 0)].set_index("cell").prediction.reindex(query_ids)
            for row, title, prediction in [(0, "Original counts", full_predictions[method]),
                                            (1, f"{CONFUSION_DEPTH} UMIs · repeat 0", low)]:
                cm = confusion_matrix(truth, prediction, labels=classes)
                confusion_tables[f"{method}_{'original' if row == 0 else CONFUSION_DEPTH}"] = pd.DataFrame(cm, index=classes, columns=classes)
                ax = axes[row, column]
                image = ax.imshow(cm / np.maximum(cm.sum(axis=1, keepdims=True), 1), vmin=0, vmax=1, cmap="Blues")
                for i in range(len(classes)):
                    for j in range(len(classes)):
                        ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                                color="white" if cm[i, j] > 15 else "#30343B")
                ax.set(xticks=np.arange(len(classes)), xticklabels=classes,
                       yticks=np.arange(len(classes)), yticklabels=classes, xlabel="Predicted", ylabel="ADT phenotype",
                       title=method + " · " + title)
        fig.savefig(OUTPUT_DIR / "original_and_low_umi_confusion.png", bbox_inches="tight")
        fig.savefig(OUTPUT_DIR / "original_and_low_umi_confusion.svg", bbox_inches="tight")
        plt.show()
    else:
        print("Choose a CONFUSION_DEPTH in DEPTHS to display an example.")
    ''')
    md('''
    ## 12. Save all measurements and summarize the observed results

    The CSV files contain every repeat and cell; no precomputed benchmark predictions are
    loaded. The run manifest records source hashes, cohort/gating rules, network-training
    provenance, exact depth budgets, settings, and software versions.
    ''')
    code('''
    full_summary.to_csv(OUTPUT_DIR / "original_count_metrics.csv", index_label="method")
    metrics.to_csv(OUTPUT_DIR / "metrics_all_depths_repeats.csv", index=False)
    summary.to_csv(OUTPUT_DIR / "depth_summary_mean_sd.csv")
    accuracy_table.to_csv(OUTPUT_DIR / "accuracy_by_depth_mean_sd.csv")
    readable_depth_table = metrics.groupby(["depth", "method"]).agg(
        accuracy_mean=("accuracy", "mean"), accuracy_sd=("accuracy", "std"),
        macro_f1_mean=("macro_f1", "mean"), macro_f1_sd=("macro_f1", "std"),
        prediction_retention_mean=("prediction_retention", "mean"),
        n_sampling_repeats=("repeat", "size")).reset_index().sort_values(["depth", "method"], ascending=[False, True])
    readable_depth_table.to_csv(OUTPUT_DIR / "depth_comparison.csv", index=False)
    all_predictions.to_csv(OUTPUT_DIR / "predictions_all_cells_depths.csv.gz", index=False)
    per_label.to_csv(OUTPUT_DIR / "per_phenotype_recall.csv", index=False)
    budgets.to_csv(OUTPUT_DIR / "realized_umi_budgets.csv.gz", index=False)
    paired.to_csv(OUTPUT_DIR / "paired_accuracy_differences.csv")
    feasibility.to_csv(OUTPUT_DIR / "minimum_tested_depth.csv")
    metadata.to_csv(OUTPUT_DIR / "cohort_metadata.csv", index_label="cell")
    pd.DataFrame({"truth": truth, **full_predictions}).to_csv(OUTPUT_DIR / "original_count_predictions.csv", index_label="cell")
    for name, table in confusion_tables.items():
        table.to_csv(OUTPUT_DIR / (name.lower() + "_confusion.csv"), index_label="ADT phenotype")
    report = {"data_manifest": MANIFEST, "depths": DEPTHS, "repeats": REPEATS, "seed": SEED,
              "n_query": len(query_ids), "n_reference": len(reference_ids),
              "n_analysis_genes": len(analysis_genes), "n_activity_features": len(frozen_activity_rows),
              "min_regulon_targets": MIN_REGULON_TARGETS, "sampling": "exact_without_replacement",
              "accuracy_target": ACCURACY_TARGET, "relative_accuracy_fraction": RELATIVE_ACCURACY_FRACTION,
              "same_query_cohort_at_every_depth": True, "all_realized_budgets_verified": bool((budgets.realized_umi == budgets.depth).all()),
              "reference_and_network_fixed": True, "network_trained_on_reference_only": True,
              "original_count_metrics": full_summary.to_dict(orient="index"),
              "versions": {name: version(name) for name in ["numpy", "pandas", "scipy", "scikit-learn", "networkx", "matplotlib", "singler"]},
              "python": sys.version}
    (OUTPUT_DIR / "run_manifest.json").write_text(json.dumps(report, indent=2) + "\\n")
    compact = metrics.groupby(["depth", "method"]).accuracy.mean().unstack("method").sort_index(ascending=False)
    display(compact.round(4))
    display(Markdown(
        f"**Original-count accuracy:** SingleViper {full_summary.loc['SingleViper', 'accuracy']:.1%}; "
        f"SingleR {full_summary.loc['SingleR', 'accuracy']:.1%}. "
        f"Evaluated **{len(query_ids)} identical query cells** at **{len(DEPTHS)} exact UMI depths**, "
        f"with **{REPEATS} independent thinning repeats** and verified molecule budgets."
    ))
    print("Saved results to:", OUTPUT_DIR)
    ''')
    md('''
    ## What this establishes—and what still needs testing

    This measures how each fixed-reference annotation method tolerates loss of **observed
    RNA UMI molecules**, including which phenotypes degrade first and the smallest tested
    depth meeting a chosen mean-accuracy target. It can reveal an advantage for either
    method or no clear difference. A performance advantage is not assumed.

    It does **not** establish that a regulatory network can be learned from 20–100 UMI cells:
    the reference-only network is held fixed. Network reconstruction at each low depth is
    a separate experiment requiring ARACNe execution. The high-starting-depth, clean
    protein-gated cohort is also a selected subset of one CITE-seq dataset, not a
    multi-donor clinical validation. Reference/query cells share their study and library
    preparation. Protein gates provide an operational phenotype standard, not complete
    expert annotations.

    To use another dataset, supply real nonnegative integer RNA counts and independently
    established labels, select one common query cohort supporting the maximum requested
    depth, and learn preprocessing/network parameters using the reference only. Preserve
    all RNA genes for UMI sampling and normalization before restricting analysis features.

    Sources: [GSE100866 RNA/ADT UMI data](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE100866),
    [CITE-seq study](https://doi.org/10.1038/nmeth.4380),
    [SingleR Python implementation](https://github.com/SingleR-inc/singler-py),
    [VIPER](https://doi.org/10.1038/ng.3593), and
    [ARACNe3](https://github.com/califano-lab/ARACNe3).
    ''')
    notebook = nbf.v4.new_notebook(cells=cells)
    notebook.metadata.update({"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                              "language_info": {"name": "python", "version": "3.10"},
                              "title": "SingleViper vs SingleR — exact UMI depth comparison"})
    nbf.validate(notebook)
    for index, cell in enumerate(cells):
        if cell.cell_type == "code":
            compile(cell.source, f"notebook-cell-{index}", "exec")
    path = HERE / "SingleViper_vs_SingleR_UMI_depth.ipynb"
    nbf.write(notebook, path)
    (HERE / "umi_dataset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Created {path} ({path.stat().st_size / 1e6:.2f} MB); {sum(c.cell_type == 'code' for c in cells)} code cells")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared", type=Path, default=HERE / ".umi_build")
    args = parser.parse_args()
    build(args.prepared.resolve())
