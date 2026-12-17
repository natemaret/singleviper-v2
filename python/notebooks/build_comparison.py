"""Build the portable notebook from local labeled data and tested Python sources.

The generated notebook needs neither this builder, repository files, R, nor an
ARACNe executable. Only regeneration uses the original local RDS and network.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
import base64
import hashlib
import io
import json
import subprocess
import textwrap
import zipfile
import numpy as np
import pandas as pd
import nbformat as nbf
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
SEED = 42


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def payloads():
    source = ROOT / "sv/svdata/ref/ref.rds"
    network_source = ROOT / "ob lab/SVV3/aracne_query/tfs/tfs/consolidated-net_defaultid.tsv"
    export = r'''
    suppressPackageStartupMessages(library(SummarizedExperiment))
    args <- commandArgs(trailingOnly=TRUE)
    x <- readRDS(args[1])
    con <- file(file.path(args[2], 'expression.bin'), 'wb')
    writeBin(as.double(assay(x, 'logcounts')), con, size=8, endian='little')
    close(con)
    writeLines(rownames(x), file.path(args[2], 'genes.txt'))
    write.table(data.frame(sample=colnames(x), label=x$label.main, label_fine=x$label.fine),
                file.path(args[2], 'samples.tsv'), sep='\t', quote=FALSE, row.names=FALSE)
    '''
    with TemporaryDirectory(prefix="singleviper-notebook-data-") as directory:
        subprocess.run(["Rscript", "-e", export, str(source), directory], check=True, capture_output=True, text=True)
        directory = Path(directory)
        genes = pd.Index((directory / "genes.txt").read_text().splitlines())
        samples = pd.read_csv(directory / "samples.tsv", sep="\t", index_col=0)
        expression = np.fromfile(directory / "expression.bin", dtype="<f8").reshape((len(genes), len(samples)), order="F")
    eligible = samples.label.value_counts()
    retained = samples.label.isin(eligible[eligible >= 5].index)
    samples = samples.loc[retained].copy()
    expression = expression[:, retained.to_numpy()]
    train, test = train_test_split(np.arange(len(samples)), test_size=0.30, random_state=SEED, stratify=samples.label)
    samples["split"] = "reference"
    samples.iloc[test, samples.columns.get_loc("split")] = "query"
    training = expression[:, train]
    mean = training.mean(axis=1)
    variance = training.var(axis=1)
    dispersion = variance / np.maximum(np.abs(mean), 1e-12)
    candidates = np.flatnonzero(variance > 1e-12)
    selected = candidates[np.argsort(-dispersion[candidates], kind="stable")[:5000]]
    genes = genes[selected]
    expression = expression[selected]
    edges = pd.read_csv(network_source, sep="\t").iloc[:, :3]
    edges.columns = ["regulator", "target", "mi"]
    edges = edges.loc[edges.target.isin(genes)].copy()
    buffer = io.BytesIO()
    np.savez_compressed(buffer, expression=expression.astype(np.float32),
                        genes=genes.to_numpy(dtype=str), samples=samples.index.to_numpy(dtype=str),
                        labels=samples.label.to_numpy(dtype=str), fine_labels=samples.label_fine.to_numpy(dtype=str),
                        split=samples.split.to_numpy(dtype=str),
                        edge_regulator=edges.regulator.to_numpy(dtype=str), edge_target=edges.target.to_numpy(dtype=str),
                        edge_mi=edges.mi.to_numpy(dtype=float))
    data = buffer.getvalue()
    package_buffer = io.BytesIO()
    sources = {}
    with zipfile.ZipFile(package_buffer, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in sorted((ROOT / "python/src/singleviper").iterdir()):
            if path.suffix not in {".py", ".R"}:
                continue
            contents = path.read_bytes()
            info = zipfile.ZipInfo("singleviper/" + path.name, date_time=(2026, 1, 1, 0, 0, 0))
            archive.writestr(info, contents, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
            sources[path.name] = hashlib.sha256(contents).hexdigest()
    package = package_buffer.getvalue()
    manifest = {
        "dataset": "Local Blueprint/ENCODE labeled bulk RNA-seq reference",
        "original_source": str(source.relative_to(ROOT)), "original_source_sha256": sha256(source),
        "network_source": str(network_source.relative_to(ROOT)), "network_source_sha256": sha256(network_source),
        "original_shape": [19859, 259], "embedded_shape": list(expression.shape),
        "reference_profiles": len(train), "query_profiles": len(test), "n_labels": samples.label.nunique(),
        "minimum_profiles_per_label": 5, "test_fraction": .30, "split_seed": SEED,
        "gene_selection": "Top 5000 training-reference genes by variance / absolute mean of supplied logcounts",
        "stored_precision": "float32 expression; float64 network MI", "network_edges": len(edges),
        "data_sha256": hashlib.sha256(data).hexdigest(), "code_sha256": hashlib.sha256(package).hexdigest(),
        "embedded_python_sources": sources,
    }
    return base64.b64encode(data).decode(), base64.b64encode(package).decode(), manifest


def build():
    data64, code64, manifest = payloads()
    cells = []
    def md(source):
        cells.append(nbf.v4.new_markdown_cell(textwrap.dedent(source).strip()))
    def code(source, **metadata):
        cells.append(nbf.v4.new_code_cell(textwrap.dedent(source).strip(), metadata=metadata))

    md('''
    # SingleViper versus SingleR: a standalone, real-data comparison

    **Run → Run All.** This notebook contains a labeled dataset, fixed regulatory networks,
    and a snapshot of the tested Python SingleViper implementation. It can be moved to a
    different folder or computer; no repository checkout, R installation, ARACNe executable,
    or dataset download is needed. Python dependencies may be installed in the first cell.

    The default experiment holds out profiles from the **Blueprint/ENCODE reference already
    present in this workspace**. These are normalized **bulk RNA-seq profiles of purified
    populations**, not single cells. Labels with at least five profiles are retained, and
    a fixed stratified 70/30 split separates reference and query samples. This is a practical
    reference-label benchmark, not an independent-donor or single-cell benchmark.

    We compare **SingleViper** with the maintained **Python SingleR** implementation using
    classic marker selection, quantile Spearman scores, and fine-tuning. SingleR's unpruned
    best labels are used so both methods produce forced assignments. The repository's
    simpler nearest-reference expression classifier is not substituted for SingleR.

    Outputs include accuracy, balanced accuracy, macro F1, class-level results, confusion
    matrices, a paired bootstrap interval, and an optional missing-expression stress test.
    ''')
    md('''
    ## 1. Dependencies and experiment settings

    Tested with Python 3.14 and `singler==0.5.0`. Use Python 3.10+ with binary wheels available
    for your platform. Set `AUTO_INSTALL=False` to manage dependencies yourself. Dependencies
    are installed into the current notebook kernel, only when missing. No packages are
    installed for dataset access.
    ''')
    code('''
    import importlib.util
    import subprocess
    import sys

    AUTO_INSTALL = True
    requirements = {
        "numpy": "numpy>=1.26", "pandas": "pandas>=2.0", "scipy": "scipy>=1.11",
        "sklearn": "scikit-learn>=1.3", "networkx": "networkx>=3.2",
        "matplotlib": "matplotlib>=3.7", "singler": "singler==0.5.0",
    }
    missing = [requirement for module, requirement in requirements.items()
               if importlib.util.find_spec(module) is None]
    if missing:
        if not AUTO_INSTALL:
            raise ImportError("Install into this kernel: " + " ".join(missing))
        subprocess.run([sys.executable, "-m", "pip", "install", *missing], check=True)
    print("Python:", sys.version.split()[0])
    print("Dependencies ready.")
    ''')
    code('''
    from pathlib import Path
    from time import perf_counter
    from importlib.metadata import version
    import base64, hashlib, io, json, tempfile, zipfile
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import singler
    from IPython.display import display, Markdown
    from sklearn.metrics import (
        accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix,
        precision_recall_fscore_support,
    )

    # Features are selected using the reference split only, then shared by both methods.
    N_ANALYSIS_GENES = 3000
    MIN_REGULON_TARGETS = 25
    THREADS = 2
    SEED = 42                       # Perturbation/bootstrap seed; the data split is frozen.
    RUN_MASKING_EXPERIMENT = True
    RETENTIONS = [1.0, 0.5, 0.25]
    MASKING_REPEATS = 3
    OUTPUT_DIR = Path.cwd() / "SingleViper_vs_SingleR_results"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 180,
                         "axes.spines.top": False, "axes.spines.right": False})
    METHOD_COLORS = {"SingleViper": "#6654C0", "SingleR": "#168A88"}
    print("Outputs:", OUTPUT_DIR)
    print("SingleR Python version:", version("singler"))
    ''', tags=["parameters"])
    md('''
    ## 2. Embedded data and SingleViper source snapshot

    The next cell holds compressed data and Python source, with SHA-256 checks. It is
    collapsed to keep the analysis readable. Expanding it exposes the payload; the following
    cell loads it without accessing any original files. The code is the same package used
    for the R-compatibility tests in this workspace.
    ''')
    code("MANIFEST = " + repr(manifest) + "\n\nDATA_B64 = " + repr(data64) + "\n\nSINGLEVIPER_CODE_B64 = " + repr(code64),
         jupyter={"source_hidden": True}, tags=["embedded-payload"])
    code('''
    data_bytes = base64.b64decode(DATA_B64)
    code_bytes = base64.b64decode(SINGLEVIPER_CODE_B64)
    assert hashlib.sha256(data_bytes).hexdigest() == MANIFEST["data_sha256"]
    assert hashlib.sha256(code_bytes).hexdigest() == MANIFEST["code_sha256"]

    # ZIP import keeps the package self-contained and avoids installing local source files.
    _embedded_code_directory = tempfile.TemporaryDirectory(prefix="singleviper-notebook-")
    embedded_package = Path(_embedded_code_directory.name) / "singleviper_embedded.zip"
    embedded_package.write_bytes(code_bytes)
    sys.path.insert(0, str(embedded_package))
    # Ensure rerunning this notebook uses the bundled implementation in this kernel.
    for module_name in list(sys.modules):
        if module_name == "singleviper" or module_name.startswith("singleviper."):
            del sys.modules[module_name]
    from singleviper import SingleViper, SingleViperConfig, viper, annotate
    from singleviper.preprocessing import variable_genes
    import singleviper
    assert str(embedded_package) in singleviper.__file__

    with np.load(io.BytesIO(data_bytes), allow_pickle=False) as payload:
        expression = pd.DataFrame(payload["expression"].astype(float),
                                  index=payload["genes"], columns=payload["samples"])
        sample_metadata = pd.DataFrame({"label": payload["labels"], "label_fine": payload["fine_labels"],
                                        "split": payload["split"]}, index=payload["samples"])
        network_edges = pd.DataFrame({"regulator": payload["edge_regulator"],
                                       "target": payload["edge_target"], "mi": payload["edge_mi"]})
    assert expression.index.is_unique and expression.columns.is_unique
    assert np.isfinite(expression.to_numpy()).all()
    print(f"Embedded data: {expression.shape[0]:,} genes × {expression.shape[1]} profiles")
    print(f"Fixed network: {len(network_edges):,} edges; {network_edges.regulator.nunique()} regulators")
    print("Integrity checks passed; no external data or source files were read.")
    ''')
    md('''
    ## 3. Define the held-out comparison

    The embedded 5,000-gene pool was selected using only the frozen training split.
    We now select the requested analysis genes from that reference using variance/mean
    dispersion and give the **same gene universe and reference labels** to both methods.
    Query labels enter only the evaluation cells.

    The supplied `logcounts` values are already normalized, so neither method applies a
    second logarithm or assumes a logarithm base. SingleViper additionally constructs
    reference-anchored gene z-scores. SingleR receives the normalized log-expression values
    required by its reference marker detection step.
    ''')
    code('''
    reference_ids = sample_metadata.index[sample_metadata["split"] == "reference"]
    query_ids = sample_metadata.index[sample_metadata["split"] == "query"]
    assert len(reference_ids.intersection(query_ids)) == 0
    reference_labels = sample_metadata.loc[reference_ids, "label"].copy()
    truth = sample_metadata.loc[query_ids, "label"].copy()
    assert set(truth).issubset(set(reference_labels))
    assert N_ANALYSIS_GENES is None or 2 <= N_ANALYSIS_GENES <= len(expression.index)

    genes = expression.index if N_ANALYSIS_GENES is None else variable_genes(
        expression.loc[:, reference_ids], N_ANALYSIS_GENES)
    reference_log = expression.loc[genes, reference_ids].copy()
    query_log = expression.loc[genes, query_ids].copy()
    design = pd.crosstab(sample_metadata.label, sample_metadata["split"]).reindex(
        columns=["reference", "query"], fill_value=0)
    display(design)
    print(f"Analysis: {len(genes):,} genes; {len(reference_ids)} reference and {len(query_ids)} query profiles")
    ''')
    md('''
    ## 4. Run SingleViper

    This uses the later R runner's **positive edge modes, no pruning, and fixed-network**
    workflow. Gene means and sample standard deviations come from the reference; the same
    network scores both datasets with aREA/VIPER. The final classifier is the repository's
    `SingleR_custom2` Pearson rule operating on regulator activities.

    Networks were previously inferred from the separate CITE-seq query dataset in the
    workspace. They are supplied unchanged for this experiment; no held-out labels are
    used for their construction. This notebook evaluates the fixed-network inference and
    annotation stages, not new ARACNe reconstruction. Their cross-dataset suitability is
    part of the observed result.
    ''')
    code('''
    sv_config = SingleViperConfig(
        normalization="none", zscore=True, n_genes=None,
        tfmode="positive", prune_cutoff=None, minsize=MIN_REGULON_TARGETS,
        eset_filter=True, network_combination="pool", metric="pearson",
        drop_constant_rows=True, query_prefixes=(), seed=SEED,
    )
    started = perf_counter()
    sv_result = SingleViper(sv_config).fit_predict(
        reference_log, query_log, reference_labels,
        network_files=[network_edges], return_scores=True,
    )
    sv_fit_predict_seconds = perf_counter() - started
    sv_predictions = sv_result.labels.reindex(query_ids)
    assert sv_predictions.notna().all()
    print(f"SingleViper: {sv_result.query_activity.shape[0]} activity features; "
          f"{sv_fit_predict_seconds:.3f} s for conversion, scoring, and prediction")
    display(sv_predictions.value_counts().rename("query assignments").to_frame())
    ''')
    md('''
    ## 5. Run the SingleR baseline

    The [`singler` Python bindings](https://github.com/SingleR-inc/singler-py) implement the
    SingleR method: reference marker discovery, label-level quantile Spearman scoring,
    and optional fine-tuning. Here classic markers are learned from the training reference,
    the correlation quantile is 0.8, and fine-tuning is enabled. Both methods are evaluated
    on their best labels without a rejection/pruning rule. SingleR does not receive the
    gene-wise z-scores used by SingleViper.
    ''')
    code('''
    started = perf_counter()
    sr_trained = singler.train_single(
        ref_data=np.ascontiguousarray(reference_log.to_numpy()),
        ref_labels=reference_labels.tolist(),
        ref_features=reference_log.index.tolist(), test_features=query_log.index.tolist(),
        marker_method="classic", num_de=None, aggregate=False, num_threads=THREADS,
    )
    sr_train_seconds = perf_counter() - started
    started = perf_counter()
    sr_result = singler.classify_single(
        np.ascontiguousarray(query_log.to_numpy()), sr_trained,
        quantile=0.8, use_fine_tune=True, fine_tune_threshold=0.05, num_threads=THREADS,
    )
    sr_predict_seconds = perf_counter() - started
    sr_predictions = pd.Series(list(sr_result["best"]), index=query_ids, name="SingleR")
    sr_scores = pd.DataFrame({str(label): np.asarray(sr_result["scores"][label])
                              for label in sr_result["scores"].get_column_names()}, index=query_ids)
    print(f"SingleR: {sr_trained.num_markers()} marker genes; "
          f"{sr_train_seconds:.3f} s training + {sr_predict_seconds:.3f} s prediction")
    display(sr_predictions.value_counts().rename("query assignments").to_frame())
    ''')
    md('''
    ## 6. Accuracy, balanced accuracy, macro F1, and agreement

    Accuracy weights each query profile equally. Balanced accuracy averages recall across
    labels; macro F1 gives each label equal weight. The common confusion-matrix label order
    comes from the reference. Timing excludes dataset loading and historical ARACNe network
    construction, so these timings are not a comparison of complete network-training costs.
    ''')
    code('''
    predictions = pd.DataFrame({"truth": truth, "SingleViper": sv_predictions, "SingleR": sr_predictions})
    classes = sorted(reference_labels.unique())

    def metrics_for(prediction, expected):
        prediction = prediction.reindex(expected.index)
        if prediction.isna().any():
            raise ValueError("Prediction alignment left unassigned samples")
        return {"accuracy": accuracy_score(expected, prediction),
                "balanced_accuracy": balanced_accuracy_score(expected, prediction),
                "macro_f1": f1_score(expected, prediction, labels=classes, average="macro", zero_division=0)}

    summary = pd.DataFrame({method: metrics_for(predictions[method], truth)
                            for method in ["SingleViper", "SingleR"]}).T
    summary["fit_predict_seconds"] = [sv_fit_predict_seconds, sr_train_seconds + sr_predict_seconds]
    summary["n_query"] = len(truth)
    display(summary.round(4))
    agreement = (predictions.SingleViper == predictions.SingleR).mean()
    print(f"Prediction agreement: {agreement:.1%}")
    display(predictions.head(12))

    # Paired bootstrap resamples the same held-out profiles for both methods.
    delta = ((predictions.SingleViper == truth).astype(float)
             - (predictions.SingleR == truth).astype(float)).to_numpy()
    rng = np.random.default_rng(SEED)
    bootstrapped_delta = rng.choice(delta, size=(5000, len(delta)), replace=True).mean(axis=1)
    delta_interval = np.quantile(bootstrapped_delta, [0.025, 0.975])
    print(f"Accuracy difference (SingleViper − SingleR): {delta.mean():+.1%}; "
          f"paired 95% bootstrap interval [{delta_interval[0]:+.1%}, {delta_interval[1]:+.1%}]")
    ''')
    code('''
    fig, ax = plt.subplots(figsize=(8, 4))
    measures = ["accuracy", "balanced_accuracy", "macro_f1"]
    positions = np.arange(len(measures))
    for offset, method in [(-0.18, "SingleViper"), (0.18, "SingleR")]:
        bars = ax.bar(positions + offset, summary.loc[method, measures], width=0.34,
                      color=METHOD_COLORS[method], label=method)
        ax.bar_label(bars, labels=[f"{value:.1%}" for value in summary.loc[method, measures]], padding=4, fontsize=9)
    ax.set(xticks=positions, xticklabels=["Accuracy", "Balanced accuracy", "Macro F1"],
           ylim=(0, 1.12), ylabel="Score", title="Held-out Blueprint/ENCODE profiles")
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "performance.png", bbox_inches="tight")
    fig.savefig(OUTPUT_DIR / "performance.svg", bbox_inches="tight")
    plt.show()
    ''')
    code('''
    confusion_tables = {}
    fig, axes = plt.subplots(1, 2, figsize=(16, 7), constrained_layout=True)
    for ax, method in zip(axes, ["SingleViper", "SingleR"]):
        counts = confusion_matrix(truth, predictions[method], labels=classes)
        fraction = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
        image = ax.imshow(fraction, vmin=0, vmax=1, cmap="Blues", aspect="equal")
        for row, column in zip(*np.nonzero(counts)):
            ax.text(column, row, str(counts[row, column]), ha="center", va="center",
                    color="white" if fraction[row, column] > 0.55 else "#30343B", fontsize=8)
        ax.set(xticks=np.arange(len(classes)), yticks=np.arange(len(classes)),
               xticklabels=classes, yticklabels=classes, xlabel="Predicted label", ylabel="True label", title=method)
        plt.setp(ax.get_xticklabels(), rotation=65, ha="right", fontsize=8)
        plt.setp(ax.get_yticklabels(), fontsize=8)
        confusion_tables[method] = pd.DataFrame(counts, index=classes, columns=classes)
    fig.colorbar(image, ax=list(axes), label="Fraction within true label", shrink=0.65)
    fig.suptitle("Confusion matrices · numbers are query profile counts", fontsize=13)
    fig.savefig(OUTPUT_DIR / "confusion_matrices.png", bbox_inches="tight")
    fig.savefig(OUTPUT_DIR / "confusion_matrices.svg", bbox_inches="tight")
    plt.show()

    per_label = pd.DataFrame(index=classes)
    for method in ["SingleViper", "SingleR"]:
        precision, recall, f1, support = precision_recall_fscore_support(
            truth, predictions[method], labels=classes, zero_division=0)
        per_label[method + "_precision"] = precision
        per_label[method + "_recall"] = recall
        per_label[method + "_f1"] = f1
        per_label["query_support"] = support
    display(per_label.round(3))
    disagreements = predictions.loc[predictions.SingleViper != predictions.SingleR]
    display(disagreements)
    ''')
    md('''
    ## 7. Optional missing-expression stress test

    Independently mask entries of the held-out log-expression matrix to zero, keeping the
    reference, features, scaling statistics, networks, and SingleR model fixed. Three seeded
    replicates are run at each retention level. This is **artificial expression masking of
    bulk profiles**, not UMI thinning or a calibrated read-depth experiment. Error bars are
    replicate standard deviations and do not describe population sampling uncertainty.
    ''')
    code('''
    robustness_rows = []

    def predict_singleviper_fixed(query_values):
        # Use baseline-fitted reference statistics and networks, without fitting on truth.
        signature = sv_result.scaler.transform(query_values)
        activity = viper(signature, sv_result.regulons, minsize=sv_config.minsize,
                         eset_filter=sv_config.eset_filter, combine=sv_config.network_combination)
        return annotate(activity, sv_result.reference_activity, reference_labels,
                        metric=sv_config.metric, drop_constant_rows=sv_config.drop_constant_rows,
                        return_scores=False).labels

    if RUN_MASKING_EXPERIMENT:
        original = query_log.to_numpy()
        for retention in RETENTIONS:
            if not 0 < retention <= 1:
                raise ValueError("RETENTIONS must be in (0, 1]")
            for repeat in range(MASKING_REPEATS):
                if retention == 1:
                    masked = query_log
                    method_predictions = {"SingleViper": sv_predictions, "SingleR": sr_predictions}
                else:
                    rng = np.random.default_rng(np.random.SeedSequence([SEED, repeat, int(retention * 10000)]))
                    mask = rng.random(original.shape) < retention
                    masked = pd.DataFrame(original * mask, index=query_log.index, columns=query_ids)
                    sv_masked = predict_singleviper_fixed(masked)
                    sr_masked_result = singler.classify_single(
                        np.ascontiguousarray(masked.to_numpy()), sr_trained,
                        quantile=0.8, use_fine_tune=True, fine_tune_threshold=0.05, num_threads=THREADS)
                    sr_masked = pd.Series(list(sr_masked_result["best"]), index=query_ids)
                    method_predictions = {"SingleViper": sv_masked, "SingleR": sr_masked}
                for method, prediction in method_predictions.items():
                    robustness_rows.append({"method": method, "retention": retention, "repeat": repeat,
                                            **metrics_for(prediction, truth)})
        robustness = pd.DataFrame(robustness_rows)
        robustness_summary = robustness.groupby(["method", "retention"])[["accuracy", "macro_f1"]].agg(["mean", "std"])
        display(robustness_summary.round(3))
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
        for ax, measure, title in zip(axes, ["accuracy", "macro_f1"], ["Accuracy", "Macro F1"]):
            for method in ["SingleViper", "SingleR"]:
                aggregated = robustness.groupby(["method", "retention"])[measure].agg(["mean", "std"]).loc[method].sort_index()
                ax.errorbar(aggregated.index, aggregated["mean"], yerr=aggregated["std"].fillna(0),
                            marker="o", capsize=4, color=METHOD_COLORS[method], label=method)
            ax.set(xlabel="Fraction of expression entries retained", ylabel=title, ylim=(0, 1.05),
                   title=title, xticks=sorted(RETENTIONS))
        axes[0].legend(frameon=False)
        fig.suptitle("Artificial expression masking · fixed reference and networks")
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / "masking_robustness.png", bbox_inches="tight")
        fig.savefig(OUTPUT_DIR / "masking_robustness.svg", bbox_inches="tight")
        plt.show()
    else:
        robustness = pd.DataFrame()
        print("Masking experiment disabled.")
    ''')
    md('''
    ## 8. Save the comparison and record the environment

    Files below are regenerated on each run. Scores are method-specific similarities, not
    calibrated probabilities. The manifest records data/source hashes and the fixed split.
    ''')
    code('''
    summary.to_csv(OUTPUT_DIR / "method_metrics.csv", index_label="method")
    predictions.to_csv(OUTPUT_DIR / "query_predictions.csv", index_label="sample")
    per_label.to_csv(OUTPUT_DIR / "per_label_metrics.csv", index_label="label")
    sample_metadata.to_csv(OUTPUT_DIR / "sample_metadata.csv", index_label="sample")
    pd.Series(genes).to_csv(OUTPUT_DIR / "analysis_genes.txt", index=False, header=False)
    disagreements.to_csv(OUTPUT_DIR / "disagreements.csv", index_label="sample")
    sr_scores.to_csv(OUTPUT_DIR / "singler_scores.csv", index_label="sample")
    sv_result.annotation.scores.to_csv(OUTPUT_DIR / "singleviper_reference_correlations.csv", index_label="sample")
    sv_result.query_activity.to_csv(OUTPUT_DIR / "singleviper_query_activity.tsv.gz", sep="\t", index_label="regulator")
    for method, table in confusion_tables.items():
        table.to_csv(OUTPUT_DIR / (method.lower() + "_confusion.csv"), index_label="true_label")
    if not robustness.empty:
        robustness.to_csv(OUTPUT_DIR / "masking_results.csv", index=False)
    report = {
        "data_manifest": MANIFEST,
        "settings": {"analysis_genes": len(genes), "min_regulon_targets": MIN_REGULON_TARGETS,
                     "singleviper_positive_modes": True, "singleviper_pruning": False,
                     "singler_quantile": 0.8, "singler_fine_tune": True, "singler_pruning": False,
                     "seed": SEED, "masking_retention": RETENTIONS, "masking_repeats": MASKING_REPEATS},
        "metrics": summary.to_dict(orient="index"), "agreement": float(agreement),
        "accuracy_difference": float(delta.mean()), "paired_bootstrap_95_interval": delta_interval.tolist(),
        "versions": {name: version(name) for name in ["numpy", "pandas", "scipy", "scikit-learn", "networkx", "matplotlib", "singler"]},
        "python": sys.version,
    }
    (OUTPUT_DIR / "run_manifest.json").write_text(json.dumps(report, indent=2) + "\\n")
    display(Markdown(
        f"**Observed held-out accuracy:** SingleViper **{summary.loc['SingleViper', 'accuracy']:.1%}**; "
        f"SingleR **{summary.loc['SingleR', 'accuracy']:.1%}**. "
        f"Results cover **{len(truth)} query profiles** across **{len(classes)} labels**. "
        f"Tables and figures are saved in `{OUTPUT_DIR}`."
    ))
    display(pd.DataFrame({"file": sorted(path.name for path in OUTPUT_DIR.iterdir() if path.is_file())}))
    ''')
    md('''
    ## Interpretation and using another dataset

    This is one fixed split of a bulk reference collection. Shared study/donor effects may
    make it easier than transfer to independent single-cell data. The profile bootstrap
    assumes independent query profiles; donor-level uncertainty is not available here.
    Historical network inference is excluded from both runtime and resampling. The masking
    test introduces artificial zeros and does not estimate performance at a particular UMI
    count. No settings were optimized using held-out labels.

    To use real single-cell queries, replace `reference_log`, `query_log`, and
    `reference_labels` with your aligned DataFrames/Series, and replace `network_edges` with
    an appropriate ARACNe edge table. Expression matrices have genes on rows and samples on
    columns. Normalize raw counts per library and apply log1p before the baseline. The
    embedded SingleViper package also supports raw counts, RDS adapters when R is available,
    saved regulons, clustering/metacells, and external ARACNe3 inference.

    Provide independently established `truth` indexed by query cell ID for accuracy/F1;
    otherwise compare assignments and scores without claiming accuracy. Select features
    using the reference and fit all scaling/markers before looking at query truth. Gene
    symbols must match the network. Rebuild networks separately if your study needs them;
    this notebook's supplied CITE-seq networks are a fixed example.

    **Method/data references:** [SingleR Python implementation](https://github.com/SingleR-inc/singler-py),
    [SingleR method](https://doi.org/10.1038/s41590-018-0276-y),
    [celldex reference datasets](https://bioconductor.org/packages/release/data/experiment/html/celldex.html),
    [VIPER](https://doi.org/10.1038/ng.3593), and
    [ARACNe3](https://github.com/califano-lab/ARACNe3).
    ''')
    notebook = nbf.v4.new_notebook(cells=cells)
    notebook.metadata.update({"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                              "language_info": {"name": "python", "version": "3.10"},
                              "title": "SingleViper vs SingleR — standalone real-data comparison"})
    nbf.validate(notebook)
    destination = HERE / "SingleViper_vs_SingleR.ipynb"
    nbf.write(notebook, destination)
    (HERE / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Created {destination} ({destination.stat().st_size / 1e6:.2f} MB)")
    print(json.dumps({key: manifest[key] for key in ["embedded_shape", "reference_profiles", "query_profiles", "n_labels", "network_edges"]}, indent=2))


if __name__ == "__main__":
    build()
