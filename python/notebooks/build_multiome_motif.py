"""Build the self-contained paired RNA activity / ATAC motif notebook."""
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

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def build():
    prepared = HERE / ".multiome_build"
    qc = pd.read_csv(prepared / "cells.csv", index_col=0)
    genes = (prepared / "genes.txt").read_text().splitlines()
    raw = sparse.load_npz(prepared / "rna_counts.npz").tocsc()
    info = pd.read_csv(prepared / "motif_info.csv", index_col=0)
    targets = np.load(prepared / "atac_motif_targets.npz")
    edges = (prepared / "training_aracne_edges.tsv").read_bytes()
    buf = io.BytesIO()
    np.savez_compressed(buf, data=raw.data.astype(np.int32), indices=raw.indices.astype(np.int32),
        indptr=raw.indptr.astype(np.int32), shape=raw.shape, genes=np.asarray(genes, dtype=str),
        cells=qc.index.to_numpy(dtype=str), qc=qc[["rna_umi", "rna_genes", "atac_peak_counts",
            "atac_detected_peaks", "rna_mito_fraction"]].to_numpy(dtype=np.float64),
        qc_columns=np.asarray(["rna_umi", "rna_genes", "atac_peak_counts", "atac_detected_peaks", "rna_mito_fraction"]),
        split=qc.split.to_numpy(dtype=str), z=targets["z"], deviations=targets["deviations"],
        tfs=info.index.to_numpy(dtype=str), motif_ids=info.motif_id.to_numpy(dtype=str),
        motif_peaks=info.n_motif_peaks.to_numpy(dtype=np.int32))
    data = buf.getvalue()
    codebuf = io.BytesIO()
    hashes = {}
    with zipfile.ZipFile(codebuf, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        paths = [(p, "singleviper/" + p.name) for p in sorted((ROOT / "python/src/singleviper").iterdir())
                 if p.suffix in {".py", ".R"}]
        paths += [(HERE / "multiome_motif_benchmark.py", "multiome_motif_benchmark.py")]
        for p, name in paths:
            content = p.read_bytes()
            archive.writestr(zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0)), content,
                             compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
            hashes[name] = hashlib.sha256(content).hexdigest()
    code = codebuf.getvalue()
    manifest = json.loads((prepared / "preparation_manifest.json").read_text())
    manifest.update(data_sha256=hashlib.sha256(data).hexdigest(), code_sha256=hashlib.sha256(code).hexdigest(),
                    source_hashes=hashes, cached_network=True, permutations=499, cell_bootstraps=1000)
    cells = []
    def md(s): cells.append(nbf.v4.new_markdown_cell(textwrap.dedent(s).strip()))
    def py(s, **metadata): cells.append(nbf.v4.new_code_cell(textwrap.dedent(s).strip(), metadata=metadata))

    md('''
    # Do RNA-inferred TF activities predict accessibility at matching TF motifs?

    This asks a different biological question from cell-label transfer: **does the
    SingleViper activity representation contain information about an independent,
    paired chromatin measurement?** The outcome is accessibility of motif-containing
    ATAC peaks in the **same cell**. The key comparator is the TF's own RNA expression.

    **Real data:** 10x Genomics 3k granulocyte-sorted PBMC Multiome, with 2,391 paired
    cells after QC. A fixed 75/25 split gives **1,793 training cells and 598 held-out
    cells**. Twenty TFs pass the RNA-regulon / exact human motif eligibility filters.
    SingleR's cell-label accuracy is not the endpoint of this experiment.

    **Standalone:** the RNA count matrix, ATAC motif outcomes, training-only ARACNe
    network, and Python scoring/evaluation source are embedded. Run all cells with
    Python 3.10+; no genome, R, GPU, ARACNe executable, or data download is needed.
    The saved network is a frozen training fit, not a network inferred from test cells.
    Settings, cell identities, feature identities, and payload checksums are verified.

    **Primary question:** does adding RNA TF activity improve held-out motif prediction
    beyond TF expression, sequencing QC, and RNA-derived cell groups? We also test a
    stricter baseline with 20 RNA PCs, signed regulons, non-Z-scored deviations,
    within-group pairing shuffles, and matched versus mismatched TF motifs.

    This is one public library. Held-out cells test within-library prediction;
    they do not establish transfer across donors, direct binding, or causal regulation.
    ''')
    md('''
    ## 1. Dependencies and fixed analysis settings

    Missing Python packages can be installed by this cell. The scientific computation
    uses NumPy, pandas, SciPy, scikit-learn, NetworkX, and matplotlib. This notebook
    uses the same native Python VIPER/aREA implementation as the earlier notebooks.
    ''')
    py('''
    import sys, importlib.util, subprocess
    requirements = {"numpy": "numpy>=1.24", "pandas": "pandas>=2.0", "scipy": "scipy>=1.10",
                    "sklearn": "scikit-learn>=1.3", "networkx": "networkx>=3.0",
                    "matplotlib": "matplotlib>=3.7"}
    missing = [requirement for name, requirement in requirements.items() if importlib.util.find_spec(name) is None]
    if missing:
        subprocess.check_call([sys.executable, "-m", "pip", "install", *missing])
    import base64, hashlib, io, json, tempfile
    from pathlib import Path
    from importlib.metadata import version
    import numpy as np
    import pandas as pd
    from scipy import sparse
    import matplotlib.pyplot as plt
    from IPython.display import display, Markdown

    # Frozen split/network: changing these requires rebuilding from the public raw data.
    SEED, N_GENES, MIN_TARGETS = 42, 3000, 25
    PERMUTATIONS, CELL_BOOTSTRAPS = 499, 1000
    OUTPUT_DIR = Path.cwd() / "RNA_TF_activity_vs_ATAC_motifs_results"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 180,
                         "axes.spines.top": False, "axes.spines.right": False})
    colors = {"expression": "#168A88", "activity": "#6654C0", "both": "#C46A30"}
    def savefig(fig, stem):
        for extension in ["png", "svg"]:
            fig.savefig(OUTPUT_DIR / f"{stem}.{extension}", bbox_inches="tight")
        plt.show()
    print("Output directory:", OUTPUT_DIR)
    ''', tags=["parameters"])
    md('''
    ## 2. Load paired measurements and verify training provenance

    Both assays come from the same 10x barcodes. RNA remains at its original UMI
    counts; **no query or training downsampling** is performed. Full-library RNA
    normalization precedes the training-only 3,000-gene variance selection.

    Cell QC follows the public pychromVAR PBMC tutorial. ATAC peaks are restricted
    to primary hg38 chromosomes and detection in at least 50 **training** cells.
    No clinical labels, ATAC clusters, or integrated RNA/ATAC embeddings enter the
    RNA activity calculation or the cell-state baseline.
    ''')
    py("MANIFEST = " + repr(manifest) + "\nDATA_B64 = " + repr(base64.b64encode(data).decode()) +
       "\nCODE_B64 = " + repr(base64.b64encode(code).decode()) +
       "\nNETWORK_B64 = " + repr(base64.b64encode(edges).decode()),
       tags=["embedded-payload"], jupyter={"source_hidden": True})
    py('''
    data_bytes, code_bytes = base64.b64decode(DATA_B64), base64.b64decode(CODE_B64)
    edge_bytes = base64.b64decode(NETWORK_B64)
    assert hashlib.sha256(data_bytes).hexdigest() == MANIFEST["data_sha256"]
    assert hashlib.sha256(code_bytes).hexdigest() == MANIFEST["code_sha256"]
    assert hashlib.sha256(edge_bytes).hexdigest() == MANIFEST["network_sha256"]
    _embedded_directory = tempfile.TemporaryDirectory(prefix="singleviper-multiome-")
    archive_path = Path(_embedded_directory.name) / "source.zip"
    archive_path.write_bytes(code_bytes)
    sys.path.insert(0, str(archive_path))
    for name in list(sys.modules):
        if name == "singleviper" or name.startswith("singleviper.") or name == "multiome_motif_benchmark":
            del sys.modules[name]
    from multiome_motif_benchmark import (
        split_cells, matrix_hash, rna_preprocessing, activity_scores, evaluate, motif_specificity,
    )
    with np.load(io.BytesIO(data_bytes), allow_pickle=False) as payload:
        counts = sparse.csc_matrix((payload["data"], payload["indices"], payload["indptr"]),
                                   shape=tuple(payload["shape"]))
        genes, ids = pd.Index(payload["genes"]), pd.Index(payload["cells"], name="cell")
        qc = pd.DataFrame(payload["qc"], index=ids, columns=payload["qc_columns"])
        frozen_split = payload["split"].copy()
        motif_info = pd.DataFrame({"motif_id": payload["motif_ids"], "n_motif_peaks": payload["motif_peaks"]},
                                   index=pd.Index(payload["tfs"], name="tf"))
        motif_Z = pd.DataFrame(payload["z"], index=ids, columns=motif_info.index)
        motif_deviation = pd.DataFrame(payload["deviations"], index=ids, columns=motif_info.index)
    train, test = split_cells(len(ids), seed=SEED)
    assert np.all(frozen_split[train] == "train") and np.all(frozen_split[test] == "test")
    assert not set(ids[train]) & set(ids[test])
    assert ids.is_unique and genes.is_unique
    assert matrix_hash(counts, genes, ids) == MANIFEST["rna_hash"]
    assert hashlib.sha256("\\n".join(ids[train]).encode()).hexdigest() == MANIFEST["training_cell_hash"]
    edges = pd.read_csv(io.BytesIO(edge_bytes), sep="\\t")
    qc["split"] = frozen_split
    qc.to_csv(OUTPUT_DIR / "paired_cells.csv")
    motif_info.to_csv(OUTPUT_DIR / "TF_motif_mapping.csv")
    (OUTPUT_DIR / "training_ARACNe_network.tsv").write_bytes(edge_bytes)
    (OUTPUT_DIR / "data_manifest.json").write_text(json.dumps(MANIFEST, indent=2) + "\\n")
    display(pd.DataFrame({"cells": [len(train), len(test)],
        "median_RNA_UMI": [qc.iloc[train].rna_umi.median(), qc.iloc[test].rna_umi.median()],
        "median_ATAC_peak_counts": [qc.iloc[train].atac_peak_counts.median(), qc.iloc[test].atac_peak_counts.median()]},
        index=["training", "held out"]))
    display(motif_info)
    ''')
    md('''
    ## 3. What is the ATAC outcome?

    Each peak's hg38 DNA sequence was scanned on **both strands** against a single
    JASPAR2024 human CORE motif per eligible TF, using MOODS at p=5×10⁻⁵. Only exact
    single-TF symbols are included; complexes and ambiguous symbol variants are
    excluded. Multiple matrices are resolved before evaluating outcomes: highest
    version, then smallest matrix ID. A motif must occur in at least 100 peaks.

    The outcome uses the original **chromVAR deviation and deviation-Z equations**.
    Expected peak frequencies are fitted from training ATAC. For each peak, 100
    background peaks are drawn from 200 nearest neighbors in covariance-whitened
    GC / log-average-training-accessibility space, excluding itself. This is a
    **custom background sampler**, rather than chromVAR's default density/bin sampler.

    For each motif/cell, the count deviation `(observed − expected) / expected`
    is corrected by the mean deviation of those matched backgrounds. The Z score
    divides by their sample SD. Repeated sampled peaks retain multiplicity.
    We test **both the Z score and the corrected deviation**, because Z magnitude
    can depend on sequencing depth. Undefined scores are preserved as missing.

    These are independent ATAC measurements. No RNA values enter motif scanning,
    background matching, or ATAC expectation fitting. The RNA-derived TF eligibility
    filter only determines which motifs are evaluated.
    ''')
    py('''
    display(pd.Series(MANIFEST["background"], name="ATAC background matching"))
    print("Finite ATAC motif Z scores:", int(np.isfinite(motif_Z).sum().sum()), "/", motif_Z.size)
    print("No test ATAC enters peak selection, backgrounds, or expected peak frequencies.")
    ''')
    md('''
    ## 4. Compute RNA TF activities and RNA-only cell-state controls

    The embedded ARACNe network was inferred from **training RNA alone**, using
    3,000 variable genes, curated TFs detected in ≥10% of training cells, and
    metacells formed from each center plus five training-cell RNA correlation
    neighbors. ARACNe3 uses seed 42, four threads, FDR alpha 0.05 and one subnet.
    A single global training network is used here; no ATAC-informed or query-specific
    network is selected. At least 25 regulon targets are required by VIPER.

    **Primary activity:** the existing positive-edge SingleViper setting.
    **Sensitivity:** the same edges with signed Spearman TF-target modes estimated
    from training RNA. Both use training gene means/SDs, followed by the same
    independent per-cell VIPER/aREA scoring. Signed mode is a variant, not a new
    winner chosen after seeing the test scores.

    Training RNA also sets scaling, 20 PCs, and eight k-means cell groups; test
    cells are projected and assigned without refitting. These are **RNA groups**,
    not independently validated cell-type labels. The stricter baseline includes
    all 20 PCs to absorb additional continuous RNA cell state.
    ''')
    py('''
    full_log, analysis_log, pcs, groups, pc_variance = rna_preprocessing(counts, genes, ids, train)
    assert len(analysis_log) == N_GENES == MANIFEST["n_analysis_genes"]
    feature_bytes = ("\\n".join(analysis_log.index) + "\\n").encode()
    assert hashlib.sha256(feature_bytes).hexdigest() == MANIFEST["analysis_genes_sha256"]
    activities = {mode: activity_scores(analysis_log, train, edges, mode=mode)
                  for mode in ["positive", "spearman"]}
    assert all(frame.index.equals(ids) for frame in activities.values())
    qc["RNA_group"] = groups
    qc.to_csv(OUTPUT_DIR / "paired_cells.csv")
    eligibility = motif_info.copy()
    eligibility["positive_activity_available"] = eligibility.index.isin(activities["positive"].columns)
    eligibility["signed_activity_available"] = eligibility.index.isin(activities["spearman"].columns)
    eligibility.to_csv(OUTPUT_DIR / "TF_eligibility.csv")
    display(eligibility)
    display(pd.crosstab(qc.RNA_group, qc.split))
    for mode, frame in activities.items():
        frame.to_csv(OUTPUT_DIR / f"RNA_TF_activities_{mode}.csv.gz")
    motif_Z.to_csv(OUTPUT_DIR / "ATAC_motif_Z.csv.gz")
    motif_deviation.to_csv(OUTPUT_DIR / "ATAC_motif_deviations.csv.gz")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for split, color in [("train", "#5576AB"), ("test", "#C46A30")]:
        selected = qc.split == split
        axes[0].scatter(qc.loc[selected, "rna_umi"], qc.loc[selected, "atac_peak_counts"],
                        s=6, alpha=.35, color=color, label=split)
    axes[0].set(xscale="log", yscale="log", xlabel="RNA UMIs", ylabel="ATAC counts in peaks", title="Paired measurements")
    axes[0].legend(frameon=False)
    scatter = axes[1].scatter(pcs[:, 0], pcs[:, 1], c=groups, cmap="tab10", s=6, alpha=.6)
    axes[1].set(xlabel="RNA PC1", ylabel="RNA PC2", title="Groups learned from training RNA")
    fig.colorbar(scatter, ax=axes[1], label="RNA group")
    fig.tight_layout()
    savefig(fig, "paired_QC_RNA_groups")
    ''')
    md('''
    ## 5. Predict held-out motif accessibility

    Each TF has its **own corresponding motif outcome** and its own calibrated
    ridge regression, with fixed alpha=10. All scaling and regression coefficients
    are fitted in training cells. Test ATAC is accessed only for evaluation.

    Two simple models use **TF expression alone** or **TF activity alone**, with no
    ATAC covariates. They directly measure RNA-only prediction of the motif outcome.
    Regression may learn either slope direction; the signed correlations are
    retained above so inverse associations remain visible.
    The six adjusted models are QC + RNA group; that baseline + TF expression; + TF activity;
    + both; and two stricter models with 20 RNA PCs and TF expression, with/without
    activity. QC includes log RNA UMIs, log ATAC counts in peaks, log detected RNA
    genes, log detected ATAC peaks, and RNA mitochondrial fraction.

    **Primary endpoint:** held-out ΔR² = R²(expression + activity) − R²(expression),
    with the same QC/group covariates in both. Positive values indicate additional
    predictive information. Negative test R² and negative ΔR² are valid results.
    Because ATAC depth is a covariate, this evaluates RNA–ATAC association conditional
    on measured QC; it is not a deployment model that needs no ATAC measurement.

    The 95% intervals resample **held-out cells within each RNA group**, keeping the
    fitted network/model fixed. They describe test-cell uncertainty within this
    library, not network-estimation uncertainty or independent biological replication.
    The per-TF bootstrap intervals are not adjusted for testing multiple TFs.
    We report all eligible TFs, including exclusions, rather than selecting winners.
    ''')
    py('''
    results, prediction_tables = {}, {}
    analyses = [("positive", "motif_Z", motif_Z), ("spearman", "motif_Z", motif_Z),
                ("positive", "corrected_deviation", motif_deviation)]
    for mode, target_name, target in analyses:
        key = f"{mode}__{target_name}"
        result, predictions = evaluate(activities[mode], full_log, target, motif_info, qc,
            groups, pcs, train, test, permutations=PERMUTATIONS, bootstraps=CELL_BOOTSTRAPS,
            seed=SEED, outcome=target_name, variant=mode)
        results[key], prediction_tables[key] = result, predictions
        result.to_csv(OUTPUT_DIR / f"metrics_{key}.csv", index=False)
        predictions.to_csv(OUTPUT_DIR / f"heldout_predictions_{key}.csv.gz", index=False)
        print(key, ":", int((result.status == "ok").sum()), "evaluable TFs")
    primary = results["positive__motif_Z"].query("status == 'ok'").set_index("tf")
    primary_predictions = prediction_tables["positive__motif_Z"]
    display(Markdown("**RNA-only prediction**, with one TF feature and no QC or cell-state covariates:"))
    display(primary[["R2_TF_expression_only", "R2_TF_activity_only"]].round(4))
    display(Markdown("**Adjusted prediction**, with QC and RNA groups in all models:"))
    display(primary[["raw_activity_spearman", "raw_expression_spearman", "R2_expression", "R2_activity",
        "R2_expression+activity", "delta_R2_over_expression", "delta_R2_cell_CI_low",
        "delta_R2_cell_CI_high", "delta_R2_over_RNAstate"]].round(4))
    ''')
    py('''
    ordered = primary.sort_values("delta_R2_over_expression")
    fig, axes = plt.subplots(1, 3, figsize=(15, 6), gridspec_kw={"width_ratios": [1, 1, 1.35]})
    axes[0].scatter(primary.raw_expression_spearman, primary.raw_activity_spearman, color=colors["activity"], s=30)
    for tf, row in primary.iterrows():
        axes[0].annotate(tf, (row.raw_expression_spearman, row.raw_activity_spearman), fontsize=6, xytext=(3, 2), textcoords="offset points")
    low = min(primary.raw_expression_spearman.min(), primary.raw_activity_spearman.min(), -.1) - .05
    high = max(primary.raw_expression_spearman.max(), primary.raw_activity_spearman.max(), .1) + .05
    axes[0].plot([low, high], [low, high], color=".6", ls="--", lw=1)
    axes[0].set(xlim=(low, high), ylim=(low, high), xlabel="TF expression vs motif (Spearman)",
                ylabel="TF activity vs motif (Spearman)", title="Pooled held-out correlations")
    y = np.arange(len(ordered))
    axes[1].scatter(ordered.R2_expression, y, label="Expression", color=colors["expression"], s=24)
    axes[1].scatter(ordered.R2_activity, y, label="Activity", color=colors["activity"], s=24, marker="x")
    axes[1].scatter(ordered["R2_expression+activity"], y, label="Expression + activity", color=colors["both"], s=24)
    for j, (_, row) in enumerate(ordered.iterrows()):
        axes[1].plot([row.R2_expression, row["R2_expression+activity"]], [j, j], color=".7", lw=1)
    axes[1].set(yticks=y, yticklabels=ordered.index, xlabel="Held-out R²", title="QC and RNA groups in both models")
    axes[1].legend(frameon=False, fontsize=8)
    axes[2].hlines(y, ordered.delta_R2_cell_CI_low, ordered.delta_R2_cell_CI_high, color=".45", lw=1.4)
    axes[2].scatter(ordered.delta_R2_over_expression, y, color=colors["activity"], s=24, zorder=3)
    axes[2].axvline(0, color=".4", ls="--", lw=1)
    axes[2].set(yticks=y, yticklabels=ordered.index, xlabel="ΔR² over TF expression", title="Added activity value; 95% cell intervals")
    fig.tight_layout()
    savefig(fig, "TF_expression_vs_activity_prediction")
    ''')
    md('''
    ## 6. Does the result survive stricter controls?

    The left panel adds 20 RNA PCs to the expression/QC/group baseline. A large
    pooled correlation with little remaining improvement suggests that activity
    primarily tracks RNA cell identity/state already captured by that baseline.
    The other panels show two prespecified sensitivities, without choosing the
    best setting separately for each TF.

    These comparisons are intentionally demanding. Adding RNA PCs can absorb
    genuine TF-driven biological variation too; loss of incremental prediction
    does not prove absence of TF biology. It limits the added value of this
    particular activity representation over the measured RNA features.
    ''')
    py('''
    signed = results["spearman__motif_Z"].query("status == 'ok'").set_index("tf")
    deviation = results["positive__corrected_deviation"].query("status == 'ok'").set_index("tf")
    sensitivity = primary[["delta_R2_over_expression", "delta_R2_over_RNAstate"]].join(
        signed.delta_R2_over_expression.rename("signed_delta_R2")).join(
        deviation.delta_R2_over_expression.rename("deviation_delta_R2"))
    sensitivity.to_csv(OUTPUT_DIR / "sensitivity_comparison.csv")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    panels = [("delta_R2_over_RNAstate", "Stricter RNA-state baseline"),
              ("signed_delta_R2", "Signed-network sensitivity"),
              ("deviation_delta_R2", "Corrected deviation sensitivity")]
    for ax, (column, title) in zip(axes, panels):
        frame = sensitivity[["delta_R2_over_expression", column]].dropna()
        ax.scatter(frame.delta_R2_over_expression, frame[column], color=colors["activity"], s=25)
        for tf, row in frame.iterrows():
            ax.annotate(tf, (row.delta_R2_over_expression, row[column]), fontsize=6, xytext=(2, 2), textcoords="offset points")
        ax.axhline(0, color=".65", lw=1); ax.axvline(0, color=".65", lw=1)
        ax.set(xlabel="Primary ΔR² over expression", ylabel="Sensitivity ΔR²", title=title)
    fig.tight_layout()
    savefig(fig, "RNA_state_and_activity_sensitivities")
    display(sensitivity.round(4))
    ''')
    md('''
    ## 7. Pairing and motif-specificity controls

    **Within-RNA-group shuffle:** activity and motif outcomes are first residualized
    against training-fitted QC/group/expression baselines. In held-out cells, activity
    residuals are shuffled within RNA groups 499 times. This preserves group membership
    while breaking finer same-cell correspondence. The two-sided residual-correlation
    p values are BH-adjusted across the tested TFs. These are **diagnostic pairing
    nulls**, relying on residual exchangeability within the groups; they are not
    conditional causal tests or donor-level significance. PC-adjusted prediction
    in the preceding section remains a separate, stricter check.

    **Mismatched motif control:** compare every TF activity residual to all motif
    residuals. For each TF, rank the absolute correlation with its own motif against
    mismatches. This is a descriptive rank, not a p value: TFs can be co-regulated,
    and related TFs often recognize similar motifs. A matched correlation alone
    cannot identify which family member physically bound DNA.
    ''')
    py('''
    specificity, cross_motif = motif_specificity(primary_predictions)
    specificity = specificity.set_index("tf")
    specificity.to_csv(OUTPUT_DIR / "matched_vs_mismatched_motifs.csv")
    cross_motif.to_csv(OUTPUT_DIR / "adjusted_cross_motif_correlations.csv")
    pairing = primary[["adjusted_activity_pearson", "pairing_null_abs_r_q95", "pairing_permutation_p",
                       "pairing_permutation_q"]].join(specificity)
    pairing.to_csv(OUTPUT_DIR / "pairing_and_specificity_controls.csv")
    display(pairing.round(4))
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), gridspec_kw={"width_ratios": [1.45, 1]})
    im = axes[0].imshow(cross_motif, cmap="RdBu_r", vmin=-1, vmax=1, aspect="equal")
    axes[0].set(xticks=np.arange(len(cross_motif)), xticklabels=cross_motif.columns,
                yticks=np.arange(len(cross_motif)), yticklabels=cross_motif.index,
                xlabel="ATAC motif residual", ylabel="RNA activity residual", title="Adjusted TF-to-motif correlations")
    axes[0].tick_params(axis="x", rotation=90, labelsize=7); axes[0].tick_params(axis="y", labelsize=7)
    fig.colorbar(im, ax=axes[0], shrink=.7, label="Pearson r")
    ordered = pairing.sort_values("adjusted_activity_pearson")
    positions = np.arange(len(ordered))
    axes[1].scatter(ordered.adjusted_activity_pearson.abs(), positions, color=colors["activity"], label="Observed |r|")
    axes[1].scatter(ordered.pairing_null_abs_r_q95, positions, color=".5", marker="x", label="Shuffle |r| 95th percentile")
    axes[1].set(yticks=positions, yticklabels=ordered.index, xlabel="Adjusted association magnitude", title="Same-cell pairing vs within-group null")
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    savefig(fig, "pairing_and_motif_specificity")
    ''')
    md('''
    ## 8. Prespecified TF examples

    CEBPB, IRF8, ETS1, and CTCF were selected as examples before inspecting outcome
    associations. All eligible TFs remain in the preceding tables, regardless of
    their direction or performance. The residual plots remove the expression/QC/
    RNA-group prediction; their spread shows how much finer paired-cell signal remains.
    ''')
    py('''
    examples = [tf for tf in ["CEBPB", "IRF8", "ETS1", "CTCF"] if tf in primary.index]
    fig, axes = plt.subplots(2, len(examples), figsize=(3.5*len(examples), 6), squeeze=False)
    for j, tf in enumerate(examples):
        frame = primary_predictions.query("tf == @tf")
        axes[0, j].scatter(frame.activity, frame.observed, c=frame.RNA_group, cmap="tab10", s=7, alpha=.5)
        axes[0, j].set(title=f"{tf}: pooled held-out cells", xlabel="RNA TF activity", ylabel="ATAC motif Z")
        axes[1, j].scatter(frame.activity_residual, frame.outcome_residual, c=frame.RNA_group, cmap="tab10", s=7, alpha=.5)
        axes[1, j].set(title=f"Adjusted r={primary.loc[tf, 'adjusted_activity_pearson']:.2f}",
                       xlabel="Activity residual", ylabel="Motif residual")
    fig.tight_layout()
    savefig(fig, "prespecified_TF_examples")
    ''')
    md('''
    ## 9. Readout and limits

    The text below is calculated from this run. Improvements and failures are reported
    on the same fixed held-out cells. Counts of positive effects summarize this TF
    panel; correlated TFs are not independent biological replicates.
    ''')
    py('''
    n = len(primary)
    positive = int((primary.delta_R2_over_expression > 0).sum())
    supported = int((primary.delta_R2_cell_CI_low > 0).sum())
    state_positive = int((primary.delta_R2_over_RNAstate > 0).sum())
    pairing_count = int((primary.pairing_permutation_q < .05).sum())
    median_delta = float(primary.delta_R2_over_expression.median())
    median_state_delta = float(primary.delta_R2_over_RNAstate.median())
    median_rank = float(specificity.matched_percentile_vs_mismatched.median())
    rna_only_better = int((primary.R2_TF_activity_only > primary.R2_TF_expression_only).sum())
    median_activity_R2 = float(primary.R2_TF_activity_only.median())
    median_expression_R2 = float(primary.R2_TF_expression_only.median())
    conclusion = (f"RNA-only activity models predict corresponding motif accessibility with median held-out R²={median_activity_R2:.3f}, "
                  f"compared with {median_expression_R2:.3f} for TF expression alone. "
                  f"After QC and RNA-group adjustment, median added prediction from activity is ΔR²={median_delta:.6f} over TF expression "
                  f"and {median_state_delta:.6f} with the stricter RNA-state baseline. "
                  "The pooled cross-assay prediction is stronger than the evidence for additional information beyond RNA cell state.")
    interval_tfs = ", ".join(primary.index[primary.delta_R2_cell_CI_low > 0]) or "none"
    text = f"""**Result:** {conclusion}

    - RNA-only activity prediction has higher held-out R² than expression-only prediction for **{rna_only_better}/{n}** TFs; those simple models use no ATAC covariates.
    - **{positive}/{n}** TFs have positive ΔR² over TF expression; **{supported}/{n}** have a 95% held-out-cell interval entirely above zero ({interval_tfs}). These intervals are descriptive and not multiplicity-adjusted.
    - Median ΔR² over expression is **{median_delta:.6f}**; median ΔR² after the 20-PC RNA-state adjustment is **{median_state_delta:.6f}** (**{state_positive}/{n}** positive).
    - **{pairing_count}/{n}** pass the within-group residual-pairing diagnostic at BH q<0.05.
    - Median matched-motif rank against mismatches is **{median_rank:.1%}** (a descriptive percentile, not a p value).

    **Interpretation:** Pooled correlation establishes cross-assay agreement, while incremental held-out prediction asks whether this activity representation adds information over its RNA baselines. Neither establishes direct TF binding or causal regulation. Motif sharing, sparse nuclear RNA/ATAC, peak calling, network quality, and the custom background sampler can affect these estimates.

    **Scope:** This evaluates the RNA-derived activity component of SingleViper, using one global training network. It does not evaluate cell-label transfer or every network configuration. The test contains cells from the same library; it does not test new donors or batches. Cell bootstrap intervals hold the training network fixed. The original public peak set was called on the whole library, so this is a fixed-feature within-library benchmark rather than end-to-end prospective peak discovery. No independent doublet calls, fragment-level TSS enrichment, or FRiP are available in the embedded count matrices.

    **Next independent validation:** freeze the analysis and evaluate held-out donors/samples in paired multiome data, with donor-level summaries, additional TF/network coverage, and a default-chromVAR-background sensitivity. These results concern this dataset and TF panel; they cannot establish a general ranking of annotation algorithms.
    """
    display(Markdown(text))
    (OUTPUT_DIR / "INTERPRETATION.md").write_text(text + "\\n")
    summary = {"n_TFs": n, "positive_delta_R2": positive, "cell_CI_above_zero": supported,
               "RNAstate_positive_delta_R2": state_positive, "pairing_diagnostic_q_lt_0_05": pairing_count,
               "median_delta_R2_over_expression": median_delta, "median_delta_R2_over_RNAstate": median_state_delta,
               "median_matched_motif_percentile": median_rank}
    summary.update(RNA_only_activity_better_than_expression=rna_only_better,
                   median_R2_RNA_activity_only=median_activity_R2,
                   median_R2_TF_expression_only=median_expression_R2)
    (OUTPUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\\n")
    environment = {name: version(name) for name in ["numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "networkx"]}
    environment["python"] = sys.version
    (OUTPUT_DIR / "environment.json").write_text(json.dumps(environment, indent=2) + "\\n")
    print("Saved metrics, all held-out predictions, scores, motif mapping, controls, figures, provenance, and interpretation to:", OUTPUT_DIR)
    ''')
    md('''
    ## Sources and rebuilding the frozen inputs

    - [10x paired PBMC raw feature matrix](https://cf.10xgenomics.com/samples/cell-arc/2.0.0/pbmc_granulocyte_sorted_3k/pbmc_granulocyte_sorted_3k_filtered_feature_bc_matrix.h5)
      and [the primary pychromVAR PBMC tutorial](https://pychromvar.readthedocs.io/en/latest/notebooks/multimodal_pbmc_3k.html).
    - [JASPAR](https://jaspar.elixir.no/) human CORE motifs (frozen JASPAR2024 SQLite release via pyjaspar).
    - [chromVAR deviation definitions and depth caveat](https://greenleaflab.github.io/chromVAR/articles/Articles/Deviations.html)
      and [original R deviation equations](https://github.com/GreenleafLab/chromVAR/blob/master/R/compute_deviations.R).
    - [MOODS motif matching](https://github.com/jhkorhonen/MOODS) and [UCSC hg38 reference sequence](https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/).

    The companion `prepare_multiome_motif.py` rebuilds the raw paired-cell cohort,
    training-only ARACNe network, hg38 motif matches, and ATAC outcomes. It needs
    h5py, pyfaidx, pyjaspar, MOODS-python, a local hg38 FASTA, and the repository's
    ARACNe3 binary. `build_multiome_motif.py` embeds those frozen inputs and the
    scoring source into this notebook. Neither companion file is needed to run
    this notebook as supplied. Dataset, code, network, and motif-PFM hashes are
    retained in the manifest; the repository also has a frozen numerical oracle
    against the original R chromVAR deviation function.
    ''')
    notebook = nbf.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10"},
        "singleviper_multiome_manifest": manifest,
    })
    path = HERE / "RNA_TF_activity_vs_ATAC_motifs.ipynb"
    nbf.validate(notebook)
    nbf.write(notebook, path)
    (HERE / "multiome_motif_dataset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Built {path}; {path.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    build()
