"""Verify manuscript claims and saved predictions without rerunning experiments."""
from pathlib import Path
import gzip
import hashlib
import io
import json
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from scipy import sparse

ROOT = Path(__file__).resolve().parents[2]


def verify():
    nb = ROOT / "python/notebooks"
    primary = nb / "Proposal_expression_activity_combined_results"
    multi = nb / "RNA_TF_activity_vs_ATAC_motifs_results"
    out = ROOT / "reports/final_report/evidence"
    out.mkdir(parents=True, exist_ok=True)
    claims = []

    def check(name, actual, expected, source, decimals=None):
        good = round(float(actual), decimals) == expected if decimals is not None else bool(np.isclose(actual, expected))
        assert good, (name, actual, expected)
        claims.append({"claim": name, "verified_value": float(actual), "reported_value": expected, "source": source})

    counts = sparse.load_npz(nb / ".umi_build/human_umi_counts.npz")
    cells = pd.read_csv(nb / ".umi_build/cells.tsv", sep="\t", index_col=0)
    check("classification genes", counts.shape[0], 14342, "classification prepared counts")
    check("classification cells", counts.shape[1], 360, "classification prepared counts")
    check("training cells", (cells.split == "reference").sum(), 240, "classification cells.tsv")
    check("held-out cells", (cells.split == "query").sum(), 120, "classification cells.tsv")
    check("median original depth", np.median(np.asarray(counts.sum(axis=0)).ravel()), 2512,
          "classification prepared counts", 0)
    check("RNA zero percentage", 100 * (1 - counts.nnz / np.prod(counts.shape)), 92.4,
          "classification prepared counts", 1)
    assert (cells.groupby(["split", "label"]).size().loc["reference"] == 60).all()
    assert (cells.groupby(["split", "label"]).size().loc["query"] == 30).all()
    multi_manifest = json.loads((nb / "multiome_motif_dataset_manifest.json").read_text())
    for key, expected in [("n_paired_qc_cells", 2391), ("n_train", 1793), ("n_test", 598),
                          ("n_atac_peaks", 49617), ("n_tfs_with_motifs", 20)]:
        check(key, multi_manifest[key], expected, "multiome_motif_dataset_manifest.json")

    summary = pd.read_csv(primary / "summary_by_condition.csv")
    baseline = summary[summary.experiment == "baseline"].set_index("method")
    for method, value in {"Expression LR": .958, "Expression matched LR": .891,
                         "Activity LR": .866, "Activity signed LR": .857,
                         "Combined LR": .941, "Combined signed LR": .908,
                         "SingleR": .933, "SingleViper correlation": .823}.items():
        check("original macro-F1: " + method, baseline.loc[method, "macro_f1_mean"], value,
              "classification/results/summary_by_condition.csv", 3)
    for experiment, method, value in [
        ("query_depth", "Expression LR", .434), ("query_depth", "Expression matched LR", .639),
        ("query_depth", "Activity signed LR", .756), ("query_depth", "SingleR", .811),
        ("matched_depth", "Expression LR", .798), ("matched_depth", "Activity signed LR", .516)]:
        d = summary[(summary.experiment == experiment) & (summary.depth == 250) & (summary.method == method)]
        check(experiment + " 250 macro-F1: " + method, d.iloc[0].macro_f1_mean, value,
              "classification/results/summary_by_condition.csv", 3)
    for method, value in [("Expression LR", .827), ("Activity LR", .776)]:
        d = summary[(summary.experiment == "label_efficiency") & (summary.n_labels_per_class == 5) & (summary.method == method)]
        check("five labels: " + method, d.iloc[0].macro_f1_mean, value,
              "classification/results/summary_by_condition.csv", 3)
    for experiment, winner in [("query_depth", "SingleR"), ("matched_depth", "Expression LR")]:
        pivot = summary[summary.experiment == experiment].pivot(index="depth", columns="method", values="macro_f1_mean")
        assert (pivot.idxmax(axis=1) == winner).all()
    curve = summary[summary.experiment == "label_efficiency"].pivot(index="n_labels_per_class", columns="method", values="macro_f1_mean")
    assert (curve.idxmax(axis=1) == "Expression LR").all()
    for m in ["Expression LR", "SingleR"]:
        assert curve.index[curve[m] >= .90].min() == 40
    for m in ["Combined LR", "Combined signed LR"]:
        assert curve.index[curve[m] >= .90].min() == 60
    for m in ["Activity LR", "Activity signed LR"]:
        assert not (curve[m] >= .90).any()
    failures = summary[(summary.experiment == "matched_depth") & (summary.depth <= 100) &
                       summary.method.isin(["Activity LR", "Activity signed LR", "Combined LR", "Combined signed LR"])]
    assert (failures.fit_success_rate == 0).all()
    paired = pd.read_csv(primary / "paired_macro_F1_advantages.csv")
    d = paired[(paired.experiment == "query_depth") & (paired.depth == 250) &
               (paired.candidate == "Activity signed LR") & (paired.baseline == "Expression matched LR")].iloc[0]
    for col, value in [("delta_macro_f1", .118), ("CI_low", .049), ("CI_high", .175)]:
        check("250 signed minus dimension-matched: " + col, d[col], value,
              "classification/results/paired_macro_F1_advantages.csv", 3)
    d = paired[(paired.experiment == "query_depth") & (paired.candidate == "Activity LR") &
               (paired.baseline == "Expression matched LR")]
    assert not (d.CI_low > 0).any()
    pc = pd.read_csv(primary / "per_class_metrics.csv")
    recall = pc[(pc.experiment == "query_depth") & (pc.depth == 250)].groupby(["method", "class"]).recall.mean()
    for method, vals in {"Expression LR": [.14, 1., 0., .98],
                         "Activity signed LR": [.94, .673333333, .446666667, 1.]}.items():
        for label, value in zip(["B", "CD4 T", "CD8 T", "Monocyte"], vals):
            check("250 recall: " + method + " " + label, recall.loc[(method, label)], value,
                  "classification/results/per_class_metrics.csv")
    for method, vals in {"Expression LR": [1., 28/30, 27/30, 1.],
                         "Activity LR": [1., 21/30, 23/30, 1.]}.items():
        for label, value in zip(["B", "CD4 T", "CD8 T", "Monocyte"], vals):
            actual = pc[(pc.experiment == "baseline") & (pc.method == method) & (pc['class'] == label)].iloc[0].recall
            check("original recall: " + method + " " + label, actual, value,
                  "classification/results/per_class_metrics.csv")
    motif = pd.read_csv(multi / "metrics_positive__motif_Z.csv")
    check("TFs with higher activity-only R2", (motif.R2_TF_activity_only > motif.R2_TF_expression_only).sum(), 15,
          "multiome/results/metrics_positive__motif_Z.csv")
    for col, expected, dec in [("R2_TF_activity_only", .122, 3), ("R2_TF_expression_only", .0579, 4),
                               ("delta_R2_over_expression", .00054, 5), ("delta_R2_over_RNAstate", -.0000393, 7)]:
        check("median motif " + col, motif[col].median(), expected, "multiome/results/metrics_positive__motif_Z.csv", dec)
    multi_summary = json.loads((multi / "summary.json").read_text())
    check("TFs with positive increments", multi_summary["positive_delta_R2"], 11, "multiome/results/summary.json")
    check("TF cell intervals above zero", multi_summary["cell_CI_above_zero"], 2, "multiome/results/summary.json")
    # Every saved classification row is independently recomputed from predictions.
    predictions = pd.read_csv(primary / "all_test_predictions.csv.gz")
    keys = ["experiment", "depth", "n_labels_per_class", "repeat", "method"]
    recomputed = predictions.groupby(keys, sort=False).apply(
        lambda g: f1_score(g.truth, g.prediction, labels=["B", "CD4 T", "CD8 T", "Monocyte"],
                          average="macro", zero_division=0), include_groups=False).rename("verified_f1")
    metrics = pd.read_csv(primary / "all_metrics.csv").set_index(keys)
    np.testing.assert_allclose(metrics.macro_f1.reindex(recomputed.index), recomputed, atol=1e-12, rtol=0)
    with gzip.open(primary / "verified_network_bundle.json.gz", "rt") as stream:
        bundle = json.load(stream)
    edges = pd.read_csv(io.StringIO(bundle["edge_text"]["original"]), sep="\t")
    check("original consumed network edges", len(edges), 10557, "classification/results/verified_network_bundle.json.gz")
    pilot_edges = pd.read_csv(nb / ".multiome_build/training_aracne_edges.tsv", sep="\t")
    check("multiome network edges", len(pilot_edges), 5797, "multiome frozen edges")
    check("multiome eligible regulons", (pilot_edges.groupby(pilot_edges.columns[0]).size() >= 25).sum(),
          58, "multiome frozen edges")
    network = pd.read_csv(out / "regulon_summary.csv", index_col=0)
    for tf, nt, nn in [("SPIB", 93, 15), ("MEF2C", 165, 52), ("TCF7", 233, 79)]:
        check(tf + " targets", network.loc[tf, "n_targets"], nt, "inspection/regulon_summary.csv")
        check(tf + " negative modes", network.loc[tf, "n_negative"], nn, "inspection/regulon_summary.csv")
    profiles = pd.read_csv(out / "activity_means_by_lineage.csv")
    s = profiles[(profiles.condition == "test_250") & (profiles['mode'] == "spearman")].set_index("label")
    for tf in ["SPIB", "MEF2C"]:
        assert s[tf].idxmax() == "B"
    assert min(s.loc[["CD4 T", "CD8 T"], "TCF7"]) > max(s.loc[["B", "Monocyte"], "TCF7"])
    # Review-only descriptive claims: inspect existing data, never refit.
    fits = pd.read_csv(primary / "classifier_fits_and_CV.csv")
    signed = fits[fits.method == "Activity signed LR"]
    assert signed.loc[signed.fit_id == "original", "n_features"].to_list() == [169]
    dims = signed[signed.fit_id.str.match(r"reference_250_\d+$")].n_features.to_list()
    assert dims == [4, 3, 4, 4, 2], dims
    for depth, expected in [(2000, 114), (1000, 42.8), (500, 13.8), (250, 3.4)]:
        value = signed[signed.fit_id.str.match(fr"reference_{depth}_\d+$")].n_features.mean()
        check(f"mean activity dimension at {depth} training UMIs", value, expected,
              "classification/results/classifier_fits_and_CV.csv", 0 if depth == 2000 else 1)
    full20 = fits[(fits.method == "Expression LR") & fits.fit_id.str.match(r"reference_20_\d+$")]
    check("mean expression dimension at 20 UMIs, thousands", full20.n_features.mean()/1000,
          1.71, "classification/results/classifier_fits_and_CV.csv", 2)
    new_profiles = pd.read_csv(out / "activity_profiles.csv.gz")
    derived = pd.read_csv(out / "reviewed_lineage_contrasts.csv")
    expected_ratios = {"SPIB": (.434, .369), "MEF2C": (.441, .697), "IRF8": (.681, .957)}
    for tf, expected in expected_ratios.items():
        for mode, reported in zip(["positive", "spearman"], expected):
            original = new_profiles[(new_profiles.condition == "test_original") & (new_profiles['mode'] == mode)]
            shallow = new_profiles[(new_profiles.condition == "test_250") & (new_profiles['mode'] == mode)]
            def b_difference(g):
                values = g.groupby("label")[tf].mean()
                return values["B"] - values.loc[["CD4 T", "CD8 T", "Monocyte"]].mean()
            ratios = shallow.groupby("repeat").apply(b_difference, include_groups=False) / b_difference(original)
            check(f"{tf} {mode} retained B-cell contrast", ratios.mean(), reported,
                  "inspection/activity_profiles.csv.gz", 3)
            saved = derived[(derived.regulator == tf) & (derived['mode'] == mode) & (derived.contrast == "B_vs_other")]
            np.testing.assert_allclose(saved.sort_values("repeat").contrast_retained, ratios.sort_index(), atol=1e-12)
    edges = pd.read_csv(out / "signed_original_regulon_edges.csv")
    check("IRF8 targets", (edges.regulator == "IRF8").sum(), 110, "inspection/signed_original_regulon_edges.csv")
    for tf, positives, negatives in [
        ("MEF2C", ["CD79A", "CD79B", "CD74"], []),
        ("IRF8", ["CD74"], ["CD3E", "ZAP70"]),
        ("TCF7", ["CD3D", "TRAC", "IL7R"], ["CTSS", "HLA-DPB1"])]:
        signed_targets = edges[edges.regulator == tf].set_index("target").spearman_mode
        assert (signed_targets.loc[positives] > 0).all()
        assert (signed_targets.loc[negatives] < 0).all()
        if tf in ["MEF2C", "IRF8"]:
            assert ((signed_targets.index.str.startswith(("HLA-DP", "HLA-DQ", "HLA-DR"))) & (signed_targets > 0)).any()
    displayed = pd.read_csv(out / "reviewed_activity_per_cell.csv")
    for mode in ["positive", "spearman"]:
        for label in ["CD4 T", "CD8 T"]:
            shown = displayed[(displayed.regulator == "TCF7") & (displayed['mode'] == mode) & (displayed.label == label)]
            assert len(shown) == shown.cell.nunique() == 30
            train = new_profiles[(new_profiles.condition == "training_original") & (new_profiles['mode'] == mode)].TCF7
            low = new_profiles[(new_profiles.condition == "test_250") & (new_profiles['mode'] == mode) & (new_profiles.label == label)]
            actual = (low.groupby("cell").TCF7.mean()-train.mean())/train.std(ddof=1)
            np.testing.assert_allclose(shown.set_index("cell").activity_training_Z.sort_index(), actual.sort_index(), atol=1e-12)
    # Verify source identities for both saved experiments.
    source_count = 0
    for manifest_name in ["proposal_benchmark_manifest.json", "multiome_motif_dataset_manifest.json"]:
        manifest = json.loads((nb / manifest_name).read_text())
        for name, sha in manifest["source_hashes"].items():
            p = ROOT / "python/src" / name if name.startswith("singleviper/") else nb / name
            assert hashlib.sha256(p.read_bytes()).hexdigest() == sha, p
            source_count += 1
    pd.DataFrame(claims).to_csv(out / "verified_numerical_claims.csv", index=False)
    result = {"status": "passed", "numerical_claims_checked": len(claims),
              "prediction_metric_rows_recomputed": len(recomputed),
              "prediction_records": len(predictions), "unchanged_source_hashes_checked": source_count,
              "model_or_network_refits": 0,
              "checks": ["main-text macro-F1 and class recall", "bootstrap contrast", "label thresholds",
                         "depth-regime winners and failures", "paired-assay medians", "lineage target counts",
                         "frozen activity lineage patterns", "all saved classification macro-F1 values",
                         "depth-specific feature coverage", "post hoc B-cell contrast fractions",
                         "curated target directions", "per-cell TCF7 summaries"]}
    (out / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    verify()
