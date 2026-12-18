"""Descriptive review analysis of frozen outputs; no model or network fitting.

Lineage examples were chosen after inspecting the existing regulon targets and
profiles. Their contrasts are not statistical tests or classifier attributions.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PRIMARY = ROOT / "python/notebooks/Proposal_expression_activity_combined_results"
EVIDENCE = ROOT / "reports/final_report/evidence"
REGULATORS = ["SPIB", "MEF2C", "IRF8", "TCF7", "LEF1", "BCL11B"]
CLASSES = ["B", "CD4 T", "CD8 T", "Monocyte"]


def contrast(frame, tf, which):
    means = frame.groupby("label")[tf].mean()
    if which == "B_vs_other":
        return means["B"] - means.loc[["CD4 T", "CD8 T", "Monocyte"]].mean()
    if which == "T_vs_nonT":
        return means.loc[["CD4 T", "CD8 T"]].mean() - means.loc[["B", "Monocyte"]].mean()
    return means["CD8 T"] - means["CD4 T"]


def analyze():
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    path = EVIDENCE / "activity_profiles.csv.gz"
    profiles = pd.read_csv(path)
    assert profiles.groupby(["condition", "mode"]).size().to_dict() == {
        ("test_250", "positive"): 600, ("test_250", "spearman"): 600,
        ("test_original", "positive"): 120, ("test_original", "spearman"): 120,
        ("training_original", "positive"): 240, ("training_original", "spearman"): 240}
    contrast_rows, cell_rows, shifts = [], [], []
    for mode in ["positive", "spearman"]:
        tr = profiles[(profiles.condition == "training_original") & (profiles["mode"] == mode)]
        original = profiles[(profiles.condition == "test_original") & (profiles["mode"] == mode)]
        low = profiles[(profiles.condition == "test_250") & (profiles["mode"] == mode)]
        for tf in REGULATORS:
            mu, sd = float(tr[tf].mean()), float(tr[tf].std(ddof=1))
            assert sd > 0
            for which in ["B_vs_other", "T_vs_nonT", "CD8_vs_CD4"]:
                baseline = float(contrast(original, tf, which))
                for repeat, draw in low.groupby("repeat"):
                    shallow = float(contrast(draw, tf, which))
                    contrast_rows.append({"regulator": tf, "mode": mode, "contrast": which,
                        "repeat": int(repeat), "original_contrast": baseline,
                        "low_contrast": shallow, "original_contrast_training_SD": baseline/sd,
                        "low_contrast_training_SD": shallow/sd,
                        "contrast_retained": shallow/baseline if abs(baseline) > 1e-8 else np.nan})
            for label in CLASSES:
                base_mean = original.loc[original.label == label, tf].mean()
                for repeat, draw in low.groupby("repeat"):
                    mean = draw.loc[draw.label == label, tf].mean()
                    shifts.append({"regulator": tf, "mode": mode, "label": label,
                        "repeat": int(repeat), "original_mean_training_Z": (base_mean-mu)/sd,
                        "low_mean_training_Z": (mean-mu)/sd,
                        "absolute_centroid_shift_training_SD": abs(mean-base_mean)/sd})
            # Average the five draws within each cell before displaying a cell
            # distribution; do not count 150 repeated profiles as 150 cells.
            averaged = low.groupby(["cell", "label"])[tf].mean().reset_index()
            for _, row in averaged.iterrows():
                cell_rows.append({"regulator": tf, "mode": mode, "cell": row.cell,
                    "label": row.label, "depth": 250, "activity_mean_of_five_draws": row[tf],
                    "activity_training_Z": (row[tf]-mu)/sd})
    contrasts = pd.DataFrame(contrast_rows)
    contrasts.to_csv(EVIDENCE / "reviewed_lineage_contrasts.csv", index=False)
    pd.DataFrame(cell_rows).to_csv(EVIDENCE / "reviewed_activity_per_cell.csv", index=False)
    pd.DataFrame(shifts).to_csv(EVIDENCE / "reviewed_centroid_shifts.csv", index=False)
    selected = contrasts[(contrasts.contrast == "B_vs_other") & contrasts.regulator.isin(["SPIB", "MEF2C", "IRF8"])]
    selected.groupby(["regulator", "mode"]).contrast_retained.agg(["mean", "min", "max"]).to_csv(
        EVIDENCE / "reviewed_B_contrast_summary.csv")

    fits = pd.read_csv(PRIMARY / "classifier_fits_and_CV.csv")
    fits = fits[fits.method.isin(["Activity LR", "Activity signed LR"]) &
                ((fits.fit_id == "original") | fits.fit_id.str.match(r"reference_\d+_\d+$"))].copy()
    fits["depth"] = fits.fit_id.str.extract(r"reference_(\d+)_")[0].fillna(0).astype(int)
    fits[["fit_id", "method", "depth", "n_activity_features", "n_features", "fit_success", "reason"]].to_csv(
        EVIDENCE / "reviewed_activity_feature_counts.csv", index=False)
    low_dimensions = fits[(fits.method == "Activity signed LR") & (fits.depth == 250)].n_features.to_list()
    assert low_dimensions == [4, 3, 4, 4, 2]

    predictions = pd.read_csv(PRIMARY / "all_test_predictions.csv.gz")
    confusions = []
    for method in ["Expression LR", "Activity LR", "Activity signed LR", "SingleR"]:
        p = predictions[(predictions.experiment == "query_depth") & (predictions.depth == 250) &
                        (predictions.method == method)]
        assert len(p) == 600 and p.cell.nunique() == 120
        for truth in CLASSES:
            q = p[p.truth == truth]
            assert len(q) == 150
            for assigned in CLASSES:
                count = int((q.prediction == assigned).sum())
                confusions.append({"method": method, "truth": truth, "prediction": assigned,
                    "count_over_five_draws": count, "fraction": count/len(q),
                    "unique_cells_per_true_class": 30, "paired_draws": 5})
    pd.DataFrame(confusions).to_csv(EVIDENCE / "reviewed_confusion_250.csv", index=False)
    paths = [path, PRIMARY/"classifier_fits_and_CV.csv", PRIMARY/"all_test_predictions.csv.gz",
             EVIDENCE/"signed_original_regulon_edges.csv"]
    manifest = {
        "purpose": "Post hoc descriptive analysis of saved profiles, fits, networks and predictions",
        "model_fits": 0, "network_fits": 0, "activity_rescoring": 0,
        "regulator_selection": "Lineage-associated examples chosen after inspection; includes SPIB as a counterexample to uniform signed-mode stabilization",
        "B_contrast_definition": "Mean B-cell activity minus the equally weighted mean of the other three class means",
        "retention_definition": "250-UMI contrast divided by the original-test contrast, within each regulator and mode; average five draw-specific ratios",
        "cell_distribution_definition": "One mean score per test cell across five draws, standardized by that mode's 240 original training-cell mean and sample SD",
        "independence_limit": "Thirty cells per class are reused across draws. Draw summaries and cell distributions are descriptive, not donor replication or inferential intervals.",
        "attribution_limit": "Classifier coefficients were not persisted. No claim of classifier importance or causality is made.",
        "inputs": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}}
    (EVIDENCE/"reviewed_analysis_manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    print(selected.groupby(["regulator", "mode"]).contrast_retained.mean().round(4).to_string())
    print("250-UMI training dimensions:", low_dimensions)
    print("Saved profile analysis complete; no fitted component was rerun.")


if __name__ == "__main__":
    analyze()
