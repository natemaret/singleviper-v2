"""Describe the frozen classification network without refitting any model.

Reconstruct activity profiles from the saved input matrices and original network.
These are descriptive checks of an existing representation, not new performance
experiments or feature attributions. No labels select edges or change classifiers.
"""
from pathlib import Path
import gzip
import hashlib
import io
import json
import sys

import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "python/src"), str(ROOT / "python/notebooks")]
from singleviper import ExpressionMatrix
from proposal_classifier_benchmark import FeatureMap, sample_counts


def main():
    nb = ROOT / "python/notebooks"
    out = ROOT / "reports/final_report/evidence"
    out.mkdir(parents=True, exist_ok=True)
    source = nb / "Proposal_expression_activity_combined_results"
    bundle_path = source / "verified_network_bundle.json.gz"
    with gzip.open(bundle_path, "rt") as stream:
        bundle = json.load(stream)
    edges = pd.read_csv(io.StringIO(bundle["edge_text"]["original"]), sep="\t")
    prepared = nb / ".umi_build"
    meta = pd.read_csv(prepared / "cells.tsv", sep="\t", index_col=0)
    counts = ExpressionMatrix(sparse.load_npz(prepared / "human_umi_counts.npz"),
                              pd.Index((prepared / "genes.txt").read_text().splitlines()), meta.index)
    train = counts.subset(cells=meta.index[meta.split == "reference"])
    test = counts.subset(cells=meta.index[meta.split == "query"])
    feature_map = FeatureMap(train, edges, bundle["records"]["original"])
    signed = feature_map.networks["spearman"]
    edge_rows = []
    for tf, reg in signed.items():
        for gene, mode, weight in zip(reg.targets, reg.tfmode, reg.likelihood):
            edge_rows.append({"regulator": tf, "target": gene, "spearman_mode": mode,
                              "MI_weight": weight, "eligible_activity": tf in feature_map.activity["spearman"]})
    edge_table = pd.DataFrame(edge_rows)
    edge_table.to_csv(out / "signed_original_regulon_edges.csv", index=False)
    profiles = []
    for mode, frame in feature_map.activity.items():
        d = frame.copy()
        d.insert(0, "label", meta.loc[d.index, "label"])
        d.insert(0, "mode", mode)
        d.insert(0, "condition", "training_original")
        d.insert(0, "repeat", -1)
        profiles.append(d)
    for depth in [0, 250]:
        for repeat in range(1 if depth == 0 else 5):
            query = test if depth == 0 else sample_counts(test, depth, repeat, role=0)
            _, _, activities = feature_map.transform(query)
            for mode, frame in activities.items():
                d = frame.copy()
                d.insert(0, "label", meta.loc[d.index, "label"])
                d.insert(0, "mode", mode)
                d.insert(0, "condition", "test_original" if depth == 0 else "test_250")
                d.insert(0, "repeat", repeat)
                profiles.append(d)
    all_profiles = pd.concat(profiles).rename_axis("cell").reset_index()
    all_profiles.to_csv(out / "activity_profiles.csv.gz", index=False)
    means = all_profiles.groupby(["condition", "mode", "label"])[feature_map.activity["positive"].columns].mean()
    means.to_csv(out / "activity_means_by_lineage.csv")
    summaries = edge_table.groupby("regulator").agg(n_targets=("target", "size"),
        n_negative=("spearman_mode", lambda s: int((s < 0).sum())),
        n_positive=("spearman_mode", lambda s: int((s > 0).sum())),
        eligible=("eligible_activity", "first"))
    summaries.to_csv(out / "regulon_summary.csv")
    selected = ["SPIB", "MEF2C", "TCF7", "LEF1", "BCL11B", "IRF8", "POU2F2"]
    report = []
    for tf in selected:
        if tf not in signed:
            continue
        report.append(f"\n{tf}: {summaries.loc[tf].to_dict()}")
        d = edge_table[edge_table.regulator == tf]
        report.append("Strongest positive: " + ", ".join(d[d.spearman_mode > 0].nlargest(12, "MI_weight").target))
        report.append("Strongest negative: " + ", ".join(d[d.spearman_mode < 0].nlargest(12, "MI_weight").target))
        if tf in means:
            report.append(means[tf].round(3).to_string())
    (out / "lineage_evidence.txt").write_text("\n".join(report) + "\n")
    manifest = {"purpose": "Descriptive re-scoring of the frozen original network, without model or network refitting",
        "classifier_coefficients": "Not persisted in the original benchmark. No fitted model files or coefficient arrays were found; no coefficient attribution is claimed.",
        "training_edges": len(edges), "signed_activity_features": len(feature_map.activity["spearman"].columns),
        "network_sha256": hashlib.sha256(bundle_path.read_bytes()).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "sampling": "Same role=0 seeds as the original query-depth experiment, 250 UMIs, repeats 0..4",
        "inference_limit": "Profiles and network associations do not establish a causal mechanism or classifier feature importance."}
    (out / "inspection_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("\n".join(report))


if __name__ == "__main__":
    main()
