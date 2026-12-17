"""Verify existing per-depth RNA networks and infer strict sample-size networks.

No test labels or test RNA are used for network inference. The frozen network
bundle allows the new classifier notebook to run without ARACNe installed.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from scipy import sparse
from singleviper import ExpressionMatrix, generate_metacells, ARACNeRunner
from proposal_classifier_benchmark import (
    matrix_hash, feature_hash, training_log, labeled_subset, sample_counts, LABEL_SIZES,
)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PREPARED = HERE / ".proposal_build"


def canonical(edges):
    result = edges.iloc[:, :3].copy()
    result.columns = ["regulator", "target", "mi"]
    return result.to_csv(sep="\t", index=False)


def prepare():
    PREPARED.mkdir(parents=True, exist_ok=True)
    original = HERE / ".umi_build"
    metadata = pd.read_csv(original / "cells.tsv", sep="\t", index_col=0)
    genes = pd.Index((original / "genes.txt").read_text().splitlines())
    counts = ExpressionMatrix(sparse.load_npz(original / "human_umi_counts.npz"), genes, metadata.index)
    ref = counts.subset(cells=metadata.index[metadata.split == "reference"])
    labels = metadata.loc[ref.cells, "label"]
    previous = HERE / "SingleViper_vs_SingleR_reference_depth_results"
    diagnostics = pd.read_csv(previous / "fit_diagnostics.csv").query("method == 'SingleViper'")
    base = pd.read_csv(previous / "original_reference_metrics.csv").query("method == 'SingleViper'").iloc[0]
    records, text = {}, {}

    def add(key, data, row=None):
        log, selected = training_log(data)
        identity = {"reference_hash": matrix_hash(data), "feature_hash": feature_hash(selected),
                    "n_training_RNA_cells": len(data.cells), "n_selected_genes": len(selected)}
        if row is not None:
            if identity["reference_hash"] != row.reference_hash or identity["feature_hash"] != row.feature_hash:
                raise AssertionError(f"Previous inference inputs do not match {key}")
            path = Path(str(row.network_path)) if pd.notna(row.network_path) else None
            if path is not None:
                if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != row.network_sha256:
                    raise AssertionError(f"Missing or changed previous network: {key}")
                edge_text = canonical(pd.read_csv(path, sep="\t"))
                identity.update(network_source=str(path), source_network_sha256=row.network_sha256,
                                inference_source="verified per-condition ARACNe inference from reference-depth experiment",
                                n_edges=int(row.n_edges))
            else:
                edge_text = None
                identity.update(inference_source="previous data-induced no-network condition", n_edges=0)
            identity["network_reason"] = str(row.reason) if pd.notna(row.reason) else ""
        else:
            directory = PREPARED / key
            cache_file = directory / "network_record.json"
            edge_file = directory / "edges.tsv"
            if cache_file.exists():
                old = json.loads(cache_file.read_text())
                if any(old.get(k) != value for k, value in identity.items()):
                    raise AssertionError(f"Different strict sample-size network input: {key}")
                edge_text = edge_file.read_text() if edge_file.exists() else None
                identity = old
            else:
                directory.mkdir(exist_ok=False)
                regulators = (ROOT / "sv/human_hugo/tfs-hugo.txt").read_text().splitlines()
                detected = np.asarray((data.values > 0).mean(axis=1)).ravel() >= .1
                regulators = sorted(set(regulators).intersection(selected).intersection(data.genes[detected]))
                identity.update(n_candidate_tfs=len(regulators), n_edges=0, network_reason="",
                                inference_source="new RNA-only strict sample-size ARACNe inference")
                if len(data.cells) <= 50:
                    identity["network_reason"] = "Configured metacell eligibility requires more than 50 training RNA cells"
                    edge_text = None
                elif not regulators:
                    identity["network_reason"] = "No TFs pass current training RNA eligibility"
                    edge_text = None
                else:
                    (directory / "tfs.txt").write_text("\n".join(regulators) + "\n")
                    metacells = generate_metacells(data, ["reference"] * len(data.cells),
                        n_neighbors=5, size_threshold=50, sub_size=200, seed=42).raw["reference"]
                    expression = metacells.subset(genes=selected)
                    runner = ARACNeRunner(ROOT / "ARACNe3/build/src/app/ARACNe3_app",
                                          {"tfs": directory / "tfs.txt"}, threads=4, seed=42)
                    paths = runner.run({"reference": expression}, directory / "aracne")
                    edges = pd.read_csv(paths[0], sep="\t")
                    edge_text = canonical(edges)
                    identity.update(n_edges=len(edges), network_source=str(paths[0]),
                                    source_network_sha256=hashlib.sha256(paths[0].read_bytes()).hexdigest())
                    if edges.empty:
                        identity["network_reason"] = "New ARACNe inference returned no edges"
                    edge_file.write_text(edge_text)
                cache_file.write_text(json.dumps(identity, indent=2) + "\n")
        if edge_text is not None:
            text[key] = edge_text
            identity["embedded_edges_sha256"] = hashlib.sha256(edge_text.encode()).hexdigest()
        records[key] = identity
        print(key, ":", identity.get("n_edges", 0), "edges;", len(data.cells), "RNA cells", flush=True)

    add("original", ref, base)
    for _, row in diagnostics.iterrows():
        depth, repeat = int(row.depth), int(row["repeat"])
        sampled = sample_counts(ref, depth, repeat, role=1)
        add(f"reference_{depth}_{repeat}", sampled, row)
    for repeat in range(5):
        for size in LABEL_SIZES:
            if size == 60:
                continue
            chosen = labeled_subset(labels, size, repeat)
            data = ref.subset(cells=ref.cells[chosen])
            add(f"strict_{size}_{repeat}", data)
    payload = {"records": records, "edge_text": text,
               "policy": "Verified condition-specific training-RNA networks; no test data used for inference",
               "curated_tf_sha256": hashlib.sha256((ROOT / "sv/human_hugo/tfs-hugo.txt").read_bytes()).hexdigest(),
               "aracne_executable_sha256": hashlib.sha256((ROOT / "ARACNe3/build/src/app/ARACNe3_app").read_bytes()).hexdigest()}
    (PREPARED / "network_bundle.json").write_text(json.dumps(payload, separators=(",", ":")) + "\n")
    print("Saved", len(records), "network condition records", flush=True)


if __name__ == "__main__":
    prepare()
