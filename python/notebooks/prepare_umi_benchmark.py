"""Prepare real CITE-seq counts and a reference-only ARACNe network for the UMI notebook."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python/src"))
from singleviper import ExpressionMatrix, ARACNeRunner, generate_metacells, normalize


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def protein_labels(adt):
    """Transparent conservative gates defined solely on protein measurements.

    CLR here is log1p(count) minus the per-cell mean log1p across 13 proteins.
    Thresholds are in these natural-log units, not raw ADT counts.
    """
    transformed = np.log1p(adt.T.astype(float))
    clr = transformed.sub(transformed.mean(axis=1), axis=0)
    non_t = (clr.CD19 < .5) & (clr.CD14 < 1.5) & (clr.CD56 < 1.5)
    gates = {
        "CD4 T": (clr.CD3 > 1.5) & (clr.CD4 > 1.5) & (clr.CD8 < .5) & non_t,
        "CD8 T": (clr.CD3 > 1.5) & (clr.CD8 > 1.5) & (clr.CD4 < .5) & non_t,
        "B": (clr.CD19 > 1.5) & (clr.CD3 < .5) & (clr.CD14 < 1.5) & (clr.CD56 < 1.5),
        "NK": (clr.CD56 > 1.5) & (clr.CD3 < .5) & (clr.CD19 < .5) & (clr.CD14 < 1.5),
        "Monocyte": (clr.CD14 > 1.5) & (clr.CD3 < .5) & (clr.CD19 < .5) & (clr.CD56 < 1.5),
    }
    membership = pd.DataFrame(gates)
    labels = pd.Series(index=adt.columns, dtype="str", name="label")
    for name, mask in gates.items():
        labels.loc[mask & (membership.sum(axis=1) == 1)] = name
    return labels.dropna(), clr


def prepare(directory):
    directory.mkdir(parents=True, exist_ok=True)
    rna_file, adt_file = ROOT / "sv/RNA.csv.gz", ROOT / "sv/UMI.csv.gz"
    adt = pd.read_csv(adt_file, index_col=0)
    labels, clr = protein_labels(adt)
    print("Protein-gated cells:", labels.value_counts().to_dict(), flush=True)
    candidates = []
    gene_names = []
    other = np.zeros(len(labels), dtype=np.int64)
    columns = ["Unnamed: 0", *labels.index]
    for chunk in pd.read_csv(rna_file, usecols=columns, index_col=0, chunksize=512):
        chunk = chunk.loc[:, labels.index]
        human = chunk.index.str.startswith("HUMAN_")
        other += chunk.loc[~human].to_numpy(dtype=np.int64).sum(axis=0)
        values = chunk.loc[human].to_numpy(dtype=np.int32)
        if (values < 0).any() or not np.equal(values, chunk.loc[human].to_numpy()).all():
            raise ValueError("RNA values must be nonnegative integer UMI counts")
        candidates.append(sparse.csr_matrix(values))
        gene_names.extend(chunk.index[human].str.removeprefix("HUMAN_"))
    counts = sparse.vstack(candidates, format="csc")
    genes = pd.Index(gene_names)
    totals = np.asarray(counts.sum(axis=0)).ravel()
    all_metadata = labels.to_frame()
    all_metadata["human_umi"] = totals
    all_metadata["other_umi"] = other
    all_metadata["human_fraction"] = totals / (totals + other)
    eligible = all_metadata[(all_metadata.human_umi >= 2000) & (all_metadata.human_fraction > .9)]
    eligible_counts = eligible.label.value_counts()
    print("Eligible at >=2000 human UMIs and >90% human:", eligible_counts.to_dict(), flush=True)
    retained_labels = sorted(eligible_counts[eligible_counts >= 90].index)
    if len(retained_labels) < 2:
        raise ValueError("At least two phenotypes need 90 eligible cells")
    rng = np.random.default_rng(42)
    metadata = []
    for label in retained_labels:
        selected = rng.choice(eligible.index[eligible.label == label], size=90, replace=False)
        frame = eligible.loc[selected].copy()
        frame["split"] = ["reference"] * 60 + ["query"] * 30
        metadata.append(frame)
    metadata = pd.concat(metadata)
    chosen = labels.index.get_indexer(metadata.index)
    counts = counts[:, chosen]
    expressed = np.asarray(counts.sum(axis=1)).ravel() > 0
    counts, genes = counts[expressed, :], genes[expressed]
    sparse.save_npz(directory / "human_umi_counts.npz", counts)
    pd.Series(genes).to_csv(directory / "genes.txt", index=False, header=False)
    metadata.to_csv(directory / "cells.tsv", sep="\t", index_label="cell")
    adt.loc[:, metadata.index].to_csv(directory / "adt_counts.tsv", sep="\t", index_label="protein")
    clr.loc[metadata.index].to_csv(directory / "adt_clr.tsv", sep="\t", index_label="cell")
    all_metadata.to_csv(directory / "all_gated_cells.tsv", sep="\t", index_label="cell")
    reference_ids = metadata.index[metadata.split == "reference"]
    all_expression = ExpressionMatrix(counts, genes, metadata.index)
    reference = all_expression.subset(cells=reference_ids)
    # Log-expression dispersion favors extremely rare genes in this sparse dataset.
    # Use reference-only log-expression variance for this fixed shared gene universe.
    reference_log = normalize(reference).to_frame()
    analysis_genes = reference_log.var(axis=1, ddof=1).nlargest(3000, keep="first").index
    pd.Series(analysis_genes).to_csv(directory / "analysis_genes.txt", index=False, header=False)
    tfs = (ROOT / "sv/human_hugo/tfs-hugo.txt").read_text().splitlines()
    detection = np.asarray((reference.values > 0).mean(axis=1)).ravel()
    detected_tfs = set(reference.genes[detection >= .10])
    selected_tfs = sorted(set(tfs).intersection(analysis_genes).intersection(detected_tfs))
    if not selected_tfs:
        raise ValueError("No curated TFs overlap the reference-selected features")
    (directory / "reference_tfs.txt").write_text("\n".join(selected_tfs) + "\n")
    print(f"Cohort: {len(reference_ids)} reference and {sum(metadata.split == 'query')} query cells; "
          f"{len(genes)} human genes; {len(selected_tfs)} TFs in 3000 analysis genes", flush=True)
    # One pooled reference network; nearest-neighbor aggregation uses reference RNA only.
    metacells = generate_metacells(reference, ["reference"] * len(reference_ids),
                                  n_neighbors=5, size_threshold=50, sub_size=200, seed=42)
    network_input = metacells.raw["reference"].subset(genes=analysis_genes)
    executable = ROOT / "ARACNe3/build/src/app/ARACNe3_app"
    runner = ARACNeRunner(executable, {"tfs": directory / "reference_tfs.txt"}, threads=4, seed=42)
    print("Inferring a fixed network from reference-only metacells with ARACNe3 defaults...", flush=True)
    network_paths = runner.run({"reference": network_input}, directory / "aracne_reference_variance")
    network_file = network_paths[0]
    manifest = {
        "dataset": "GSE100866 CITE-seq CBMC RNA/ADT UMI counts",
        "source_rna": str(rna_file.relative_to(ROOT)), "source_rna_sha256": digest(rna_file),
        "source_adt": str(adt_file.relative_to(ROOT)), "source_adt_sha256": digest(adt_file),
        "counts_shape": list(counts.shape), "n_reference": len(reference_ids),
        "n_query": int((metadata.split == "query").sum()), "classes": retained_labels,
        "gating": {"transform": "ln(1+ADT) minus within-cell mean across all 13 proteins",
                   "positive_cutoff": 1.5, "negative_cutoff": .5,
                   "off-lineage_CD14_CD56_cutoff": 1.5,
                   "rules": {"CD4 T": "CD3>1.5, CD4>1.5, CD8<0.5, CD19<0.5, CD14<1.5, CD56<1.5",
                             "CD8 T": "CD3>1.5, CD8>1.5, CD4<0.5, CD19<0.5, CD14<1.5, CD56<1.5",
                             "B": "CD19>1.5, CD3<0.5, CD14<1.5, CD56<1.5",
                             "NK": "CD56>1.5, CD3<0.5, CD19<0.5, CD14<1.5",
                             "Monocyte": "CD14>1.5, CD3<0.5, CD19<0.5, CD56<1.5"}},
        "eligible_counts": {str(k): int(v) for k, v in eligible_counts.items()},
        "cohort_rule": "human RNA UMIs >=2000, human fraction >0.90; phenotypes with >=90 cells; 60 reference +30 query per type",
        "split_seed": 42, "feature_selection": "3000 highest-variance genes from reference log1p(CPM) only",
        "network_training": "One pooled network on reference-only center-plus-5-neighbor raw metacells; curated TFs within selected genes detected in >=10% of reference cells",
        "network_file": str(network_file.resolve()), "network_sha256": digest(network_file),
        "aracne_executable_sha256": digest(executable), "aracne_manifest": json.loads((directory / "aracne_reference_variance/manifest.json").read_text()),
        "positive_tfmode": True, "prune_cutoff": None, "minsize": 25,
        "analysis_genes_sha256": digest(directory / "analysis_genes.txt"),
    }
    (directory / "preparation_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("Prepared benchmark:", directory, flush=True)
    print("Network:", network_file, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name(".umi_build"))
    arguments = parser.parse_args()
    prepare(arguments.output.resolve())
