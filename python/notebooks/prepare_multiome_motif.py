"""Prepare a frozen, paired PBMC multiome benchmark from public primary data.

Run once with a local hg38 FASTA. The final notebook embeds the prepared RNA,
ATAC motif scores, and a training-only ARACNe network, and needs no genome/GPU.
"""
from pathlib import Path
import argparse
import hashlib
import json
import re
from importlib.metadata import version
import numpy as np
import pandas as pd
import h5py
from scipy import sparse
from pyfaidx import Fasta
from pyjaspar import jaspardb
import MOODS.scan
import MOODS.tools
from singleviper import ExpressionMatrix, generate_metacells, ARACNeRunner
from multiome_motif_benchmark import (
    SEED, N_GENES, MIN_TARGETS, split_cells, matrix_hash, rna_preprocessing,
    matched_backgrounds, chromvar_scores,
)

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
SOURCE_URL = ("https://cf.10xgenomics.com/samples/cell-arc/2.0.0/"
              "pbmc_granulocyte_sorted_3k/pbmc_granulocyte_sorted_3k_filtered_feature_bc_matrix.h5")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def scan_motifs(sequences, motifs):
    bg = MOODS.tools.flat_bg(4)
    matrices, thresholds = [], []
    for m in motifs:
        counts = tuple(tuple(m.counts[b]) for b in "ACGT")
        mat = MOODS.tools.log_odds(counts, bg, .0001)
        threshold = MOODS.tools.threshold_from_p(mat, bg, 5e-5)
        matrices.extend([mat, MOODS.tools.reverse_complement(mat)])
        thresholds.extend([threshold, threshold])
    scanner = MOODS.scan.Scanner(7)
    scanner.set_motifs(matrices, bg, thresholds)
    row, col = [], []
    for i, sequence in enumerate(sequences):
        matches = scanner.scan(sequence)
        for j in range(len(motifs)):
            if len(matches[2*j]) or len(matches[2*j + 1]):
                row.append(i)
                col.append(j)
        if i % 10000 == 0:
            print(f"Scanned {i:,}/{len(sequences):,} peak sequences", flush=True)
    return sparse.csc_matrix((np.ones(len(row), dtype=np.uint8), (row, col)),
                             shape=(len(sequences), len(motifs)))


def prepare(fasta_path, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    source = directory / "pbmc3k_filtered.h5"
    if not source.exists():
        from urllib.request import urlretrieve
        urlretrieve(SOURCE_URL, source)
    with h5py.File(source, "r") as f:
        m = f["matrix"]
        x = sparse.csc_matrix((m["data"][:], m["indices"][:], m["indptr"][:]), shape=m["shape"][:])
        names = np.asarray(m["features/name"][:]).astype(str)
        feature_type = np.asarray(m["features/feature_type"][:]).astype(str)
        intervals = np.asarray(m["features/interval"][:]).astype(str)
        barcodes = np.asarray(m["barcodes"][:]).astype(str)
    rna = x[feature_type == "Gene Expression"]
    genes = names[feature_type == "Gene Expression"]
    # Sum counts of duplicate gene symbols rather than adding arbitrary suffixes.
    unique_genes = pd.Index(genes).drop_duplicates()
    aggregation = sparse.csr_matrix((np.ones(len(genes), dtype=np.int32),
        (unique_genes.get_indexer(genes), np.arange(len(genes)))), shape=(len(unique_genes), len(genes)))
    rna = (aggregation @ rna).tocsc()
    genes = unique_genes
    atac = x[feature_type == "Peaks"].T.tocsr()
    peaks = intervals[feature_type == "Peaks"]
    qc = pd.DataFrame({
        "rna_umi": np.asarray(rna.sum(axis=0)).ravel(),
        "rna_genes": np.asarray((rna > 0).sum(axis=0)).ravel(),
        "atac_peak_counts": np.asarray(atac.sum(axis=1)).ravel(),
        "atac_detected_peaks": np.asarray((atac > 0).sum(axis=1)).ravel(),
    }, index=pd.Index(barcodes, name="cell"))
    qc["rna_mito_fraction"] = np.asarray(rna[np.asarray(genes.str.startswith("MT-"))].sum(axis=0)).ravel() / qc.rna_umi
    keep = ((qc.rna_genes >= 200) & (qc.rna_genes < 5000) & (qc.rna_umi < 15000) &
            (qc.rna_mito_fraction < .2) & (qc.atac_detected_peaks >= 2000) &
            (qc.atac_detected_peaks <= 15000) & (qc.atac_peak_counts >= 4000) &
            (qc.atac_peak_counts <= 40000)).to_numpy()
    qc, rna, atac = qc.loc[keep].copy(), rna[:, keep], atac[keep]
    cells = qc.index
    measured = np.asarray((rna > 0).sum(axis=1)).ravel() >= 1
    rna, genes = rna[measured].tocsc(), genes[measured]
    train, test = split_cells(len(cells))
    qc["split"] = "test"
    qc.iloc[train, qc.columns.get_loc("split")] = "train"
    print(f"Paired QC: {len(cells)} cells, train={len(train)}, test={len(test)}", flush=True)
    full_log, log, pcs, groups, explained = rna_preprocessing(rna, genes, cells, train)
    qc["RNA_group"] = groups
    curated = set((ROOT / "sv/human_hugo/tfs-hugo.txt").read_text().splitlines())
    detection = np.asarray((rna[:, train] > 0).mean(axis=1)).ravel()
    regulators = sorted(curated.intersection(log.index).intersection(genes[detection >= .1]))
    network_path = directory / "training_aracne_edges.tsv"
    network_identity = {
        "training_RNA_hash": matrix_hash(rna[:, train], genes, cells[train]),
        "analysis_gene_hash": hashlib.sha256("\n".join(log.index).encode()).hexdigest(),
        "regulator_hash": hashlib.sha256("\n".join(regulators).encode()).hexdigest(),
        "seed": SEED, "n_neighbors": 5,
    }
    identity_path = directory / "network_training_identity.json"
    if network_path.exists():
        if identity_path.exists():
            if json.loads(identity_path.read_text()) != network_identity:
                raise ValueError("Cached network inputs differ; use a fresh preparation directory")
        else:
            # Migrate the initial frozen build only when its full input identity matches.
            previous = json.loads((directory / "preparation_manifest.json").read_text())
            if previous["rna_hash"] != matrix_hash(rna, genes, cells):
                raise ValueError("Cached network lacks matching preparation provenance")
            if previous["analysis_genes_sha256"] != sha(directory / "analysis_genes.txt"):
                raise ValueError("Cached network feature provenance differs")
    identity_path.write_text(json.dumps(network_identity, indent=2) + "\n")
    if not network_path.exists():
        regulator_path = directory / "training_detected_tfs.txt"
        regulator_path.write_text("\n".join(regulators) + "\n")
        print(f"Training RNA-only ARACNe: {len(regulators)} regulators", flush=True)
        # Match the existing SingleViper metacell procedure: center + five raw-count
        # correlation neighbors, using training cells alone. No ATAC or test RNA.
        reference = ExpressionMatrix(rna[:, train], genes, cells[train])
        metacells = generate_metacells(reference, ["training"] * len(train), n_neighbors=5,
                                       size_threshold=50, seed=SEED).raw["training"]
        expression = metacells.subset(genes=log.index)
        binary = ROOT / "ARACNe3/build/src/app/ARACNe3_app"
        runner = ARACNeRunner(binary, {"tfs": regulator_path}, threads=4, seed=SEED)
        paths = runner.run({"training": expression}, directory / "aracne_training")
        edges = pd.read_csv(paths[0], sep="\t").iloc[:, :3]
        edges.columns = ["regulator", "target", "mi"]
        edges.to_csv(network_path, sep="\t", index=False)
    edges = pd.read_csv(network_path, sep="\t")
    eligible = set(edges.groupby("regulator").target.nunique().loc[lambda s: s >= MIN_TARGETS].index)
    print(f"Network edges={len(edges):,}, TFs with >=25 targets={len(eligible)}", flush=True)
    # One exact human single-TF motif per symbol, fixed before looking at ATAC scores.
    # Highest matrix version, then smallest numeric matrix ID, resolves duplicates.
    jdb = jaspardb(release="JASPAR2024")
    motifs = jdb.fetch_motifs(collection="CORE", tax_group=["vertebrates"], species=["9606"])
    motifs = [m for m in motifs if m.name in eligible and re.fullmatch(r"[A-Z0-9]+", m.name)]
    motifs.sort(key=lambda m: (m.name, -int(m.matrix_id.split(".")[1]), int(m.matrix_id[2:].split(".")[0])))
    by_tf = {}
    for m in motifs:
        by_tf.setdefault(m.name, m)
    motifs = [by_tf[name] for name in sorted(by_tf)]
    primary_chrom = np.asarray([bool(re.match(r"^chr(?:[1-9]|1[0-9]|2[0-2]|X|Y):", p)) for p in peaks])
    peak_filter = (np.asarray((atac[train] > 0).sum(axis=0)).ravel() >= 50) & primary_chrom
    atac, peaks = atac[:, peak_filter].tocsr(), peaks[peak_filter]
    print(f"Peaks={len(peaks):,}; exact human TF motifs={len(motifs)}", flush=True)
    motif_path = directory / "motif_matches.npz"
    motif_identity = {"peaks_hash": hashlib.sha256("\n".join(peaks).encode()).hexdigest(),
                      "motifs": [(m.name, m.matrix_id) for m in motifs], "scan_p": 5e-5,
                      "reference_genome": "hg38", "genome_file_size": Path(fasta_path).stat().st_size}
    motif_identity_path = directory / "motif_scan_identity.json"
    if motif_path.exists():
        if motif_identity_path.exists():
            if json.loads(motif_identity_path.read_text()) != json.loads(json.dumps(motif_identity)):
                raise ValueError("Cached motif scan inputs differ; use a fresh preparation directory")
        elif not (directory / "preparation_manifest.json").exists():
            raise ValueError("Cached motif scan lacks provenance; use a fresh preparation directory")
        motif_match = sparse.load_npz(motif_path)
        gc = np.load(directory / "peak_gc.npy")
    else:
        genome = Fasta(str(fasta_path), as_raw=True, sequence_always_upper=True)
        sequences = []
        for peak in peaks:
            chrom, coordinates = peak.split(":")
            start, end = map(int, coordinates.split("-"))
            sequences.append(genome[chrom][start:end])
        genome.close()
        gc = np.asarray([(s.count("G") + s.count("C")) / max(1, sum(s.count(b) for b in "ACGT"))
                         for s in sequences])
        motif_match = scan_motifs(sequences, motifs)
        sparse.save_npz(motif_path, motif_match)
        np.save(directory / "peak_gc.npy", gc)
        del sequences
    motif_identity_path.write_text(json.dumps(motif_identity, indent=2) + "\n")
    motif_info = pd.DataFrame({"tf": [m.name for m in motifs], "motif_id": [m.matrix_id for m in motifs],
                               "n_motif_peaks": np.asarray(motif_match.sum(axis=0)).ravel()})
    usable = motif_info.n_motif_peaks >= 100
    motif_info, motif_match = motif_info.loc[usable].set_index("tf"), motif_match[:, usable.to_numpy()]
    background, expected, diagnostics = matched_backgrounds(atac, gc, train)
    z, deviations = chromvar_scores(atac, motif_match, background, expected)
    print(f"Scored {z.shape[1]} TF motifs; finite fraction={np.isfinite(z).mean():.5f}", flush=True)
    sparse.save_npz(directory / "rna_counts.npz", rna)
    sparse.save_npz(directory / "atac_peak_counts.npz", atac)
    sparse.save_npz(directory / "used_motif_matches.npz", motif_match)
    np.savez_compressed(directory / "atac_motif_targets.npz", z=z.astype(np.float32),
                        deviations=deviations.astype(np.float32), background=background,
                        expected=expected, peaks=peaks, gc=gc)
    motif_info.to_csv(directory / "motif_info.csv")
    qc.to_csv(directory / "cells.csv")
    pd.Series(genes).to_csv(directory / "genes.txt", index=False, header=False)
    pd.Series(log.index).to_csv(directory / "analysis_genes.txt", index=False, header=False)
    # Store PFMs as well as IDs so peak matching can be audited independently.
    pfms = {m.name: {"matrix_id": m.matrix_id, "counts": {b: list(m.counts[b]) for b in "ACGT"}}
            for m in motifs if m.name in motif_info.index}
    (directory / "motif_pfms.json").write_text(json.dumps(pfms, indent=2) + "\n")
    manifest = {
        "dataset": "10x Genomics granulocyte-sorted PBMC 3k, paired Multiome ATAC + Gene Expression",
        "source_url": SOURCE_URL, "source_sha256": sha(source), "source_bytes": source.stat().st_size,
        "n_initial_cells": len(barcodes), "n_paired_qc_cells": len(cells),
        "n_train": len(train), "n_test": len(test), "n_rna_genes": len(genes),
        "n_analysis_genes": len(log), "n_atac_peaks": len(peaks), "n_tfs_with_motifs": len(motif_info),
        "seed": SEED, "rna_hash": matrix_hash(rna, genes, cells),
        "network_training_identity": network_identity,
        "training_cell_hash": hashlib.sha256("\n".join(cells[train]).encode()).hexdigest(),
        "analysis_genes_sha256": sha(directory / "analysis_genes.txt"),
        "network_sha256": sha(network_path), "motif_pfms_sha256": sha(directory / "motif_pfms.json"),
        "reference_genome": "UCSC hg38, primary chromosomes 1-22/X/Y only; 0-based half-open intervals",
        "reference_genome_url": "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.fa.gz",
        "motifs": "JASPAR2024 CORE, human species 9606; exact symbol single TF only",
        "motif_mapping": "One per TF: highest version, then smallest matrix ID; no test-outcome selection",
        "motif_scan": "MOODS 1.9.4.1; both strands; p=5e-5; uniform base background; pseudocount=0.0001",
        "motif_peak_filter": ">=100 motif-containing peaks; peaks detected in >=50 training cells",
        "chromvar": "R chromVAR deviation/Z equations with custom GC/accessibility-matched backgrounds",
        "background": diagnostics, "ATAC_expectation_and_background_fit": "training ATAC cells only",
        "qc": "RNA genes [200,5000), UMI<15000, mito<20%; ATAC detected peaks [2000,15000], peak counts [4000,40000]",
        "replication_unit": "One public library; held-out cells, not independent donors",
        "network_fit": "Training RNA only; 3000 variable genes; curated TF detection>=10%; five-neighbor raw metacells; ARACNe3 alpha=0.05, one subnet",
        "regulon_min_targets": MIN_TARGETS,
        "preparation_versions": {name: version(name) for name in
            ["numpy", "pandas", "scipy", "scikit-learn", "h5py", "pyfaidx", "pyjaspar", "MOODS-python"]},
    }
    (directory / "preparation_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--genome", type=Path, required=True)
    parser.add_argument("--directory", type=Path, default=HERE / ".multiome_build")
    args = parser.parse_args()
    prepare(args.genome, args.directory)
