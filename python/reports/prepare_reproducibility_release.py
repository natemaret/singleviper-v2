"""Assemble reviewable local code/data releases. Never uploads files."""
from pathlib import Path
import hashlib
import json
import shutil
import zipfile

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports/final_report"
NB = ROOT / "python/notebooks"
RELEASE_NAME = "SingleViper-Python"

README = """# SingleViper Python: depth robustness and label efficiency

This release accompanies Nate Maretzki's ML4FG final project. It contains the
current Python implementation and the two experiments reported in the paper.
The earlier R workflow is prior work: https://github.com/natemaret/SingleViper.
This local release has not been published there or anywhere else.

The result is conditional: signed activity is more tolerant than the expression
logistic models to sparse test RNA after original-depth training. SingleR remains
stronger under that mismatch. Full expression leads at matched depths, activity
does not improve original-depth label efficiency, and the paired RNA/ATAC pilot
adds little median prediction after RNA-state adjustment.

## Install

Use Python 3.14 for the closest match to the archived runs. Create an environment
inside the extracted release directory:

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-reproduce.txt
python -m pip install -e ./python
```

`requirements-reproduce.txt` pins the scientific packages recorded in the saved
runs and lists the notebook execution tools. `SAVED_ENVIRONMENTS.json` preserves
the original classification, multiome, and preparation version records. The
optional report dependencies are in `requirements-report.txt`.

## Reproduce the experiments from the supplied frozen inputs

The following two standalone notebooks embed the processed matrices, network
fits, and exact scoring source. They need no data download, genome, R, GPU, or
ARACNe executable. In Jupyter, open either notebook and Run All. The first cell
installs only missing dependencies, so install the pinned environment first.

Alternatively, run these commands from the release root:

```bash
python python/notebooks/execute_comparison.py --notebook python/notebooks/Proposal_expression_activity_combined.ipynb --work-dir ./reproduced-classification
python python/notebooks/execute_comparison.py --notebook python/notebooks/RNA_TF_activity_vs_ATAC_motifs.ipynb --work-dir ./reproduced-multiome
```

The runner updates notebook outputs in place and writes result tables and figures
to the specified work directory. Copy a notebook first if you want to preserve its
archived outputs. The classification notebook retrains all 848 method attempts
over 106 contexts and repeats the paired bootstrap. The pilot retrains ridge
models, bootstraps test cells, and runs residual shuffles. These can take time on
a laptop. The networks are frozen training-only fits, including each depth and
strict-data condition. A failed network is retained as a failure, not replaced.

Expected saved endpoints: original full-expression macro-F1 0.958; original-depth
training / 250-test-UMI signed macro-F1 0.756 versus expression 0.434 and SingleR
0.811; matched-250-UMI expression 0.798. Pilot median added R² is 0.000543 before
RNA-PC adjustment and approximately zero after adjustment. Floating-point and
package changes can affect refits; archived predictions remain the report's source.

## Inspect existing results without rerunning experiments

Extract the processed-data archive into the same parent directory as the code
archive. Both archives share the `SingleViper-Python/` top-level folder. This
restores the original relative paths expected by the scripts.

```bash
python python/reports/validate_release.py
python python/reports/verify_report_evidence.py
python -m unittest discover -s python/tests -v
```

The first command validates notebook payloads and processed-file checksums. The
second recomputes all 2,488 saved macro-F1 rows from predictions and checks the
paper's numerical claims. It does not train a model. Unit tests verify small
algorithm and leakage/integrity cases, not biological performance.

To reconstruct only the descriptive activity profiles used in the Discussion:

```bash
python python/reports/inspect_regulon_evidence.py
```

That command scores frozen regulons with existing RNA counts and the original
sampling seeds. It does not refit classifiers or networks. Coefficients were not
persisted by the original benchmark; the report makes no coefficient attribution.

The supplied processed-data release already contains those frozen profiles.
To recreate the reviewed manuscript's new descriptive contrasts and confusion
summaries directly from them, without scoring activity or fitting anything:

```bash
python python/reports/analyze_reviewed_outputs.py
python python/reports/verify_report_evidence.py
```

Lineage examples were selected after inspecting the results. They support
descriptive hypotheses, not independent tests or classifier importance.

## Rebuild the paper

```bash
python -m pip install -r requirements-report.txt
python python/reports/build_final_report.py
```

`reports/final_report/manuscript_source.json` is the canonical editable prose.
The build produces PDF, Word, LaTeX, vector figures, manifests, and the two release
archives from that same text and the saved results. The PDF is compiled directly
in Python, without TeX. The LaTeX export is also editable but was not compiled in
this revision. The supplied PDF uses 11-point Times New Roman. On systems without
that font the renderer uses STIX fonts distributed with matplotlib; pagination
should be inspected again after any rebuild or edit.

## Reconstruct from public raw data (separate preparation workflow)

This is not required to reproduce the fixed-network experiments. See
`python/README.md`, `python/notebooks/README.md`, the preparation scripts, and
the included manifests. Classification inputs derive from GEO GSE100866. The
multiome source is the 10x granulocyte-sorted PBMC 3k Cell Ranger ARC 2.0.0 matrix,
whose exact URL and checksum are recorded in the multiome manifest.

Fresh network inference needs a local build of ARACNe3 and the supplied curated
TF list at `sv/human_hugo/tfs-hugo.txt`. Raw classification preparation and
per-depth network inference are documented in `prepare_umi_benchmark.py`,
`reference_training_benchmark.py`, and `prepare_proposal_benchmark.py`. The latter
also expects the earlier per-depth inference outputs, which are not replaced by
the compact release's frozen network bundle. For a fresh end-to-end network
reconstruction, rerun that preceding workflow first. The compact release supports
all reported classifier comparisons directly from verified network fits.

Multiome preparation additionally needs the hg38 FASTA, h5py, pyfaidx, pyjaspar,
and MOODS-python. Install `requirements-preparation-saved.txt`, set up ARACNe3,
and run `prepare_multiome_motif.py --genome /path/to/hg38.fa` with
`PYTHONPATH=python/src`. Large raw data, the genome, and external executables are
not redistributed. The prepared motif targets supplied here reproduce the
reported regression analysis, not a fresh motif scan or peak calling.

## Files and interpretation

`DATA_DICTIONARY.md` documents the matrices, result schema, method-name mapping,
splits, activity formula, and inference limits. `SHA256SUMS_CODE.json` and
`SHA256SUMS_DATA.json` identify release contents. The inspection and statistical
outputs are descriptive within the original cohorts, not independent-donor tests.
Preserve attribution to VIPER/metaVIPER, ARACNe, SingleR, chromVAR, JASPAR, the
public data authors, and the original SingleViper R workflow. The original R
workflow's license is supplied separately when available. No license is assigned
to third-party data by this release. Author publication steps are in
`PUBLICATION_STEPS.md`. No credentials are included or needed to inspect files.
"""

DICTIONARY = """# Processed data and result dictionary

Both release archives extract into `SingleViper-Python/`. IDs and feature order
are preserved. All original experiment files are copied unchanged.

| Location | Meaning |
|---|---|
| `python/notebooks/.umi_build/human_umi_counts.npz` | SciPy CSC sparse integer RNA counts, 14,342 genes × 360 selected cells. |
| `.umi_build/genes.txt` | Gene symbols in matrix row order. |
| `.umi_build/cells.tsv` | Cell IDs in matrix column order, reference/query split, ADT-derived label, depth and QC metadata. |
| `.umi_build/adt_counts.tsv`, `adt_clr.tsv` | 13 protein rows × cell columns, raw counts and centered log1p protein values. Proteins define labels, never RNA model inputs. |
| `.umi_build/preparation_manifest.json` | Public input URLs/hashes, protein gates, cohort rules and split seed. |
| `.proposal_build/network_bundle.json` | 66 frozen condition records and TSV edge text. Includes original, depth-specific, strict-data and no-network states. Training-count and feature hashes are checked before use. |
| `Proposal_expression_activity_combined_results/` | Saved primary experiment tables and manifests. |
| `.multiome_build/rna_counts.npz` | SciPy sparse RNA counts, 25,403 genes × 2,391 paired cells. |
| `.multiome_build/genes.txt`, `cells.csv` | Ordered gene symbols and cell/QC/split metadata. |
| `.multiome_build/atac_motif_targets.npz` | NumPy arrays `z` and `deviations`, cells × 20 TFs, chromVAR-equation outcomes with custom training-derived backgrounds. |
| `.multiome_build/motif_info.csv` | TF order, motif IDs and matched-peak counts. |
| `.multiome_build/training_aracne_edges.tsv` | Frozen training-only RNA network for the pilot. |
| `RNA_TF_activity_vs_ATAC_motifs_results/` | Per-TF metrics, held-out predictions, activity/outcome matrices, TF-to-motif mappings, controls and manifests. |
| `reports/final_report/evidence/` | Descriptive lineage edges/profiles, verified claims, and verification logs from this revision. |
| `reports/assets/` | Saved training-fitted PCA coordinates and cohort overview manifest. |

Paths beginning `.umi_build`, `.proposal_build`, and `.multiome_build` in this table
are relative to `python/notebooks/`.

Primary tables share `experiment`, `depth`, `n_labels_per_class`, `repeat`, and
`method`. `depth=0` means original counts. `reference` means training and `query`
means test. Experiment values are `baseline`, `query_depth` (test-only thinning),
`reference_depth` (training-only thinning), `matched_depth` (equal training/test
depth), `label_efficiency`, `label_query_depth`, and `strict_data_efficiency`.
See the actual table for exact identifiers. Failed fits have `fit_success=false`
and Unassigned predictions, with zero operational F1/accuracy. AP/PR-AUC on a
failed fit is mathematically undefined; effective summaries assign utility zero.

| Saved method identifier | Paper name |
|---|---|
| Expression LR | Full expression |
| Expression matched LR | Dimension-matched expression |
| Activity LR | Positive activity |
| Activity signed LR | Signed activity |
| Combined LR | Combined (positive) |
| Combined signed LR | Combined (signed) |
| SingleR | SingleR |
| SingleViper correlation | Activity-correlation baseline |

`all_test_predictions.csv.gz` contains 298,560 rows with truth, prediction, and
one `score_` column per class. `all_metrics.csv` contains 2,488 method/condition
rows. `summary_by_condition.csv` aggregates draws. `per_class_metrics.csv` gives
precision/recall/F1, AP and PR-AUC. `classifier_fits_and_CV.csv` saves penalty
choices, dimensions, fold scores and failures, not fitted coefficients.
`paired_macro_F1_advantages.csv` gives candidate-minus-baseline differences and
pointwise paired bootstrap bounds. `labeled_training_cells.json` records nested
label selections. `query_integrity_audit.csv` verifies cell IDs and count hashes.
Labels: B, CD4 T, CD8 T, Monocyte. The same 120 test cells are repeatedly evaluated.

Activity matrices in `evidence/activity_profiles.csv.gz` are rows of cells with
`condition`, `mode`, `repeat`, and `label`, followed by regulator columns. Modes
are `positive` and `spearman` (paper: signed). Profiles are reconstructed from
frozen inputs and are not new classifier results. Target edge lists include
continuous correlation modes, MI weights, and eligibility. No regulator-level
causal or feature-importance conclusion follows from these profiles.

Exact analytic scoring: for regulon target weights w=MI/sum(MI), edge modes m,
within-cell ranks r=rank/(G+1), and M=max(2|r−0.5|) within that cell,
S=Σ(w m Φ⁻¹(r)), U=Σ[w(1−|m|) Φ⁻¹(2|r−0.5|+(1−M)/2)].
The normalized enrichment score is
L sign(S)(|S|+max(U,0)), L=||MI/max(MI)||₂, with sign(0)=+1.
The original network uses the implementation's loop path (>1,000 target genes).
Positive mode sets m=1. Signed mode uses continuous Spearman correlations across
log1p(CPM) training expression, not a fitted sign mixture. Gene signatures use
training means/sample standard deviations and the network regulator/target rank
universe. Both modes can yield negative scores. Missing RNA alone is not proof
of repression. See `regulon.py`, `enrichment.py`, and `preprocessing.py` for the
fully specified implementation, including ties and minimum-size filtering.

Pilot metric files include test R² for TF-expression-only and activity-only ridge
models, increments beyond expression/QC/RNA groups and PCs, and cell-bootstrap
intervals. Adjusted models include ATAC depth. Outcomes are motif-associated
accessibility, not physical occupancy. One library and 20 TFs limit inference.
Public dataset and motif provenance remain in the original manifests. Raw genome,
fragments, and the full peak matrix are excluded. Prepared targets suffice for
the reported fixed-network prediction analyses.
"""

PUBLICATION = """# Author actions required for public code and data links

No files have been uploaded. The paper currently states this truthfully. The
course requires two public links, so publication remains the submission blocker.

1. Extract `SingleViper_benchmark_code.zip`. On GitHub, sign in to your account and
   create a new **public** repository (for example, named `SingleViper-Python`).
   Upload the CONTENTS of the extracted `SingleViper-Python` folder, preserving
   its directory structure. Include README, dependency files, Python source and
   both standalone notebooks. Review the files before committing. For the full
   tree, Git or GitHub Desktop is easier than a browser upload. Copy the actual
   public repository URL from the browser. Do not use the earlier R repository
   link unless you actually add this Python release there.
2. In Google Drive, create a separate project processed-data folder. Upload
   `SingleViper_processed_data.zip`, this data dictionary, and the checksum file.
   Grant the intended course audience reader access. If permitted, use “Anyone
   with the link — Viewer” so the instructor does not need to request access.
   Copy the actual folder-sharing URL. Do not include unrelated lab data.
3. Open BOTH links in a signed-out/private browser. Confirm that the repository
   lists the Python notebooks and that the processed-data archive downloads.
   The processed inputs are also embedded in the notebooks for direct execution.
4. In `reports/final_report/manuscript_source.json`, replace only the body of the
   `Code and data availability` section with a sentence containing the two real
   links. Supported markup is `<link href="REAL_URL">descriptive text</link>`.
   Keep the original R-workflow acknowledgment in reference [5]. Update the
   pending-publication paragraph at the end of Appendix C to match the release.
   Store the actual links in `reproducibility/publication_links.json` as well.
5. Rebuild with `python python/reports/build_final_report.py`. Check all five
   main-text pages again because link labels can change line wrapping. Submit
   the rebuilt PDF. You can instead edit the Word source and export, but then
   verify its pagination and figure quality separately.

The current PDF is scientifically revised and locally reproducible. It cannot
satisfy the course's public-link requirement until you complete these uploads.
There are no invented repository, notebook, Drive, or DOI deposit links.
"""


def prepare():
    release = OUT / "reproducibility"
    release.mkdir(parents=True, exist_ok=True)
    links = release / "publication_links.json"
    if not links.exists():
        links.write_text(json.dumps({"python_code_url": None, "processed_data_url": None,
                                     "status": "Awaiting author upload; no public URLs assigned"}, indent=2) + "\n")
    publication = json.loads(links.read_text())
    readme, instructions = README, PUBLICATION
    if publication.get("python_code_url"):
        readme = readme.replace(
            "This local release has not been published there or anywhere else.",
            "Current Python repository: " + publication["python_code_url"] + ".\n" +
            "Processed-data sharing link: " + publication.get("processed_data_url", "pending") + ".\n" +
            "Access verification: " + publication.get("status", "not recorded") + "\n")
        instructions = """# Publication links and final access check

The supplied code repository is publicly readable and contains both analysis notebooks:
""" + publication["python_code_url"] + "\n\nProcessed-data sharing link:\n" + publication.get("processed_data_url", "pending") + "\n\n"
        if publication.get("processed_data_publicly_verified") and publication.get("processed_data_contents_verified"):
            instructions += "Both public access and processed-data contents have been verified.\n"
            if publication.get("reviewed_local_additions_published") is False:
                instructions += """
The current review adds a descriptive script, verification checks, revised prose,
and derived summary tables locally. These additions have NOT been pushed/uploaded.
The public links already provide the original experimental workflow and inputs.
To make the public deposit match the reviewed paper exactly:

1. Extract SingleViper_benchmark_code.zip and merge the contents of its
   SingleViper-Python folder into a local checkout of your existing public
   singleviper-v2 repository. Preserve the python/ and reports/ paths. Review
   the changes, then commit and push them with your own GitHub credentials.
   This updates analyze_reviewed_outputs.py, verify_report_evidence.py, the
   manuscript, figure builder, documentation, and release checksums together.
2. Upload the newly prepared SingleViper_processed_data.zip to the existing
   shared Drive folder as a new, dated reviewed release. Keep the older deposit
   if useful. Upload the corresponding SHA256SUMS_DATA.json and data dictionary
   from reproducibility/ beside it. The new archive includes review-derived
   tables. Original experimental matrices, predictions, and networks are unchanged.
3. Check both links in a private browser. Download the new archives and verify
   their checksums. The report's URLs do not need changing if these same locations
   continue to host the files. Do not replace them with fabricated deposit URLs.

This is a publication synchronization step, not a request to rerun experiments.
No remote repository, data, or sharing settings were changed by the revision.
"""
        else:
            instructions += """The Drive folder redirected an unauthenticated request to Google sign-in.
Its contents and public download access have not been verified. In Drive, open
the folder, choose Share, and set General access to Anyone with the link — Viewer.
Confirm it contains SingleViper_processed_data.zip, then open the link in a
private/signed-out browser and check that the archive can be downloaded.

The report now contains the separate GitHub and Drive links. No further wording
change is needed once this same Drive URL provides access to the correct data.
The original R workflow remains acknowledged in reference [5]. Local changes
have not been pushed to GitHub or uploaded to Drive.
"""
    (release / "README.md").write_text(readme)
    (release / "DATA_DICTIONARY.md").write_text(DICTIONARY)
    (release / "PUBLICATION_STEPS.md").write_text(instructions)
    environment = {
        "classification": json.loads((NB / "Proposal_expression_activity_combined_results/run_manifest.json").read_text()),
        "multiome_analysis": json.loads((NB / "RNA_TF_activity_vs_ATAC_motifs_results/environment.json").read_text()),
        "multiome_preparation": json.loads((NB / "multiome_motif_dataset_manifest.json").read_text())["preparation_versions"]}
    (release / "SAVED_ENVIRONMENTS.json").write_text(json.dumps(environment, indent=2) + "\n")
    versions = dict(environment["classification"]["versions"])
    versions["matplotlib"] = environment["multiome_analysis"]["matplotlib"]
    (release / "requirements-reproduce.txt").write_text(
        "# Scientific versions recorded in the original runs; Python 3.14.7\n" +
        "\n".join(f"{k}=={v}" for k, v in versions.items()) +
        "\nthreadpoolctl\nnbformat>=5.10\nnbclient>=0.10\njupyter-client>=8\nipykernel>=6\nipython>=8\nmatplotlib-inline\n")
    (release / "requirements-report.txt").write_text(
        "numpy>=1.26\npandas>=2\nmatplotlib>=3.7\npypdf==7.4.1\nreportlab==5.1.3\npython-docx==1.2.0\npymupdf==2.2\n")
    (release / "requirements-preparation-saved.txt").write_text(
        "# Additional versions recorded during multiome preparation\n" +
        "\n".join(f"{k}=={v}" for k, v in environment["multiome_preparation"].items()) + "\n")
    code = {}

    def add(mapping, path, name=None):
        path = Path(path)
        assert path.is_file(), path
        mapping[name or str(path.relative_to(ROOT))] = path

    for p in release.iterdir():
        if p.is_file() and p.suffix in {".md", ".txt", ".json"} and not p.name.startswith(("SHA256", "ARCHIVE_SHA256")):
            add(code, p, p.name)
    for name in ["python/README.md", "python/pyproject.toml", "README_PYTHON.md"]:
        add(code, ROOT / name)
    for folder in ["python/src", "python/tests", "python/docs", "python/reports", "python/examples"]:
        for p in (ROOT / folder).rglob("*"):
            if p.is_file() and "__pycache__" not in p.parts and p.suffix not in {".pyc", ".DS_Store"}:
                add(code, p)
    for p in NB.iterdir():
        if p.is_file() and p.suffix in {".py", ".json", ".md", ".txt"}:
            add(code, p)
    for name in ["Proposal_expression_activity_combined.ipynb", "RNA_TF_activity_vs_ATAC_motifs.ipynb"]:
        add(code, NB / name)
    for name in ["manuscript_source.json", "ML4FG_Final_Report.tex", "ML4FG_Final_Report.docx", "REVISION_SUMMARY.md", "final_report_sources.json"]:
        p = OUT / name
        if p.exists(): add(code, p)
    for p in (OUT / "figures").glob("*.pdf"):
        add(code, p)
    for name in ["sv/human_hugo/tfs-hugo.txt", "ARACNe3/LICENSE"]:
        add(code, ROOT / name)
    for p in [ROOT / "singleviper/LICENSE", ROOT / "sv/LICENSE"]:
        if p.exists(): add(code, p, "PRIOR_R_WORKFLOW_LICENSE.txt")
    data = {}
    for name in ["human_umi_counts.npz", "genes.txt", "cells.tsv", "adt_counts.tsv", "adt_clr.tsv", "preparation_manifest.json"]:
        add(data, NB / ".umi_build" / name)
    add(data, NB / ".proposal_build/network_bundle.json")
    for name in ["rna_counts.npz", "atac_motif_targets.npz", "genes.txt", "cells.csv", "motif_info.csv",
                 "training_aracne_edges.tsv", "motif_scan_identity.json", "preparation_manifest.json"]:
        add(data, NB / ".multiome_build" / name)
    for folder in ["Proposal_expression_activity_combined_results", "RNA_TF_activity_vs_ATAC_motifs_results"]:
        for p in (NB / folder).rglob("*"):
            if p.is_file() and p.suffix in {".csv", ".gz", ".json", ".tsv", ".md", ".log"}:
                add(data, p)
    for p in (OUT / "evidence").iterdir():
        if p.is_file(): add(data, p)
    for name in ["interim_PCA_coordinates.csv", "interim_EDA_manifest.json"]:
        add(data, ROOT / "reports/assets" / name)
    hashes = {}
    for kind, mapping, filename in [("CODE", code, "SingleViper_benchmark_code.zip"),
                                     ("DATA", data, "SingleViper_processed_data.zip")]:
        sums = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in sorted(mapping.items())}
        (release / f"SHA256SUMS_{kind}.json").write_text(json.dumps(sums, indent=2) + "\n")
        with zipfile.ZipFile(OUT / filename, "w", zipfile.ZIP_DEFLATED) as z:
            for name, path in sorted(mapping.items()):
                z.write(path, RELEASE_NAME + "/" + name)
            z.writestr(RELEASE_NAME + f"/SHA256SUMS_{kind}.json", json.dumps(sums, indent=2) + "\n")
            if kind == "DATA":
                z.writestr(RELEASE_NAME + "/DATA_DICTIONARY.md", DICTIONARY)
        hashes[filename] = hashlib.sha256((OUT / filename).read_bytes()).hexdigest()
    (release / "ARCHIVE_SHA256SUMS.json").write_text(json.dumps(hashes, indent=2) + "\n")
    print("Prepared local code and processed-data archives; no remote publication.")


if __name__ == "__main__":
    prepare()
