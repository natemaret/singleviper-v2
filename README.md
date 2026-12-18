# SingleViper Python: depth robustness and label efficiency

This release accompanies my (Nate Maretzki) ML4FG final project. It contains the
current Python implementation and the two experiments reported in the paper.
The earlier R workflow is prior work: https://github.com/natemaret/SingleViper.
Current Python repository: https://github.com/natemaret/singleviper-v2.
Processed-data sharing link: https://drive.google.com/drive/folders/1bcLhHlsWOD4nCdoLHav-RNOZfocZfXsE?usp=sharing.
Access verification: Original experimental workflow and processed-input release publicly accessible. The downloaded public checksum manifest matched all 111 entries of the pre-review release manifest. Review-only source and descriptive summaries are prepared locally and have not been uploaded.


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
