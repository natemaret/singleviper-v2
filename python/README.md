# SingleViper in Python

This implements the SingleViper workflow developed in the R files across this workspace: shared expression features, reference-anchored signatures, query-derived regulatory networks, VIPER activities in reference and query, and correlation-based reference label transfer. The [source audit](docs/R_SOURCE_AUDIT.md) records the variants and deliberate differences.

The core calculations run in Python. Network inference invokes your existing ARACNe3 executable. Reading RDS files optionally invokes R solely to export the data; scoring does not invoke R.

For a runnable comparison, open [the standalone SingleViper versus SingleR notebook](notebooks/SingleViper_vs_SingleR.ipynb). It embeds real labeled data, fixed networks, and the Python source, and uses the maintained Python SingleR implementation as its baseline. [Notebook instructions](notebooks/README.md) describe the benchmark and saved results.

For **actual RNA UMI downsampling**, use [the standalone UMI-depth notebook](notebooks/SingleViper_vs_SingleR_UMI_depth.ipynb). It samples molecules without replacement from paired CITE-seq count data and compares both methods across nine exact depths with five repeats.

For **training/reference downsampling with clean test data**, use [the reference-depth retraining notebook](notebooks/SingleViper_vs_SingleR_reference_depth.ipynb). It rebuilds features, ARACNe networks, reference scaling, and SingleR markers for every training draw. Data/code are embedded; rerunning network training requires ARACNe3. [Results and protocol](notebooks/REFERENCE_DEPTH_RESULTS.md) distinguish absolute accuracy, baseline-relative degradation, and failed fits.

For **cross-assay biological validation**, use [RNA TF activity versus ATAC motifs](notebooks/RNA_TF_activity_vs_ATAC_motifs.ipynb). It evaluates RNA-inferred activity against matching motif accessibility in 2,391 paired multiome cells, with 598 held out. Expression, RNA-state, QC, pairing-shuffle, and mismatched-motif controls distinguish pooled agreement from additional predictive value. Data, training-only network, and source are embedded. [Protocol and results](notebooks/MULTIOME_MOTIF_RESULTS.md) describe the small observed increments and the single-library scope.

For the **proposal's controlled ML experiments**, use [expression, activity, and combined classifiers](notebooks/Proposal_expression_activity_combined.ipynb). It runs the same logistic classifier on each representation, with feature-count controls, labeled-sample learning curves, three UMI-depth regimes, hybrid features, signed-mode sensitivity, and SingleR. [Protocol and results](notebooks/PROPOSAL_CLASSIFIER_RESULTS.md) distinguish the observed sparse-test robustness advantage from the absence of a general label-efficiency or matched-depth advantage.

## Install and run

From the workspace root, using Python 3.10 or later:

```bash
python -m pip install ./python
python python/examples/synthetic.py --output /tmp/singleviper-example
python -m singleviper --help
```

For development, install with `python -m pip install -e ./python`. Without installing, set `PYTHONPATH=python/src` when running Python from the workspace root. NumPy, pandas, SciPy, scikit-learn, and NetworkX must be installed in that interpreter.

The synthetic example uses supplied regulons and needs neither R nor ARACNe. It is a software demonstration, not evidence of biological accuracy.

## Python API

All DataFrames have **genes or activity features on rows, samples/cells on columns**. Reference labels should be a Series indexed by the exact reference sample IDs. The sparse `ExpressionMatrix` type is also accepted.

```python
from singleviper import SingleViper, SingleViperConfig, read_matrix, read_labels, load_regulons

reference = read_matrix("reference.tsv")
query = read_matrix("query.tsv")
labels = read_labels("reference_labels.tsv")

result = SingleViper(SingleViperConfig()).fit_predict(
    reference, query, labels,
    regulons=load_regulons("regulons.json"),
)
result.save("results")
print(result.labels)
```

To use existing ARACNe outputs, replace `regulons=...` with `network_files=["consolidated-net_defaultid.tsv", ...]`. Headered ARACNe3 and headerless three-column networks are supported. To infer networks:

```python
from singleviper import ARACNeRunner

runner = ARACNeRunner(
    "ARACNe3/build/src/app/ARACNe3_app",
    {"tfs": "sv/human_hugo/tfs-hugo.txt",
     "cotfs": "sv/human_hugo/cotfs-hugo.txt",
     "surface": "sv/human_hugo/surface-hugo.txt",
     "sig": "sv/human_hugo/sig-hugo.txt"},
    threads=4, seed=42,
)
result = SingleViper().fit_predict(
    reference, query, labels,
    aracne_runner=runner, work_dir="new_run",
)
result.save("new_run")
```

This clusters the query, chooses a resolution by silhouette score, generates metacells, and infers one network per retained cluster and regulator class. Pass `clusters=a_series_indexed_by_query_cell` to use existing cluster assignments, including assignments exported from Seurat. Networks are fixed while both reference and query are scored. Each ARACNe run records its arguments and log. Reusing an inference output directory is rejected.

## Command line

```bash
python -m singleviper \
  --reference reference.tsv \
  --query query.tsv \
  --labels reference_labels.tsv \
  --networks network1.tsv network2.tsv \
  --output results
```

For inference, replace `--networks ...` with:

```bash
--aracne ARACNe3/build/src/app/ARACNe3_app \
--regulators tfs=sv/human_hugo/tfs-hugo.txt \
--regulators cotfs=sv/human_hugo/cotfs-hugo.txt \
--threads 4
```

Use `--regulons results/regulons.json` for an exported network collection, `--clusters clusters.tsv` for saved clusters, and `--config settings.json` for configuration. Output must be new or empty. `--save-scores` retains full query-by-reference correlation matrices; these are omitted by default to save memory.

The labels file is tab-separated, or comma-separated with a `.csv` extension:

```text
sample	label
ref_1	B-cells
ref_2	Monocytes
```

A cluster file has the same structure with a `cluster` column. Duplicate identifiers, missing reference labels, nonfinite matrices, and empty networks raise errors.

QC is explicit: use `qc_metrics` and `filter_counts` before the pipeline to apply mitochondrial, library-size, feature-count and gene-detection thresholds. Remove zero-library cells before CPM normalization.

## Input scales and your RDS files

`read_matrix` supports TSV/CSV (including gzip), 10X/Matrix Market directories, RDS, and optional AnnData `.h5ad`. Matrix Market directories need `matrix.mtx`, `features.tsv` or `genes.tsv`, and `barcodes.tsv`. For `.h5ad`, install `singleviper[anndata]`; pass `assay="X"` explicitly for `.X` or name a layer. Gene symbols must be unique and match the regulator files; no annotation database or ID conversion is downloaded automatically.

Your `sv/svdata/ref/ref.rds` is a SummarizedExperiment with a **logcounts** assay and `label.main` metadata. Your `sv/svdata/query/query.rds` is a genes-by-cells data.frame with `HUMAN_`/`ERCC_` prefixes. The default configuration removes those query prefixes. The assay name `logcounts` alone does not establish the logarithm base: choose the input scale from how the reference was generated.

```python
reference = read_matrix("sv/svdata/ref/ref.rds", assay="logcounts")
query = read_matrix("sv/svdata/query/query.rds")
```

To export the reference and its labels once, run from the workspace root:

```bash
Rscript python/src/singleviper/export_r.R \
  sv/svdata/ref/ref.rds /tmp/singleviper-reference logcounts
```

This writes a sparse Matrix Market directory and `labels.tsv`. No reference data is fetched from celldex.

Set `reference_scale="log2p1"` **if the reference is log2(linear expression + 1)**; set `"log1p"` for natural log(linear expression + 1), and `"linear"` for untransformed counts or abundances. Log inputs are inverted before CPM normalization. Query counts use `query_scale="linear"`. For already prepared signed signatures, use `normalization="none"`, `zscore=False`, both input scales `"linear"`, and usually `n_genes=None`.

## Configuration and compatibility

| Setting | Default | Meaning |
|---|---|---|
| `normalization` | `"log_cpm"` | CPM over each full input library, then natural log1p; alternatives `"log1p"`, `"none"` |
| `zscore` | `True` | Both datasets use reference gene means and sample SD (`ddof=1`), floored at 1e-6 |
| `n_genes` | `3000` | Reference feature selection by dispersion; `None` keeps all shared genes |
| `min_reference_sd`, `max_reference_mean` | `None` | Optional filters from the comparison scripts, e.g. `0.2` and `5` |
| `tfmode` | `"positive"` | Latest runner behavior; alternatives `"spearman"`, `"mixture"` |
| `prune_cutoff` | `None` | Latest runner disables pruning; set `50` for older adaptive pruning |
| `minsize` | `25` | Required measured targets per regulon; some scripts use `15` |
| `adaptive_size` | `False` | Use squared, max-normalized likelihoods for effective target count |
| `eset_filter` | `True` | Restrict VIPER's rank universe to network regulators and targets |
| `network_combination` | `"pool"` | Keep TF/network pairs as separate features, as in flattened-regulon scripts; `"meta"` integrates activities across networks |
| `metric` | `"pearson"` | Reference profile correlation; `"spearman"` is also implemented |
| `drop_constant_rows` | `True` | `SingleR_custom2` row-variance filter; disable for single-cell queries |
| `metacell_source` | `"raw"` | All summed metacells, matching what R Runner actually reads; `"cpm_subset"` uses the normalized subset |
| `size_threshold` | `50` | A cluster must contain **more than** this many cells |
| `n_metacell_neighbors`, `metacell_subset` | `5`, `200` | Sum center plus five neighbors; retain at most 200 in the CPM subset |
| `seed`, `batch_size` | `42`, `256` | Reproducibility and scoring/distance memory limits |

Clustering options are passed as the `clustering` dictionary, e.g. `{"n_pcs": 30, "resolutions": [0.2, 0.4, 0.8]}`. Its defaults use 2,000 features, up to 50 PCs, a 20-neighbor shared-neighbor graph, Louvain clustering, and 100 silhouette subsamples of up to 1,000 cells. Small inputs reduce the PCA dimension automatically. Invalid single-cluster solutions raise an error. Feature selection and Louvain implementations differ from Seurat; export Seurat cluster labels when those assignments must be preserved.

The classifier is the repository's **SingleR_custom/SingleR_custom2 correlation rule**, not the full Bioconductor SingleR algorithm with marker selection, quantile scoring, fine tuning, and pruning. The expression baseline uses that same custom rule. Correlation and the best-label margin are descriptive scores, not probabilities.

VIPER supports the analytic default path with no null model, bootstraps, or pleiotropy correction. `area` exposes both R scoring paths; `viper` supports untransformed and row-scaled signatures. SCTransform, SCT/fastMNN integration, CITE-seq ADT preprocessing, automatic cell-type atlases, and the R plotting suite are outside this implementation. These can supply matrices or clusters to the Python workflow.

## Depth experiments and outputs

`thin_to_depth(counts, depth, seed=1)` implements binomial thinning; shallow cells remain unchanged. `exact=True` samples without replacement to an exact molecule count and drops shallow cells. Random draws are repeatable in Python but do not reproduce R's RNG stream. `evaluate` returns overall accuracy, purity, per-label accuracy, and a confusion table. `matched_fidelity` compares the same cell across depths. Label mappings are explicit through `recode_labels`.

`result.save(...)` writes compressed reference/query activity matrices, cell-level predictions with matched reference sample, expression-baseline predictions, regulons in portable JSON, reference scaling statistics, and configuration. Inferred runs also retain ARACNe logs/manifest; automatic clustering adds selected clusters, PCA coordinates, and silhouette scores. Full correlation matrices and signature matrices can be saved explicitly. No cell-type names are hardcoded into the algorithm.

`fit_predict` determines common genes jointly from its reference and query inputs; it is not a persistent trained model. Use the same matrices, feature settings, and saved regulons when comparing depths. The separate normalization/scoring/annotation functions support more controlled experiments.

## Verification

```bash
PYTHONPATH=python/src python -m unittest discover -s python/tests -v
```

Frozen numerical fixtures were generated using R VIPER 1.42.0. Rebuild them with `Rscript python/tests/generate_r_fixtures.R` from the workspace root. Tests check both aREA paths with ties, NES, rank-universe filtering, adaptive size/pruning, pooled and meta-network scoring, constrained TF-mode fitting, Pearson/Spearman label transfer, sparse I/O, thinning, metacells, clustering, and end-to-end behavior.

A separate check on 1,200 genes, 80 reference profiles, and 120 query cells from your RDS files matched R activities to within 8e-15 and matched all 120 R label assignments when given identical signatures and networks. This validates scoring/annotation equivalence on that subset; it does not validate biological accuracy or whole-pipeline equivalence with Seurat. An actual local ARACNe3 smoke test also completed through predictions using two inferred networks. See [validation notes](docs/VALIDATION.md).

The implementation follows the local R workflow and the analytic equations documented by [VIPER](https://bioconductor.org/packages/release/bioc/html/viper.html). Network inference uses the external [ARACNe3 implementation](https://github.com/califano-lab/ARACNe3). Upstream software and the original R sources retain their respective terms; no new redistribution license is assigned here.
