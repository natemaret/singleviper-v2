# Exact UMI-depth comparison

Open **[SingleViper_vs_SingleR_UMI_depth.ipynb](SingleViper_vs_SingleR_UMI_depth.ipynb)** and choose **Run All**. Data, network, and code are embedded; no repository paths, R, ARACNe executable, or dataset download are needed at runtime. The first cell can install missing Python dependencies. The notebook was executed in a separate directory and includes five figures and all output tables.

The original comparison notebook masks logged expression. This new notebook instead downsamples **actual integer RNA UMI molecules**, without replacement, to an exact total per cell.

## Dataset and evaluation design

- Public CITE-seq CBMC data, [GSE100866](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE100866), from the workspace's `sv/RNA.csv.gz` and `sv/UMI.csv.gz`. Despite its filename, the second file contains the 13 **ADT/protein** UMI measurements.
- Four operational protein-marker phenotypes: B, CD4 T, CD8 T, and monocyte. Exact CLR gate definitions are printed and reproduced in the notebook. These are **ADT-derived evaluation labels**, not expert-validated cell annotations.
- Select cells with at least 2,000 human RNA UMIs and >90% human molecules. Phenotypes require at least 90 eligible cells; choose 60 reference and 30 query cells per phenotype using seed 42. This yields 240 reference cells and **120 held-out query cells**. NK cells did not meet the cohort-size criterion.
- Keep the same query cells at every depth. Original query totals range from **2,003 to 6,809 human RNA UMIs**. No cells are dropped, counts are never increased, and no molecules are synthesized from normalized expression.
- Sample across **all 14,342 human genes expressed in the fixed cohort**, then normalize each sampled full library and select the analysis features. This preserves a valid per-cell molecule budget.
- Select 3,000 genes by variance of reference log1p(CPM), independently of query RNA/labels. Use the identical gene universe for both methods.
- Build one ARACNe3 network from **reference-only** nearest-neighbor metacells. The final network contains **10,558 edges**; **169 activity features** pass the configured minimum of 25 targets and reference-variance filter. The network uses curated, detected TFs and default ARACNe statistical pruning, with positive modes and no additional VIPER regulon pruning.
- Freeze reference cells, normalization statistics, analysis features, network, activity-row filter, and SingleR classic markers. SingleR uses the maintained Python implementation, 0.8-quantile Spearman scoring, fine-tuning, and unpruned assignments.

## Observed results

Accuracy against the ADT phenotype labels, averaged over **five independent exact-UMI sampling repeats**. The ± values are **sampling-repeat standard deviations in percentage points**, not donor-level confidence intervals.

| Human RNA UMIs/cell | SingleViper accuracy | SingleR accuracy |
|---:|---:|---:|
| Original counts (2,003–6,809) | 82.5% | 93.3% |
| 2,000 | 76.8% ± 4.5 | 89.7% ± 1.3 |
| 1,500 | 78.7% ± 3.8 | 87.8% ± 1.7 |
| 1,000 | 76.7% ± 3.3 | 87.7% ± 2.5 |
| 750 | 75.7% ± 2.2 | 84.7% ± 2.7 |
| 500 | 73.2% ± 2.3 | 82.8% ± 1.7 |
| 250 | 68.0% ± 1.9 | 81.8% ± 4.1 |
| 100 | 47.2% ± 2.4 | 76.5% ± 4.1 |
| 50 | 37.7% ± 2.2 | 73.8% ± 3.3 |
| 20 | 29.7% ± 0.7 | 59.8% ± 4.3 |

SingleR has higher mean accuracy at every tested depth in this configuration. The notebook also reports macro F1, per-phenotype recall, retention of each method's original assignments, matched-cell representation fidelity, paired cell-bootstrap accuracy differences, and confusion matrices.

Neither method reaches the default **90% absolute mean-accuracy target** after exact thinning, including at 2,000 UMIs. Both first retain at least **90% of their own original-count accuracy at 750 UMIs** among the tested depths; that relative threshold compares different original accuracies and does not imply equal absolute performance.

## What feasibility means here

This evaluates **query annotation with a fixed reference and a reference-trained network**. It does not test whether ARACNe can learn a useful network from 20–100 UMI cells. Gene-wise reference scaling, positive edge modes, network design, and the selected phenotype cohort are part of the tested SingleViper configuration. The result does not establish a universal ordering across algorithms or other datasets.

This is molecule-level thinning of observed RNA counts, not read/FASTQ-level resequencing. It cannot introduce previously unseen molecules. Conservative ADT gating and the ≥2,000-UMI starting threshold select a subset of one study. Reference/query cells share that study and preparation. Bootstrap intervals resample query cells and do not establish independent-donor generalization.

## Files and reproduction

The executed run's CSVs and PNG/SVG figures are saved in [SingleViper_vs_SingleR_UMI_depth_results](SingleViper_vs_SingleR_UMI_depth_results/). Key files:

- `depth_comparison.csv`: a flat, readable accuracy/F1/retention table by method and depth.
- `metrics_all_depths_repeats.csv`: all 90 method/depth/repeat measurements.
- `predictions_all_cells_depths.csv.gz`: all **10,800** paired prediction records.
- `realized_umi_budgets.csv.gz`: verified exact totals and detected genes for all **5,400** sampled cell/depth/repeat combinations.
- `paired_accuracy_differences.csv`, `per_phenotype_recall.csv`, and `minimum_tested_depth.csv`.
- `run_manifest.json`: source hashes, cohort/gate rules, network provenance, sampling settings, and versions.

`umi_dataset_manifest.json` records the embedded data/network provenance separately. To regenerate from workspace sources, use `prepare_umi_benchmark.py` with a **fresh output directory**, then `build_umi_depth.py --prepared DIRECTORY`. Preparation requires the local ARACNe binary and the original count files. It creates a pooled reference-only metacell network; it does not rerun the entire Seurat clustering workflow. The `.umi_build/aracne_reference_variance/` logs preserve the actual network-building command.

To execute the notebook with the supplied runner:

```bash
python python/notebooks/execute_comparison.py \
  --notebook python/notebooks/SingleViper_vs_SingleR_UMI_depth.ipynb \
  --work-dir /tmp/singleviper-umi-depth
```

The runner supports `--dependency-dir` for an isolated dependency directory and `--engine kernel` where local Jupyter TCP sockets are permitted. The notebook itself uses ordinary Python cells and can be run in Jupyter normally.
