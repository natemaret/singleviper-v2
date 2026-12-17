# Reference-depth retraining with unchanged query cells

Open **[SingleViper_vs_SingleR_reference_depth.ipynb](SingleViper_vs_SingleR_reference_depth.ipynb)**. The executed notebook asks whether SingleViper tolerates noisy training references better than SingleR. It contains the count dataset, code, four figures, full result tables, failure statuses, and the observed answer.

**Rerunning requires a working ARACNe3 executable.** Set `ARACNE3_EXECUTABLE` in the notebook or environment, or let the notebook discover the existing workspace executable. Python dependencies may be installed in its first cell. No original dataset paths or downloaded references are needed. A rerun writes fresh training directories and genuinely reconstructs networks; it does not replay stored model predictions.

## What changes—and what stays fixed

The cohort is the same paired CITE-seq RNA/ADT dataset used for the previous UMI notebook: **240 reference cells and 120 held-out query cells**, balanced across B, CD4 T, CD8 T, and monocyte ADT-derived phenotypes. These protein-gate labels are an operational evaluation standard, not expert-validated cell annotations.

Only reference RNA counts are downsampled. At each of nine depths and five repeats:

1. Sample exactly the requested number of RNA UMIs per reference cell, without replacement, across all human genes. Keep all 240 reference cells and their labels.
2. Recompute reference log1p(CPM) and select up to 3,000 positive-variance genes using this sampled reference alone. Give both methods that newly selected gene universe.
3. Relearn SingleR classic markers and its reference index.
4. Recompute SingleViper TF eligibility, reference neighbors and metacells, then run **fresh ARACNe3 inference**. Refit gene means/SDs and reference activities. Positive modes, default ARACNe pruning, no extra regulon pruning, and a 25-target minimum are held constant.
5. Predict the same 120 query cells using their **original RNA counts**. The full-library query log-expression is calculated once; the fitted model determines its current feature projection and, for SV, reference-based scaling.

Query counts and normalized expression are hashed before and after every training draw. The **same query hashes were verified in all 45 draws**. No query labels enter feature selection, marker discovery, or network training. No full-depth model is used as a fallback.

One original-reference baseline is also freshly trained. It yields **82.5% SV accuracy and 93.3% SR accuracy** on the clean query cells.

## Observed results

Accuracy against ADT-derived labels, mean ± sampling-repeat SD in percentage points, on the unchanged query cells:

| Reference UMIs/cell | SingleViper | SingleR |
|---:|---:|---:|
| 2,000 | 79.8% ± 2.5 | 89.2% ± 1.6 |
| 1,500 | 75.5% ± 2.9 | 89.5% ± 2.3 |
| 1,000 | 75.8% ± 3.9 | 85.5% ± 3.0 |
| 750 | 75.2% ± 5.8 | 82.8% ± 5.9 |
| 500 | 67.8% ± 3.5 | 82.2% ± 6.8 |
| 250 | 32.7% ± 13.2 | 73.5% ± 3.8 |
| 100 | Failed in 5/5 fits | 73.0% ± 4.0 |
| 50 | Failed in 5/5 fits | 53.5% ± 7.7 |
| 20 | Failed in 5/5 fits | Failed in 5/5 fits |

**This experiment did not show a supported SingleViper robustness advantage.** SingleR had higher mean accuracy at every depth where both produced operational classifiers. SV could not train a usable model at 100 or 50 reference UMIs under the stated TF/network/regulon requirements. At 20 UMIs, SV had no eligible TFs and the SingleR classic-marker baseline selected fewer than two markers.

The notebook separates **absolute accuracy** from **loss relative to each method's own original-reference accuracy**. SV had slightly smaller mean losses at some higher depths, but the paired uncertainty intervals included zero. For example, at 750 UMIs its smaller-drop advantage was +3.17 percentage points, with a pointwise 95% bootstrap interval of **−6.50 to +13.17**.

At 20 UMIs both methods fail. SV's lower original accuracy mechanically gives it a smaller numerical drop to zero; the notebook explicitly excludes this floor effect from a robustness claim.

## Failure policy and uncertainty

Failed models return `Unassigned` for all query cells. They therefore contribute **zero effective accuracy and zero assignment coverage**, while successful-fit accuracy is reported separately. Failed attempts are retained in every method/depth denominator. These zeros describe operational failure, not a trained classifier that made 120 ordinary wrong predictions. ARACNe executable errors or crashes stop execution rather than being treated as data-induced training failures.

Pointwise paired bootstrap intervals resample training-thinning repeats and clean query cells, keeping the two methods paired. Bootstrap resampling is only for uncertainty calculations; it does not modify the prediction-time query count matrix. Intervals are exploratory, not multiplicity-adjusted or independent-donor intervals.

The comparison uses one positive-mode pooled-network SV configuration and one SingleR classic-marker policy, matching the previous baseline. Alternative network choices, sparse-reference marker policies, donors, or cohorts are not tested here. This is a selected high-starting-depth, protein-gated subset of one study. The result applies to this experiment and does not establish a universal ranking.

## Integrity checks and saved artifacts

The run completed **12 code cells**, **90 method/depth/repeat attempts**, **10,800 clean-query prediction records**, and **10,800 exact reference molecule budgets**. All counts, alignments, and 45 unchanged-query audits passed. Forty sampled-reference draws reached fresh ARACNe execution, plus the original-reference baseline. Five 20-UMI draws were correctly rejected before ARACNe because no TF passed the configured detection filter.

Results are saved in [SingleViper_vs_SingleR_reference_depth_results](SingleViper_vs_SingleR_reference_depth_results/):

- `training_depth_summary.csv`, `accuracy_by_reference_depth.csv`, and `success_by_reference_depth.csv`.
- `training_depth_metrics.csv`: all draws, conditional/effective accuracy, coverage, model changes, and training times.
- `clean_query_predictions_all_training_draws.csv.gz` and `reference_umi_budgets.csv.gz`.
- `unchanged_query_audit.csv`: hashes proving that query RNA and its full-library normalized expression stayed fixed.
- `fit_diagnostics.csv`, `failed_attempts.csv`, and `paired_advantage_intervals.csv`.
- PNG/SVG figures, `run_manifest.json`, and per-condition ARACNe edge tables, command manifests, feature/TF lists, and logs under `training_runs/`.

The compact archived results omit regenerable metacell input tables and ARACNe null-model cache files. Complete native execution outputs remain in the execution directory recorded in the notebook; rerunning recreates those files. A full sweep can write several hundred MB of native inputs/caches.

`build_reference_depth.py` regenerates the notebook from the local prepared cohort and source files. `reference_training_benchmark.py` contains the fitting helpers embedded into the notebook. To execute with the provided runner:

```bash
ARACNE3_EXECUTABLE=/path/to/ARACNe3_app \
python python/notebooks/execute_comparison.py \
  --notebook python/notebooks/SingleViper_vs_SingleR_reference_depth.ipynb \
  --work-dir /tmp/singleviper-reference-depth
```

The native executable must match the platform and have its runtime dependencies. The saved notebook can be opened and its results read without ARACNe3.
