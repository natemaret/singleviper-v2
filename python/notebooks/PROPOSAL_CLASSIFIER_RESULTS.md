# Controlled expression, VIPER activity, and combined classifiers

Open **[Proposal_expression_activity_combined.ipynb](Proposal_expression_activity_combined.ipynb)**. This standalone notebook implements the proposal's common-classifier comparison, labeled-sample learning curves, hybrid representation, feature-count control, UMI-depth experiments, and precision–recall metrics. All input counts, verified condition-specific networks, and source code are embedded. The saved notebook contains executed results and figures.

**The main finding is conditional robustness, rather than a general activity or label-efficiency advantage.** Signed VIPER activity features tolerate a sparse-test/clean-training depth mismatch better than the fixed expression logistic classifiers in this cohort. Expression performs better on original test RNA and when training and test RNA are thinned to the same depth. SingleR remains the strongest method across the test-only depth series.

## Original counts and the same classifier

Macro F1 on the same 120 held-out cells, using all 240 labeled training cells:

| Representation / method | Macro F1 |
|---|---:|
| Expression logistic regression, 3,000 genes | **0.958** |
| Expression + positive activity logistic regression | 0.941 |
| SingleR | 0.933 |
| Expression + signed activity logistic regression | 0.908 |
| Expression logistic regression, 169 matched genes | 0.891 |
| Positive activity logistic regression, 169 features | 0.866 |
| Signed activity logistic regression | 0.857 |
| Existing SingleViper activity-correlation rule | 0.823 |

Changing the downstream classifier improves the activity result relative to the existing correlation rule. It does not make the activity representation outperform full expression at original counts. Combining activity and expression also does not improve the original-count result.

## A real exploratory advantage: sparse test RNA with clean training RNA

All logistic classifiers are trained and tuned using original-depth training RNA, then applied unchanged to the same UMI-thinned test cells. Mean macro F1 across five molecule draws:

| Test UMIs/cell | Full expression LR | Matched expression LR | Positive activity LR | Signed activity LR | SingleR |
|---:|---:|---:|---:|---:|---:|
| 2,000 | 0.899 | 0.874 | 0.825 | 0.812 | **0.902** |
| 1,000 | 0.670 | 0.775 | 0.707 | 0.782 | **0.881** |
| 750 | 0.648 | 0.747 | 0.669 | 0.831 | **0.866** |
| 500 | 0.622 | 0.705 | 0.649 | 0.760 | **0.854** |
| 250 | 0.434 | 0.639 | 0.600 | 0.756 | **0.811** |
| 100 | 0.292 | 0.475 | 0.337 | 0.693 | **0.772** |
| 50 | 0.123 | 0.231 | 0.123 | 0.581 | **0.692** |
| 20 | 0.100 | 0.120 | 0.103 | 0.451 | **0.631** |

The complete table also contains 1,500 UMIs and both combined models. The strongest activity evidence comes from the **raw-Spearman signed variant**, distinct from the current positive-edge setting. At 250 test UMIs, it exceeds full-expression LR by **0.322 macro-F1**, with a paired pointwise 95% interval of approximately **0.26–0.40**, and matched expression by **0.118**, interval approximately **0.05–0.17**. Thus dimensionality reduction alone does not explain the signed result.

Primary positive activity also exceeds full expression in some sparse-test settings, but has **no tested conditions with a positive paired interval versus matched expression**. The signed variant has positive pointwise intervals versus matched expression at 750, 250, 100, 50, and 20 test UMIs, and in several joint low-label/low-test-depth settings. These intervals are exploratory and uncorrected for the many comparisons. They do not represent independent donor replications.

Neither positive nor signed activity LR has a positive paired macro-F1 interval over SingleR in the tested conditions. SingleR has higher mean macro F1 at every depth in the test-only series.

## The matched-depth control limits that conclusion

We also evaluate each low-depth training fit on test RNA at the **same UMI depth**, reusing the exact same network/classifier fit from the reference-depth experiment:

| Training and test UMIs/cell | Full expression LR | Positive activity LR | Signed activity LR | Combined positive LR | SingleR |
|---:|---:|---:|---:|---:|---:|
| 2,000 | **0.951** | 0.838 | 0.842 | 0.889 | 0.865 |
| 1,000 | **0.892** | 0.786 | 0.775 | 0.832 | 0.809 |
| 500 | **0.838** | 0.711 | 0.730 | 0.772 | 0.758 |
| 250 | **0.798** | 0.515 | 0.516 | 0.757 | 0.703 |
| 100 | **0.699** | Failed | Failed | Failed | 0.652 |
| 50 | **0.609** | Failed | Failed | Failed | 0.420 |
| 20 | **0.525** | Failed | Failed | Failed | Failed |

Expression has the highest mean macro F1 at **every tested matched depth**, including the additional 1,500 and 750 conditions. The apparent sparse-test advantage is therefore conditional on how clean the training representation/network is and whether training and test depths differ. It is not evidence that activity is universally preferable for low-depth classification.

Reference-only thinning with original-count test RNA is also included. Activity/network feasibility collapses at 100 UMIs and below under the retained TF/regulon requirements. Combined models sometimes match or exceed SingleR at moderate reference depths, but the full-expression logistic model explains most of that performance; combining activity gives no supported advantage over it in this regime.

## Label efficiency

For the primary learning curves, all methods can use the same 240-cell **unlabeled training-RNA pool** to construct features. Only classifier labels are restricted. Mean macro F1 across ten nested label draws, with test RNA kept at original counts:

| Labels per class | Full expression LR | Positive activity LR | Combined positive LR | Signed activity LR | SingleR |
|---:|---:|---:|---:|---:|---:|
| 5 | **0.827** | 0.776 | 0.795 | 0.760 | 0.817 |
| 10 | **0.870** | 0.792 | 0.828 | 0.783 | 0.840 |
| 20 | **0.898** | 0.824 | 0.864 | 0.807 | 0.864 |
| 40 | **0.935** | 0.829 | 0.883 | 0.836 | 0.914 |
| 60 | **0.958** | 0.866 | 0.941 | 0.857 | 0.933 |

There is **no clean-test label-efficiency advantage for activity or combined features** in these curves. Full expression and SingleR reach mean macro F1 ≥0.90 at **40 tested labels per class**. Both combined variants first reach it at 60. Neither activity-only variant reaches it within the tested range. The 60-label point uses the same full-training fit in every repeat; it is not ten independent fits.

A strict total-data sensitivity removes the unlabeled RNA pool and rebuilds features/networks using only the selected labeled cells, with five repeats. Expression again leads. At 5/10 cells per class, activity-dependent models cannot build networks under the inherited **>50-total-cell metacell eligibility** rule. These are explicit configuration failures; they do not establish an intrinsic minimum sample size for VIPER. The feature-count control is also unavailable when there is no activity dimension to match.

## Protocol and relation to the proposal

- **Cohort:** GSE100866 CITE-seq CBMC, 14,342 expressed human genes, 240 training and 120 test cells, four conservative ADT-derived phenotypes. The cohort and test set were previously explored, so this is not independent confirmation.
- **Classifier:** the same L2 multinomial logistic regression for all six LR variants. C = 0.01/0.1/1/10/100 is selected using three-fold training-only macro F1; exact ties favor smaller C. StandardScaler is refitted inside each labeled CV fold. All methods use the same folds within a draw.
- **Representation:** up to 3,000 genes selected by training-RNA log1p(CPM) variance; training-anchored VIPER signatures with at least 25 regulon targets. The primary has positive TF modes. The signed sensitivity estimates raw Spearman TF-target modes from training RNA. The matched expression control selects the first K variance-ranked genes, where K is the positive activity dimension.
- **Combined features:** standardize each feature and divide each block by the square root of its dimension. Blocks therefore have equal total training variance; their relative weight is fixed at one, not chosen on test performance.
- **Depth:** exact UMI sampling without replacement over all human genes, followed by normalization and feature projection. Nine depths from 2,000 to 20 UMIs, five repeats, with test-only, reference-only, and matched-depth regimes.
- **Labels:** 5/10/20/40/60 cells per class, nested within ten repeats. Joint label/test sparsity uses 500 and 100 test UMIs. A separate five-repeat strict-data sensitivity limits the RNA pool as well.
- **Network provenance:** the original and 45 reference-depth networks come from verified per-condition inferences in the earlier experiment; their count/feature/network hashes are checked. Ten new 80/160-cell networks supply the strict-data conditions. A frozen bundle contains 66 network-condition records, including no-network states. All classifiers and activity scores were freshly computed in the new benchmark.
- **Validation boundary:** the RNA feature map in label-efficiency experiments uses outer-training unlabeled RNA, including RNA belonging to inner validation folds; no validation labels enter it. Classifier scalers, C selection, and fits use only the permitted labeled folds. Strict-data experiments rebuild the RNA map in the selected pool. Test RNA is excluded from every fitted feature map, and test labels never choose model settings.
- **Metrics:** macro F1, accuracy, macro precision/recall, per-class precision/recall/F1, macro one-vs-rest average precision, and trapezoidal PR-AUC. AP and trapezoidal PR-AUC are different summaries and both are saved. SingleR uses returned per-class correlations for ranking metrics and fine-tuned labels for classification; correlations are not calibrated probabilities.
- **Failures:** retained without a full-depth or expression-only hybrid fallback. Failed predictions are Unassigned and have zero F1/accuracy. Mathematical AP/PR-AUC is undefined on failure; effective aggregates assign zero operational utility and report success rates.
- **Uncertainty:** paired resampling of draw IDs and test cells within class, averaging per-draw macro-F1 differences, with 1,000 bootstrap replicates. Intervals are pointwise, not multiplicity-adjusted or donor-level intervals. Test cells are shared across draws and experiments.

## Reproducibility and saved outputs

The notebook completed **13 code cells**, with **11 figures**, **106 training contexts**, **848 method-fit attempts**, **2,488 evaluated method/condition rows**, and **298,560 test prediction records**. All original test-count hash checks and cell-identity audits passed; no logistic convergence warnings were recorded. All **27** package/benchmark tests passed, including six new checks for nested label draws, exact thinning, training-only feature maps, network-cache identity, block scaling, score-based precision–recall metrics, and paired uncertainty.

The figures were visually checked and re-rendered from the unchanged fitted prediction tables after layout fixes; the classifier-source and input hashes were verified before reusing those results. The supplied notebook recomputes all classifier fits when run normally.

Results are archived in [Proposal_expression_activity_combined_results](Proposal_expression_activity_combined_results/), including:

- `all_metrics.csv`, `summary_by_condition.csv`, `per_class_metrics.csv`, and `curve_average_summary.csv`.
- `all_test_predictions.csv.gz`: all predictions and per-class scores.
- `classifier_fits_and_CV.csv`: C choices, training CV scores, dimensions, timings, convergence status, and failure reasons.
- `labeled_training_cells.json` and `query_integrity_audit.csv`.
- `paired_macro_F1_advantages.csv` and `minimum_labels_for_macro_F1_0_9.csv`.
- PNG/SVG figures, generated interpretation, data/code manifest, and runtime manifest.

Companion source:

- [proposal_classifier_benchmark.py](proposal_classifier_benchmark.py): feature maps, common classifier, metrics, paired experiments, and bootstrap.
- [proposal_benchmark_reporting.py](proposal_benchmark_reporting.py): figures and results readout.
- [prepare_proposal_benchmark.py](prepare_proposal_benchmark.py): verified network bundle and fresh strict-data ARACNe inferences.
- [build_proposal_benchmark.py](build_proposal_benchmark.py): regenerates the standalone notebook, clearing its outputs.
- [test_proposal_classifier.py](../tests/test_proposal_classifier.py): integrity checks.

To execute the supplied notebook from the workspace root:

```bash
python python/notebooks/execute_comparison.py \
  --notebook python/notebooks/Proposal_expression_activity_combined.ipynb \
  --work-dir /tmp/singleviper-proposal
```

The result advances the proposal by identifying **a specific condition where an activity representation helps a common classifier**, while showing that this does not extend to better clean-test label efficiency, matched-depth classification, or a general advantage over SingleR. An independent cohort, with the protocol frozen, is the appropriate next test.
