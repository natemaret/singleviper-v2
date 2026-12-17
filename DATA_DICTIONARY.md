# Processed data and result dictionary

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
