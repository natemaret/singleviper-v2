# R source audit

The workspace contains **72 R files with 37 distinct file contents**. [r_source_inventory.json](r_source_inventory.json) records each path, line count, and SHA-256 digest. The inventory excludes the new Python adapter/tests and vendored C++ dependencies. Identical copies were grouped before tracing the workflows.

## Source families

| R sources | Role in the Python implementation |
|---|---|
| `ObradovicLab/SingleViperFinal.R`, `SingleViperV2.R`; `*/standard-workflow-main/SingleViperV1.R`, `SingleViperV3.R`, `SingleViperFinal.R` | Earlier reference/query normalization, independent ARACNe networks, activity projection, correlation or full SingleR annotation |
| `*/standard-workflow-main/SVFF.R` | Shared feature selection, reference-anchored expression signatures, query networks applied to both datasets, custom correlation labels |
| `ObradovicLab/CompareRetentions.R`, `Compare_Retentions.R`, `compareretentionss.R`, `comparenew.R`; `*/standard-workflow-main/compareNew.R`, `newcompare.R`; `singleviper/CompareRetentions.R`, `sv/CompareRetentions.R` | Fixed networks across sequencing depths, binomial/exact thinning, accuracy, purity, reference-label alignment, and fidelity |
| `sv/classes/loader.r` and identical copies | Named count matrices and metadata; Python supports common files and optional RDS export |
| `sv/classes/preprocessor.r`, `SVpreprocessor.R` and copies | QC rules ported; SCTransform/atlas annotation remain external |
| `sv/classes/clusterer.r`, `citeseqclusterer.r` and copies | PCA, SNN/Louvain, silhouette means/SD and highest-resolution tie rule; Python is an analogue, not Seurat parity |
| `sv/classes/metacell_generator.r`, `utils.r` and copies | Cluster size eligibility, correlation distance, center-plus-neighbor sums, CPM subset, ARACNe tables |
| `sv/classes/runner.r`, `runnercustom.r` and copies | ARACNe3 execution, edge conversion, adaptive pruning, VIPER |
| `ObradovicLab/standard-workflow-main/classes/runnercustom.r` | Later positive-edge conversion and disabled pruning; default Python conversion behavior |
| `*/standard-workflow-main/main_workflow.r`, `ob lab/MW_From_Luka.R` | General preprocessing/integration/clustering/network workflow and file-format repairs |
| `citeseq.R`, `ObradovicLab/citeseqq.R`, `classes/citesequtils.R` | ADT-derived cluster labels and evaluation truth; accepted as external metadata rather than hardcoded cell identities |
| `classes/plotter.r`, `table_generator.r`, `integrator.r`, `converter.r` and copies | Plotting, summaries, batch integration and database conversion; not core SingleViper scoring |
| `ob lab/CountsToRDS.R`, `MakeMultipleRDS.R`, `SingleR Example.R`, `monaco data getter.R`, `hcabm40k.SeuratData/R/data.R` | Input preparation, atlas acquisition, demonstrations, and dataset documentation |

The class files are byte-identical across `sv/classes/`, `singleviper/standard-workflow-main/classes/`, and `ObradovicLab/standard-workflow-main/classes/`, except the last folder's `runnercustom.r`. That variant is materially different, not merely a renamed copy.

## Defaults selected from the variants

1. CPM normalization over full libraries, natural log1p, then shared genes and optional reference-selected features.
2. Reference means and **sample** SD for both datasets. No optional mean/SD filter unless requested.
3. Query-derived networks applied unchanged to both datasets. Saved networks can bypass inference. `viper` can also score independent networks directly for earlier experiments.
4. Positive modes and no pruning, following the October 2025 custom runner. The older signed path uses Spearman edge correlations and the constrained three-normal TFscore fit; select `tfmode="mixture"`. Raw signed correlations are an additional explicit option.
5. Pooled regulator/network pairs as activity features for the later flattened-list experiments. Python assigns stable `network_N::TF` identifiers to preserve duplicate TFs across networks. `network_combination="meta"` reproduces the network-integrating call used by the original Runner.
6. Custom nearest-reference Pearson annotation with optional row-variance filtering. Reference labels are aligned by sample ID rather than inferred from an unrelated atlas's position.

## Issues corrected or made explicit

- Several scripts mix raw counts, CPM and already logged reference values. Input transformations must be declared; `logcounts` is not automatically treated as raw counts.
- Some versions use erroneous transpose/recycling expressions for reference scaling. Python subtracts and divides by **gene** statistics explicitly.
- Gene names and sample names are preserved, checked, and aligned before arithmetic or label comparison. Labels must match the supplied reference columns.
- The R metacell generator saves both a raw `_all_all` matrix and a CPM subset. Runner actually reads the raw `_all_all` files. Python defaults to that path and exposes `cpm_subset` separately.
- The R neighbor lookup assumes self is first in a sorted distance row. With identical profiles that can duplicate the center and omit a real neighbor. Python explicitly excludes self and keeps deterministic tie order.
- ARACNe subprocess errors are checked. A failed run cannot silently consume stale networks. Output directories are isolated and original data is not rewritten or recursively deleted.
- Network headers are detected rather than always skipped. Duplicate regulator/target edges retain the largest MI. MI normalization is irrelevant to aREA after its per-regulon normalization, and supports both older and newer converters.
- Adaptive pruning preserves the R behavior where `eliminate` has an effect only in the nonadaptive branch.
- R aREA has different unsigned-rank shifts in its matrix and loop branches. Both branches are implemented; batching preserves the matrix branch's **global** shift.
- An all-zero meta-network integration returns zero instead of R's `0/0` NaN. Nonfinite input matrices otherwise raise errors. Undefined query-profile correlations yield an unassigned prediction.
- Later depth scripts include all-pairs reference/query correlation as one fidelity measure. Python's `matched_fidelity` explicitly compares matching query cells across depths.
- Random thinning and subsampling are reproducible within Python, with no claim to match R's RNG stream.

This is an explicit, configurable implementation of the SingleViper workflow. The repository does not contain one consistent executable R specification for every stage; exact whole-pipeline parity across all experimental versions is not claimed.
