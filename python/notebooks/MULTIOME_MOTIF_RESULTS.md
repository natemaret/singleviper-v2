# RNA-inferred TF activity versus paired chromatin motif accessibility

Open **[RNA_TF_activity_vs_ATAC_motifs.ipynb](RNA_TF_activity_vs_ATAC_motifs.ipynb)** and run all cells. RNA counts, ATAC motif outcomes, a frozen training-only ARACNe network, and the scoring/evaluation source are embedded. Running the supplied notebook needs standard scientific Python packages, with installation of missing dependencies in the first cell. It does not need external data, R, a genome, a GPU, or ARACNe.

The notebook was executed from a separate directory with the repository absent from its import path. All 11 code cells completed and saved five figures, the per-TF metrics, all held-out predictions, activity/outcome matrices, controls, and a generated interpretation. Results are archived in [RNA_TF_activity_vs_ATAC_motifs_results](RNA_TF_activity_vs_ATAC_motifs_results/).

## Observed answer

**At the pooled-cell level, yes: RNA-inferred activities predict corresponding motif accessibility.** The simple activity-only models have higher held-out R² than expression-only models for **15/20 TFs**, with median R² **0.122 versus 0.058**. These models use no ATAC covariates. For illustration, FOS activity alone achieves held-out R² **0.657**, compared with **0.243** from FOS expression alone. These are paired-cell predictions across the library's mixed RNA cell states, rather than evidence of direct binding.

Held-out Spearman correlations are **0.675 for FOS**, **0.567 for MEF2C**, and **0.461 for CEBPB**. There are also inverse associations, such as **−0.638 for TCF12**; the regression models can learn either direction. Neither direction alone identifies physical binding by that TF.

**Additional predictive value over expression, RNA groups, and QC is small in this split.** The median held-out ΔR² from adding activity is **0.000543**, or about **0.054 percentage points of total test-outcome variance**. With 20 RNA PCs also in the baseline, the median increment is **−0.000039**, effectively near zero. This supports cross-assay agreement at the pooled level more strongly than a general, distinctive benefit from these activity scores.

| Analysis | Median ΔR² over expression + QC + RNA groups | TFs with cell-bootstrap interval above zero | Median ΔR² with additional RNA PCs |
|---|---:|---:|---:|
| Positive-mode activity; motif Z | 0.000543 | 2/20 | −0.000039 |
| Signed Spearman activity; motif Z | −0.000040 | 0/20 | −0.000110 |
| Positive-mode activity; corrected deviation | 0.000733 | 1/20 | −0.000173 |

In the primary analysis, **11/20** TFs have positive increments. CTCF (**+0.000880**) and MEF2C (**+0.004493**) have individual 95% test-cell bootstrap intervals above zero; these intervals hold the trained model fixed and are **not corrected for multiple TFs**. Their increments after RNA-PC adjustment are only **+0.000058** and **+0.000225**. POU2F2 has the largest primary increment (**+0.005706**), but its interval spans zero. These are modest effects with limited within-library support, rather than broad evidence of superior TF-specific prediction.

FOS is the only TF passing the within-RNA-group residual-pairing diagnostic at BH q<0.05 (**adjusted r=0.175, q=0.040**). That diagnostic asks about residual pairing under within-group exchangeability, rather than the improvement of a trained prediction model. Its result and a ΔR² interval spanning zero are therefore not interchangeable. The median matched-motif percentile against mismatched motifs is **63.2%**. Co-regulation and similar motif sequences limit the interpretation of that rank.

## Data and evaluation

The independent assay is **ATAC**, unlike the earlier RNA/protein CITE-seq benchmark. The [public 10x paired feature matrix](https://cf.10xgenomics.com/samples/cell-arc/2.0.0/pbmc_granulocyte_sorted_3k/pbmc_granulocyte_sorted_3k_filtered_feature_bc_matrix.h5) contains 2,711 initial barcodes. RNA/ATAC QC retains **2,391 paired cells**, with **1,793 training** and **598 held-out** cells in a fixed seed-42 split. No counts are downsampled.

Training RNA determines 3,000 variable genes, curated detected TFs, five-neighbor metacells, ARACNe edges, VIPER reference scaling, 20 RNA PCs, and eight RNA cell groups. The global ARACNe network has **5,797 edges** and **58 TFs with at least 25 targets**. Twenty TFs also have eligible exact human JASPAR2024 single-TF motifs. Positive mode matches the current workflow; signed Spearman mode is a separate sensitivity. Neither mode uses ATAC to infer edges or select activity features.

The ATAC outcome uses **49,617 primary-chromosome peaks**, detected in at least 50 training cells. MOODS scans hg38 peak sequences on both strands at p=5×10⁻⁵ against one motif per TF, fixed by version and matrix ID before evaluating outcomes. Motifs must match at least 100 peaks. The [manifest](multiome_motif_dataset_manifest.json) records source and payload hashes, software versions, eligibility rules, and training identities.

Scores follow the [original R chromVAR deviation and Z equations](https://github.com/GreenleafLab/chromVAR/blob/master/R/compute_deviations.R), using **custom matched backgrounds**, not the default chromVAR density/bin sampler. Each peak draws 100 backgrounds from 200 nearest neighbors in covariance-whitened GC/log-training-accessibility space, excluding itself. Peak expectation and backgrounds use training ATAC only. Median absolute GC mismatch is **0.00531**, with 95th percentile **0.01708**. Median absolute log10-accessibility mismatch is **0.02098**. Repeated sampled peaks retain multiplicity. Both Z scores and unscaled corrected deviations are evaluated because [Z-score magnitudes can depend on depth](https://greenleaflab.github.io/chromVAR/articles/Articles/Deviations.html).

For each TF, two fixed-alpha ridge models first use **TF expression alone** or **TF activity alone**, providing direct RNA-only prediction without any ATAC covariates. Six adjusted models then predict its motif outcome from QC/RNA groups, those controls plus expression, plus activity, or plus both; two include 20 RNA PCs and expression, with/without activity. All coefficients and scalers are fitted on training cells. The endpoint is held-out R² and ΔR² on the same cells. The adjusted models' use of ATAC depth as a QC covariate makes them conditional association analyses; the two simple RNA-only models have no such ATAC input.

The notebook also reports raw correlations, training-residualized associations, 499 within-group activity-residual shuffles, BH-adjusted pairing diagnostics, 1,000 stratified held-out-cell bootstraps, and adjusted TF-to-all-motif correlations. Figures retain all evaluated TFs; four TF examples are fixed by identity rather than selected by a performance ranking.

## What this establishes

This checks the biological information in the **activity representation**, rather than SingleViper/SingleR label-transfer accuracy. Pooled cross-assay agreement can reflect RNA/ATAC cell identity, coordinated TF families, or depth. The stricter controls show that little incremental prediction remains for this network and TF panel. This does not show that RNA-inferred activity is biologically meaningless or that no network configuration could perform better.

The public data are one library, so test cells do not supply independent donor validation. Cell bootstrap intervals omit training/network uncertainty and are not per-TF multiplicity-adjusted. The peak set was originally called using the full library; the benchmark freezes that feature set instead of testing prospective peak discovery. The embedded matrices do not provide independent doublet calls, fragment-level TSS enrichment, or FRiP. Motif accessibility measures sequence-associated chromatin state, not TF occupancy, biochemical activity, or causality. A next validation should freeze the protocol and hold out complete donors/samples, expand network/TF coverage, and test default chromVAR backgrounds.

## Rebuild and verify

Companion files:

- [multiome_motif_benchmark.py](multiome_motif_benchmark.py): RNA-only fitting, sparse chromVAR equations, held-out models, and controls; embedded in the notebook.
- [prepare_multiome_motif.py](prepare_multiome_motif.py): reconstructs the real-data cohort, network, hg38 motif matches, and ATAC targets.
- [build_multiome_motif.py](build_multiome_motif.py): embeds the prepared inputs and source into a fresh notebook, clearing saved outputs.
- [test_multiome_motifs.py](../tests/test_multiome_motifs.py): a frozen oracle from the original R chromVAR function, train-only preprocessing/background checks, and a synthetic software check that broken pairing loses prediction. Synthetic data never enter biological results.

Preparation needs h5py, pyfaidx, pyjaspar, MOODS-python, the local SingleViper source, an hg38 FASTA, and the existing ARACNe3 executable. The large genome and raw preparation caches are excluded from version control. To rebuild from the workspace root:

```bash
PYTHONPATH=python/src python python/notebooks/prepare_multiome_motif.py --genome /path/to/hg38.fa
python python/notebooks/build_multiome_motif.py
python python/notebooks/execute_comparison.py \
  --notebook python/notebooks/RNA_TF_activity_vs_ATAC_motifs.ipynb \
  --work-dir /tmp/singleviper-multiome
```

The chromVAR equation check agrees with the original R function to **5.2×10⁻¹⁵**. All **21** package/benchmark tests pass, including the four new multiome checks.
