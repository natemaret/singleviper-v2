# Validation

Checks performed in this workspace:

| Check | Result |
|---|---|
| Frozen R fixtures | R 4.5.1 with VIPER 1.42.0; version recorded in `tests/fixtures/VERSION.txt` |
| aREA ES and NES | Matrix and loop branches match R at 1e-11 tolerance, including tied ranks, constant sample, unsigned targets, signed targets and unequal weights |
| Cell batching | Batch sizes 1, 4 and 256 give the same R-compatible result |
| VIPER | Rank-universe filtering, minimum target count, adaptive size, adaptive pruning, pooled networks and meta-network integration match frozen R outputs; all-zero meta integration intentionally becomes zero |
| TFscore mixture | Three-component constrained ECM means, SDs and weights match R mixtools within 1e-7 relative tolerance |
| Custom annotation | Pearson/Spearman correlations, first-maximum labels, named-label reordering, singleton query and constant-profile behavior checked |
| Full synthetic example | 90 query cells, 24 reference profiles, 240 genes, 12 regulons; 100% synthetic label accuracy |
| Local RDS adapters | Read a subset of the workspace's SummarizedExperiment reference and data.frame query through the optional R export adapter |
| Local data numerical comparison | 1,200 genes, 80 reference profiles, 120 query cells; existing `ob lab/SVV3/aracne_query/tfs/tfs/consolidated-net_defaultid.tsv`; positive modes, minsize 15 |
| Reference activity agreement | Maximum absolute difference from R: 7.105427357601002e-15 |
| Query activity agreement | Maximum absolute difference from R: 5.995204332975845e-15 |
| Local data custom labels | 120/120 labels agree with R using identical reference/query signatures and networks |
| Actual ARACNe3 subprocess smoke | Local arm64 binary, 60 synthetic genes, 40 reference profiles, 200 query cells, two query clusters, three regulators; two inferred networks yielded six activity features and 200 predictions |

The ARACNe smoke test used permissive settings (`--alpha 1 --noMaxEnt --subsample 1 --numnulls 1000`) to exercise the executable quickly. These settings are test-specific and are not the pipeline defaults. Other checks cover sparse I/O, CPM totals, reference scaling, exact molecule conservation, deterministic binomial thinning, identical-profile metacells, deterministic resolution selection, JSON round trips, subprocess failure handling and paths containing spaces.

The local-data smoke test used an explicit log2(x+1) interpretation for the reference input. Its R comparison starts from the **same prepared signatures**, so the numerical agreement does not establish the original reference's logarithm base or validate preprocessing choices. The 120-cell subset has no supplied ground truth in this check; matching R assignments is not a biological-accuracy result.

Whole-dataset inference and Seurat-equivalent preprocessing/clustering were not benchmarked. Counts remain sparse during supported loading/normalization operations. PCA features, cluster-local neighbor profiles, reference signatures, activity outputs and requested correlation outputs become dense; large inputs still need suitable memory.

Run the automated suite from the workspace root:

```bash
PYTHONPATH=python/src python -m unittest discover -s python/tests -v
```

Regenerate the numerical oracle files:

```bash
Rscript python/tests/generate_r_fixtures.R
```
