# Standalone SingleViper versus SingleR notebook

For **the proposal's common-classifier and sample-efficiency experiments**, open **[Proposal_expression_activity_combined.ipynb](Proposal_expression_activity_combined.ipynb)**. It fits the same logistic regression to expression, VIPER activity, and combined features, with label learning curves, feature-count control, three UMI-depth regimes, signed sensitivity, and SingleR. Data, condition-specific networks, and source are embedded. [Detailed findings](PROPOSAL_CLASSIFIER_RESULTS.md) describe the conditional sparse-test advantage and the limits shown by matched-depth and label-efficiency controls.

For the new **paired RNA–chromatin question**, open **[RNA_TF_activity_vs_ATAC_motifs.ipynb](RNA_TF_activity_vs_ATAC_motifs.ipynb)**. This standalone notebook tests whether SingleViper TF activities predict matching ATAC motif accessibility beyond TF expression, RNA state, and QC. It embeds real 10x multiome data and a training-only network. [Multiome protocol and results](MULTIOME_MOTIF_RESULTS.md) explain the held-out-cell design, custom chromVAR background sampler, and limits of the observed association.

For **training/reference UMI downsampling while keeping test data unchanged**, open **[SingleViper_vs_SingleR_reference_depth.ipynb](SingleViper_vs_SingleR_reference_depth.ipynb)**. It retrains both models at each depth, including fresh ARACNe network inference, and records query-count hashes to verify the test cells remain clean. Rerunning requires ARACNe3; data/Python code are embedded. [Reference-depth results](REFERENCE_DEPTH_RESULTS.md) give the observed answer and failure diagnostics.

For **real UMI-count downsampling**, open **[SingleViper_vs_SingleR_UMI_depth.ipynb](SingleViper_vs_SingleR_UMI_depth.ipynb)**. It is a separate executed notebook using single-cell CITE-seq RNA/ADT data, exact molecule sampling, a fixed reference-only network, nine depths, and five repeats. [UMI benchmark details and results](UMI_DEPTH_RESULTS.md) explain the experiment. The original notebook below uses bulk reference profiles and artificial masking.

Open **[SingleViper_vs_SingleR.ipynb](SingleViper_vs_SingleR.ipynb)** and choose **Run All**. You can copy that one file to another folder or computer. Data, fixed regulatory networks, and the SingleViper source snapshot are embedded. The notebook does not need this repository, R, an ARACNe binary, or an external dataset download. Its first cell installs missing Python dependencies when `AUTO_INSTALL=True`.

The saved notebook has been executed: all 12 code cells completed without errors, with tables and three figures included. It was run in a separate directory with the repository absent from the kernel's import path, using IPython cell execution because the execution environment disallows TCP kernel sockets. The source ZIP was imported from the notebook payload; scientific computations were rerun rather than replaced by cached predictions.

The default dataset is the labeled **Blueprint/ENCODE bulk RNA-seq reference** already in `sv/svdata/ref/ref.rds`. A fixed stratified split provides **162 reference profiles and 70 held-out query profiles across 14 labels**. Types with fewer than five profiles are excluded. A 5,000-gene candidate pool was selected using the training split only; the notebook selects 3,000 analysis genes from that reference and supplies them to both methods. Query labels are used for evaluation only.

SingleViper uses the later runner's fixed-network positive-mode path with no pruning, reference-anchored signatures, native VIPER scoring, and custom Pearson annotation. The embedded networks come from the separate CITE-seq query analysis in this workspace. They are not rebuilt by the notebook.

The SingleR baseline uses [`singler==0.5.0`](https://github.com/SingleR-inc/singler-py), with classic reference marker selection, a 0.8 Spearman-score quantile, and fine-tuning. Best labels are evaluated without pruning/rejection. This is separate from the simplified expression-correlation control in the existing SingleViper package.

Results from the default run:

| Method | Accuracy | Balanced accuracy | Macro F1 |
|---|---:|---:|---:|
| SingleViper | 94.29% | 92.32% | 92.39% |
| SingleR | 87.14% | 89.12% | 87.32% |

The paired profile-bootstrap 95% interval for the accuracy difference is **−1.43 to +17.14 percentage points**. This one split does not establish a population-level advantage. This is a bulk reference-profile holdout, not an independent-donor or single-cell benchmark. Artificial entry masking is included as a separate stress test; SingleR is substantially more stable under that perturbation in this setup. Masking is not UMI thinning or a calibrated sequencing-depth model.

Each run saves metrics, query predictions, class-level reports, confusion matrices, disagreement cases, activity/similarity matrices, masking results, PNG/SVG figures, and an environment/data manifest to `SingleViper_vs_SingleR_results` beneath the notebook's current working directory. Reference network reconstruction is excluded from runtime. SingleViper timing covers the package's full `fit_predict` call, including its expression-only diagnostic.

Optional support files:

- `requirements.txt`: dependencies for the notebook kernel.
- `dataset_manifest.json`: original data/network hashes, split information, and embedded source hashes.
- `build_comparison.py`: regenerates the notebook from this workspace's RDS/network files and Python source. Requires R with SummarizedExperiment and Python nbformat. Regeneration clears saved notebook outputs.
- `execute_comparison.py`: executes all cells in a clean subprocess and saves outputs. Default execution uses IPython without TCP sockets; `--engine kernel` uses a Jupyter kernel where permitted. `--dependency-dir` can supply a workspace-local dependency directory.

The notebook's final section explains how to replace the embedded profiles with independently labeled single-cell query data.
