# Revision summary

The paper has been substantively revised from the existing report and experimental
record. The original report, Word/LaTeX source, manuscript blocks, and build script
are preserved in `../final_report_before_revision/`. No network or classifier was
refitted for this revision. Existing experiments, including negative findings and
failed fits, remain the source of reported performance.

| Feedback or requirement | Revision |
|---|---|
| 1. Natural, connected writing | Rewrote the prose in a first-person academic voice. Methods now explains why each step follows from the preceding step. Removed phrases such as “audited Python workflow,” “operational protein-gated labels,” and software-validation language from the scientific discussion. |
| 2. Focused abstract | Reduced the abstract to the biological question, common-classifier design, key depth-mismatch comparison, stronger SingleR baseline, and the absence of general classification or label-efficiency gains. |
| 3. Stronger introduction | Added realistic atlas/query depth mismatches, the redundancy of regulatory programs, distinctions from VIPER/metaVIPER/SingleR and the earlier SingleViper R workflow, the reasons for classifier/dimension/training-depth controls, and the rationale for the paired RNA/ATAC pilot. Ends with questions and hypotheses. |
| 4. Intuitive and reproducible Methods | Defined regulons and explained metacells, ARACNe3 mutual information and pruning, training-anchored VIPER ranks, and positive versus signed edge modes. Checked those statements against `regulon.py`, `enrichment.py`, `preprocessing.py`, metacell code, and benchmark configuration. Positive mode assigns +1 to every edge but can produce negative scores. Signed mode uses continuous Spearman correlations across **log-normalized training expression**, not just ±1 signs, raw-count correlations, clipping, or mixture-derived modes. Preserved training-only network inference, held-out evaluation, paired molecule draws, and the matched/mismatched distinction. |
| 5. Findings-led Results | Organized around original-depth performance, label requirements, conditional mismatch robustness, matched-depth recovery, and limited incremental chromatin prediction. Retained only decisive numerical comparisons. Moved the original-count metric table and cohort overview to Appendix A. Added Figure 3C to show the B/CD8 recall gains and CD4 recall cost directly. SingleR's stronger mismatch performance remains explicit. |
| 6. Biological Discussion | Replaced the implementation/test paragraph with interpretation of the frozen SPIB, MEF2C, TCF7, LEF1, and BCL11B regulons and activity profiles. Names CD79A/CD79B/MS4A1 and T-cell receptor/lineage genes only where present in the inspected network. Distinguishes descriptive lineage persistence from causal explanations and classifier importance. Discusses matched-depth expression recovery, related T-cell ambiguity, and shared RNA/ATAC state. Concludes with independent donors, randomized regulon controls, depth-augmented expression training, and RNA thinning with ATAC held fixed. |
| 7. Current Python code and processed data | Rebuilt separate local code/data release archives with a root README, pinned recorded scientific versions, report dependencies, preparation versions, notebooks, scripts, processed matrices, condition-specific frozen networks, saved predictions, checksums, and a data dictionary. Preserved prior R-workflow acknowledgment. Replaced the misleading availability paragraph with an accurate pending-upload statement. Exact author upload and signed-out access-check instructions are in `reproducibility/PUBLICATION_STEPS.md`. |
| 8. Formatting and validation | Kept five main-text pages in 11-point type, followed by references and three appendix pages. Preserved vector figures, improved captions, standardized representation names, and verified manuscript numerical claims against saved outputs. Recomputed all 2,488 macro-F1 rows from 298,560 saved prediction records and checked unchanged analysis-source identities. The compiled PDF is rendered from the same canonical manuscript as the editable Word and LaTeX exports. Page previews and the visual-validation record accompany the delivery. |

The detailed instructor comments supplied during this revision are covered by the
corresponding rows above. Additional factual corrections include using **10,557
edges** for the actual frozen classification-network bundle and clarifying that
signed modes are estimated from log1p(CPM) training profiles. These corrections do
not change any experimental output or reported classification result.

The lineage inspection reconstructs only activity scores from existing RNA and
frozen networks using the original sampling seeds. Full descriptive profiles and
edge lists are in `evidence/`. The original benchmark did not persist classifier
coefficients or fitted classifier objects, so the report does not claim that a
named regulator caused the prediction improvement. Generating coefficient-based
attributions would require an additional model refit and is a possible follow-up,
not a result of this revision.

## Remaining author actions

1. Upload the current Python code/notebooks to a public repository and the
   processed-data archive to a separate reader-accessible folder. The course
   specifically requests both links, so this is the remaining submission blocker.
2. Check both links while signed out, insert the actual URLs into the editable
   availability paragraph, update Appendix C's release status, and rebuild the
   PDF. Follow `reproducibility/PUBLICATION_STEPS.md`. No credentials, upload
   permission, fabricated URLs, or remote publication were used in this revision.
3. Read the scientific interpretation and confirm it reflects your intended
   authorial meaning before submitting. The compiled PDF is the verified layout.
   Word and the optional LaTeX export may paginate differently if re-exported.

The core editable source is `manuscript_source.json`, read by
`python/reports/build_final_report.py`. The Word file is supplied for conventional
editing. The PDF is compiled directly with the Python renderer, without a TeX
installation. The separate LaTeX export has not been used to generate this PDF.
