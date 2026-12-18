# Substantive revisions and feedback mapping

The starting point was `FINALFINALFINAL.pdf`, not an earlier uncorrected draft.
Its original file and matching source are preserved in `baseline/`. The initial
mock review was written before revising the canonical manuscript. No classifier,
network, or activity scoring was rerun for this review.

| Feedback or review concern | Implemented change |
|---|---|
| Clearer, connected writing and first-person voice | Rewrote the abstract, Introduction, Methods, Results, and Discussion around questions, controlled comparisons, evidence, and interpretation. Removed repeated conclusions and awkward constructions. The Methods connects metacells to association inference and target enrichment to classification. |
| Explain practical depth mismatch and the contribution | Added atlas-to-shallow-query examples and the target-aggregation rationale. Distinguished the controlled representation benchmark from published VIPER, metaVIPER, ARACNe, SingleR, and prior SingleViper work. The Introduction ends with hypotheses and introduces the paired-assay question. |
| Explain positive versus signed activity | Added an original scoring cartoon (Figure 2), continuous correlation weights and their unsigned component in the main text, and implementation-specific equations in Appendix B. Positive-mode outputs can be negative. Negative correlations are not presented as evidence of direct repression. |
| Use consistent names and reduce numerical clutter | Retained one mapping between saved method IDs and paper names. Moved the complete original-count metric table, confidence intervals, detailed coverage counts, target sets, and secondary pilot results to appendices. |
| Lead with the scientific findings | Put the conditional depth-mismatch benefit first, followed immediately by per-cell-type tradeoffs and the matched-depth qualification. Retained SingleR's stronger mismatch performance and all negative clean-depth, combined-feature, and label-efficiency findings. |
| Expose the matched-depth confound | Verified that original activity had 169 features, whereas the five 250-UMI training draws retained 4, 3, 4, 4, and 2. Brought this into the main Results. Matched-depth results now describe the implemented retraining pipeline rather than isolating a property of activity itself. |
| Replace software commentary with biological interpretation | Figure 5 compares frozen positive/signed B-cell contrasts and CD4/CD8 TCF7 distributions. Signed MEF2C and IRF8 retain more B-cell contrast, but SPIB is an explicit counterexample. The Discussion relates inferred targets to retained lineage programs and leaves CD8 mechanism unresolved. No feature importance or causal mechanism is claimed. |
| Preserve methodological safeguards and limits | Kept training-only network inference, held-out fits, paired molecule draws, and distinct matched/mismatched designs. Added the fixed outer-training RNA map's inner-CV boundary, previously explored cohort status, limited biological replication, and the difference between molecule thinning and changing reads, chemistry, or donors. |
| Interpret RNA/ATAC conservatively | Named the one-TF-transcript comparator and the selected RNA/QC/PC controls. Clarified that activity is a transformation of RNA, adjusted models include ATAC depth, and motif accessibility does not establish occupancy or biochemical activity. The principal near-zero adjusted gain remains in the main text. |
| Concrete future experiments | Added independent-donor validation, size/weight-matched randomized regulons, depth-augmented expression training, a fixed high-depth regulatory-map experiment, and separate sign/weight ablations. |
| Current Python and separate processed-data links | Retained verified public URLs, explicit blue underlined PDF links, and acknowledgment of the R workflow. Prepared updated local code/data releases and exact instructions for publishing the new review additions without changing existing URLs. Nothing was uploaded. |
| Formatting and reproducibility | Exactly five main pages, followed by one reference page and four appendix pages. Body and captions are 11 pt with 0.75-inch margins. Five original vector main figures. Word, canonical JSON, LaTeX, figure assets, dependencies, verification results, and release documentation accompany the PDF. |

Validation checked 74 numerical claims, recomputed all 2,488 saved classification
macro-F1 rows from 298,560 prediction records, and confirmed 33 scientific-source
hashes against the archived runs. The focused descriptive checks independently
recomputed the displayed lineage contrasts, target directions, feature counts,
and per-cell TCF7 summaries. See `FINAL_MOCK_REVIEW.md` and
`UNRESOLVED_LIMITATIONS.md` for what writing cannot resolve.
