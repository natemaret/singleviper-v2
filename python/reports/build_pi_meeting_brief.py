"""Build a source-checked PI meeting brief in PDF and plain text.

Uses saved results; does not rerun scientific experiments. Requires pandas,
reportlab, pypdf, and matplotlib (for its bundled DejaVu fonts).
"""
from __future__ import annotations

from datetime import date
from pathlib import Path
import hashlib
import html
import json
import re
import textwrap

import matplotlib
import pandas as pd
from pypdf import PdfReader
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
)


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports"
NB = ROOT / "python/notebooks"
STEM = "PI_Meeting_Brief"
PREPARED = date(2026, 11, 29)
WIDTH = 516


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_evidence():
    classifier = NB / "Proposal_expression_activity_combined_results"
    multiome = NB / "RNA_TF_activity_vs_ATAC_motifs_results"
    summary = pd.read_csv(classifier / "summary_by_condition.csv")
    intervals = pd.read_csv(classifier / "paired_macro_F1_advantages.csv")
    motifs = pd.read_csv(multiome / "metrics_positive__motif_Z.csv")
    motif_summary = json.loads((multiome / "summary.json").read_text())
    checks = {}
    for folder, filename in [
        (classifier, "data_and_code_manifest.json"),
        (multiome, "data_manifest.json"),
    ]:
        manifest = json.loads((folder / filename).read_text())
        mismatch = []
        for name, expected in manifest["source_hashes"].items():
            path = ROOT / "python/src" / name if name.startswith("singleviper/") else NB / name
            if sha256(path) != expected:
                mismatch.append(name)
        assert not mismatch, (folder.name, mismatch)
        checks[folder.name] = {"source_hashes_checked": len(manifest["source_hashes"]), "mismatches": mismatch}
    notebooks = []
    for path in sorted(NB.glob("*.ipynb")):
        notebook = json.loads(path.read_text())
        cells = [c for c in notebook["cells"] if c["cell_type"] == "code"]
        errors = [o for c in cells for o in c.get("outputs", []) if o.get("output_type") == "error"]
        executed = sum(c.get("execution_count") is not None for c in cells)
        assert executed == len(cells) and not errors, path.name
        notebooks.append({"path": str(path.relative_to(ROOT)), "code_cells": len(cells), "executed": executed, "errors": 0})
    assert len(notebooks) == 5
    checks["saved_notebook_outputs"] = notebooks
    return summary, intervals, motifs, motif_summary, checks


def content(summary, intervals, motifs, motif_summary):
    def f1(experiment, method, depth=0, labels=60):
        row = summary[(summary.experiment == experiment) & (summary.method == method)
                      & (summary.depth == depth) & (summary.n_labels_per_class == labels)]
        assert len(row) == 1, (experiment, method, depth, labels)
        return float(row.iloc[0].macro_f1_mean)

    def ci(baseline):
        row = intervals[(intervals.experiment == "query_depth") & (intervals.depth == 250)
                        & (intervals.n_labels_per_class == 60)
                        & (intervals.candidate == "Activity signed LR") & (intervals.baseline == baseline)]
        assert len(row) == 1
        return row.iloc[0]

    full, matched = ci("Expression LR"), ci("Expression matched LR")
    fos = motifs.set_index("tf").loc["FOS"]
    pages = []

    pages.append(("Meeting overview", [
        ("title", "SingleViper: PI meeting brief"),
        ("meta", "Nate Maretzki | Former lab PI meeting | Prepared 29 November 2026"),
        ("p", "Based on the saved project analyses and your Slack update. This is a synthesis of completed work, with proposed experiments labeled explicitly. No new biological analysis was run to prepare this document."),
        ("h", "Suggested opening (about one minute)"),
        ("callout", "I returned to the summer SingleViper project for David Knowles' ML for Functional Genomics course. With Codex's help, I built and checked a Python implementation, then separated representation choice from classifier choice using the same logistic regression on expression, activity, and combined features. Expression is strongest at original depth and when training and test depths match. The interesting exception is signed activity under sparse-test, full-depth-training conditions. A paired RNA-ATAC pilot also shows cross-assay agreement, but most of its added predictive value disappears after accounting for RNA cell state. I would like your advice on the network assumptions and which focused validation would be most informative."),
        ("h", "Five points to lead with"),
        ("bullet", "<b>A substantial implementation and evaluation update:</b> audited lab R variants, a reusable Python package, five executed standalone notebooks, numerical comparisons with R, and saved predictions, figures, and provenance."),
        ("bullet", "<b>Main classification result:</b> at original counts, expression macro F1 is 0.958 versus 0.866 for positive activity and 0.857 for signed activity. Combined positive features score 0.941."),
        ("bullet", "<b>Specific robustness result:</b> with full-depth training and 250 test UMIs, signed activity scores 0.756 versus 0.434 for full expression and 0.639 for a feature-count-matched expression control. SingleR scores 0.811."),
        ("bullet", "<b>The controls narrow the claim:</b> expression wins at every tested matched training/test depth; activity has no clean-test label-efficiency advantage. Learning networks from very sparse training RNA also fails under the retained requirements."),
        ("bullet", "<b>Biological pilot:</b> activity alone predicts corresponding ATAC motif scores better than TF expression alone for 15/20 TFs, but median added held-out R² after RNA-PC adjustment is approximately zero."),
        ("h", "How this relates to the Slack update"),
        ("p", "The message already communicates the main findings accurately. The useful additions are the quantitative comparisons, matched-depth and label-budget controls, and the limits of the multiome result. Existing RNA-group/PC adjustment and within-group shuffling are complete. Holding ATAC fixed while thinning RNA, analysis within independently annotated cell types, and donor-level validation remain proposed work in the saved artifacts. The Slack message has no date here, so this brief does not label particular results as newer than that message."),
    ]))

    pages.append(("Background and completed changes", [
        ("h", "Background: the question carried forward from summer"),
        ("p", "SingleViper represents cells through inferred regulator activity and transfers reference labels using activity profiles. ARACNe infers regulator-target associations; VIPER summarizes target-gene expression into regulator activity scores. A regulon is a regulator's set of target genes. The hypothesis is that aggregating targets can make classification less sensitive to missing transcripts and reduce the labels needed for training. This is inferred activity from RNA, rather than a direct protein measurement. [1, 2, 8]"),
        ("h", "What has been implemented or made explicit"),
        ("bullet", "<b>R workflow audit:</b> cataloged 72 R files with 37 distinct contents and identified materially different normalization, signing, pruning, network-combination, and annotation choices. There was no single consistent R specification to port. [2]"),
        ("bullet", "<b>Python core:</b> matrix/RDS adapters, QC and normalization, reference-anchored scaling, feature selection, clustering/metacells, ARACNe execution, native Python aREA/VIPER scoring, correlation annotation, depth sampling, evaluation, and a CLI. ARACNe remains an external executable; optional RDS export uses R. [2]"),
        ("bullet", "<b>Reliability fixes:</b> explicit input scales; alignment by gene/cell/sample IDs; gene-wise reference scaling; deterministic handling of identical neighbors; network-header parsing; isolated ARACNe runs with checked errors; explicit failures rather than stale-output reuse. [2]"),
        ("bullet", "<b>Validation:</b> frozen fixtures from R VIPER 1.42.0 cover scoring variants. With identical signatures/networks, a local subset matched activities within about 8 × 10⁻¹⁵ and all 120 R label assignments. These establish numerical agreement for the tested components. Seurat clustering and the whole original pipeline are not proven equivalent. The latest benchmark documentation records 27 passing tests. [2, 6]"),
        ("h", "Completed benchmark sequence"),
        ("table", (["Analysis", "What it established"], [
            ["Initial bulk-profile comparison [3]", "162 reference / 70 held-out profiles, 14 labels: SingleViper accuracy 94.3%, SingleR 87.1%; paired difference interval includes zero. Artificial masking was an early stress test."],
            ["True test-UMI thinning [4]", "Fixed reference/network; exact molecule sampling. SingleR had higher mean accuracy at all nine tested depths."],
            ["Training-UMI retraining [5]", "Fresh networks/markers for each training draw, unchanged test RNA. No supported SingleViper advantage; explicit sparse-training failures."],
            ["Common-classifier study [6]", "Expression/activity/combined LR, signed and dimension controls, label curves, and three training/test-depth regimes."],
            ["Paired RNA-ATAC pilot [7]", "Held-out matching-motif prediction with expression, RNA-state, QC, pairing, and specificity controls."],
        ], [155, 361])),
        ("p", "<b>Important protocol change:</b> the reusable package supports the original query-derived network workflow. The controlled benchmarks deliberately use pooled training-only networks to exclude test RNA from model fitting. Results therefore describe the stated benchmark variant, rather than every original cluster-specific SingleViper configuration."),
    ]))

    result_rows = []
    for label, method in [
        ("Expression LR (full)", "Expression LR"),
        ("Expression LR (matched dimension)", "Expression matched LR"),
        ("Positive activity LR", "Activity LR"),
        ("Signed activity LR", "Activity signed LR"),
        ("Expression + positive activity", "Combined LR"),
        ("Expression + signed activity", "Combined signed LR"),
        ("SingleR", "SingleR"),
        ("SingleViper correlation rule", "SingleViper correlation"),
    ]:
        result_rows.append([label, f"{f1('baseline', method):.3f}", f"{f1('query_depth', method, 250):.3f}", f"{f1('matched_depth', method, 250):.3f}"])
    pages.append(("Classification: results and interpretation", [
        ("h", "Controlled design"),
        ("p", "GSE100866 CITE-seq cord blood mononuclear cells (CBMC): 360 selected cells, 14,342 human genes, and 13 antibody-derived tags (ADTs). Conservative protein gates define B, CD4 T, CD8 T, and monocyte phenotypes: 60 training and 30 test cells per class. Labels are an operational standard; cells are balanced, high-starting-depth, and from one study. NK cells lacked enough eligible cells. [4, 6]"),
        ("p", "All LR representations use L2 multinomial logistic regression, the same within-draw folds, and C selected from 0.01/0.1/1/10/100 by three-fold training macro F1. Normalize full libraries as log1p(CPM); select up to 3,000 variable training genes. The baseline network has 10,558 edges and 169 eligible positive activity features, with at least 25 targets per regulon. Combined blocks are standardized and balanced by their dimensions. [6]"),
        ("h", "Key comparisons (macro F1; higher is better)"),
        ("table", (["Representation / method", "Original\ntrain + test", "Original train;\n250-UMI test", "250-UMI\ntrain + test"], result_rows, [233, 87, 105, 91])),
        ("p", "Original values use one fit; depth values average five paired draws on 120 test cells. Low-depth training fits relearn features, dimensions, networks, and markers; matched-depth tests reuse those fits. The 169-feature dimension applies to original training. Values are F1, not accuracy."),
        ("bullet", f"<b>Sparse-test evidence:</b> signed activity minus full expression is +{full.delta_macro_f1:.3f} F1 (pointwise 95% interval {full.CI_low:.3f} to {full.CI_high:.3f}); versus matched expression, +{matched.delta_macro_f1:.3f} ({matched.CI_low:.3f} to {matched.CI_high:.3f}). This is stronger evidence than the positive-mode result, which has no positive paired interval over matched expression in the tested conditions."),
        ("bullet", "<b>Limits:</b> SingleR has higher mean F1 at every test-only depth. Expression leads at every matched depth. Activity-dependent fits fail at training depths ≤100 UMIs under the retained requirements. The comparison supports a conditional depth-shift advantage over these LR expression baselines."),
        ("h", "Label budgets on original-depth test RNA"),
        ("p", "With five labels/class, mean F1 is 0.827 for expression, 0.776 for positive activity, 0.795 for combined positive features, and 0.817 for SingleR. Across 5/10/20/40/60 labels/class and ten nested draws, expression and SingleR reach mean F1 ≥0.90 at 40 tested labels/class; combined variants first do so at 60; activity-only variants never do."),
        ("p", "Primary curves share a 240-cell unlabeled training-RNA pool; the 60-label endpoint reuses the full fit. In a strict sensitivity limiting the RNA pool too, expression leads, and activity networks fail at 5/10 labels per class under the inherited >50-cell metacell eligibility rule. [6]"),
    ]))

    pages.append(("RNA-ATAC pilot: what is established", [
        ("h", "Question, data, and method"),
        ("p", "Does RNA-inferred TF activity predict accessibility at a matching TF motif in the same cell, and does it add information beyond TF expression and RNA cell state? This tests the biological information in the activity representation, separately from label-transfer performance. [7]"),
        ("p", "Public 10x granulocyte-sorted PBMC multiome: 2,711 starting barcodes, 2,391 paired QC-passing cells, 1,793 training and 598 held-out cells. Training RNA determines 3,000 genes, scaling, 20 PCs, eight RNA groups, and a global ARACNe network (5,797 edges; 58 TFs with ≥25 targets). Twenty TFs also have eligible exact human JASPAR2024 motifs. There is one library and no donor holdout."),
        ("p", "ATAC outcomes use 49,617 hg38 peaks. Motif matching is fixed before outcome evaluation. The implementation uses the original chromVAR deviation/Z equations with custom GC/accessibility-matched background sampling; it does not reproduce chromVAR's default background sampler. Expectations and backgrounds use training ATAC. An R equation oracle agrees within 5.2 × 10⁻¹⁵. Fixed-alpha ridge models and scalers are fitted on training cells. [7, 9]"),
        ("h", "Main results"),
        ("table", (["Held-out comparison", "Observed result"], [
            ["Activity-only vs TF-expression-only", f"Activity is better for 15/20 TFs; median R² {motif_summary['median_R2_RNA_activity_only']:.3f} vs {motif_summary['median_R2_TF_expression_only']:.3f}. Neither simple model uses ATAC covariates."],
            ["Illustrative FOS prediction", f"Activity-only R² {fos.R2_TF_activity_only:.3f}; FOS-expression-only R² {fos.R2_TF_expression_only:.3f}."],
            ["Add activity to expression + QC + RNA groups", f"Median ΔR² {motif_summary['median_delta_R2_over_expression']:+.6f}; 11/20 positive. Two individual cell-bootstrap intervals exclude zero (CTCF, MEF2C)."],
            ["Also adjust for 20 RNA PCs", f"Median ΔR² {motif_summary['median_delta_R2_over_RNAstate']:+.6f}, effectively zero; 8/20 positive."],
            ["Pairing and motif specificity", "Only FOS passes the within-group residual-pairing diagnostic at BH q<0.05 (q=0.040); median matched-motif percentile versus mismatches is 63.2%."],
        ], [215, 301])),
        ("h", "Interpretation to use in the meeting"),
        ("bullet", "Activity captures pooled cross-assay structure. It has little additional held-out predictive value over the tested RNA-state baselines in this split. The median primary increment, +0.000543 R², is about 0.054 percentage points of total test-outcome variance."),
        ("bullet", "Signed-mode sensitivity and corrected-deviation outcomes do not rescue a broad incremental effect. RNA-group adjustment/shuffling is complete; independently annotated within-cell-type tests are still needed."),
        ("bullet", "Motif accessibility is an indirect readout, affected by TF families and cell state; it does not identify physical occupancy, biochemical activity, or causality. Adjusting for RNA PCs may remove shared biological signal, so the conditional result answers an added-information question."),
        ("bullet", "Limits: one library, 20 eligible TFs, training uncertainty omitted by test-cell bootstraps, individual ΔR² intervals uncorrected across TFs, custom backgrounds, and a public peak set originally called on the full library. Fragment-level TSS enrichment/FRiP and independent doublet calls are unavailable in the embedded matrices."),
    ]))

    pages.append(("Further steps and decisions for the PI", [
        ("p", "The following are proposals, not completed results. Prioritize a focused mechanism check plus independent validation before expanding the number of model variants."),
        ("h", "1. Test whether the classification result reflects depth mismatch"),
        ("bullet", "Keep the existing split and comparisons; add expression LR trained with molecule-depth augmentation or a prespecified mixture of depths. Compare it with signed/positive activity at the same sparse test depths. Select augmentation and tuning policies using training data only. If expression recovers the gap, describe the current result as sensitivity to training/test measurement shift."),
        ("bullet", "Add size- and weight-matched randomized regulons, preserving target-count and relevant gene-detection properties. Compare against true signed networks and simple gene-set aggregation. This can test whether regulatory topology contributes beyond generic aggregation and dimension reduction."),
        ("h", "2. Complete the RNA-thinning / fixed-ATAC experiment from Slack"),
        ("bullet", "Freeze the cell split, ATAC peak set, motif map, ATAC counts/outcomes, and training-derived ATAC expectations/backgrounds. Downsample RNA alone, without replacing cells between depths, using repeated molecule draws and a prespecified depth grid that the paired cells can support."),
        ("bullet", "Primary test: fit the RNA feature map/network and RNA-to-ATAC prediction models at original training depth; apply them unchanged to thinned held-out RNA. Compare TF expression, positive activity, and signed activity against the same fixed motif outcome using held-out R² and Spearman agreement, with paired changes across depth."),
        ("bullet", "Separate sensitivity: thin training RNA and refit its feature map, network, and regression before testing at matched RNA depth. Record network coverage and failures. This distinguishes robustness of a trained representation from feasibility of learning it with sparse RNA."),
        ("bullet", "For RNA-state-adjusted outcomes, freeze the primary nuisance definition at original depth and label the resulting analysis as using full-depth state information. Also report RNA-only models for a sparse-RNA deployment setting. Recomputing noisy groups/PCs at every depth would change the adjustment target as well as the predictor."),
        ("h", "3. Test within cell types and across independent samples"),
        ("bullet", "Obtain defensible cell-type annotations and adequate within-type sample sizes; evaluate residual and predictive associations within types, with pairing shuffles restricted to type and donor. The eight learned RNA groups in the current pilot are not independently validated cell types."),
        ("bullet", "Freeze the pipeline, then hold out complete donors or samples in an independent CITE-seq/multiome dataset. Train preprocessing, networks, and prediction models on training donors only. Summarize by donor; assess uncertainty by donor and prespecify the TF panel and primary comparisons."),
        ("bullet", "Check default R chromVAR backgrounds alongside the current custom backgrounds; expand TF coverage only with documented eligibility. Include per-type errors and success/coverage curves in the final report."),
        ("h", "Decisions to ask the PI to help settle"),
        ("p", "Which summer R configuration is the intended biological reference: positive modes, older mixture-fitted signs, pooled features, or meta-network integration? Is training-only pooled network inference appropriate for this question, or should a frozen external/context-specific network be a separate arm? Which independent donors/datasets and annotations are available? For the course timeline, should the main story stay the controlled classification result, with multiome as a secondary pilot?"),
    ]))

    pages.append(("Likely questions: methods and design", [
        ("qa", ("1. What is new relative to the summer project?", "The audited Python implementation, numerical checks, common-classifier comparisons, training/test-depth regimes, label-budget and dimension controls, failure accounting, and paired RNA-ATAC pilot. VIPER, ARACNe, SingleR, and the original lab workflow are prior methods.")),
        ("qa", ("2. Is Python doing VIPER, or calling R?", "Enrichment, scoring, and annotation run in Python. ARACNe3 is external; R is optional for RDS export. Matching R scores on identical inputs validates those calculations. It does not establish whole-pipeline or Seurat equivalence.")),
        ("qa", ("3. Which VIPER variant produced the robustness result?", "Raw-Spearman signed mode: training TF-target Spearman correlations set continuous modes between -1 and +1. Primary positive mode sets them to +1. Older mixture-fitted TFscore signing is implemented separately and was not the reported sensitivity. Correlation signs do not establish activating/repressing causal edges.")),
        ("qa", ("4. Are the comparisons fair to expression and SingleR?", "LR variants share classifier family, labels, folds, C grid, and test cells. The 169-gene control matches baseline activity dimension. SingleR is an additional baseline using the maintained Python package's classic markers, quantile scoring, and fine-tuning, distinct from the lab's custom correlation rule.")),
        ("qa", ("5. Was test information used in fitting?", "The controlled RNA feature maps, networks, scaling, and tuning exclude test RNA/labels. Label-budget feature maps use all 240 outer-training RNA profiles, including unlabeled RNA in inner validation folds; supervised scalers/CV use permitted labeled folds only. This declared unlabeled-pool design is not fully nested feature learning. Prior exploration of the test cohort still limits confirmation.")),
        ("qa", ("6. Does fewer labels also mean fewer RNA profiles?", "Primary curves shrink labels while retaining 240 training RNA profiles. Strict-data curves shrink both. At 5/10 labels per class, the inherited >50-total-cell metacell rule prevents network training. This configuration threshold is not an intrinsic minimum sample size for VIPER.")),
        ("qa", ("7. What exactly is downsampled?", "Observed integer RNA UMIs are sampled without replacement to exact totals over all human genes, before normalization and projection. Cells remain fixed. This models molecule loss rather than FASTQ/read resequencing. The initial logged-expression masking experiment was a different perturbation.")),
        ("qa", ("8. What do failures, uncertainty, and metrics mean?", "Failed fits return Unassigned and zero effective F1/accuracy, with coverage/success reported and no full-depth fallback. Macro F1 averages classwise F1; average precision and trapezoidal PR-AUC are separate. Paired cell/draw intervals are pointwise and uncorrected across comparisons; they do not provide donor replication.")),
        ("qa", ("9. What did Codex contribute, and how was it checked?", "Codex assisted implementation, benchmarks, and documentation. Checks include R numerical oracles, identical-input comparisons, provenance hashes, exact molecule budgets, test-integrity audits, and executed notebooks. These support software consistency; scientific assumptions and biological interpretation still need expert review.")),
    ]))

    pages.append(("Likely questions: interpretation", [
        ("qa", ("10. Why does expression still win?", "Expression contains useful markers for these broad phenotypes; the 169-feature activity map compresses it and depends on network quality. Small training size, regulon coverage, scaling, and signing could matter. These are candidate explanations, not mechanisms isolated by the current experiments.")),
        ("qa", ("11. Is the sparse-test activity advantage just fewer features?", "Signed activity beats matched expression at several sparse-test depths, including 250 UMIs with an interval above zero. Dimension matching alone does not account for that gap. Randomized-regulon and depth-augmented expression controls are still needed to isolate regulatory information.")),
        ("qa", ("12. Did activity beat SingleR, or improve label efficiency?", "No supported general advantage. SingleR has higher mean F1 at every test-only depth; neither activity variant has a positive paired interval over SingleR. Expression leads clean-test label curves; adding activity does not reduce the tested labels needed for F1 0.90.")),
        ("qa", ("13. Why did the earlier notebook favor SingleViper?", "It held out 70 bulk reference profiles across 14 labels and used externally supplied fixed networks. The later experiments use single-cell RNA, protein-gated labels, and a training-only network. The earlier accuracy-difference interval included zero. Different cohorts and protocols do not establish a contradiction or a replicated benefit.")),
        ("qa", ("14. Does ATAC agreement validate true TF activity?", "It supplies an independent assay outcome, not direct TF occupancy or causality. Shared cell state and motif families can explain pooled agreement. The strong activity-only FOS example and near-zero adjusted increments answer different questions. FOS's BH-significant residual-pairing test is also distinct from an interval for predictive ΔR².")),
        ("qa", ("15. Are within-cell-type and donor tests already done?", "No independent donor test or annotated within-cell-type benchmark is present. Completed controls use eight training-RNA groups, 20 PCs, within-group residual shuffling, and mismatched motifs within one library. Those controls motivate, but do not replace, the next validation.")),
        ("h", "Evidence to open during the meeting"),
        ("small", "Paths are relative to the project root. Sources [3]-[7] are in python/notebooks/ and link to their executed notebooks and saved result tables."),
        ("source", "[1] proposal.pdf — original robustness, label-efficiency, hybrid-feature aims and multiome fallback."),
        ("source", "[2] python/README.md; python/docs/R_SOURCE_AUDIT.md; python/docs/VALIDATION.md — implementation, variants, corrections, and numerical checks."),
        ("source", "[3] README.md in python/notebooks/ — initial SingleViper_vs_SingleR.ipynb design and bulk-profile results."),
        ("source", "[4] UMI_DEPTH_RESULTS.md; [5] REFERENCE_DEPTH_RESULTS.md — molecule thinning and genuine reference retraining."),
        ("source", "[6] PROPOSAL_CLASSIFIER_RESULTS.md; Proposal_expression_activity_combined.ipynb; saved summary_by_condition.csv and paired_macro_F1_advantages.csv — primary classification evidence."),
        ("source", "[7] MULTIOME_MOTIF_RESULTS.md; RNA_TF_activity_vs_ATAC_motifs.ipynb; saved summary.json and metrics_positive__motif_Z.csv — paired-assay evidence."),
        ("source", '[8] <link href="https://bioconductor.org/packages/release/bioc/html/viper.html" color="#245c75">Bioconductor VIPER documentation</link> — inference of protein activity from expression.'),
        ("source", '[9] <link href="https://greenleaflab.github.io/chromVAR/articles/Articles/Deviations.html" color="#245c75">chromVAR deviations documentation</link> — deviation/Z outcomes, backgrounds, and depth dependence.'),
        ("small", "Document checks: all five notebooks have executed code cells without saved errors; 33 source hashes match archived manifests. Values and intervals come from saved tables. Historical test results are quoted; neither the scientific sweeps nor the full test suite was rerun. Source hashes are in pi_meeting_sources.json."),
    ]))
    return pages


def plain(markup):
    markup = re.sub(r'<link href="([^"]+)"[^>]*>(.*?)</link>', r'\2 (\1)', markup)
    return html.unescape(re.sub(r"<[^>]+>", "", markup))


def write_text(pages):
    lines = ["SINGLEVIPER — PI MEETING BRIEF", f"Prepared {PREPARED:%d %B %Y}", ""]
    for i, (title, blocks) in enumerate(pages, 1):
        lines.extend(["=" * 84, f"{i}. {title.upper()}", "=" * 84, ""])
        for kind, data in blocks:
            if kind == "table":
                headers, rows, _ = data
                table = [[h.replace("\n", " ") for h in headers]] + rows
                widths = [max(len(plain(str(row[c]))) for row in table) for c in range(len(headers))]
                if sum(widths) + 3 * (len(headers) - 1) > 100:
                    for row in rows:
                        detail = "; ".join(f"{table[0][j]}: {plain(str(row[j]))}" for j in range(1, len(headers)))
                        lines.extend([textwrap.fill(f"- {plain(str(row[0]))} — {detail}", width=92, subsequent_indent="  "), ""])
                else:
                    for ri, row in enumerate(table):
                        lines.append(" | ".join(plain(str(cell)).ljust(widths[j]) for j, cell in enumerate(row)))
                        if ri == 0:
                            lines.append("-+-".join("-" * n for n in widths))
                lines.append("")
            elif kind == "qa":
                question, answer = data
                lines.extend([question, textwrap.fill(plain(answer), width=92), ""])
            else:
                prefix = "- " if kind == "bullet" else ""
                lines.extend([textwrap.fill(prefix + plain(data), width=92, subsequent_indent="  " if prefix else ""), ""])
    (OUT / f"{STEM}.txt").write_text("\n".join(lines), encoding="utf-8")


def write_pdf(pages):
    fontdir = Path(matplotlib.get_data_path()) / "fonts/ttf"
    for name, file in [("DV", "DejaVuSans.ttf"), ("DV-Bold", "DejaVuSans-Bold.ttf"), ("DV-Oblique", "DejaVuSans-Oblique.ttf")]:
        pdfmetrics.registerFont(TTFont(name, str(fontdir / file)))
    pdfmetrics.registerFontFamily("DV", normal="DV", bold="DV-Bold", italic="DV-Oblique", boldItalic="DV-Bold")
    ink, accent, muted = colors.HexColor("#24323B"), colors.HexColor("#245C75"), colors.HexColor("#5B6872")
    styles = {
        "body": ParagraphStyle("body", fontName="DV", fontSize=9.5, leading=12.5, textColor=ink, spaceAfter=7),
        "title": ParagraphStyle("title", fontName="DV-Bold", fontSize=21, leading=25, textColor=accent, spaceAfter=9),
        "h": ParagraphStyle("h", fontName="DV-Bold", fontSize=11.4, leading=15, textColor=accent, spaceBefore=7, spaceAfter=6, keepWithNext=True),
        "meta": ParagraphStyle("meta", fontName="DV", fontSize=9, leading=12, textColor=muted, spaceAfter=9),
        "small": ParagraphStyle("small", fontName="DV", fontSize=8.0, leading=10.7, textColor=muted, spaceAfter=6),
        "source": ParagraphStyle("source", fontName="DV", fontSize=7.8, leading=10, textColor=ink, spaceAfter=4),
        "bullet": ParagraphStyle("bullet", fontName="DV", fontSize=9.5, leading=12.5, textColor=ink, spaceAfter=6, leftIndent=11, firstLineIndent=-9),
        "callout": ParagraphStyle("callout", fontName="DV", fontSize=10, leading=14, textColor=ink, backColor=colors.HexColor("#F0F5F7"), borderPadding=10, spaceBefore=6, spaceAfter=13),
        "question": ParagraphStyle("question", fontName="DV-Bold", fontSize=9.6, leading=12.7, textColor=accent, spaceAfter=3, keepWithNext=True),
        "table": ParagraphStyle("table", fontName="DV", fontSize=8.2, leading=10.9, textColor=ink),
        "th": ParagraphStyle("th", fontName="DV-Bold", fontSize=8.1, leading=10.8, textColor=colors.white),
    }
    story = []
    for i, (title, blocks) in enumerate(pages):
        if i:
            story.extend([PageBreak(), Paragraph(title, styles["title"])])
        for kind, data in blocks:
            if kind == "table":
                headers, rows, widths = data
                values = [[Paragraph(html.escape(h).replace("\n", "<br/>"), styles["th"]) for h in headers]]
                values.extend([[Paragraph(html.escape(str(cell)), styles["table"]) for cell in row] for row in rows])
                table = Table(values, colWidths=widths, repeatRows=1, hAlign="LEFT")
                table.setStyle(TableStyle([
                    ("BACKGROUND", (0, 0), (-1, 0), accent),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#F0F4F6"), colors.white]),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 8),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                    ("LINEBELOW", (0, -1), (-1, -1), 0.5, colors.HexColor("#D2DEE4")),
                ]))
                story.extend([table, Spacer(1, 7)])
            elif kind == "qa":
                question, answer = data
                story.append(KeepTogether([Paragraph(question, styles["question"]), Paragraph(answer, styles["body"])]))
            elif kind == "bullet":
                story.append(Paragraph("• " + data, styles["bullet"]))
            else:
                story.append(Paragraph(data, styles.get(kind, styles["body"])))

    def page_decoration(canvas, doc):
        canvas.saveState()
        canvas.setFillColor(muted)
        canvas.setFont("DV", 8)
        canvas.drawString(48, 765, "SINGLEVIPER  /  PI MEETING BRIEF")
        canvas.setStrokeColor(colors.HexColor("#CAD7DE"))
        canvas.line(48, 755, 564, 755)
        canvas.line(48, 38, 564, 38)
        canvas.drawString(48, 24, "Prepared 29 November 2026 • Saved project evidence and proposed next steps")
        canvas.drawRightString(564, 24, str(doc.page))
        canvas.restoreState()

    doc = SimpleDocTemplate(str(OUT / f"{STEM}.pdf"), pagesize=letter,
                            leftMargin=48, rightMargin=48, topMargin=50, bottomMargin=50,
                            title="SingleViper — PI Meeting Brief", author="Nate Maretzki",
                            subject="Background, completed work, findings, next steps, and PI questions")
    doc.build(story, onFirstPage=page_decoration, onLaterPages=page_decoration)


def build():
    OUT.mkdir(exist_ok=True)
    summary, intervals, motifs, motif_summary, checks = load_evidence()
    pages = content(summary, intervals, motifs, motif_summary)
    write_text(pages)
    write_pdf(pages)
    reader = PdfReader(OUT / f"{STEM}.pdf")
    print("PDF pages:", len(reader.pages))
    for i, page in enumerate(reader.pages, 1):
        text = page.extract_text()
        print(i, len(text.split()), text.splitlines()[1:3])
    sources = [
        ROOT / "proposal.pdf", ROOT / "python/README.md",
        ROOT / "python/docs/R_SOURCE_AUDIT.md", ROOT / "python/docs/VALIDATION.md",
        NB / "README.md", NB / "UMI_DEPTH_RESULTS.md", NB / "REFERENCE_DEPTH_RESULTS.md",
        NB / "PROPOSAL_CLASSIFIER_RESULTS.md", NB / "MULTIOME_MOTIF_RESULTS.md",
        NB / "Proposal_expression_activity_combined_results/summary_by_condition.csv",
        NB / "Proposal_expression_activity_combined_results/paired_macro_F1_advantages.csv",
        NB / "Proposal_expression_activity_combined_results/run_manifest.json",
        NB / "Proposal_expression_activity_combined_results/data_and_code_manifest.json",
        NB / "RNA_TF_activity_vs_ATAC_motifs_results/summary.json",
        NB / "RNA_TF_activity_vs_ATAC_motifs_results/metrics_positive__motif_Z.csv",
        NB / "RNA_TF_activity_vs_ATAC_motifs_results/data_manifest.json",
    ]
    manifest = {
        "prepared": PREPARED.isoformat(), "purpose": "Meeting preparation; saved-evidence synthesis only",
        "pdf_pages": len(reader.pages), "audits": checks,
        "sources": [{"path": str(p.relative_to(ROOT)), "sha256": sha256(p)} for p in sources],
        "web_background_sources": [
            "https://bioconductor.org/packages/release/bioc/html/viper.html",
            "https://greenleaflab.github.io/chromVAR/articles/Articles/Deviations.html",
        ],
        "scientific_experiments_rerun": False, "full_test_suite_rerun": False,
    }
    (OUT / "pi_meeting_sources.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("Wrote", OUT / f"{STEM}.pdf", "and", OUT / f"{STEM}.txt")


if __name__ == "__main__":
    build()
