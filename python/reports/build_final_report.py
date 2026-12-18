"""Build the ML4FG final manuscript from saved, unchanged experiment outputs.

No classifier or network is refitted. Figures use archived tables and descriptive
contrasts of frozen activity profiles. The PDF has five main-text pages, followed
by references and appendices.
The same manuscript also produces editable Word and LaTeX versions.

Run with NumPy, pandas, matplotlib, reportlab, pypdf, and python-docx installed.
"""
from pathlib import Path
import hashlib
import html
import json
import re
import zipfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.ticker import NullFormatter
from reportlab.platypus import BaseDocTemplate, PageTemplate, Frame, Paragraph, PageBreak, Flowable, Table, TableStyle
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from pypdf import PdfReader, PdfWriter, Transformation
from docx import Document
from docx.shared import Inches, Pt
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT = Path(__file__).resolve().parents[2]
NB = ROOT / "python/notebooks"
PRIMARY = NB / "Proposal_expression_activity_combined_results"
MULTI = NB / "RNA_TF_activity_vs_ATAC_motifs_results"
OUT = ROOT / "reports/final_report"
ASSETS = OUT / "figures"
STEM = "ML4FG_Final_Report"
TITLE = "Evaluating Depth Robustness and Label Efficiency of VIPER-Based Single-Cell Classifiers"
AUTHOR = "Nate Maretzki (nlm2166)"
WIDTH = 504
PALETTE = {"Expression LR": "#157F88", "Expression matched LR": "#729C9E",
           "Activity LR": "#7560AF", "Activity signed LR": "#B74F82",
           "Combined LR": "#C4752F", "SingleR": "#202B35",
           "Combined signed LR": "#D29C74", "SingleViper correlation": "#8C8F98"}
SHORT = {"Expression LR": "Full expression", "Expression matched LR": "Dimension-matched expression",
         "Activity LR": "Positive activity", "Activity signed LR": "Signed activity",
         "Combined LR": "Combined (positive)", "SingleR": "SingleR",
         "Combined signed LR": "Combined (signed)", "SingleViper correlation": "Activity correlation"}
CLASSES = ["B", "CD4 T", "CD8 T", "Monocyte"]
CLASS_COLORS = ["#8764AD", "#168A88", "#427AC0", "#C77A3C"]


def save_figure(fig, name):
    for ext in ["pdf", "svg", "png"]:
        fig.savefig(ASSETS / f"{name}.{ext}", dpi=300, facecolor="white")
    plt.close(fig)


def figures():
    ASSETS.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.titlesize": 10.5, "axes.labelsize": 10,
                         "xtick.labelsize": 9, "ytick.labelsize": 9.5,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "svg.fonttype": "none"})
    fig, ax = plt.subplots(figsize=(7, 1.35))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    def box(x, y, w, h, label, fc="#F0F5F7"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=.006,rounding_size=.02",
                                   edgecolor="#586F80", facecolor=fc, linewidth=.85))
        ax.text(x+w/2, y+h/2, label, ha="center", va="center", fontsize=9.5)
    def arrow(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>",
                                     mutation_scale=11, color="#425A6C", linewidth=1))
    box(.01, .49, .21, .40, "Paired RNA + protein\n360 selected cells")
    box(.29, .49, .23, .40, "240 training cells\nFit RNA maps + network")
    box(.59, .49, .40, .40, "Expression / activity / combined\nSame logistic regression", "#F4F0F8")
    arrow(.225, .69, .28, .69)
    arrow(.525, .69, .58, .69)
    box(.01, .06, .21, .28, "120 held-out cells", "#FAF1E8")
    box(.29, .06, .70, .28, "Paired depth draws + label budgets → F1, recall, precision–recall", "#FAF1E8")
    arrow(.225, .20, .28, .20)
    arrow(.79, .48, .79, .35)
    fig.subplots_adjust(left=.01, right=.99, top=.98, bottom=.02)
    save_figure(fig, "01_overview")

    meta = pd.read_csv(PRIMARY / "cohort.csv", index_col=0)
    coords = pd.read_csv(ROOT / "reports/assets/interim_PCA_coordinates.csv", index_col=0)
    eda = json.loads((ROOT / "reports/assets/interim_EDA_manifest.json").read_text())
    fig, axes = plt.subplots(1, 3, figsize=(7, 2.05), gridspec_kw={"width_ratios": [1.2, .8, 1.1]})
    for label, color in zip(CLASSES, CLASS_COLORS):
        d = coords[coords.label == label]
        axes[0].scatter(d.PC1, d.PC2, s=5.5, color=color, alpha=.65, label=label)
    axes[0].set(title="A  RNA structure", xlabel=f"PC1 ({eda['PCA_variance_explained'][0]:.0%})",
                ylabel=f"PC2 ({eda['PCA_variance_explained'][1]:.0%})")
    axes[1].bar(range(4), [90]*4, color=CLASS_COLORS, width=.65)
    axes[1].set(title="B  Cell counts", ylabel="Cells", ylim=(0, 108), xticks=[])
    for i in range(4): axes[1].text(i, 93, "90", ha="center", fontsize=8.5)
    for split, label, color in [("reference", "Train", "#476E9C"), ("query", "Test", "#BD713A")]:
        axes[2].hist(meta.loc[meta.split == split, "human_umi"], bins=np.linspace(2000, 8100, 17),
                     histtype="step", linewidth=1.4, color=color, label=label)
    axes[2].set(title="C  Original depth", xlabel="Human RNA UMIs / cell", ylabel="Cells")
    axes[2].set_xticks([2000, 5000, 8000], labels=["2,000", "5,000", "8,000"])
    axes[2].legend(frameon=False, fontsize=8.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=8.6, bbox_to_anchor=(.5, -.01))
    fig.subplots_adjust(left=.105, right=.985, bottom=.35, top=.84, wspace=.65)
    save_figure(fig, "A1_cohort")

    summary = pd.read_csv(PRIMARY / "summary_by_condition.csv")
    methods = ["Expression LR", "SingleR", "Combined LR", "Activity LR", "Activity signed LR"]
    order = ["Expression LR", "Combined LR", "SingleR", "Combined signed LR", "Expression matched LR",
             "Activity LR", "Activity signed LR", "SingleViper correlation"]
    base = summary[summary.experiment == "baseline"].set_index("method").loc[order]
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.90), gridspec_kw={"width_ratios": [1.1, 1]})
    positions = np.arange(8, dtype=float)
    positions[4:] += .35
    positions[5:] += .35
    # A multiline feature-control name needs a little extra row spacing.
    axes[0].barh(positions, base.macro_f1_mean, color=[PALETTE[m] for m in order], height=.60)
    bar_names = [SHORT[m].replace("Dimension-matched expression", "Dimension-matched\nexpression") for m in order]
    axes[0].set(yticks=positions, yticklabels=bar_names, xlim=(0, 1.10),
                xlabel="Macro-F1", title="A  Original training and test counts")
    axes[0].tick_params(axis="y", labelsize=8.3)
    axes[0].invert_yaxis()
    axes[0].set_xticks([0, .5, 1.0])
    for position, value in zip(positions, base.macro_f1_mean):
        axes[0].text(value+.012, position, f"{value:.3f}", va="center", fontsize=8.6)
    for method in methods:
        d = summary[(summary.experiment == "label_efficiency") & (summary.method == method)].sort_values("n_labels_per_class")
        x, y, sd = d.n_labels_per_class.to_numpy(), d.macro_f1_mean.to_numpy(), d.macro_f1_sd.fillna(0).to_numpy()
        axes[1].plot(x, y, color=PALETTE[method], marker="o", ms=3, lw=1.5,
                     ls="--" if "signed" in method else "-", label=SHORT[method])
        axes[1].fill_between(x, y-sd, y+sd, color=PALETTE[method], alpha=.08)
    axes[1].axhline(.9, color="#AAAAAA", lw=.8, ls=":")
    axes[1].set(title="B  Label efficiency", xlabel="Labeled training cells / class",
                ylabel="Mean macro-F1", xscale="log", ylim=(.65, 1.005))
    axes[1].set_xticks([5, 10, 20, 40, 60], labels=[5, 10, 20, 40, 60])
    axes[1].xaxis.set_minor_formatter(NullFormatter())
    axes[1].grid(axis="y", alpha=.15)
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=8.4, bbox_to_anchor=(.55, -.005))
    fig.subplots_adjust(left=.23, right=.985, bottom=.38, top=.88, wspace=.82)
    save_figure(fig, "04_original_and_labels")

    methods = ["Expression LR", "Expression matched LR", "Activity LR", "Activity signed LR", "SingleR"]
    fig = plt.figure(figsize=(7, 3.55))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.6, .85], hspace=.88)
    axes = [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])]
    recall_ax = fig.add_subplot(grid[1, :])
    for ax, experiment, title in zip(axes, ["query_depth", "matched_depth"],
            ["A  Original training, thinned test RNA", "B  Training and test thinned equally"]):
        for method in methods:
            d = summary[(summary.experiment == experiment) & (summary.method == method)].sort_values("depth")
            x, y, sd = d.depth.to_numpy(), d.macro_f1_mean.to_numpy(), d.macro_f1_sd.fillna(0).to_numpy()
            # Plot successful estimates. Failed activity fits are explicit crosses at zero.
            good = d.fit_success_rate.to_numpy() == 1
            yp = np.where(good, y, np.nan)
            ax.plot(x, yp, color=PALETTE[method], lw=1.5, marker="o", ms=3,
                    ls="--" if "signed" in method else "-", label=SHORT[method])
            ax.fill_between(x, np.where(good, np.maximum(0, y-sd), np.nan),
                            np.where(good, np.minimum(1, y+sd), np.nan), color=PALETTE[method], alpha=.07)
            if (~good).any():
                ax.scatter(x[~good], y[~good], marker="x", color=PALETTE[method], s=28, zorder=5)
        ax.set(title=title, xlabel="Exact RNA UMIs / cell", ylabel="Mean macro-F1", xscale="log", ylim=(-.04, 1.01))
        ax.set_xticks([2000, 500, 100, 20], labels=["2,000", "500", "100", "20"])
        ax.invert_xaxis()
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.grid(axis="y", alpha=.15)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=8.3, bbox_to_anchor=(.53, -.005))
    per_class = pd.read_csv(PRIMARY / "per_class_metrics.csv")
    pc = per_class[(per_class.experiment == "query_depth") & (per_class.depth == 250)]
    recalls = pc.groupby(["method", "class"]).recall.mean()
    xx = np.arange(4)
    for j, method in enumerate(["Expression LR", "Activity signed LR"]):
        vals = np.array([recalls.loc[(method, label)] for label in CLASSES])
        recall_ax.bar(xx + (j-.5)*.32, vals, width=.32, color=PALETTE[method])
    recall_ax.set(xticks=xx, xticklabels=CLASSES, ylim=(0, 1.08), yticks=[0, .5, 1],
                  ylabel="Mean recall", title="C  Lineage retention at 250 test UMIs")
    recall_ax.grid(axis="y", alpha=.15)
    fig.subplots_adjust(left=.09, right=.985, bottom=.29, top=.90, wspace=.32)
    save_figure(fig, "03_depth_and_recall")

    metrics = pd.read_csv(MULTI / "metrics_positive__motif_Z.csv").sort_values("tf")
    fig, axes = plt.subplots(1, 2, figsize=(7, 1.80), gridspec_kw={"width_ratios": [1.0, 1.25]})
    axes[0].scatter(metrics.R2_TF_expression_only, metrics.R2_TF_activity_only, s=19,
                    color=PALETTE["Activity LR"], alpha=.8, edgecolor="white", linewidth=.4)
    axes[0].plot([-.05, .8], [-.05, .8], color="#8A8A8A", lw=.9, ls=":")
    axes[0].set(xlim=(-.05, .8), ylim=(-.05, .8), title="A  RNA-only motif prediction",
                xlabel="TF-expression-only test R²", ylabel="Activity-only test R²")
    axes[0].text(.03, .95, "Activity higher for 15/20 TFs", transform=axes[0].transAxes,
                 va="top", fontsize=8.5)
    rng = np.random.default_rng(42)
    for i, col in enumerate(["delta_R2_over_expression", "delta_R2_over_RNAstate"]):
        values = metrics[col].to_numpy()
        axes[1].scatter(i+rng.uniform(-.13, .13, len(values)), values, s=16,
                        color=[PALETTE["Activity LR"], PALETTE["Expression LR"]][i], alpha=.65)
        axes[1].plot([i-.24, i+.24], [np.median(values)]*2, color="#202B35", lw=2)
    axes[1].axhline(0, color="#888888", lw=.8, ls=":")
    axes[1].set(title="B  Increment beyond RNA state", ylabel="Added test R²",
                xticks=[0, 1], xticklabels=["Expression + QC\n+ RNA groups", "Same controls\n+ 20 RNA PCs"], xlim=(-.5, 1.5))
    axes[1].ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
    fig.subplots_adjust(left=.09, right=.985, bottom=.30, top=.82, wspace=.49)
    save_figure(fig, "C1_multiome")
    reviewed_figures()


def reviewed_figures():
    """New explanatory and descriptive figures; no fitted analysis is rerun."""
    fig, ax = plt.subplots(figsize=(7, 1.13))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    for x, w, title in [(.01, .28, "A  Example target ranks"), (.35, .28, "B  Positive activity"), (.69, .30, "C  Signed activity")]:
        ax.text(x, .93, title, fontsize=10.2, weight="bold", va="top")
    ax.text(.02, .58, "G1: high", fontsize=9.6)
    ax.text(.02, .22, "G2: low", fontsize=9.6)
    ax.barh([.61, .25], [.10, .035], left=.17, height=.13, color=["#8A9BA8", "#B8C2CC"])
    ax.text(.35, .58, "mode +1  →  raises score", fontsize=9.5)
    ax.text(.35, .22, "mode +1  →  lowers score", fontsize=9.5)
    ax.text(.69, .58, "correlation > 0  →  raises score", fontsize=9.5)
    ax.text(.69, .22, "correlation < 0  →  raises score", fontsize=9.5)
    for x in [.315, .655]:
        ax.axvline(x, ymin=.12, ymax=.93, color="#CBD4DC", lw=.8)
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    save_figure(fig, "02_activity_modes")

    evidence = OUT / "evidence"
    d = pd.read_csv(evidence / "reviewed_lineage_contrasts.csv")
    d = d[(d.contrast == "B_vs_other") & d.regulator.isin(["SPIB", "MEF2C", "IRF8"])]
    cells = pd.read_csv(evidence / "reviewed_activity_per_cell.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7, 1.98), gridspec_kw={"width_ratios": [1.02, 1]})
    methods = [("positive", "Positive activity", PALETTE["Activity LR"]),
               ("spearman", "Signed activity", PALETTE["Activity signed LR"])]
    xs = np.arange(3)
    for j, (mode, name, color) in enumerate(methods):
        values = []
        for i, tf in enumerate(["SPIB", "MEF2C", "IRF8"]):
            v = d[(d.regulator == tf) & (d['mode'] == mode)].contrast_retained.to_numpy()*100
            values.append(v.mean())
            axes[0].scatter(i + (j-.5)*.34 + np.linspace(-.07,.07,len(v)), v,
                            color=color, edgecolor="white", linewidth=.3, s=13, zorder=4)
        axes[0].bar(xs+(j-.5)*.34, values, width=.31, color=color, alpha=.46, label=name)
    axes[0].axhline(100, color="#B7BFC6", ls=":", lw=.8)
    axes[0].set(title="A  B-cell contrast retained", xticks=xs, xticklabels=["SPIB", "MEF2C", "IRF8"],
                ylabel="Retained contrast (%)", ylim=(0, 112), yticks=[0,50,100])
    for pos, (mode, label) in enumerate([("positive","CD4 T"),("positive","CD8 T"),
                                         ("spearman","CD4 T"),("spearman","CD8 T")]):
        v = cells[(cells.regulator == "TCF7") & (cells['mode'] == mode) & (cells.label == label)].activity_training_Z.to_numpy()
        assert len(v) == 30
        color = methods[0 if mode == "positive" else 1][2]
        box = axes[1].boxplot([v], positions=[pos], widths=.52, patch_artist=True, showfliers=False,
                    medianprops={"color":"#202B35", "linewidth":1.2},
                    boxprops={"facecolor":color, "alpha":.28, "edgecolor":color},
                    whiskerprops={"color":color}, capprops={"color":color})
        jitter = np.random.default_rng(42+pos).uniform(-.16,.16,len(v))
        axes[1].scatter(pos+jitter, v, color=color, s=7, alpha=.65, linewidth=0)
    axes[1].axhline(0, color="#C5CBD2", lw=.7, ls=":")
    axes[1].set(title="B  TCF7: CD4/CD8 overlap", ylabel="Activity (training SD)",
                xticks=[0,1,2,3], xticklabels=["Positive\nCD4", "Positive\nCD8", "Signed\nCD4", "Signed\nCD8"])
    axes[1].tick_params(axis="x", labelsize=8.7)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=9,
               bbox_to_anchor=(.51,-.01))
    fig.subplots_adjust(left=.085, right=.985, top=.84, bottom=.35, wspace=.47)
    save_figure(fig, "05_lineage_evidence")

    confusion = pd.read_csv(evidence / "reviewed_confusion_250.csv")
    fig, axes = plt.subplots(1, 3, figsize=(7, 2.25))
    for ax, method, title in zip(axes,["Expression LR","Activity signed LR","SingleR"],
                                 ["Full expression","Signed activity","SingleR"]):
        mat = confusion[confusion.method == method].pivot(index="truth", columns="prediction",values="fraction").reindex(index=CLASSES,columns=CLASSES)
        # A four-by-four vector mesh keeps even the supplementary heatmap
        # resolution-independent in the compiled PDF.
        ax.pcolormesh(np.arange(5)-.5, np.arange(5)-.5, mat.to_numpy(),
                      cmap="Blues", vmin=0, vmax=1, shading="flat", rasterized=False)
        ax.set_aspect("equal")
        ax.set_xlim(-.5, 3.5); ax.set_ylim(3.5, -.5)
        for i in range(4):
            for j in range(4):
                value = mat.iloc[i,j]
                ax.text(j,i,f"{100*value:.0f}",ha="center",va="center",fontsize=8.5,
                        color="white" if value>.5 else "#202B35")
        ax.set(xticks=range(4),xticklabels=["B","CD4","CD8","Mono"],yticks=range(4),
               yticklabels=CLASSES if ax is axes[0] else [""]*4,title=title,xlabel="Predicted class")
        ax.tick_params(axis="both",labelsize=8.5)
    axes[0].set_ylabel("True class")
    fig.subplots_adjust(left=.14,right=.985,top=.83,bottom=.24,wspace=.24)
    save_figure(fig, "B1_confusions")


def content():
    """Read the editable canonical manuscript, shared by PDF, Word, and LaTeX."""
    return json.loads((OUT / "manuscript_source.json").read_text())


def strip_markup(s):
    return html.unescape(re.sub(r"<[^>]+>", "", s))


def baseline_table():
    summary = pd.read_csv(PRIMARY / "summary_by_condition.csv")
    order = ["Expression LR", "Expression matched LR", "Activity LR", "Activity signed LR",
             "Combined LR", "Combined signed LR", "SingleR", "SingleViper correlation"]
    d = summary[summary.experiment == "baseline"].set_index("method").loc[order]
    return [["Representation / method", "F1", "Accuracy", "AP", "PR-AUC"]] + [
        [SHORT[m].replace("\n", " ")] + [f"{r[k]:.3f}" for k in ["macro_f1_mean", "accuracy_mean", "macro_ap_mean", "macro_pr_auc_mean"]]
        for m, r in d.iterrows()]


def build_pdf(pages):
    font_dir = Path("/System/Library/Fonts/Supplemental")
    font_files = [("ReportTimes", "Times New Roman.ttf"),
                           ("ReportTimes-Bold", "Times New Roman Bold.ttf"),
                           ("ReportTimes-Italic", "Times New Roman Italic.ttf"),
                           ("ReportTimes-BoldItalic", "Times New Roman Bold Italic.ttf")]
    if not (font_dir / "Times New Roman.ttf").exists():
        font_dir = Path(matplotlib.get_data_path()) / "fonts/ttf"
        font_files = [("ReportTimes", "STIXGeneral.ttf"),
                      ("ReportTimes-Bold", "STIXGeneralBol.ttf"),
                      ("ReportTimes-Italic", "STIXGeneralItalic.ttf"),
                      ("ReportTimes-BoldItalic", "STIXGeneralBolIta.ttf")]
    for name, filename in font_files:
        pdfmetrics.registerFont(TTFont(name, str(font_dir / filename)))
    pdfmetrics.registerFontFamily("ReportTimes", normal="ReportTimes", bold="ReportTimes-Bold",
                                  italic="ReportTimes-Italic", boldItalic="ReportTimes-BoldItalic")
    body = ParagraphStyle("body", fontName="ReportTimes", fontSize=11, leading=13, spaceAfter=5)
    styles = {"body": body,
              "title": ParagraphStyle("title", parent=body, fontName="ReportTimes-Bold", fontSize=17,
                                       leading=18.3, spaceAfter=6),
              "author": ParagraphStyle("author", parent=body, spaceAfter=7),
              "heading": ParagraphStyle("heading", parent=body, fontName="ReportTimes-Bold", fontSize=12,
                                         leading=14, spaceBefore=3, spaceAfter=5, keepWithNext=True),
              "subheading": ParagraphStyle("subheading", parent=body, fontName="ReportTimes-Bold",
                                            spaceBefore=3, spaceAfter=5, keepWithNext=True),
              "caption": ParagraphStyle("caption", parent=body, leading=12.2, spaceBefore=2, spaceAfter=7),
              "reference": ParagraphStyle("reference", parent=body, spaceAfter=8)}
    placements = []
    page_starts = []
    class PageMarker(Flowable):
        width = height = 0
        def __init__(self, intended):
            super().__init__()
            self.intended = intended
        def draw(self): page_starts.append((self.intended, self.canv.getPageNumber()))
    class VectorFigure(Flowable):
        def __init__(self, name):
            super().__init__()
            self.name = name
            page = PdfReader(ASSETS / f"{name}.pdf").pages[0]
            self.width = WIDTH
            self.height = WIDTH * float(page.mediabox.height) / float(page.mediabox.width)
        def draw(self):
            x, y = self.canv.absolutePosition(0, 0)
            placements.append((self.canv.getPageNumber()-1, x, y, self.width, self.name))
    story = []
    for i, blocks in enumerate(pages):
        if i: story.append(PageBreak())
        story.append(PageMarker(i+1))
        for kind, text in blocks:
            if kind == "figure": story.append(VectorFigure(text))
            elif kind == "table":
                rows = baseline_table()
                t = Table(rows, colWidths=[210, 60, 78, 66, 90], rowHeights=18)
                t.setStyle(TableStyle([
                    ("FONTNAME", (0, 0), (-1, -1), "ReportTimes"),
                    ("FONTNAME", (0, 0), (-1, 0), "ReportTimes-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 11),
                    ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
                    ("LINEBELOW", (0, 0), (-1, 0), .6, colors.black),
                    ("LINEBELOW", (0, -1), (-1, -1), .4, colors.black),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F4F6F7")]),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
                story.append(t)
            else:
                # Explicit styling keeps link targets visible in PDF viewers
                # that do not otherwise distinguish clickable text.
                linked_text = re.sub(
                    r'<link href="([^"]+)">(.*?)</link>',
                    lambda m: f'<link href="{m.group(1)}" color="#1155CC"><u>{m.group(2)}</u></link>',
                    text,
                )
                story.append(Paragraph(linked_text, styles[kind]))
    temp = OUT / "_layout.pdf"
    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("ReportTimes", 9)
        canvas.setFillColor(colors.HexColor("#59616A"))
        canvas.drawString(54, 25, "ML4FG | Nate Maretzki | Final report")
        canvas.drawRightString(558, 25, str(doc.page))
        canvas.restoreState()
    doc = BaseDocTemplate(str(temp), pagesize=letter, leftMargin=54, rightMargin=54,
                           topMargin=54, bottomMargin=54, title=TITLE, author=AUTHOR)
    frame = Frame(54, 54, 504, 684, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    doc.addPageTemplates(PageTemplate(id="paper", frames=[frame], onPage=footer))
    doc.build(story)
    reader = PdfReader(temp)
    if page_starts != [(i, i) for i in range(1, len(pages)+1)] or len(reader.pages) != len(pages):
        raise RuntimeError(f"Manuscript overflow: {len(reader.pages)} pages. Section starts: {page_starts}")
    writer = PdfWriter(clone_from=reader)
    for index, x, y, width, name in placements:
        figure = PdfReader(ASSETS / f"{name}.pdf").pages[0]
        factor = width / float(figure.mediabox.width)
        writer.pages[index].merge_transformed_page(figure, Transformation().scale(factor).translate(x, y))
    writer.add_metadata({"/Title": TITLE, "/Author": AUTHOR,
                         "/Subject": "Five main-text pages, references, and appendix. Saved experimental evidence."})
    with (OUT / f"{STEM}.pdf").open("wb") as f: writer.write(f)
    temp.unlink()


def add_word_runs(p, markup):
    # Word preserves semantic emphasis and links, with editable body text.
    parts = re.split(r'(<b>|</b>|<i>|</i>|<super>|</super>|<link href="[^"]+">|</link>)', markup)
    bold = italic = superscript = False
    link = None
    for part in parts:
        if part == "<b>": bold = True
        elif part == "</b>": bold = False
        elif part == "<i>": italic = True
        elif part == "</i>": italic = False
        elif part == "<super>": superscript = True
        elif part == "</super>": superscript = False
        elif part.startswith('<link href="'): link = part.split('"')[1]
        elif part == "</link>": link = None
        elif part:
            text = html.unescape(part)
            if link:
                from docx.opc.constants import RELATIONSHIP_TYPE as RT
                rid = p.part.relate_to(link, RT.HYPERLINK, is_external=True)
                h = OxmlElement("w:hyperlink")
                h.set(qn("r:id"), rid)
                r = OxmlElement("w:r")
                props = OxmlElement("w:rPr")
                color = OxmlElement("w:color"); color.set(qn("w:val"), "1155CC"); props.append(color)
                underline = OxmlElement("w:u"); underline.set(qn("w:val"), "single"); props.append(underline)
                r.append(props)
                t = OxmlElement("w:t"); t.text = text; r.append(t); h.append(r); p._p.append(h)
            else:
                run = p.add_run(text); run.bold = bold; run.italic = italic
                run.font.superscript = superscript


def build_word(pages):
    doc = Document()
    section = doc.sections[0]
    section.page_width = Inches(8.5); section.page_height = Inches(11)
    section.left_margin = section.right_margin = Inches(.75)
    section.top_margin = section.bottom_margin = Inches(.75)
    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"; style.font.size = Pt(11)
    style.paragraph_format.line_spacing = Pt(13)
    style.paragraph_format.space_after = Pt(5)
    style.paragraph_format.widow_control = False
    footer = section.footer.paragraphs[0]
    footer.add_run("ML4FG | Nate Maretzki | Final report    ")
    field = OxmlElement("w:fldSimple"); field.set(qn("w:instr"), "PAGE"); footer._p.append(field)
    for run in footer.runs: run.font.size = Pt(9)
    for i, blocks in enumerate(pages):
        if i: doc.add_page_break()
        for kind, text in blocks:
            if kind == "table":
                rows = baseline_table()
                table = doc.add_table(rows=1, cols=5)
                table.style = "Light Shading Accent 1"
                for j, value in enumerate(rows[0]): table.rows[0].cells[j].text = value
                for row in rows[1:]:
                    cells = table.add_row().cells
                    for j, value in enumerate(row): cells[j].text = value
                for row in table.rows:
                    for cell in row.cells:
                        for p in cell.paragraphs:
                            p.paragraph_format.space_after = Pt(0)
                continue
            p = doc.add_paragraph()
            if kind == "figure":
                p.paragraph_format.space_after = Pt(0)
                p.add_run().add_picture(str(ASSETS / f"{text}.png"), width=Inches(7))
                continue
            if kind in ["heading", "subheading"]:
                p.paragraph_format.keep_with_next = True
                p.paragraph_format.space_before = Pt(3)
                add_word_runs(p, "<b>"+text+"</b>")
                if kind == "heading":
                    for r in p.runs: r.font.size = Pt(12)
            elif kind == "title":
                add_word_runs(p, "<b>"+text+"</b>")
                p.paragraph_format.line_spacing = Pt(18.3)
                for r in p.runs: r.font.size = Pt(17)
            else: add_word_runs(p, text)
    doc.core_properties.title = TITLE; doc.core_properties.author = AUTHOR
    doc.save(OUT / f"{STEM}.docx")


def tex_text(text):
    # Escape prose first, then translate the small, explicitly supported markup.
    links = []
    def link_sub(m):
        links.append((m.group(1), m.group(2)))
        return f"ZZLINK{len(links)-1}ZZ"
    text = re.sub(r'<link href="([^"]+)">(.*?)</link>', link_sub, text)
    text = html.unescape(text)
    mapping = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
               "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    text = "".join(mapping.get(c, c) for c in text)
    for tag, command in [("b", "textbf"), ("i", "textit"), ("super", "textsuperscript")]:
        text = text.replace(f"<{tag}>", "\\"+command+"{").replace(f"</{tag}>", "}")
    text = text.replace("−", "-").replace("×", r"\ensuremath{\times}")
    for char, replacement in {"Φ": r"\ensuremath{\Phi}", "Σ": r"\ensuremath{\Sigma}",
                              "²": r"\textsuperscript{2}", "≥": r"\ensuremath{\geq}",
                              "≤": r"\ensuremath{\leq}"}.items():
        text = text.replace(char, replacement)
    for i, (url, label) in enumerate(links):
        text = text.replace(f"ZZLINK{i}ZZ", r"\href{"+url+"}{"+tex_text(label)+"}")
    return text


def build_tex(pages):
    lines = [r"\documentclass[11pt,letterpaper]{article}",
             r"\usepackage[T1]{fontenc}", r"\usepackage[utf8]{inputenc}",
             r"\usepackage{newtxtext,newtxmath}",
             r"\usepackage[margin=.75in]{geometry}",
             r"\usepackage{graphicx,booktabs,hyperref,fancyhdr}",
             r"\hypersetup{colorlinks=true,urlcolor=blue}",
             r"\setlength{\parindent}{0pt}", r"\setlength{\parskip}{5pt}",
             r"\setlength{\emergencystretch}{2em}",
             r"\pagestyle{fancy}\fancyhf{}\renewcommand{\headrulewidth}{0pt}",
             r"\fancyfoot[L]{\small ML4FG | Nate Maretzki | Final report}\fancyfoot[R]{\small\thepage}",
             r"\begin{document}", r"\fontsize{11}{13}\selectfont"]
    for i, blocks in enumerate(pages):
        if i: lines.append(r"\clearpage")
        lines.append(f"% Manuscript page {i+1}; PDF pagination is verified by the supplied build script.")
        for kind, text in blocks:
            if kind == "figure":
                lines.append(r"\noindent\includegraphics[width=\linewidth]{figures/"+text+".pdf}")
            elif kind == "table":
                rows = baseline_table()
                lines += [r"{\centering", r"\begin{tabular}{lrrrr}\toprule",
                          " & ".join(map(tex_text, rows[0])) + r"\\\midrule"]
                lines += [" & ".join(map(tex_text, row)) + r"\\" for row in rows[1:]]
                lines += [r"\bottomrule\end{tabular}\par}"]
            elif kind == "title": lines.append(r"{\fontsize{17}{18.3}\selectfont\bfseries "+tex_text(text)+r"\par}")
            elif kind == "heading": lines.append(r"\vspace{3pt}{\fontsize{12}{14}\selectfont\bfseries "+tex_text(text)+r"\par}\nopagebreak")
            elif kind == "subheading": lines.append(r"\vspace{3pt}\textbf{"+tex_text(text)+r"}\par\nopagebreak")
            else: lines.append(tex_text(text)+"\n")
    lines.append(r"\end{document}")
    (OUT / f"{STEM}.tex").write_text("\n".join(lines)+"\n")
    with zipfile.ZipFile(OUT / "ML4FG_Final_Report_Overleaf.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.write(OUT / f"{STEM}.tex", f"{STEM}.tex")
        used = {text for page in pages for kind, text in page if kind == "figure"}
        for name in sorted(used): z.write(ASSETS / f"{name}.pdf", f"figures/{name}.pdf")


def release_archives():
    from prepare_reproducibility_release import prepare
    prepare()


def verify_facts():
    """Check the report's numerical claims against saved primary evidence."""
    d = pd.read_csv(PRIMARY / "summary_by_condition.csv")
    expected = [("baseline", 0, "Expression LR", .9580485319996296),
                ("baseline", 0, "Activity LR", .8655960366277937),
                ("query_depth", 250, "Activity signed LR", .7562936366964326),
                ("matched_depth", 250, "Expression LR", .7984906074220657)]
    for experiment, depth, method, value in expected:
        row = d[(d.experiment == experiment) & (d.depth == depth) & (d.method == method)]
        assert len(row) == 1 and np.isclose(row.iloc[0].macro_f1_mean, value)
    paired = pd.read_csv(PRIMARY / "paired_macro_F1_advantages.csv")
    row = paired[(paired.experiment == "query_depth") & (paired.depth == 250) &
                 (paired.candidate == "Activity signed LR") & (paired.baseline == "Expression LR")].iloc[0]
    assert round(row.CI_low, 3) == .253 and round(row.CI_high, 3) == .389
    pivot = d[d.experiment == "matched_depth"].pivot(index="depth", columns="method", values="macro_f1_mean")
    assert (pivot.idxmax(axis=1) == "Expression LR").all()
    pivot = d[d.experiment == "query_depth"].pivot(index="depth", columns="method", values="macro_f1_mean")
    assert (pivot.idxmax(axis=1) == "SingleR").all()
    m = pd.read_csv(MULTI / "metrics_positive__motif_Z.csv")
    assert int((m.R2_TF_activity_only > m.R2_TF_expression_only).sum()) == 15
    assert np.isclose(m.delta_R2_over_expression.median(), .0005431247481959749)
    assert np.isclose(m.delta_R2_over_RNAstate.median(), -3.9312119878431596e-5)


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    verify_facts()
    figures()
    pages = content()
    build_pdf(pages)
    build_word(pages)
    build_tex(pages)
    lines = [TITLE, AUTHOR]
    for i, blocks in enumerate(pages, 1):
        lines.append(f"\n--- PAGE {i} ---\n")
        for kind, text in blocks:
            if kind == "figure": lines.append(f"[Figure: figures/{text}.pdf]")
            elif kind == "table": lines.extend([" | ".join(row) for row in baseline_table()])
            else: lines.append(strip_markup(text))
    (OUT / f"{STEM}.txt").write_text("\n\n".join(lines)+"\n")
    (OUT / "manuscript_blocks.json").write_text(json.dumps(pages, indent=2, ensure_ascii=False)+"\n")
    sources = [PRIMARY / name for name in ["summary_by_condition.csv", "paired_macro_F1_advantages.csv",
               "per_class_metrics.csv", "run_manifest.json", "data_and_code_manifest.json"]]
    sources += [MULTI / name for name in ["metrics_positive__motif_Z.csv", "summary.json", "data_manifest.json"]]
    sources += [ROOT / "reports/assets/interim_PCA_coordinates.csv", ROOT / "reports/assets/interim_EDA_manifest.json"]
    sources += [OUT / "evidence" / name for name in ["reviewed_lineage_contrasts.csv",
                "reviewed_activity_per_cell.csv", "reviewed_activity_feature_counts.csv",
                "reviewed_confusion_250.csv", "reviewed_analysis_manifest.json"]]
    sources += [ROOT / "python/reports/analyze_reviewed_outputs.py", OUT / "manuscript_source.json"]
    publication_file = OUT / "reproducibility/publication_links.json"
    publication = json.loads(publication_file.read_text()) if publication_file.exists() else {}
    pending = []
    if not publication.get("python_code_publicly_verified"):
        pending.append("Publish and verify current Python benchmarks")
    if not publication.get("processed_data_publicly_verified") or not publication.get("processed_data_contents_verified"):
        pending.append("Verify processed-data folder access and release archive contents")
    if publication.get("reviewed_local_additions_published") is False:
        pending.append("Publish the prepared review-only source and descriptive summaries to the existing public locations")
    manifest = {"team_size": 1, "main_text_pages": 5, "reference_pages": 1, "appendix_pages": len(pages)-6,
                "body_font_points": 11, "margins_inches": .75, "main_figures": 5,
                "model_refitting_for_report": False,
                "activity_rescoring_for_this_review": False,
                "frozen_profile_descriptive_analysis": True,
                "classifier_coefficient_attribution": False,
                "original_network_edges_consumed": 10557,
                "canonical_manuscript": "reports/final_report/manuscript_source.json",
                "pdf_compiler": "Python ReportLab with vector PDF figure composition",
                "public_original_workflow": "https://github.com/natemaret/SingleViper",
                "publication": publication,
                "pending_availability": pending,
                "source_files": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}}
    (OUT / "final_report_sources.json").write_text(json.dumps(manifest, indent=2)+"\n")
    notes = """The PDF contains five main-text pages, references, and four appendix pages.
Body and captions use 11-point type. Vector figures are preserved in the PDF.
The canonical editable source is manuscript_source.json. The Word and LaTeX
files export the same prose. The PDF is compiled by the Python build script;
no TeX compiler is required. The separate LaTeX export has not been compiled.

See ../professor_review/ for the initial review, final review, changes,
course compliance checklist, and remaining limitations.
See reproducibility/PUBLICATION_STEPS.md for the final access check.
No remote files or sharing settings were changed. No model/network was refitted.
This review summarizes frozen profiles without recomputing activity.
Original report/source files are preserved in ../professor_review/baseline/.
"""
    (OUT / "REVIEW_NOTES.txt").write_text(notes)
    release_archives()
    print("Saved final report artifacts:")
    for p in sorted(OUT.iterdir()):
        if p.is_file(): print(p.relative_to(ROOT), f"{p.stat().st_size:,} bytes")


if __name__ == "__main__":
    build()
