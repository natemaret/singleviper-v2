"""Create a three-page, evidence-backed interim outline in PDF, DOCX, and text.

Requires reportlab, python-docx, pypdf and the normal scientific environment.
All plots use the frozen project cohort and saved evaluation tables.
"""
from pathlib import Path
import hashlib
import html
import json
import re
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.ticker import NullFormatter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak, Flowable, KeepTogether
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_LEFT
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from pypdf import PdfReader, PdfWriter, Transformation
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"reports"
ASSETS=OUT/"assets"
NB=ROOT/"python/notebooks"
TITLE="Robustness and Sample Efficiency of VIPER-Inferred Activity for Single-Cell Classification"
AUTHOR="Nate Maretzki (nlm2166)"
STEM="ML4FG_Interim_Report_Outline"
BODY_WIDTH=7*72
LABELS=["B","CD4 T","CD8 T","Monocyte"]
CLASS_COLORS={"B":"#8764AD","CD4 T":"#168A88","CD8 T":"#427AC0","Monocyte":"#C77A3C"}


def plot_save(fig,name):
    for extension in ["pdf","png","svg"]:
        fig.savefig(ASSETS/f"{name}.{extension}",dpi=300,bbox_inches="tight",pad_inches=.03)
    plt.close(fig)


def figures():
    ASSETS.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9.5,"axes.titlesize":10.5,
        "axes.labelsize":9.5,"xtick.labelsize":8.7,"ytick.labelsize":8.7,
        "axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42,"svg.fonttype":"none"})
    fig,ax=plt.subplots(figsize=(7,1.23));ax.set(xlim=(-.02,1.02),ylim=(0,1));ax.axis("off")
    boxes=[(.005,.43,.25,.48,"Paired RNA + protein\n360 selected cells"),
           (.315,.43,.25,.48,"Frozen train/test split\n240 train / 120 test"),
           (.625,.43,.37,.48,"Expression / VIPER / combined\nSame logistic classifier")]
    for x,y,w,h,text in boxes:
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=.008,rounding_size=.025",
            linewidth=.9,edgecolor="#607487",facecolor="#F1F5F7"))
        ax.text(x+w/2,y+h/2,text,ha="center",va="center",fontsize=9.5)
    for x0,x1 in [(.263,.305),(.575,.615)]:
        ax.add_patch(FancyArrowPatch((x0,.67),(x1,.67),arrowstyle="-|>",mutation_scale=12,color="#43586B"))
    ax.text(.5,.17,"Paired depth and label perturbations  |  SingleR baseline  |  Fixed test cells",
        ha="center",va="center",fontsize=9.2)
    plot_save(fig,"interim_01_workflow")

    prepared=NB/".umi_build"
    meta=pd.read_csv(prepared/"cells.tsv",sep="\t",index_col=0)
    raw=sparse.load_npz(prepared/"human_umi_counts.npz").tocsc()
    total=np.asarray(raw.sum(axis=0)).ravel()
    log=raw.astype(float).multiply(1e6/total).tocsc();log.data=np.log1p(log.data)
    train=np.flatnonzero(meta.split.to_numpy()=="reference")
    dense=log.toarray()
    variance=dense[:,train].var(axis=1,ddof=1)
    selected=np.argsort(-variance,kind="stable")[:3000]
    x=dense[selected].T
    scaler=StandardScaler().fit(x[train]);z=scaler.transform(x)
    pca=PCA(n_components=2,svd_solver="randomized",random_state=42).fit(z[train])
    coords=pca.transform(z)
    pca_frame=pd.DataFrame(coords,index=meta.index,columns=["PC1","PC2"])
    pca_frame["label"]=meta.label;pca_frame["split"]=meta.split
    pca_frame.to_csv(ASSETS/"interim_PCA_coordinates.csv")
    fig,axes=plt.subplots(1,3,figsize=(7,2.12),gridspec_kw={"width_ratios":[1.25,.85,1.1]})
    for label in LABELS:
        keep=meta.label.to_numpy()==label
        axes[0].scatter(coords[keep,0],coords[keep,1],s=7,alpha=.7,color=CLASS_COLORS[label],label=label,rasterized=False)
    axes[0].set(title="A  Training-fitted RNA PCA",xlabel=f"PC1 ({pca.explained_variance_ratio_[0]:.1%})",
                ylabel=f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
    counts=meta.label.value_counts().reindex(LABELS)
    axes[1].bar(np.arange(4),counts,color=[CLASS_COLORS[k] for k in LABELS],width=.72)
    axes[1].set(xticks=np.arange(4),xticklabels=["B","CD4","CD8","Mono"],ylabel="Selected cells",ylim=(0,105),title="B  Label distribution")
    for i,n in enumerate(counts):axes[1].text(i,n+2,str(n),ha="center",fontsize=8.5)
    for split,color,label in [("reference","#5576AB","Train"),("query","#C46A30","Test")]:
        values=meta.loc[meta.split==split,"human_umi"]
        axes[2].hist(values,bins=np.linspace(2000,8100,17),histtype="step",lw=1.6,color=color,label=label)
    axes[2].set(title="C  Original RNA depth",xlabel="Human RNA UMIs / cell",ylabel="Cells")
    axes[2].legend(frameon=False,fontsize=8)
    handles,legend_labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,legend_labels,loc="lower center",ncol=4,frameon=False,bbox_to_anchor=(.5,-.08),fontsize=8.5)
    fig.tight_layout(w_pad=1)
    plot_save(fig,"interim_02_data_exploration")

    summary=pd.read_csv(NB/"Proposal_expression_activity_combined_results/summary_by_condition.csv")
    methods=["Expression LR","Activity LR","Activity signed LR","Combined LR","SingleR"]
    names={"Expression LR":"Expression","Activity LR":"VIPER (+)","Activity signed LR":"VIPER (signed)",
           "Combined LR":"Combined (+)","SingleR":"SingleR"}
    palette={"Expression LR":"#168A88","Activity LR":"#6654C0","Activity signed LR":"#B663B5",
             "Combined LR":"#C46A30","SingleR":"#333333"}
    fig,axes=plt.subplots(1,2,figsize=(7,2.28))
    for method in methods:
        for ax,experiment,x in [(axes[0],"label_efficiency","n_labels_per_class"),(axes[1],"query_depth","depth")]:
            data=summary[(summary.experiment==experiment)&(summary.method==method)].sort_values(x)
            ax.plot(data[x],data.macro_f1_mean,color=palette[method],lw=1.4,marker="o",ms=2.5,
                ls="--" if "signed" in method else "-",label=names[method])
            if ax is axes[0]:
                sd=data.macro_f1_sd.fillna(0)
                ax.fill_between(data[x],np.maximum(0,data.macro_f1_mean-sd),np.minimum(1,data.macro_f1_mean+sd),
                                color=palette[method],alpha=.08)
    axes[0].set(title="A  Clean-test label efficiency",xlabel="Labeled training cells / class",ylabel="Mean macro-F1",xscale="log",ylim=(.65,1.01))
    axes[0].set_xticks([5,10,20,40,60],labels=[5,10,20,40,60])
    axes[1].set(title="B  Clean training, sparse test RNA",xlabel="Exact test UMIs / cell",ylabel="Mean macro-F1",xscale="log",ylim=(0,1.01))
    axes[1].invert_xaxis();axes[1].set_xticks([2000,500,100,20],labels=[2000,500,100,20])
    for ax in axes:
        ax.xaxis.set_minor_formatter(NullFormatter());ax.grid(axis="y",alpha=.15)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",ncol=5,frameon=False,bbox_to_anchor=(.5,-.055),fontsize=8.3,columnspacing=1)
    fig.tight_layout(w_pad=1.3)
    plot_save(fig,"interim_03_preliminary_results")
    info={"cells":len(meta),"genes":raw.shape[0],"median_UMI":float(np.median(total)),
          "min_UMI":int(total.min()),"max_UMI":int(total.max()),
          "zero_fraction":float(1-raw.nnz/(raw.shape[0]*raw.shape[1])),
          "PCA_variance_explained":pca.explained_variance_ratio_.tolist(),
          "PCA_fit_cells":"240 training cells only; all 360 projected"}
    (ASSETS/"interim_EDA_manifest.json").write_text(json.dumps(info,indent=2)+"\n")


def content():
    # Each page is deliberately an outline, not a full manuscript.
    return [
      [
       ("title",TITLE),
       ("author",AUTHOR+" | Machine Learning for Functional Genomics"),
       ("subtitle","Interim report outline | Evidence-backed scaffold, 11 November 2026"),
       ("heading","1. Introduction"),
       ("bullet","<b>Question and motivation.</b> Does inferred regulator activity improve single-cell type classification when RNA measurements or training labels are limited? Aggregating target-gene signals could reduce dependence on noisy individual transcripts."),
       ("bullet","<b>Related work and hypothesis.</b> VIPER (virtual inference of protein activity by enriched regulon analysis) estimates activity from target-gene expression [1]. The single-cell motivation follows metaVIPER [2]. I compare expression, activity, and combined features using the same classifier, with SingleR as a reference baseline [3]."),
       ("figure","interim_01_workflow"),
       ("caption","Figure 1. Project overview. Feature/network fitting excludes test RNA. All methods share the same test cells and paired molecule draws."),
       ("heading","2. Data and exploratory analysis"),
       ("bullet","<b>Source and selected cohort.</b> Public paired RNA/antibody data from GSE100866 [4], available in the lab workspace: <b>360 cells, 14,342 human genes, and 13 antibody measurements</b>. Conservative antibody-derived tag (ADT) gates define B, CD4 T, CD8 T, and monocyte phenotypes. Each has 60 training and 30 test cells. These are operational labels, not expert-validated annotations."),
       ("bullet","<b>Depth, sparsity, and selection.</b> Human RNA unique molecular identifier (UMI) totals range from <b>2,000 to 8,019</b> (median <b>2,512</b>), and <b>92.4%</b> of count-matrix entries are zero. The four-class cohort is deliberately balanced and excludes ambiguous/low-depth cells, so it does not retain the source study's natural class distribution."),
       ("figure","interim_02_data_exploration"),
       ("caption","Figure 2. Training-fitted principal component analysis (PCA) shows separate B and monocyte groups with substantial CD4/CD8 T overlap. Labels only color points. Panels B–C show balanced selected phenotypes and UMI distributions concentrated at lower depths. PCA separation does not establish annotation accuracy."),
      ],
      [
       ("heading","3. Methods tried and project contributions"),
       ("bullet","<b>Implementation and attribution.</b> Existing lab R code and published network-inference, VIPER, and SingleR methods are prior work. Project contributions are an audited Python implementation, reproducible standalone notebooks, and paired experiments that separate feature representation, label availability, and training/test depth mismatch."),
       ("bullet","<b>Representations and classifier.</b> I normalized complete RNA libraries as log1p(counts per million) and selected 3,000 variable training genes. Training-only ARACNe (algorithm for reconstruction of accurate cellular networks) inference produces 169 baseline VIPER features (minimum 25 targets per regulon). I fit L2 multinomial logistic regression (LR) on expression, activity, or both. A 169-gene control matches activity dimension. Positive-edge modes are primary, with raw-Spearman signed modes as a sensitivity."),
       ("bullet","<b>Training and paired experiments.</b> I selected C in {0.01, 0.1, 1, 10, 100} by three-fold training-only macro-F1, standardized inside each labeled fold, and balanced combined blocks by dimension. I tested 5/10/20/40/60 labels per class (10 nested repeats) and nine exact UMI depths from 2,000 to 20 (five repeats), with test-only, reference-only, and matched-depth conditions. Primary label curves use a fixed unlabeled training-RNA pool. A strict-data sensitivity removes that pool."),
       ("bullet","<b>Evaluation.</b> I report macro-F1 (mean per-class F1), one-vs-rest average precision and trapezoidal precision–recall area (PR-AUC) separately, and per-class precision/recall. Failed fits count as zero operational F1. Paired bootstrap intervals resample test cells and draws. They are exploratory pointwise intervals, not independent-donor evidence."),
       ("heading","4. Preliminary results"),
       ("figure","interim_03_preliminary_results"),
       ("caption","Figure 3. Representation comparison using the same LR classifier. A: clean-test learning curves (10 label draws, shading = repeat SD). B: five test-thinning draws, with clean training models fixed. Signed activity is a sensitivity, not the primary configuration."),
       ("bullet","<b>Original counts and label efficiency.</b> Macro-F1 is <b>0.958</b> for expression, <b>0.866</b> for positive activity, <b>0.941</b> for combined features, and <b>0.933</b> for SingleR. Expression and SingleR reach mean macro-F1 ≥0.90 at 40 tested labels/class. Combined models need 60. Activity alone does not reach the target."),
       ("bullet","<b>Conditional depth robustness.</b> At 250 test UMIs with clean training, signed activity scores <b>0.756</b>, versus <b>0.434</b> for full expression, <b>0.639</b> for matched expression, and <b>0.811</b> for SingleR. With both training and test at 250 UMIs, expression leads (<b>0.798</b> versus <b>0.516</b> signed activity). The activity advantage is condition-dependent, not a general annotation improvement."),
      ],
      [
       ("heading","5. Next steps, challenges, and final-report aims"),
       ("bullet","<b>Independent validation.</b> Freeze this protocol and evaluate another labeled cohort or donor-level holdout. The current 120 test cells come from one previously examined study. Label gates, balanced selection, and repeated reuse of the same cells limit generalization and uncertainty estimates."),
       ("bullet","<b>Explain the robustness mechanism.</b> Test depth-augmented expression training and randomized-regulon controls. These would help distinguish depth-shift tolerance, generic aggregation/dimensionality reduction, and regulatory-network information. Compare signed and positive modes without selecting the best variant on test labels."),
       ("bullet","<b>Address feasibility and reporting.</b> Networks fail at ≤100 training UMIs under the tested settings. Small-pool activity fits also fail the inherited >50-cell metacell rule at 5/10 cells per class. Treat these as configuration/feasibility limits. For the final report, consolidate per-class errors, precision–recall curves, failure rates, and uncertainty, and provide documented code/data access."),
       ("bullet","<b>Secondary biological direction.</b> A paired RNA/chromatin pilot, proposed as a fallback, is already complete: 2,391 cells and 20 transcription factors. Activity-only models beat factor-expression models for 15/20 factors, but median added R² after RNA-state adjustment is approximately zero. Keep this secondary and pursue independent-sample replication if time permits."),
       ("heading","6. References"),
       ("reference",'[1] Alvarez, M. J. et al. Functional characterization of somatic mutations in cancer using network-based inference of protein activity. <i>Nature Genetics</i> <b>48</b>, 838–847 (2016). <link href="https://doi.org/10.1038/ng.3593">https://doi.org/10.1038/ng.3593</link>.'),
       ("reference",'[2] Ding, H. et al. Quantitative assessment of protein activity in orphan tissues and single cells using the metaVIPER algorithm. <i>Nature Communications</i> <b>9</b>, 1471 (2018). <link href="https://doi.org/10.1038/s41467-018-03843-3">https://doi.org/10.1038/s41467-018-03843-3</link>.'),
       ("reference",'[3] Aran, D. et al. Reference-based analysis of lung single-cell sequencing reveals a transitional profibrotic macrophage. <i>Nature Immunology</i> <b>20</b>, 163–172 (2019). <link href="https://doi.org/10.1038/s41590-018-0276-y">https://doi.org/10.1038/s41590-018-0276-y</link>.'),
       ("reference",'[4] Stoeckius, M. et al. Simultaneous epitope and transcriptome measurement in single cells. <i>Nature Methods</i> <b>14</b>, 865–868 (2017). <link href="https://doi.org/10.1038/nmeth.4380">https://doi.org/10.1038/nmeth.4380</link>.'),
       ("heading","Supporting project artifacts"),
       ("body","Primary evidence: Proposal_expression_activity_combined.ipynb and PROPOSAL_CLASSIFIER_RESULTS.md. Secondary pilot: RNA_TF_activity_vs_ATAC_motifs.ipynb. These currently reside in python/notebooks/. Add public notebook/repository and processed-data links before final submission."),
      ]]


def strip_markup(text):
    return html.unescape(re.sub(r"<[^>]+>","",text))


def build_pdf(pages):
    placements=[]
    class VectorFigure(Flowable):
        def __init__(self,name):
            super().__init__();self.name=name
            page=PdfReader(ASSETS/f"{name}.pdf").pages[0]
            self.width=BODY_WIDTH;self.height=self.width*float(page.mediabox.height)/float(page.mediabox.width)
        def draw(self):
            x,y=self.canv.absolutePosition(0,0)
            placements.append((self.canv.getPageNumber()-1,x,y,self.width,self.name))
    body=ParagraphStyle("body",fontName="Times-Roman",fontSize=11,leading=13.1,spaceAfter=5.5)
    styles={"body":body,
        "bullet":ParagraphStyle("bullet",parent=body,leftIndent=10,firstLineIndent=-8,bulletIndent=0),
        "title":ParagraphStyle("title",parent=body,fontName="Times-Bold",fontSize=16,leading=17,spaceAfter=7),
        "author":ParagraphStyle("author",parent=body,fontName="Times-Bold",spaceAfter=3),
        "subtitle":ParagraphStyle("subtitle",parent=body,textColor=colors.HexColor("#43586B"),spaceAfter=9),
        "heading":ParagraphStyle("heading",parent=body,fontName="Times-Bold",fontSize=12,leading=14,spaceBefore=5,spaceAfter=6),
        "caption":ParagraphStyle("caption",parent=body,fontSize=11,leading=12.5,spaceBefore=2,spaceAfter=7),
        "reference":ParagraphStyle("reference",parent=body,spaceAfter=7)}
    story=[]
    for page_index,blocks in enumerate(pages):
        if page_index:story.append(PageBreak())
        for kind,text in blocks:
            if kind=="figure":story.append(VectorFigure(text))
            else:story.append(Paragraph(("• " if kind=="bullet" else "")+text,styles[kind]))
    temporary=OUT/(STEM+"_layout.pdf")
    def footer(canvas,doc):
        canvas.saveState();canvas.setFont("Times-Roman",9)
        canvas.setFillColor(colors.HexColor("#56616A"))
        canvas.drawString(54,27,"ML4FG | Interim report outline | "+AUTHOR)
        canvas.drawRightString(letter[0]-54,27,str(doc.page))
        canvas.restoreState()
    doc=SimpleDocTemplate(str(temporary),pagesize=letter,leftMargin=54,rightMargin=54,
                          topMargin=42,bottomMargin=43,title=TITLE,author=AUTHOR)
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
    reader=PdfReader(temporary)
    if len(reader.pages)!=3:
        raise RuntimeError(f"Outline overflowed: {len(reader.pages)} PDF pages instead of 3")
    writer=PdfWriter(clone_from=reader)
    for page_index,x,y,width,name in placements:
        figure=PdfReader(ASSETS/f"{name}.pdf").pages[0]
        factor=width/float(figure.mediabox.width)
        writer.pages[page_index].merge_transformed_page(figure,Transformation().scale(factor).translate(x,y))
    writer.add_metadata({"/Title":TITLE,"/Author":AUTHOR,"/Subject":"Three-page interim report outline following ML4FG projects.pdf, page 6"})
    with (OUT/(STEM+".pdf")).open("wb") as output:writer.write(output)
    temporary.unlink()


def add_docx_runs(paragraph,markup):
    # Preserve short bold/italic labels; URLs remain editable plain text.
    markup=re.sub(r'<link href="[^"]+">(.*?)</link>',r'\1',markup)
    parts=re.split(r"(<b>|</b>|<i>|</i>)",markup)
    bold=italic=False
    for part in parts:
        if part=="<b>":bold=True
        elif part=="</b>":bold=False
        elif part=="<i>":italic=True
        elif part=="</i>":italic=False
        elif part:
            run=paragraph.add_run(html.unescape(part));run.bold=bold;run.italic=italic


def build_word(pages):
    doc=Document();section=doc.sections[0]
    section.page_width=Inches(8.5);section.page_height=Inches(11)
    section.top_margin=Inches(.58);section.bottom_margin=Inches(.6)
    section.left_margin=section.right_margin=Inches(.75)
    normal=doc.styles["Normal"];normal.font.name="Times New Roman";normal.font.size=Pt(11)
    normal.paragraph_format.line_spacing=1.02;normal.paragraph_format.space_after=Pt(5)
    for name in ["Title","Subtitle","Heading 1","Heading 2"]:
        doc.styles[name].font.name="Times New Roman";doc.styles[name].font.color.rgb=RGBColor.from_string("1B2C3A")
    footer=section.footer.paragraphs[0]
    footer.paragraph_format.space_after=Pt(0)
    footer.add_run("ML4FG | Interim report outline | "+AUTHOR+"    ")
    field=OxmlElement("w:fldSimple");field.set(qn("w:instr"),"PAGE");footer._p.append(field)
    for run in footer.runs:run.font.size=Pt(9)
    for i,blocks in enumerate(pages):
        if i:doc.add_page_break()
        for kind,text in blocks:
            if kind=="figure":
                p=doc.add_paragraph();p.paragraph_format.space_after=Pt(0)
                p.add_run().add_picture(str(ASSETS/f"{text}.png"),width=Inches(7))
                continue
            p=doc.add_paragraph()
            if kind=="title":
                p.paragraph_format.space_after=Pt(6)
                add_docx_runs(p,"<b>"+text+"</b>")
                for run in p.runs:run.font.size=Pt(16)
            elif kind=="heading":
                p.paragraph_format.space_before=Pt(5);p.paragraph_format.space_after=Pt(5)
                p.paragraph_format.keep_with_next=True
                add_docx_runs(p,"<b>"+text+"</b>")
                for run in p.runs:run.font.size=Pt(12)
            elif kind=="bullet":
                p.paragraph_format.left_indent=Inches(.13);p.paragraph_format.first_line_indent=Inches(-.13)
                add_docx_runs(p,"• "+text)
            elif kind=="author":add_docx_runs(p,"<b>"+text+"</b>")
            else:add_docx_runs(p,text)
    doc.core_properties.title=TITLE;doc.core_properties.author=AUTHOR
    doc.core_properties.subject="Interim outline based on ML4FG projects.pdf page 6, proposal, and completed experiments"
    doc.save(OUT/(STEM+".docx"))


def build():
    OUT.mkdir(exist_ok=True);figures();pages=content();build_pdf(pages);build_word(pages)
    lines=[TITLE,AUTHOR,"Interim report outline\n"]
    for i,blocks in enumerate(pages,1):
        lines.append(f"\n--- PAGE {i} ---\n")
        for kind,text in blocks:
            if kind=="figure":lines.append(f"[Figure: assets/{text}.png]")
            elif kind not in ["title","author"]:lines.append(("- " if kind=="bullet" else "")+strip_markup(text))
    (OUT/(STEM+".txt")).write_text("\n\n".join(lines)+"\n")
    manifest={"guideline_file":"ML4FG projects.pdf","guideline_page":6,"team_size":1,"PDF_pages":3,
        "body_font_points":11,"sections":["Title/team","Introduction","Data/EDA","Methods","Preliminary results","Next steps","References"],
        "figures":["Project workflow","RNA PCA, label counts, RNA UMI distribution","Label and test-depth performance curves"],
        "source_files":{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [
            ROOT/"ML4FG projects.pdf",ROOT/"proposal.pdf",NB/"Proposal_expression_activity_combined_results/summary_by_condition.csv",
            NB/"Proposal_expression_activity_combined_results/key_results.json",NB/"RNA_TF_activity_vs_ATAC_motifs_results/summary.json"]}}
    (OUT/"interim_outline_sources.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print("Created:")
    for suffix in ["pdf","docx","txt"]:
        p=OUT/f"{STEM}.{suffix}";print(p,p.stat().st_size,"bytes")


if __name__=="__main__":build()
