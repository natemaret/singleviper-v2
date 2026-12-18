"""Three editable slides and a timed script, built only from saved results.

No experimental model, network, or statistical analysis is rerun. The same
geometry creates an editable PowerPoint deck and a vector PDF viewing copy.
"""
from pathlib import Path
import hashlib
import json
import math
import re

import numpy as np
import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt
from pptx.oxml.xmlchemy import OxmlElement
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from docx import Document
from docx.shared import Inches as DocInches, Pt as DocPt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports/final_video"
PRIMARY = ROOT / "python/notebooks/Proposal_expression_activity_combined_results"
W, H = 13.333333, 7.5
FONT = "Arial"
NAVY, MUTED, LIGHT, RULE = "172B43", "5D6A78", "F2F5F8", "DCE3E9"
TEAL, MATCH, PURPLE, PINK, INK = "157F88", "729C9E", "7560AF", "B74F82", "202B35"
BLUE, WHITE = "1155CC", "FFFFFF"
CLASSES = [("B", "8764AD"), ("CD4 T", "168A88"), ("CD8 T", "427AC0"), ("Monocyte", "C77A3C")]
STEM = "ML4FG_Final_Presentation"

SCRIPTS = [
    {
        "title": "Problem and data",
        "time": "0:00–0:50",
        "cue": "Introduce yourself, then point from the deeper reference to the sparse query and the four cell types.",
        "text": """Hi, I’m Nate Maretzki. I asked whether inferred regulator activity preserves cell identity when single-cell RNA sequencing becomes sparse.

For example, a deeply sequenced reference atlas may be used to annotate a much shallower dataset. Normalization cannot recover missing transcripts, so the classifier may lose informative markers.

VIPER combines evidence across a regulator’s associated target genes. My hypothesis was that this redundancy would improve robustness and reduce label requirements.

I tested 360 cord-blood cells across four surface-protein-defined types, with 240 training and 120 held-out cells. A separate paired RNA and chromatin dataset tested whether activity predicts motif accessibility.""",
        "sources": ["GSE100866; Stoeckius et al., Nature Methods 14, 865–868 (2017).",
                    "10x Genomics granulocyte-depleted PBMC Multiome 3k, Cell Ranger ARC 2.0.0."],
    },
    {
        "title": "Methods and controls",
        "time": "0:50–1:45",
        "cue": "Trace the regulon diagram, explain the two edge modes, and finish with shared evaluation and depth regimes.",
        "text": """To isolate the representation, I used the same regularized logistic regression for expression, activity, and combined features. A dimension-matched expression control addressed feature count, and SingleR supplied a separate annotation baseline.

I used ARACNe3 to infer networks from training RNA only. Each regulon is a regulator’s associated target set, which VIPER summarizes into one activity score.

Positive activity gives all edges a mode of plus one. Signed activity uses continuous training correlations, so negatively correlated targets contribute in the opposite direction. These signs do not prove direct activation or repression.

I used paired molecule sampling, separated mismatched from matched training and test depths, and varied the labels available per cell type. Macro-F1 gave each cell type equal weight.""",
        "sources": ["Alvarez et al., Nature Genetics 48, 838–847 (2016), VIPER.",
                    "Aran et al., Nature Immunology 20, 163–172 (2019), SingleR.",
                    "The native Python scoring and controlled classifier comparisons build on the earlier SingleViper R workflow."],
    },
    {
        "title": "Results and discussion",
        "time": "1:45–3:00",
        "cue": "Compare the left and right panels. Read only the decisive comparisons rather than every bar. Pause before the final conclusion.",
        "text": """The main finding is a conditional benefit. With original-depth training and 250 molecules per test cell, signed activity reached macro-F1 about 0.76, compared with 0.43 for full expression. It also exceeded the dimension-matched control in this setting, so feature count alone did not explain the gain. SingleR still performed better, at about 0.81.

When I trained and tested at the same shallow depth, expression recovered and became the strongest method. Signed activity retained more B-cell and CD8 T-cell predictions under mismatch, but lost some CD4 T-cell recall.

Activity did not reduce label requirements at original test depth. In the paired chromatin pilot, its additional predictive value largely disappeared after controlling for RNA state.

The result is conditional robustness to a measurement shift. The next tests are independent donors, randomized regulons, and expression training across multiple depths.""",
        "sources": ["Saved classification summary_by_condition.csv, query_depth and matched_depth at 250 UMIs.",
                    "Saved per_class_metrics.csv, minimum_labels_for_macro_F1_0_9.csv, and multiome summary.json.",
                    "Bar values are means of five paired draws on the same 120 held-out cells, not independent-donor replication.",
                    "The expression dimension control follows activity dimension after training is refitted. At original depth it uses 169 genes.",
                    "Positive activity was the original configuration; signed activity was a sensitivity with the same network edges. Correlation signs are associations, not proof of repression.",
                    "The pilot had 2,391 paired cells and 20 eligible TFs. Median added R² was 0.000543 before RNA-PC adjustment and approximately zero after adjustment."],
    },
]


def rgb(value):
    return RGBColor.from_string(value)


class Slide:
    """Geometry uses inches from the upper-left corner, and type sizes use points."""
    def __init__(self, number):
        self.number = number
        self.items = []

    def box(self, x, y, w, h, fill=LIGHT, stroke=None, radius=.12, line_width=1):
        self.items.append(dict(kind="box", x=x, y=y, w=w, h=h, fill=fill, stroke=stroke,
                               radius=radius, line_width=line_width))

    def text(self, x, y, w, h, text, size=20, color=NAVY, bold=False, align="left", href=None):
        self.items.append(dict(kind="text", x=x, y=y, w=w, h=h, text=text, size=size,
                               color=color, bold=bold, align=align, href=href))

    def line(self, x1, y1, x2, y2, color=RULE, width=1.2, arrow=False):
        self.items.append(dict(kind="line", x1=x1, y1=y1, x2=x2, y2=y2, color=color,
                               line_width=width, arrow=arrow))

    def circle(self, cx, cy, radius, fill, stroke=None):
        self.items.append(dict(kind="circle", cx=cx, cy=cy, radius=radius, fill=fill, stroke=stroke))

    def header(self, title, subtitle):
        self.text(.60, .27, 11.5, .25, "ML4FG FINAL PROJECT  |  NATE MARETZKI", 12, MUTED, True)
        self.text(.60, .77, 12.1, .65, title, 32, NAVY, True)
        self.text(.62, 1.48, 12.05, .38, subtitle, 18, MUTED)

    def footer(self, source, links=None):
        self.line(.60, 7.09, 12.72, 7.09, RULE, .8)
        self.text(.62, 7.20, 10.35, .22, source, 11.5, MUTED)
        if links:
            self.text(11.02, 7.18, .57, .24, "Code", 12, BLUE, href=links["python_code_url"])
            self.text(11.78, 7.18, .56, .24, "Data", 12, BLUE, href=links["processed_data_url"])
        self.text(12.35, 7.18, .35, .25, f"{self.number}/3", 12, MUTED, align="right")


def slide_one():
    s = Slide(1)
    s.text(.60, .27, 11.6, .25, "ML4FG FINAL PROJECT  |  NATE MARETZKI", 12, MUTED, True)
    s.text(.60, .76, 12.1, 1.02,
           "Can regulator activity preserve cell identity\nwhen RNA measurements become sparse?", 32, NAVY, True)
    s.text(.62, 1.83, 12.0, .36, "Depth robustness and label efficiency of VIPER-based classifiers", 18, MUTED)

    s.box(.60, 2.43, 6.31, 3.43, LIGHT)
    s.text(.86, 2.66, 5.8, .3, "THE CHALLENGE: A DEPTH MISMATCH", 14, MUTED, True)
    s.text(.88, 3.12, 2.45, .35, "Deeper reference", 21, NAVY, True)
    s.text(4.03, 3.12, 2.40, .35, "Shallower query", 21, NAVY, True)
    s.box(.87, 3.63, 2.35, 1.13, WHITE, RULE)
    s.box(4.04, 3.63, 2.35, 1.13, WHITE, RULE)
    for row in range(4):
        for col in range(9):
            s.circle(1.06 + col*.225, 3.86 + row*.22, .050, TEAL)
    for row, col in [(0, 1), (0, 6), (1, 3), (2, 0), (2, 7), (3, 4)]:
        s.circle(4.23 + col*.225, 3.86 + row*.22, .050, PINK)
    s.line(3.38, 4.18, 3.85, 4.18, MUTED, 2.0, arrow=True)
    s.text(3.29, 3.79, .72, .25, "annotate", 12.5, MUTED, align="center")
    s.text(.89, 5.04, 5.60, .55, "Missing transcripts can hide cell identity.", 20, NAVY)
    s.text(.88, 5.61, 5.60, .20, "Schematic measurements, not measured molecule totals", 11.5, MUTED)

    s.text(7.47, 2.66, 5.1, .30, "THE DATA", 14, MUTED, True)
    s.text(7.47, 3.13, 5.1, .48, "360 CITE-seq cells", 28, NAVY, True)
    s.text(7.49, 3.70, 5.0, .36, "4 types defined by surface proteins", 18, MUTED)
    for cx, (label, color) in zip([7.94, 9.30, 10.65, 12.03], CLASSES):
        s.circle(cx, 4.45, .18, color)
        s.text(cx-.60, 4.78, 1.20, .33, label, 16, NAVY, align="center")
    s.text(7.48, 5.39, 5.15, .40, "240 training / 120 held out", 23, NAVY, True)

    s.text(.65, 6.13, 12.0, .40, "Hypothesis: target-gene aggregation preserves identity as RNA is lost.", 22, NAVY, True)
    s.text(.65, 6.66, 12.0, .31, "Complementary check: paired RNA + chromatin accessibility (2,391 cells)", 17, MUTED)
    s.footer("CITE-seq: GSE100866, Stoeckius et al. 2017  |  Chromatin pilot: 10x PBMC Multiome 3k")
    return s


def slide_two():
    s = Slide(2)
    s.header("Compare representations, keep the classifier fixed", "Training RNA defines the network; held-out cells evaluate the classifiers.")
    s.box(.62, 2.57, 1.35, .90, LIGHT, RULE)
    s.text(2.05, 2.02, 2.45, .28, "ARACNe3 network", 15, MUTED, True)
    s.text(.68, 2.72, 1.22, .64, "RNA\ncounts", 20, NAVY, True, "center")
    s.line(2.06, 3.02, 2.34, 3.02, MUTED, 1.8, arrow=True)
    for i, (cy, sign) in enumerate([(2.23, "+"), (2.78, "+"), (3.33, "−"), (3.88, "−")]):
        color = TEAL if i < 2 else PINK
        s.line(2.92, 3.02, 4.09, cy, color, 1.8)
        s.text(3.50, (3.02+cy)/2-.18, .30, .30, sign, 18, color, True, "center")
        s.circle(4.23, cy, .13, WHITE, color)
        s.text(4.43, cy-.14, .4, .29, f"G{i+1}", 15, NAVY)
    s.circle(2.75, 3.02, .31, NAVY)
    s.text(2.48, 2.85, .54, .33, "TF", 20, WHITE, True, "center")
    s.text(2.23, 4.18, 2.45, .37, "Regulon", 23, NAVY, True, "center")
    s.text(2.05, 4.57, 2.90, .29, "targets of one regulator", 16, MUTED, align="center")
    s.line(4.85, 3.02, 5.14, 3.02, MUTED, 1.8, arrow=True)
    s.box(5.25, 2.57, 1.38, .90, "F6F0F5", "E5CDDC")
    s.text(5.31, 2.72, 1.26, .64, "Activity\nscore", 20, PINK, True, "center")
    s.text(5.26, 3.69, 1.36, .36, "VIPER", 22, PINK, True, "center")

    s.box(.62, 5.13, 6.03, .58, "F2F5FA")
    s.text(.80, 5.28, 5.70, .31, "Positive: every edge mode is +1", 19, PURPLE, True)
    s.box(.62, 5.92, 6.03, .58, "F8F0F5")
    s.text(.80, 6.07, 5.70, .31, "Signed: continuous +/− training correlations", 18.5, PINK, True)

    s.box(7.07, 2.13, 5.66, 4.37, LIGHT)
    s.text(7.34, 2.41, 5.12, .42, "Same logistic regression", 25, NAVY, True)
    for y, label in [(3.12, "Full + dimension-matched expression"),
                     (3.66, "Positive + signed activity"),
                     (4.20, "Expression + activity (combined)")]:
        s.circle(7.43, y+.13, .045, TEAL)
        s.text(7.64, y, 4.70, .36, label, 18.5, NAVY)
    s.line(7.34, 4.81, 12.44, 4.81, RULE, 1)
    s.text(7.34, 5.01, 5.10, .34, "Depth: mismatched vs matched", 20, NAVY, True)
    s.text(7.34, 5.51, 5.10, .34, "Labels: 5–60 per cell type", 20, NAVY, True)
    s.text(7.34, 6.02, 5.10, .27, "Separate reference baseline: SingleR", 17, MUTED)
    s.text(.65, 6.75, 12.0, .29, "Train-only networks  •  same test cells  •  paired molecule draws", 18, MUTED, True)
    s.footer("VIPER: Alvarez et al. 2016  |  SingleR: Aran et al. 2019  |  TF = transcription factor")
    return s


def metric(summary, experiment, method):
    row = summary[(summary.experiment == experiment) & (summary.depth == 250) & (summary.method == method)]
    assert len(row) == 1
    return float(row.iloc[0].macro_f1_mean)


def slide_three(summary, links):
    s = Slide(3)
    s.header("Signed activity helps under a depth mismatch", "Same test depth: 250 counted RNA molecules per cell")
    methods = [
        ("Expression LR", "Full expression", TEAL),
        ("Expression matched LR", "Dimension-matched\nexpression", MATCH),
        ("Activity LR", "Positive activity", PURPLE),
        ("Activity signed LR", "Signed activity", PINK),
        ("SingleR", "SingleR", INK),
    ]
    panels = [(.65, "query_depth", "Original-depth training", "Depth mismatch", PINK),
              (6.94, "matched_depth", "250-molecule training", "Matched depth", TEAL)]
    for x, experiment, title, sub, accent in panels:
        s.text(x, 2.14, 5.70, .40, title, 24, NAVY, True)
        s.text(x, 2.64, 5.70, .32, sub, 18, accent, True)
        bx, bw = x+2.28, 2.75
        for tick in [0, .5, 1]:
            xx = bx + tick*bw
            s.line(xx, 3.17, xx, 5.71, RULE, .8)
            s.text(xx-.18, 5.78, .36, .25, f"{tick:g}", 14, MUTED, align="center")
        for i, (method, name, color) in enumerate(methods):
            cy = 3.42 + .51*i
            value = metric(summary, experiment, method)
            s.text(x, cy-.23 if "\n" in name else cy-.14, 2.14, .52 if "\n" in name else .31,
                   name, 17, color if method == "Activity signed LR" else NAVY,
                   method == "Activity signed LR")
            s.box(bx, cy-.12, bw*value, .24, color, radius=0)
            s.text(bx+bw*value+.08, cy-.15, .72, .34, f"{value:.3f}", 18.5, color, True)
        s.text(bx+.25, 6.07, 2.20, .27, "Macro-F1", 15, MUTED, align="center")
    s.box(.62, 6.49, 12.1, .48, LIGHT)
    s.text(.82, 6.61, 11.72, .29, "No clean-test label-efficiency gain  •  Chromatin pilot: little gain beyond RNA state", 17, NAVY, True)
    s.footer("Means of 5 paired draws; one cohort and 120 shared test cells. Exploratory, not donor validation.", links)
    return s


def register_fonts():
    fonts = Path("/System/Library/Fonts/Supplemental")
    for alias, name in [("SlideArial", "Arial.ttf"), ("SlideArial-Bold", "Arial Bold.ttf")]:
        pdfmetrics.registerFont(TTFont(alias, str(fonts/name)))


def check_text(item, errors, slide_number):
    if item["kind"] != "text":
        return
    font = "SlideArial-Bold" if item["bold"] else "SlideArial"
    for line in item["text"].split("\n"):
        width = pdfmetrics.stringWidth(line, font, item["size"])
        if width > item["w"]*72 + .5:
            errors.append(f"Slide {slide_number}: text too wide: {line!r} ({width:.1f} > {item['w']*72:.1f} pt)")
    need = len(item["text"].split("\n"))*item["size"]*1.08
    if need > item["h"]*72 + 1:
        errors.append(f"Slide {slide_number}: textbox too short for {item['text']!r}")


def render_pdf(slides, path):
    c = canvas.Canvas(str(path), pagesize=(W*72, H*72))
    c.setTitle("VIPER classifiers: ML4FG three-slide final presentation")
    c.setAuthor("Nate Maretzki")
    def color(value):
        return tuple(int(value[i:i+2],16)/255 for i in [0,2,4])
    for slide in slides:
        c.setFillColorRGB(1,1,1)
        c.rect(0,0,W*72,H*72,fill=1,stroke=0)
        for item in slide.items:
            kind = item["kind"]
            if kind == "text":
                font = "SlideArial-Bold" if item["bold"] else "SlideArial"
                c.setFont(font,item["size"])
                c.setFillColorRGB(*color(item["color"]))
                for i, line in enumerate(item["text"].split("\n")):
                    x, y = item["x"]*72, H*72-item["y"]*72-item["size"]*.84-i*item["size"]*1.08
                    width = pdfmetrics.stringWidth(line,font,item["size"])
                    if item["align"] == "center":x += (item["w"]*72-width)/2
                    elif item["align"] == "right":x += item["w"]*72-width
                    c.drawString(x,y,line)
                    if item.get("href"):
                        c.setStrokeColorRGB(*color(item["color"]));c.setLineWidth(.6)
                        c.line(x,y-1.5,x+width,y-1.5)
                        c.linkURL(item["href"],(x,y-2,x+width,y+item["size"]),relative=0)
            elif kind == "box":
                c.setFillColorRGB(*color(item["fill"]))
                if item["stroke"]:c.setStrokeColorRGB(*color(item["stroke"]))
                c.setLineWidth(item["line_width"])
                c.roundRect(item["x"]*72,(H-item["y"]-item["h"])*72,item["w"]*72,item["h"]*72,
                            item["radius"]*72,fill=1,stroke=int(bool(item["stroke"])))
            elif kind == "circle":
                c.setFillColorRGB(*color(item["fill"]))
                if item["stroke"]:c.setStrokeColorRGB(*color(item["stroke"]))
                c.setLineWidth(1.3)
                c.circle(item["cx"]*72,(H-item["cy"])*72,item["radius"]*72,fill=1,stroke=int(bool(item["stroke"])))
            else:
                x1,y1,x2,y2 = item["x1"]*72,(H-item["y1"])*72,item["x2"]*72,(H-item["y2"])*72
                c.setStrokeColorRGB(*color(item["color"]));c.setFillColorRGB(*color(item["color"]));c.setLineWidth(item["line_width"])
                c.line(x1,y1,x2,y2)
                if item["arrow"]:
                    angle=math.atan2(y2-y1,x2-x1);a=7
                    q=c.beginPath();q.moveTo(x2,y2)
                    q.lineTo(x2-a*math.cos(angle-.5),y2-a*math.sin(angle-.5))
                    q.lineTo(x2-a*math.cos(angle+.5),y2-a*math.sin(angle+.5));q.close();c.drawPath(q,fill=1,stroke=0)
        c.showPage()
    c.save()


def render_pptx(slides, path):
    prs=Presentation();prs.slide_width=Inches(W);prs.slide_height=Inches(H)
    prs.core_properties.title="Evaluating Depth Robustness and Label Efficiency of VIPER-Based Single-Cell Classifiers"
    prs.core_properties.author="Nate Maretzki"
    prs.core_properties.subject="ML4FG final video: three slides, three minutes"
    for spec, script in zip(slides,SCRIPTS):
        slide=prs.slides.add_slide(prs.slide_layouts[6])
        slide.background.fill.solid();slide.background.fill.fore_color.rgb=rgb(WHITE)
        for item in spec.items:
            kind=item["kind"]
            if kind=="text":
                shape=slide.shapes.add_textbox(Inches(item["x"]),Inches(item["y"]),Inches(item["w"]),Inches(item["h"]))
                tf=shape.text_frame;tf.clear();tf.word_wrap=False
                tf.margin_left=tf.margin_right=tf.margin_top=tf.margin_bottom=0
                tf.vertical_anchor=MSO_ANCHOR.TOP
                for i,line in enumerate(item["text"].split("\n")):
                    p=tf.paragraphs[0] if i==0 else tf.add_paragraph()
                    p.space_before=p.space_after=Pt(0);p.line_spacing=Pt(item["size"]*1.08)
                    p.alignment={"left":PP_ALIGN.LEFT,"center":PP_ALIGN.CENTER,"right":PP_ALIGN.RIGHT}[item["align"]]
                    run=p.add_run();run.text=line;run.font.name=FONT;run.font.size=Pt(item["size"])
                    run.font.bold=item["bold"];run.font.color.rgb=rgb(item["color"])
                    if item.get("href"):run.hyperlink.address=item["href"];run.font.underline=True
            elif kind in {"box","circle"}:
                if kind=="box":
                    shape=slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if item["radius"] else MSO_SHAPE.RECTANGLE,
                        Inches(item["x"]),Inches(item["y"]),Inches(item["w"]),Inches(item["h"]))
                    if item["radius"]:
                        shape.adjustments[0]=min(.13,item["radius"]/min(item["w"],item["h"]))
                else:
                    shape=slide.shapes.add_shape(MSO_SHAPE.OVAL,Inches(item["cx"]-item["radius"]),Inches(item["cy"]-item["radius"]),
                        Inches(item["radius"]*2),Inches(item["radius"]*2))
                shape.fill.solid();shape.fill.fore_color.rgb=rgb(item["fill"])
                if item["stroke"]:shape.line.color.rgb=rgb(item["stroke"]);shape.line.width=Pt(item.get("line_width",1.3))
                else:shape.line.fill.background()
            else:
                line=slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT,Inches(item["x1"]),Inches(item["y1"]),Inches(item["x2"]),Inches(item["y2"]))
                line.line.color.rgb=rgb(item["color"]);line.line.width=Pt(item["line_width"])
                if item["arrow"]:
                    arrow=OxmlElement("a:tailEnd");arrow.set("type","triangle");arrow.set("w","sm");arrow.set("len","sm")
                    line._element.spPr.get_or_add_ln().append(arrow)
        note=script["time"]+" | "+script["title"]+"\n\n"+script["text"]+"\n\nDelivery cue: "+script["cue"]
        note+="\n\nSources / precision notes (not spoken):\n"+"\n".join(script["sources"])
        slide.notes_slide.notes_text_frame.text=note
    prs.save(path)


def script_files():
    count=sum(len(re.findall(r"\S+",s["text"])) for s in SCRIPTS)
    intro=f"Three slides, three minutes. Rough narration: {count} words. Timings are rehearsal targets, not automatic slide advances. Read the script in your own voice and leave short pauses at slide changes."
    lines=["# ML4FG final video — rough script",intro]
    doc=Document();sec=doc.sections[0]
    sec.top_margin=sec.bottom_margin=DocInches(.65)
    style=doc.styles["Normal"];style.font.name="Arial";style.font.size=DocPt(11)
    style.paragraph_format.space_after=DocPt(6)
    doc.add_heading("ML4FG final video — rough script",0);doc.add_paragraph(intro)
    for i,s in enumerate(SCRIPTS,1):
        heading=f"Slide {i}: {s['title']} ({s['time']})"
        lines += ["", "## "+heading, "",s["text"],"", "*Delivery cue: "+s["cue"]+"*"]
        doc.add_heading(heading,1)
        for para in s["text"].split("\n\n"):doc.add_paragraph(para)
        run=doc.add_paragraph("Delivery cue: "+s["cue"]).runs[0];run.italic=True
    lines += ["", "## Recording notes", "", "The full narration is embedded in the PowerPoint speaker notes. There are exactly three slides, with no extra title or reference slide. Record your own narration, then upload the finished video to YouTube or Vimeo as required by the course. This package contains slides and script, not a recorded or uploaded video.", "", "## Sources and detail omitted from the spoken script", ""]
    for i,s in enumerate(SCRIPTS,1):
        lines.append(f"Slide {i}:")
        lines += ["- "+item for item in s["sources"]]
    (OUT/"ML4FG_Video_Script.md").write_text("\n\n".join(lines)+"\n")
    doc.save(OUT/"ML4FG_Video_Script.docx")
    return count


def build():
    OUT.mkdir(parents=True,exist_ok=True)
    register_fonts()
    summary=pd.read_csv(PRIMARY/"summary_by_condition.csv")
    links=json.loads((ROOT/"reports/final_report/reproducibility/publication_links.json").read_text())
    slides=[slide_one(),slide_two(),slide_three(summary,links)]
    errors=[]
    for slide in slides:
        for item in slide.items:check_text(item,errors,slide.number)
    if errors:raise RuntimeError("\n".join(errors))
    render_pptx(slides,OUT/f"{STEM}.pptx")
    render_pdf(slides,OUT/f"{STEM}.pdf")
    words=script_files()
    plotted=summary[(summary.experiment.isin(["query_depth","matched_depth"])) & (summary.depth==250)]
    plotted[plotted.method.isin(["Expression LR","Expression matched LR","Activity LR","Activity signed LR","SingleR"])].to_csv(OUT/"slide_3_source_values.csv",index=False)
    (OUT/"slide_design.json").write_text(json.dumps([s.items for s in slides],indent=2,ensure_ascii=False)+"\n")
    manifest={"slides":3,"allotted_minutes":3,"script_words":words,"no_experiments_rerun":True,
              "editable_elements":"All slide text, diagrams, bars, values, and axes are native PowerPoint objects.",
              "pdf_renderer":"Shared design specification, vector ReportLab PDF. Native PowerPoint export was unavailable in this automation environment.",
              "sources":{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                  [PRIMARY/"summary_by_condition.csv",ROOT/"reports/final_report/manuscript_source.json"]}}
    (OUT/"presentation_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(json.dumps(manifest,indent=2))


if __name__=="__main__":build()
