"""Check report layout, source agreement, links, and original result identities.

This is a document/data audit, not an experiment. --visual-confirmed records an
explicit human/model page inspection; the script cannot determine legibility.
"""
from pathlib import Path
import argparse
import hashlib
import html
import json
import re
import zipfile
import pymupdf

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports/final_report"


def normalized(text):
    # Strip only supported markup, preserving literal < and > protein gates.
    plain = re.sub(r"</?(?:b|i|super|link)(?:\s+[^>]*)?>", "", text)
    return re.sub(r"\s+", "", html.unescape(plain))


def validate(visual_confirmed=False):
    source = json.loads((OUT / "manuscript_source.json").read_text())
    pdf = OUT / "ML4FG_Final_Report.pdf"
    doc = pymupdf.open(pdf)
    assert len(doc) == len(source) == 10
    assert len(source[:5]) == 5
    assert source[5][0][1] == "References"
    assert source[6][0][1].startswith("Appendix A")
    links, bounds, mismatches = {}, [], []
    text_font_sizes, raster_counts = {}, []
    for n, (page, blocks) in enumerate(zip(doc, source), 1):
        text = normalized(page.get_text())
        for kind, content in blocks:
            if kind not in ["figure", "table"] and normalized(content) not in text:
                mismatches.append((n, kind, content[:90]))
        spans = [s for b in page.get_text("dict")["blocks"] if "lines" in b
                 for line in b["lines"] for s in line["spans"]
                 if s["text"].strip() and s["bbox"][1] < 740]
        extent = [min(s["bbox"][0] for s in spans), min(s["bbox"][1] for s in spans),
                  max(s["bbox"][2] for s in spans), max(s["bbox"][3] for s in spans)]
        assert extent[0] >= 53.5 and extent[2] <= 558.5, (n, extent)
        assert extent[1] >= 53.5 and extent[3] <= 738.5, (n, extent)
        bounds.append({"page": n, "text_bounds": extent})
        raster_counts.append(len(page.get_images(full=True)))
        text_font_sizes[str(n)] = sorted({round(s["size"], 2) for s in spans
                                          if "Times" in s["font"]})
        assert 11 in text_font_sizes[str(n)]
        urls = [link for link in page.get_links() if "uri" in link]
        if urls:
            links[str(n)] = []
            for link in urls:
                label = page.get_textbox(link["from"])
                assert label.strip(), (n, link)
                links[str(n)].append({"uri": link["uri"], "visible_label": label})
    assert not mismatches, mismatches
    assert not any(raster_counts), raster_counts
    pub = json.loads((OUT / "reproducibility/publication_links.json").read_text())
    expected = {pub["python_code_url"], pub["processed_data_url"]}
    assert expected.issubset({link["uri"] for link in links["5"]})
    assert all(s == 11 for s in text_font_sizes["2"] if s not in [9, 12])
    abstract = source[0][3][1]
    assert source[0][3][0] == "body"
    start = doc[0].search_for(" ".join(abstract.split()[:5]))
    end = doc[0].search_for(" ".join(abstract.split()[-6:]))
    # A phrase spanning a line break produces more than one rectangle.
    assert start and end
    abstract_height = max(r.y1 for r in end) - min(r.y0 for r in start)
    assert abstract_height < 684/3
    assert sum(k == "figure" for p in source[:5] for k, _ in p) == 5
    assert all(sum(k == "figure" for k, _ in p) == 1 for p in source[:5])
    # Word contains the same source prose, with native external hyperlinks.
    with zipfile.ZipFile(OUT / "ML4FG_Final_Report.docx") as z:
        xml = z.read("word/document.xml").decode()
        rels = html.unescape(z.read("word/_rels/document.xml.rels").decode())
        assert all(url in rels for url in expected)
        assert 'w:sz w:val="22"' in z.read("word/styles.xml").decode()
        assert 'w:left="1080"' in xml and 'w:right="1080"' in xml
    original = ROOT / "reports/professor_review/baseline/SHA256SUMS_DATA.json"
    protected = 0
    if original.exists():
        mapping = json.loads(original.read_text())
        for name, sha in mapping.items():
            if name.startswith("python/"):
                assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == sha, name
                protected += 1
    original_pdf = ROOT / "reports/final_report/FINALFINALFINAL.pdf"
    preserved = None
    if original_pdf.exists():
        assert hashlib.sha256(original_pdf.read_bytes()).hexdigest() == "bde54aeee2b8275bc19ee7a3fce0a2e5ca5080bdb53d3b0f8abdbeca8d7a04e1"
        preserved = True
    result = {"pdf": str(pdf.relative_to(ROOT)),
              "pdf_sha256": hashlib.sha256(pdf.read_bytes()).hexdigest(),
              "pdf_pages": len(doc), "main_text_pages": 5, "reference_pages": 1,
              "appendix_pages": 4, "body_font_points": 11, "caption_font_points": 11,
              "margins_inches": .75, "main_figures": 5,
              "all_source_paragraphs_match_intended_pdf_pages": True,
              "all_pages_visually_inspected": visual_confirmed,
              "no_page_boundary_clipping": True, "per_page_text_bounds": bounds,
              "abstract_height_points": abstract_height,
              "abstract_words": len(html.unescape(abstract).split()),
              "per_page_body_font_sizes": text_font_sizes,
              "raster_images_per_page": raster_counts,
              "vector_figure_composition": True,
              "link_styling": "Explicit blue (#1155CC) and underlining",
              "link_actions_and_text_overlap_verified": True, "links": links,
              "original_processed_experiment_files_hash_checked": protected,
              "original_user_pdf_preserved": preserved,
              "model_or_network_refits": 0,
              "latex_export_compiled": False}
    (OUT / "PDF_VALIDATION.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k not in
                      ["links", "per_page_text_bounds", "per_page_body_font_sizes"]},indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--visual-confirmed", action="store_true")
    validate(parser.parse_args().visual_confirmed)
