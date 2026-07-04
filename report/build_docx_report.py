"""Assembles the final Word document from report/data/report_data.json,
report/charts/*.png, and report/prose.py. Pure assembly, no numbers or
narrative claims originate in this file.
"""
import json
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

import prose

REPORT_DIR = Path(__file__).resolve().parent
CHARTS = REPORT_DIR / "charts"
OUT = REPORT_DIR / "out" / "CogniMax_Research_Report.docx"
DATA = json.loads((REPORT_DIR / "data" / "report_data.json").read_text())

NAVY = RGBColor(0x0D, 0x2C, 0x54)
ACCENT = RGBColor(0x15, 0x65, 0xC0)
DARK = RGBColor(0x22, 0x22, 0x22)
LINK_COL = "1155CC"


# ---------------------------------------------------------------------------
# Low-level OOXML helpers
# ---------------------------------------------------------------------------
def add_field(paragraph, instr_text, placeholder="1"):
    # w:fldSimple must be a direct child of w:p, wrapping a w:r, not the
    # reverse. Nesting it inside a run produces invalid OOXML that Word and
    # LibreOffice silently render as empty instead of erroring.
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), instr_text)
    run = OxmlElement("w:r")
    t = OxmlElement("w:t")
    t.text = placeholder
    run.append(t)
    fld.append(run)
    paragraph._p.append(fld)


def add_hyperlink(paragraph, url, text, size=None):
    part = paragraph.part
    r_id = part.relate_to(url, RT.HYPERLINK, is_external=True)
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), r_id)
    run = OxmlElement("w:r")
    rPr = OxmlElement("w:rPr")
    color = OxmlElement("w:color")
    color.set(qn("w:val"), LINK_COL)
    rPr.append(color)
    u = OxmlElement("w:u")
    u.set(qn("w:val"), "single")
    rPr.append(u)
    if size:
        sz = OxmlElement("w:sz")
        sz.set(qn("w:val"), str(int(size * 2)))
        rPr.append(sz)
    run.append(rPr)
    t = OxmlElement("w:t")
    t.text = text
    run.append(t)
    hyperlink.append(run)
    paragraph._p.append(hyperlink)
    return hyperlink


def bottom_border(paragraph, color_hex, size=6):
    pPr = paragraph._p.get_or_add_pPr()
    pBdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), str(size))
    bottom.set(qn("w:space"), "4")
    bottom.set(qn("w:color"), color_hex)
    pBdr.append(bottom)
    pPr.append(pBdr)


def keep_table_header(table):
    row = table.rows[0]
    trPr = row._tr.get_or_add_trPr()
    header = OxmlElement("w:tblHeader")
    header.set(qn("w:val"), "true")
    trPr.append(header)


# ---------------------------------------------------------------------------
# Styles
# ---------------------------------------------------------------------------
def setup_styles(doc):
    normal = doc.styles["Normal"]
    normal.font.name = "Georgia"
    normal.font.size = Pt(10.5)
    normal.paragraph_format.space_after = Pt(7)
    normal.paragraph_format.line_spacing = 1.12
    normal.paragraph_format.widow_control = True

    for level, size, color in [(1, 17, NAVY), (2, 13, ACCENT), (3, 11, DARK)]:
        style = doc.styles[f"Heading {level}"]
        style.font.name = "Georgia"
        style.font.size = Pt(size)
        style.font.color.rgb = color
        style.font.bold = True
        style.paragraph_format.space_before = Pt(26 if level == 1 else 12)
        style.paragraph_format.space_after = Pt(8 if level == 1 else 5)
        style.paragraph_format.keep_with_next = True
        style.paragraph_format.widow_control = True

    if "Caption" in [s.name for s in doc.styles]:
        cap = doc.styles["Caption"]
        cap.font.name = "Georgia"
        cap.font.size = Pt(9)
        cap.font.italic = True
        cap.font.color.rgb = RGBColor(0x55, 0x55, 0x55)

    section = doc.sections[0]
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)
    section.top_margin = Inches(0.9)
    section.bottom_margin = Inches(0.9)
    section.different_first_page_header_footer = True


# ---------------------------------------------------------------------------
# Content helpers
# ---------------------------------------------------------------------------
def add_title_page(doc):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(150)
    run = p.add_run("Skill-Conditioned Exploitative Search")
    run.font.size = Pt(24)
    run.font.bold = True
    run.font.color.rgb = NAVY
    run.font.name = "Georgia"

    p2 = doc.add_paragraph()
    p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run2 = p2.add_run("A human-behavior-conditioned expectimax approach to chess engine design")
    run2.font.size = Pt(13.5)
    run2.font.color.rgb = ACCENT
    run2.font.italic = True

    p3 = doc.add_paragraph()
    p3.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p3.paragraph_format.space_before = Pt(36)
    run3 = p3.add_run("CogniMax Research Report")
    run3.font.size = Pt(12.5)
    run3.font.bold = True

    p_author = doc.add_paragraph()
    p_author.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run_author = p_author.add_run("Oakar Oo")
    run_author.font.size = Pt(12.5)

    p4 = doc.add_paragraph()
    p4.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run4 = p4.add_run(
        "Status: Runs 1 to 5 complete. Run 6 (adaptive risk schedule) "
        f"{DATA['run6_completion']['pct_complete']}% complete, in progress.\n"
        "Report date: 2 July 2026"
    )
    run4.font.size = Pt(10)
    run4.font.color.rgb = RGBColor(0x66, 0x66, 0x66)

    doc.add_page_break()


def add_abstract(doc):
    doc.add_heading("Abstract", level=1)
    for kind, text in prose.ABSTRACT:
        doc.add_paragraph(text)
    doc.add_page_break()


def add_toc(doc):
    doc.add_heading("Table of Contents", level=1)
    note = doc.add_paragraph()
    run = note.add_run(
        "Right-click below and choose Update Field, then Update entire "
        "table, to populate page numbers. Most viewers prompt for this "
        "automatically on first open."
    )
    run.font.italic = True
    run.font.size = Pt(9)
    run.font.color.rgb = RGBColor(0x77, 0x77, 0x77)
    toc_p = doc.add_paragraph()
    add_field(toc_p, 'TOC \\o "1-3" \\h \\z \\u',
              placeholder="Right-click and choose Update Field to build the table of contents.")
    doc.add_page_break()


def add_header_footer(doc):
    section = doc.sections[0]
    header_p = section.header.paragraphs[0]
    header_p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = header_p.add_run("CogniMax Research Report")
    run.font.size = Pt(8.5)
    run.font.italic = True
    run.font.color.rgb = RGBColor(0x88, 0x88, 0x88)
    bottom_border(header_p, "CCCCCC", size=4)

    footer_p = section.footer.paragraphs[0]
    footer_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_field(footer_p, "PAGE")

    # different_first_page_header_footer=True (set in setup_styles) gives
    # the title page its own, separately-empty header/footer instance, so
    # no title-page suppression logic is needed here.


def add_figure(doc, filename, caption, fig_num, width=5.5):
    path = CHARTS / filename
    if not path.exists():
        doc.add_paragraph(f"[missing figure: {filename}]")
        return
    doc.add_picture(str(path), width=Inches(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.paragraphs[-1].paragraph_format.keep_with_next = True
    doc.paragraphs[-1].paragraph_format.space_before = Pt(4)
    cap = doc.add_paragraph(style="Caption" if "Caption" in [s.name for s in doc.styles] else None)
    cap.add_run(f"Figure {fig_num}: {caption}")
    cap.paragraph_format.space_after = Pt(10)


def render_block(doc, kind, text):
    if kind == "p":
        doc.add_paragraph(text)
    elif kind == "h2":
        doc.add_heading(text, level=2)
    elif kind == "h3":
        doc.add_heading(text, level=3)
    elif kind == "bullet":
        doc.add_paragraph(text, style="List Bullet")


def no_split_row(row):
    # Without this, a row that falls across a page boundary can be torn
    # in two by the renderer, leaving a blank-looking fragment on the
    # next page. Forcing the whole row to move together prevents that.
    trPr = row._tr.get_or_add_trPr()
    cant_split = OxmlElement("w:cantSplit")
    trPr.append(cant_split)


def _tighten_row(row):
    # Default paragraph spacing wastes enough vertical space that a table
    # with 25+ rows (Run 6's, with lambda_schedule) can spill 1-2 rows onto
    # an otherwise-empty page. Tightening cell spacing keeps every run's
    # table on a single page.
    for cell in row.cells:
        for p in cell.paragraphs:
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.line_spacing = 1.0


def add_simple_table(doc, headers, rows):
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Light Grid Accent 1"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr_cells = table.rows[0].cells
    for i, h in enumerate(headers):
        hdr_cells[i].text = str(h)
        for p in hdr_cells[i].paragraphs:
            for r in p.runs:
                r.font.bold = True
    no_split_row(table.rows[0])
    _tighten_row(table.rows[0])
    for row in rows:
        cells = table.add_row().cells
        for i, val in enumerate(row):
            cells[i].text = str(val)
        no_split_row(table.rows[-1])
        _tighten_row(table.rows[-1])
    keep_table_header(table)
    doc.add_paragraph()
    return table


def render_chapter(doc, number, title, blocks):
    heading = doc.add_heading(f"{number}. {title}", level=1)
    bottom_border(heading, "D0D7E2", size=6)
    fig_count = 0
    for block in blocks:
        if block[0] == "figure":
            fig_count += 1
            _, filename, caption = block
            add_figure(doc, filename, caption, f"{number}.{fig_count}")
        else:
            render_block(doc, block[0], block[1])
    # No forced page break here: chapters flow continuously, separated by
    # the heading's own spacing and rule line, so a figure or paragraph
    # that spills onto a new page is followed by real content instead of
    # a near-empty page before the next hard break.


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------
def build():
    doc = Document()
    doc.core_properties.author = "Oakar Oo"
    setup_styles(doc)

    add_title_page(doc)
    add_abstract(doc)
    add_toc(doc)
    add_header_footer(doc)

    render_chapter(doc, 1, "Introduction", prose.intro())
    render_chapter(doc, 2, "Background and Literature Review", prose.literature())
    render_chapter(doc, 3, "System Design: The SCES Engine", prose.system_design())
    render_chapter(doc, 4, "Methodology", prose.methodology())
    render_chapter(doc, 5, "Results", prose.results())
    render_chapter(doc, 6, "Computational Cost and Performance", prose.cost_chapter())
    render_chapter(doc, 7, "Discussion", prose.discussion())
    render_chapter(doc, 8, "Limitations", prose.limitations())
    render_chapter(doc, 9, "Future Work", prose.future_work())

    heading = doc.add_heading("10. Conclusion", level=1)
    bottom_border(heading, "D0D7E2", size=6)
    for kind, text in prose.conclusion():
        render_block(doc, kind, text)

    doc.add_page_break()
    doc.add_heading("References", level=1)
    for i, (ref_text, url) in enumerate(prose.REFERENCES, start=1):
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Inches(0.35)
        p.paragraph_format.first_line_indent = Inches(-0.35)
        p.paragraph_format.space_after = Pt(8)
        num = p.add_run(f"[{i}] ")
        num.font.bold = True
        p.add_run(ref_text + " Available: ")
        add_hyperlink(p, url, url, size=9.5)

    doc.add_heading("Appendix A. Glossary", level=1)
    for term, definition in prose.GLOSSARY:
        p = doc.add_paragraph()
        r1 = p.add_run(f"{term}: ")
        r1.font.bold = True
        p.add_run(definition)

    doc.add_heading("Appendix B. Configuration by Run", level=1)
    doc.add_paragraph(
        "The tables below give the exact configuration used in every run "
        "and sweep, read directly from each run's config.json. Earlier "
        "runs (1 and 2) predate parameters introduced later (k_top, "
        "k_provocative, max_sacrifice, the risk-factor lambda) and so "
        "show fewer rows; this reflects the engine's actual history, not "
        "an omission. Sweep 1 and Sweep 2 each tested many parameter "
        "arms rather than one fixed configuration; the table shows the "
        "sweep's own baseline settings, not every arm (Chapter 4 and "
        "Chapter 6.3 cover the arms and their results)."
    )
    CANONICAL_KEYS = [
        "control", "quick_mode", "games_per_condition", "paired",
        "paired_n_openings", "elo_bands", "sweep_elo", "games_per_arm",
        "anchor_elo", "shape_elos", "prob_threshold", "depth_limit",
        "trap_margin", "k_root", "k_top", "k_provocative", "root_multipv",
        "max_sacrifice", "ev_tiebreak_max", "ev_tiebreak_min", "k_inner",
        "maia_multipv", "risk_factor", "lambda_max", "lambda",
        "lambda_schedule", "leaf_nodes", "candidate_depth",
        "quick_eval_nodes", "max_plies", "maia_model", "temperature",
        "seed", "baseline_sub1300_mode", "blend_random_prob", "config_hash",
    ]
    RUN_LABELS = [
        ("run1", "Run 1 (pilot, discarded)"),
        ("run2", "Run 2 (first valid baseline)"),
        ("run3", "Run 3 (validation scale)"),
        ("run4", "Run 4 (fully powered, primary dataset)"),
        ("run5", "Run 5 (paired retest, Elo 600 and 1000)"),
        ("run6", "Run 6 (adaptive risk schedule, in progress)"),
        ("sweep1", "Sweep 1 (hyperparameter search, baseline settings)"),
        ("sweep2", "Sweep 2 (hyperparameter search, baseline settings)"),
    ]
    for i, (run_dir, label) in enumerate(RUN_LABELS):
        cfg_path = REPORT_DIR.parent / "cognimax_run" / run_dir / "config.json"
        if not cfg_path.exists():
            continue
        cfg = json.loads(cfg_path.read_text())
        heading = doc.add_heading(label, level=3)
        if i > 0:
            # Run 1's table is short enough to sit under the chapter intro;
            # every table after that gets its own page so a long one (e.g.
            # Run 6's, with lambda_schedule) never starts mid-page and
            # spills onto an otherwise-empty next page.
            heading.paragraph_format.page_break_before = True
        rows = [[k, str(cfg[k])] for k in CANONICAL_KEYS if k in cfg]
        add_simple_table(doc, ["Parameter", "Value"], rows)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUT))
    print(f"Wrote {OUT} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    build()
