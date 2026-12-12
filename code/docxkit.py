"""docxkit.py - small helpers to write the manuscript files with python-docx, and number formatting /
consistency checks used by 04_manuscript.py."""
import math
import docx
from docx.shared import Pt, Cm, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

MINUS = "−"
FAILS = []


def check(cond, msg):
    """Record a failed consistency check between a statement in the text and the estimates."""
    if not cond:
        FAILS.append(msg)


def num(x, d=2, sign=False):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    s = f"{x:,.{d}f}"
    if s.startswith("-"):
        s = MINUS + s[1:]
        if float(x) > -0.5 * 10 ** (-d):           # avoid "-0.00"
            s = s[1:]
    elif sign and x > 0:
        s = "+" + s
    return s


def pv(p, eq=True):
    """p-value text: 'p < 0.001' or 'p = 0.034' (eq=False returns only the number part)."""
    if p < 0.001:
        return "p < 0.001" if eq else "< 0.001"
    return f"p = {p:.3f}" if eq else f"{p:.3f}"


def pfmt(p):
    """bare p-value number ('0.034' or '< 0.001'); tidy() repairs 'p = < 0.001' -> 'p < 0.001'."""
    return pv(p, eq=False)


def tidy(text):
    """typographic repairs: 'p = < 0.001' and hyphenated quarter ranges (2001Q1-2007Q4, 2020Q2-Q4) -> en dash."""
    import re
    text = text.replace("p = < ", "p < ").replace("p=< ", "p < ")
    text = re.sub(r"(\d{4}Q\d)-(\d{4}Q\d|Q\d)", "\\1–\\2", text)
    return text


def pct(b, d=2, sign=True):
    """coefficient (log points per percentage point) -> percent per point text"""
    return num(100 * b, d, sign)


def stars(p):
    return "***" if p < 0.01 else ("**" if p < 0.05 else ("*" if p < 0.10 else ""))


def new_doc():
    d = docx.Document()
    st = d.styles["Normal"]
    st.font.name = "Times New Roman"; st.font.size = Pt(12)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    st.paragraph_format.space_after = Pt(6)
    st.paragraph_format.line_spacing = 1.5
    for s in ("Heading 1", "Heading 2", "Heading 3"):
        h = d.styles[s]; h.font.name = "Times New Roman"; h.font.color.rgb = None
        h.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    d.styles["Heading 1"].font.size = Pt(13); d.styles["Heading 2"].font.size = Pt(12)
    d.styles["Heading 3"].font.size = Pt(12)
    for sec in d.sections:
        sec.left_margin = sec.right_margin = Inches(1); sec.top_margin = sec.bottom_margin = Inches(1)
    return d


def para(d, text, bold_lead=None, italic=False, align=None, size=None, style=None):
    p = d.add_paragraph(style=style)
    text = tidy(text)
    if bold_lead:
        r = p.add_run(bold_lead); r.bold = True
    r = p.add_run(text); r.italic = italic
    if size:
        for r in p.runs:
            r.font.size = Pt(size)
    if align == "center":
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    return p


def equation(d, text, label):
    p = d.add_paragraph()
    p.paragraph_format.tab_stops.add_tab_stop(Cm(0.8))
    p.paragraph_format.tab_stops.add_tab_stop(Cm(16), alignment=2)
    p.add_run("\t" + text + "\t" + label)
    return p


def _borders(table, top=True, bottom=True):
    tbl = table._tbl
    tblPr = tbl.tblPr
    b = OxmlElement("w:tblBorders")
    for edge in ("top", "bottom"):
        e = OxmlElement(f"w:{edge}"); e.set(qn("w:val"), "single"); e.set(qn("w:sz"), "8"); e.set(qn("w:color"), "000000")
        b.append(e)
    for edge in ("left", "right", "insideV", "insideH"):
        e = OxmlElement(f"w:{edge}"); e.set(qn("w:val"), "nil"); b.append(e)
    tblPr.append(b)


def _cell_bottom_border(cell):
    tcPr = cell._tc.get_or_add_tcPr()
    bd = OxmlElement("w:tcBorders"); e = OxmlElement("w:bottom")
    e.set(qn("w:val"), "single"); e.set(qn("w:sz"), "4"); e.set(qn("w:color"), "000000"); bd.append(e); tcPr.append(bd)


def table(d, title, header, rows, notes=None, source="Authors' own work", size=8.5, first_col_width=None, panel_rows=()):
    """header: list of str; rows: list of lists of str. panel_rows: row indices that are panel titles (merged)."""
    para(d, title, bold_lead=None).runs[0].bold = True
    t = d.add_table(rows=1 + len(rows), cols=len(header))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    _borders(t)
    for j, h in enumerate(header):
        c = t.rows[0].cells[j]; c.text = tidy(h)
        _cell_bottom_border(c)
    for i, r in enumerate(rows, 1):
        if (i - 1) in panel_rows:
            m = t.rows[i].cells[0].merge(t.rows[i].cells[-1]); m.text = tidy(r[0])
            for p in m.paragraphs:
                for run in p.runs:
                    run.italic = True
            continue
        for j, v in enumerate(r):
            t.rows[i].cells[j].text = tidy(v)
    for row in t.rows:
        for j, c in enumerate(row.cells):
            for p in c.paragraphs:
                p.paragraph_format.space_after = Pt(0); p.paragraph_format.line_spacing = 1.0
                if j > 0:
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                for run in p.runs:
                    run.font.size = Pt(size)
    if first_col_width:
        for row in t.rows:
            row.cells[0].width = Cm(first_col_width)
    if notes:
        p = para(d, "Notes: " + notes, size=9); p.paragraph_format.line_spacing = 1.0
    if source:
        p = para(d, "Source(s): " + source, size=9); p.paragraph_format.line_spacing = 1.0
    d.add_paragraph()
    return t


def figure(d, path, caption, width_cm=16, source="Authors' own work"):
    para(d, caption).runs[0].bold = True
    d.add_picture(path, width=Cm(width_cm))
    d.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = para(d, "Source(s): " + source, size=9); p.paragraph_format.line_spacing = 1.0
    d.add_paragraph()
