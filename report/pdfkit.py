"""Minimal IEEE-conference-style two-column typesetting with reportlab.

LaTeX was not available on the build machine, so the paper is typeset from Python:
Times 10 pt body, two 3.5 in columns, numbered section heads, full-width title block,
float-like figures/tables placed in the flow.
"""
from __future__ import annotations

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (BaseDocTemplate, Frame, FrameBreak, Image, KeepTogether,
                                NextPageTemplate, PageTemplate, Paragraph, Spacer, Table,
                                TableStyle)

import os as _os

from reportlab.lib.fonts import addMapping
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

# Embed a Unicode Times face when available (Greek letters, minus sign, arrows);
# fall back to the base-14 Times otherwise.
_FONT_DIR = _os.environ.get("REPORT_FONT_DIR", r"C:\Windows\Fonts")
_TTF = {"Times-Roman": "times.ttf", "Times-Bold": "timesbd.ttf",
        "Times-Italic": "timesi.ttf", "Times-BoldItalic": "timesbi.ttf"}
if all(_os.path.exists(_os.path.join(_FONT_DIR, f)) for f in _TTF.values()):
    for _name, _file in _TTF.items():
        pdfmetrics.registerFont(TTFont("U" + _name, _os.path.join(_FONT_DIR, _file)))
    addMapping("UTimes-Roman", 0, 0, "UTimes-Roman")
    addMapping("UTimes-Roman", 1, 0, "UTimes-Bold")
    addMapping("UTimes-Roman", 0, 1, "UTimes-Italic")
    addMapping("UTimes-Roman", 1, 1, "UTimes-BoldItalic")
    _P = "U"
else:
    _P = ""
R, BD, IT = _P + "Times-Roman", _P + "Times-Bold", _P + "Times-Italic"

PAGE_W, PAGE_H = letter
MARGIN_X = 0.75 * inch
MARGIN_TOP = 0.75 * inch
MARGIN_BOTTOM = 1.0 * inch
GUTTER = 0.25 * inch
COL_W = (PAGE_W - 2 * MARGIN_X - GUTTER) / 2

body = ParagraphStyle("body", fontName=R, fontSize=9.6, leading=11.4,
                      alignment=TA_JUSTIFY, firstLineIndent=10, spaceAfter=0)
body_noindent = ParagraphStyle("body0", parent=body, firstLineIndent=0)
title = ParagraphStyle("title", fontName=R, fontSize=21, leading=25,
                       alignment=TA_CENTER, spaceAfter=8)
author = ParagraphStyle("author", fontName=R, fontSize=10.5, leading=13,
                        alignment=TA_CENTER)
abstract = ParagraphStyle("abstract", fontName=BD, fontSize=8.8, leading=10.4,
                          alignment=TA_JUSTIFY)
h1 = ParagraphStyle("h1", fontName=R, fontSize=9.6, leading=12, alignment=TA_CENTER,
                    spaceBefore=7, spaceAfter=3)
h2 = ParagraphStyle("h2", fontName=IT, fontSize=9.6, leading=12, alignment=TA_LEFT,
                    spaceBefore=4, spaceAfter=1)
caption = ParagraphStyle("caption", fontName=R, fontSize=8, leading=9.4,
                         alignment=TA_JUSTIFY, spaceBefore=2, spaceAfter=6)
tcaption = ParagraphStyle("tcaption", fontName=R, fontSize=8, leading=9.4,
                          alignment=TA_CENTER, spaceBefore=4, spaceAfter=3)
cell = ParagraphStyle("cell", fontName=R, fontSize=7.6, leading=8.8, alignment=TA_CENTER)
cell_l = ParagraphStyle("cell_l", parent=cell, alignment=TA_LEFT)
ref = ParagraphStyle("ref", fontName=R, fontSize=7.8, leading=9.2, alignment=TA_LEFT,
                     leftIndent=14, firstLineIndent=-14, spaceAfter=1.2)
bullet = ParagraphStyle("bullet", parent=body, firstLineIndent=0, leftIndent=10, bulletIndent=2)

_ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"]


class Paper:
    def __init__(self, path):
        self.path = path
        self.story = []
        self.sec = 0
        self.sub = 0
        self.fig = 0
        self.tab = 0

    # ------------------------------------------------------------- blocks
    def title_block(self, title_text, author_lines, abstract_text, keywords):
        self.story += [Paragraph(title_text, title)]
        for line in author_lines:
            self.story.append(Paragraph(line, author))
        self.story += [Spacer(1, 10), FrameBreak()]
        self.story.append(Paragraph("<i>Abstract</i>&#8212;" + abstract_text, abstract))
        self.story.append(Spacer(1, 4))
        self.story.append(Paragraph("<i>Index Terms</i>&#8212;" + keywords, abstract))

    def section(self, name):
        self.sec += 1
        self.sub = 0
        self.story.append(Paragraph(f"{_ROMAN[self.sec - 1]}. {name.upper()}", h1))

    def unnumbered(self, name):
        self.story.append(Paragraph(name.upper(), h1))

    def subsection(self, name):
        self.sub += 1
        self.story.append(Paragraph(f"{chr(64 + self.sub)}. {name}", h2))

    def p(self, text, indent=True):
        self.story.append(Paragraph(text, body if indent else body_noindent))

    def bullets(self, items):
        for it in items:
            self.story.append(Paragraph(it, bullet, bulletText="•"))

    def figure(self, png, cap, width=COL_W, height=None):
        self.fig += 1
        img = Image(png, width=width, height=height or width * 0.62)
        self.story.append(KeepTogether([img, Paragraph(f"Fig. {self.fig}. {cap}", caption)]))
        return self.fig

    def table(self, data, cap, col_widths=None, header_rows=1, font=7.6, align_left_cols=(0,),
              spans=None, rules=None):
        self.tab += 1
        rows = []
        for r, row in enumerate(data):
            out = []
            for c, val in enumerate(row):
                st = ParagraphStyle(f"c{r}{c}", parent=cell_l if c in align_left_cols else cell,
                                    fontSize=font, leading=font + 1.2,
                                    fontName=BD if r < header_rows else R)
                out.append(Paragraph(str(val), st))
            rows.append(out)
        t = Table(rows, colWidths=col_widths, hAlign="CENTER")
        style = [("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.black),
                 ("LINEBELOW", (0, header_rows - 1), (-1, header_rows - 1), 0.5, colors.black),
                 ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.black),
                 ("TOPPADDING", (0, 0), (-1, -1), 0.6),
                 ("BOTTOMPADDING", (0, 0), (-1, -1), 0.6),
                 ("LEFTPADDING", (0, 0), (-1, -1), 2), ("RIGHTPADDING", (0, 0), (-1, -1), 2),
                 ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]
        for sp in spans or []:
            style.append(("SPAN",) + sp)
        for rr in rules or []:
            style.append(("LINEBELOW", (0, rr), (-1, rr), 0.3, colors.grey))
        t.setStyle(TableStyle(style))
        label = f"TABLE {_ROMAN[self.tab - 1]}"
        self.story.append(KeepTogether([Paragraph(f"{label}<br/>{cap}", tcaption), t,
                                        Spacer(1, 6)]))
        return self.tab

    def references(self, refs):
        head = Paragraph("REFERENCES", h1)
        items = [Paragraph(f"[{i}] {r}", ref) for i, r in enumerate(refs, start=1)]
        self.story.append(KeepTogether([head] + items[:2]))  # no orphaned heading
        self.story.extend(items[2:])

    def spacer(self, h=4):
        self.story.append(Spacer(1, h))

    # -------------------------------------------------------------- build
    def build(self, title_height=1.55 * inch):
        doc = BaseDocTemplate(self.path, pagesize=letter, leftMargin=MARGIN_X,
                              rightMargin=MARGIN_X, topMargin=MARGIN_TOP,
                              bottomMargin=MARGIN_BOTTOM, title="", author="")
        top = PAGE_H - MARGIN_TOP
        usable = PAGE_H - MARGIN_TOP - MARGIN_BOTTOM
        title_frame = Frame(MARGIN_X, top - title_height, PAGE_W - 2 * MARGIN_X, title_height,
                            id="title", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
        first_l = Frame(MARGIN_X, MARGIN_BOTTOM, COL_W, usable - title_height, id="fl",
                        leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
        first_r = Frame(MARGIN_X + COL_W + GUTTER, MARGIN_BOTTOM, COL_W, usable - title_height,
                        id="fr", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
        left = Frame(MARGIN_X, MARGIN_BOTTOM, COL_W, usable, id="l",
                     leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
        right = Frame(MARGIN_X + COL_W + GUTTER, MARGIN_BOTTOM, COL_W, usable, id="r",
                      leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)

        def footer(canvas, doc_):
            canvas.saveState()
            canvas.setFont(R, 8)
            canvas.drawCentredString(PAGE_W / 2, 0.55 * inch, str(doc_.page))
            canvas.restoreState()

        doc.addPageTemplates([
            PageTemplate(id="first", frames=[title_frame, first_l, first_r], onPage=footer),
            PageTemplate(id="body", frames=[left, right], onPage=footer)])
        story = [NextPageTemplate("body")] + self.story
        doc.build(story)
