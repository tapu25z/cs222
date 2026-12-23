#!/usr/bin/env python3
"""
Convert the LaTeX Beamer presentation (slide-report/main_uit.tex + parts/*.tex)
into a native, editable 16:9 PowerPoint presentation (slide-report/main_uit.pptx)
preserving the UIT visual theme, all 35 slides, tables, figures, diagrams, and speaker notes.
"""

from __future__ import annotations

import math
import os
from io import BytesIO
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

from PIL import Image, ImageDraw
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

BASE_DIR = Path(__file__).resolve().parent
FIG_DIR = BASE_DIR / "figure"
OUT_PPTX = BASE_DIR / "main_uit.pptx"

# 16:9 widescreen dimensions (13.333 x 7.5 inches)
SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)

# Color palette (exact match to main_uit.tex)
C_CORNER_BLUE = (46, 91, 216)     # #2E5BD8
C_LINE_BLUE   = (79, 189, 242)    # #4FBDF2
C_STRIPE_BLUE = (52, 102, 224)    # #3466E0
C_TRACE_BLUE  = (169, 205, 244)   # #A9CDF4
C_DOT_BLUE    = (181, 218, 249)   # #B5DAF9
C_SECTION_BG  = (12, 76, 136)     # #0C4C88
C_CYAN        = (63, 224, 248)    # #3FE0F8
C_NAVY        = (18, 36, 90)      # #12245A
C_INK         = (38, 48, 66)      # #263042
C_MUTED       = (107, 118, 137)   # #6B7689
C_ACCENT      = (42, 91, 224)     # #2A5BE0
C_ACCENT_SOFT = (238, 243, 254)   # #EEF3FE
C_RULE        = (220, 227, 238)   # #DCE3EE
C_FOOT_GREY   = (154, 163, 178)   # #9AA3B2
C_PANEL       = (242, 245, 251)   # #F2F5FB
C_PAPER_GREEN = (20, 133, 90)     # #14855A
C_WHITE       = (255, 255, 255)


def rgb(c: Tuple[int, int, int]) -> RGBColor:
    return RGBColor(c[0], c[1], c[2])


FONT_MAIN = "Be Vietnam Pro"
FONT_MONO = "Menlo"

TOTAL_SLIDES = 35
FOOTER_TEXT = "Final Project CS222 – SymCode – Group 5"


# =====================================================================
# Background image generators (1920 x 1080, matching TikZ coordinates)
# TikZ coordinate system in main_uit.tex: x in [0, 16], y in [0, 9] (y up)
# =====================================================================
BG_W, BG_H = 1920, 1080


def tx(x_cm: float) -> float:
    return (x_cm / 16.0) * BG_W


def ty(y_cm: float) -> float:
    return (1.0 - y_cm / 9.0) * BG_H


def load_hex_image() -> Image.Image:
    im = Image.open(FIG_DIR / "bg" / "hex.jpg").convert("RGBA")
    return im.resize((BG_W, BG_H), Image.Resampling.LANCZOS)


def paste_hex_poly(
    canvas: Image.Image,
    hex_img: Image.Image,
    poly_cm: Sequence[Tuple[float, float]],
    tint: Tuple[int, int, int],
    opacity: float,
) -> None:
    mask = Image.new("L", (BG_W, BG_H), 0)
    mdraw = ImageDraw.Draw(mask)
    pts = [(tx(x), ty(y)) for x, y in poly_cm]
    mdraw.polygon(pts, fill=255)

    tinted = hex_img.copy()
    overlay = Image.new("RGBA", (BG_W, BG_H), (*tint, int(255 * opacity)))
    tinted = Image.alpha_composite(tinted, overlay)
    canvas.paste(tinted, (0, 0), mask)


def draw_polyline(
    draw: ImageDraw.ImageDraw,
    pts_cm: Sequence[Tuple[float, float]],
    color: Tuple[int, int, int],
    width_px: int = 4,
) -> None:
    pts = [(tx(x), ty(y)) for x, y in pts_cm]
    draw.line(pts, fill=(*color, 255), width=width_px, joint="curve")


def draw_corners(
    canvas: Image.Image,
    hex_img: Image.Image,
    fill_color: Tuple[int, int, int],
    line_color: Tuple[int, int, int],
) -> None:
    paste_hex_poly(canvas, hex_img, [(0, 9), (0.95, 9), (0, 8.18)], fill_color, 0.85)
    paste_hex_poly(canvas, hex_img, [(16, 0), (15.05, 0), (16, 0.82)], fill_color, 0.85)
    draw = ImageDraw.Draw(canvas)
    draw_polyline(draw, [(3.84, 8.92), (1.04, 8.92), (0.10, 8.11), (0.10, 6.88)], line_color, 4)
    draw_polyline(draw, [(12.14, 0.08), (14.96, 0.08), (15.90, 0.89), (15.90, 2.11)], line_color, 4)


def draw_stripes(canvas: Image.Image, color: Tuple[int, int, int]) -> None:
    draw = ImageDraw.Draw(canvas)
    for i in range(6):
        top = 2.93 - 0.49 * i
        bot = top - 0.45
        y0, y1 = int(ty(top)), int(ty(bot))
        x0, x1 = int(tx(0)), int(tx(0.58))
        h = max(1, y1 - y0)
        for dy in range(h):
            t = dy / max(1, h - 1)
            # Blend from color!15!white (top) -> color (bottom)
            f = 0.15 + 0.85 * t
            r = int(255 * (1 - f) + color[0] * f)
            g = int(255 * (1 - f) + color[1] * f)
            b = int(255 * (1 - f) + color[2] * f)
            draw.line([(x0, y0 + dy), (x1, y0 + dy)], fill=(r, g, b, 255))
    # White circle at bottom stripe
    cx, cy = tx(0.29), ty(0.21)
    rad = tx(0.17)
    draw.ellipse([(cx - rad, cy - rad), (cx + rad, cy + rad)], fill=(255, 255, 255, 255))


def draw_trace(
    draw: ImageDraw.ImageDraw,
    pts_cm: Sequence[Tuple[float, float]],
    dot_cm: Tuple[float, float],
) -> None:
    for mirror in (False, True):
        pts = [((16.0 - x) if mirror else x, y) for x, y in pts_cm]
        dx = (16.0 - dot_cm[0]) if mirror else dot_cm[0]
        dy = dot_cm[1]
        draw_polyline(draw, pts, C_TRACE_BLUE, 3)
        cx, cy = tx(dx), ty(dy)
        rad = tx(0.20)
        draw.ellipse(
            [(cx - rad, cy - rad), (cx + rad, cy + rad)],
            fill=(*C_DOT_BLUE, 255),
            outline=(130, 170, 235, 255),
            width=2,
        )


def make_bg_bytes(mode: str, hex_img: Image.Image) -> BytesIO:
    canvas = Image.new("RGBA", (BG_W, BG_H), (255, 255, 255, 255))
    if mode == "content":
        draw_corners(canvas, hex_img, C_CORNER_BLUE, C_LINE_BLUE)
        draw_stripes(canvas, C_STRIPE_BLUE)
    elif mode == "title":
        draw = ImageDraw.Draw(canvas)
        # Top right light blue band
        poly_band = [(tx(7.2), ty(9)), (tx(16), ty(9)), (tx(16), ty(8.8)), (tx(7.4), ty(8.8))]
        draw.polygon(poly_band, fill=(*C_LINE_BLUE, 180))
        paste_hex_poly(canvas, hex_img, [(12.75, 9), (16, 9), (16, 8.6), (13.15, 8.6)], C_CORNER_BLUE, 0.85)
        paste_hex_poly(
            canvas,
            hex_img,
            [(0, 0), (8.86, 0), (8.6, 0.25), (3.3, 0.25), (3.05, 0.40), (0, 0.40)],
            C_CORNER_BLUE,
            0.85,
        )
        cx, cy = tx(0.25), ty(0.20)
        rad = tx(0.13)
        draw = ImageDraw.Draw(canvas)
        draw.ellipse([(cx - rad, cy - rad), (cx + rad, cy + rad)], fill=(255, 255, 255, 255))
        draw_corners(canvas, hex_img, C_CORNER_BLUE, C_LINE_BLUE)
    elif mode == "agenda":
        draw_corners(canvas, hex_img, C_CORNER_BLUE, C_LINE_BLUE)
        draw = ImageDraw.Draw(canvas)
        draw_trace(draw, [(0, 6.65), (1.09, 7.34), (2.91, 7.34)], (3.11, 7.34))
        draw_trace(draw, [(0, 6.07), (1.61, 6.07)], (1.81, 6.07))
        draw_trace(draw, [(0, 4.95), (0.18, 4.95)], (0.38, 4.95))
        draw_trace(draw, [(0, 3.31), (0.28, 3.31)], (0.48, 3.31))
        draw_trace(draw, [(0, 2.41), (1.57, 2.41)], (1.77, 2.41))
        draw_trace(draw, [(0, 1.84), (1.09, 1.10), (2.91, 1.10)], (3.11, 1.10))
        cx, cy = tx(0.25), ty(0.20)
        rad = tx(0.14)
        draw.ellipse([(cx - rad, cy - rad), (cx + rad, cy + rad)], fill=(*C_CORNER_BLUE, 255))
    elif mode == "section":
        canvas = hex_img.copy()
        # Vertical gradient overlay from darker SectionBg to SectionBg
        grad = Image.new("RGBA", (BG_W, BG_H))
        gdraw = ImageDraw.Draw(grad)
        for y in range(BG_H):
            t = y / (BG_H - 1)
            r = int(C_SECTION_BG[0] * (0.78 + 0.22 * t))
            g = int(C_SECTION_BG[1] * (0.78 + 0.22 * t))
            b = int(C_SECTION_BG[2] * (0.78 + 0.22 * t))
            gdraw.line([(0, y), (BG_W, y)], fill=(r, g, b, int(255 * 0.84)))
        canvas = Image.alpha_composite(canvas, grad)
        draw_corners(canvas, hex_img, C_CYAN, C_CYAN)
        draw_stripes(canvas, C_CYAN)

    buf = BytesIO()
    canvas.convert("RGB").save(buf, format="PNG", optimize=True)
    buf.seek(0)
    return buf


# =====================================================================
# PPTX helpers
# =====================================================================
def set_slide_bg(slide, img_bytes: BytesIO) -> None:
    img_bytes.seek(0)
    pic = slide.shapes.add_picture(img_bytes, 0, 0, width=SLIDE_W, height=SLIDE_H)
    # Send picture to back
    spTree = slide.shapes._spTree
    spTree.remove(pic._element)
    spTree.insert(2, pic._element)


def add_logo(slide, x_in: float = 12.42, y_in: float = 0.14, h_in: float = 0.52) -> None:
    logo_path = FIG_DIR / "deck" / "uit_logo.png"
    slide.shapes.add_picture(str(logo_path), Inches(x_in), Inches(y_in), height=Inches(h_in))


def add_textbox(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    margin: Tuple[float, float, float, float] = (0, 0, 0, 0),
):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(margin[0])
    tf.margin_top = Inches(margin[1])
    tf.margin_right = Inches(margin[2])
    tf.margin_bottom = Inches(margin[3])
    return tb, tf


# Rich text run specification:
# str -> normal text
# tuple (text, style_dict) where style_dict may contain:
#   bold, italic, color, size, font, underline, hyperlink
RunSpec = Union[str, Tuple[str, dict]]


def add_runs(
    p,
    runs: Sequence[RunSpec],
    default_size: float = 15,
    default_color: Tuple[int, int, int] = C_INK,
    default_font: str = FONT_MAIN,
    default_bold: bool = False,
) -> None:
    for item in runs:
        if isinstance(item, str):
            text, st = item, {}
        else:
            text, st = item
        r = p.add_run()
        r.text = text
        r.font.name = st.get("font", default_font)
        r.font.size = Pt(st.get("size", default_size))
        r.font.bold = st.get("bold", default_bold)
        r.font.italic = st.get("italic", False)
        r.font.color.rgb = rgb(st.get("color", default_color))
        if st.get("underline"):
            r.font.underline = True
        if st.get("hyperlink"):
            r.hyperlink.address = st["hyperlink"]


def add_note(slide, text: str) -> None:
    if not text:
        return
    notes_slide = slide.notes_slide
    notes_slide.notes_text_frame.text = text


def add_rect(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    fill_color: Optional[Tuple[int, int, int]] = None,
    line_color: Optional[Tuple[int, int, int]] = None,
    line_width_pt: float = 1.0,
    rounded: bool = False,
):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    sh = slide.shapes.add_shape(shape_type, Inches(left), Inches(top), Inches(width), Inches(height))
    if rounded:
        sh.adjustments[0] = 0.08
    if fill_color is not None:
        sh.fill.solid()
        sh.fill.fore_color.rgb = rgb(fill_color)
    else:
        sh.fill.background()
    if line_color is not None:
        sh.line.color.rgb = rgb(line_color)
        sh.line.width = Pt(line_width_pt)
    else:
        sh.line.fill.background()
    return sh


def add_content_chrome(
    slide,
    bg_content: BytesIO,
    section_label: str,
    title: str,
    slide_num: int,
    source: str = "",
) -> None:
    set_slide_bg(slide, bg_content)
    add_logo(slide, x_in=12.40, y_in=0.14, h_in=0.52)

    # Section eyebrow
    _, tf_sec = add_textbox(slide, 0.85, 0.22, 11.0, 0.25)
    p = tf_sec.paragraphs[0]
    add_runs(p, [(section_label.upper(), {"size": 9.5, "bold": True, "color": C_ACCENT})])

    # Frame title
    _, tf_t = add_textbox(slide, 0.85, 0.46, 11.4, 0.55)
    p = tf_t.paragraphs[0]
    add_runs(p, [(title, {"size": 22, "bold": True, "color": C_NAVY})])

    # Accent underline + grey rule
    add_rect(slide, 0.85, 1.04, 0.75, 0.032, fill_color=C_ACCENT)
    add_rect(slide, 1.60, 1.05, 10.65, 0.012, fill_color=C_RULE)

    # Footer left
    _, tf_fl = add_textbox(slide, 0.72, 7.16, 6.0, 0.25)
    p = tf_fl.paragraphs[0]
    add_runs(
        p,
        [(f"{FOOTER_TEXT}   ·   {slide_num} / {TOTAL_SLIDES}", {"size": 8.5, "color": C_FOOT_GREY})],
    )

    # Source right
    if source:
        _, tf_sr = add_textbox(slide, 5.25, 6.95, 6.90, 0.36)
        tf_sr.vertical_anchor = MSO_ANCHOR.BOTTOM
        p = tf_sr.paragraphs[0]
        p.alignment = PP_ALIGN.RIGHT
        add_runs(p, [(source, {"size": 8.0, "color": C_MUTED})])


def add_sub_heading(slide, left: float, top: float, width: float, text: str) -> None:
    _, tf = add_textbox(slide, left, top, width, 0.42)
    p = tf.paragraphs[0]
    add_runs(p, [(text, {"size": 15.5, "bold": True, "color": C_ACCENT})])


def add_bullets(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    items: Sequence[Sequence[RunSpec]],
    size: float = 14.5,
    space_after: float = 8,
    numbered: bool = False,
) -> None:
    _, tf = add_textbox(slide, left, top, width, height)
    for idx, runs in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.22
        if numbered:
            prefix = [(f"{idx + 1}.  ", {"bold": True, "color": C_ACCENT, "size": size})]
        else:
            prefix = [("▪  ", {"bold": True, "color": C_ACCENT, "size": size - 1})]
        add_runs(p, list(prefix) + list(runs), default_size=size, default_color=C_INK)


def add_takeaway(
    slide,
    runs: Sequence[RunSpec],
    top: float = 5.75,
    height: float = 0.85,
    left: float = 0.85,
    width: float = 11.65,
) -> None:
    # Soft blue rounded card
    box = add_rect(slide, left, top, width, height, fill_color=C_ACCENT_SOFT, rounded=True)
    # Left accent bar
    add_rect(slide, left, top, 0.08, height, fill_color=C_ACCENT)
    # Text inside
    _, tf = add_textbox(slide, left + 0.25, top + 0.08, width - 0.40, height - 0.16)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.line_spacing = 1.2
    add_runs(p, runs, default_size=14, default_color=C_INK, default_bold=False)
    return box


def add_code_panel(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    lines: Sequence[Sequence[RunSpec]],
) -> None:
    add_rect(slide, left, top, width, height, fill_color=C_PANEL, line_color=C_RULE, line_width_pt=0.75, rounded=True)
    _, tf = add_textbox(slide, left + 0.22, top + 0.18, width - 0.44, height - 0.36)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    for i, runs in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(5)
        p.line_spacing = 1.2
        add_runs(p, runs, default_size=14, default_color=C_INK, default_font=FONT_MONO)


def set_cell_borders(cell, top=None, bottom=None) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    for tag in ("a:lnL", "a:lnR", "a:lnT", "a:lnB"):
        el = tcPr.find(qn(tag))
        if el is not None:
            tcPr.remove(el)
    # Remove left/right borders explicitly
    for tag in ("a:lnL", "a:lnR"):
        ln = OxmlElement(tag)
        noFill = OxmlElement("a:noFill")
        ln.append(noFill)
        tcPr.append(ln)
    for tag, spec in (("a:lnT", top), ("a:lnB", bottom)):
        ln = OxmlElement(tag)
        if spec is None:
            ln.append(OxmlElement("a:noFill"))
        else:
            w_pt, col = spec
            ln.set("w", str(int(w_pt * 12700)))
            sf = OxmlElement("a:solidFill")
            srgb = OxmlElement("a:srgbClr")
            srgb.set("val", f"{col[0]:02X}{col[1]:02X}{col[2]:02X}")
            sf.append(srgb)
            ln.append(sf)
        tcPr.append(ln)


def add_clean_table(
    slide,
    left: float,
    top: float,
    width: float,
    row_height: float,
    headers: Sequence[str],
    rows: Sequence[Sequence[Union[str, Tuple[str, dict]]]],
    col_widths: Optional[Sequence[float]] = None,
    font_size: float = 13.5,
    midrule_after: Optional[Sequence[int]] = None,
) -> None:
    n_rows = len(rows) + 1
    n_cols = len(headers)
    table_shape = slide.shapes.add_table(
        n_rows, n_cols, Inches(left), Inches(top), Inches(width), Inches(row_height * n_rows)
    )
    tbl = table_shape.table
    # Disable default PowerPoint banded styling
    tbl.first_row = False
    tbl.horz_banding = False

    if col_widths:
        for j, w in enumerate(col_widths):
            tbl.columns[j].width = Inches(w)

    # Header row
    for j, htext in enumerate(headers):
        cell = tbl.cell(0, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = rgb(C_PANEL)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        set_cell_borders(cell, top=(1.5, C_NAVY), bottom=(1.0, C_NAVY))
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
        add_runs(p, [(htext, {"size": font_size, "bold": True, "color": C_NAVY})])

    mid_set = set(midrule_after or [])
    for i, row in enumerate(rows):
        is_last = i == len(rows) - 1
        for j, val in enumerate(row):
            cell = tbl.cell(i + 1, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = rgb(C_WHITE)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            bot_border = (1.5, C_NAVY) if is_last else ((0.9, C_MUTED) if i in mid_set else (0.5, C_RULE))
            set_cell_borders(cell, top=None, bottom=bot_border)
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            if isinstance(val, tuple):
                add_runs(p, [val], default_size=font_size, default_color=C_INK)
            else:
                add_runs(p, [(val, {"size": font_size, "color": C_INK})])


def add_section_slide(
    prs: Presentation,
    bg_section: BytesIO,
    num_str: str,
    title: str,
    tagline: str,
    agenda_line: str = "",
) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, bg_section)
    add_logo(slide, x_in=12.40, y_in=0.14, h_in=0.52)

    # Big number "01" .. "06"
    _, tf_num = add_textbox(slide, 0.75, 2.50, 2.1, 1.8)
    p = tf_num.paragraphs[0]
    p.alignment = PP_ALIGN.RIGHT
    add_runs(p, [(f"0{num_str}", {"size": 76, "bold": True, "color": C_CYAN})])

    # Vertical divider line
    add_rect(slide, 3.05, 2.35, 0.02, 2.45, fill_color=(120, 175, 220))

    # Right text block
    _, tf = add_textbox(slide, 3.30, 2.30, 9.2, 2.8)
    p0 = tf.paragraphs[0]
    add_runs(p0, [(f"PHẦN {num_str}", {"size": 12, "bold": True, "color": C_CYAN})])
    p0.space_after = Pt(6)

    p1 = tf.add_paragraph()
    add_runs(p1, [(title, {"size": 34, "bold": True, "color": C_WHITE})])
    p1.space_after = Pt(6)

    if tagline:
        p2 = tf.add_paragraph()
        add_runs(p2, [(tagline, {"size": 18, "color": C_CYAN})])
        p2.space_after = Pt(14)

    # Cyan short rule
    rule_y = 4.10 if tagline else 3.65
    add_rect(slide, 3.30, rule_y, 1.0, 0.04, fill_color=C_CYAN)

    if agenda_line:
        _, tf_ag = add_textbox(slide, 3.30, rule_y + 0.22, 9.0, 0.6)
        pa = tf_ag.paragraphs[0]
        add_runs(pa, [(agenda_line, {"size": 16, "color": C_WHITE})])

    # Footer
    _, tf_f = add_textbox(slide, 1.00, 7.12, 6.0, 0.28)
    pf = tf_f.paragraphs[0]
    add_runs(pf, [(FOOTER_TEXT, {"size": 8.5, "color": (215, 232, 248)})])


def add_arrow_right(slide, x1: float, y: float, x2: float) -> None:
    conn = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y), Inches(x2), Inches(y))
    conn.line.color.rgb = rgb(C_MUTED)
    conn.line.width = Pt(1.75)
    # Add arrowhead at tailEnd
    ln = conn.line._get_or_add_ln()
    tailEnd = OxmlElement("a:tailEnd")
    tailEnd.set("type", "triangle")
    tailEnd.set("w", "med")
    tailEnd.set("len", "med")
    ln.append(tailEnd)


def add_diagram_box(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    text: str,
    style: str = "base",
) -> None:
    if style == "main":
        fill, line, fg, bold = C_ACCENT, C_ACCENT, C_WHITE, True
    elif style == "new":
        fill, line, fg, bold = C_ACCENT_SOFT, C_ACCENT, C_NAVY, True
    else:
        fill, line, fg, bold = C_PANEL, C_RULE, C_INK, False
    sh = add_rect(slide, left, top, width, height, fill_color=fill, line_color=line, line_width_pt=1.25, rounded=True)
    tf = sh.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    add_runs(p, [(text, {"size": 13.5, "bold": bold, "color": fg})])


def fit_picture(slide, img_path: Path, box_left: float, box_top: float, box_w: float, box_h: float, border: bool = True):
    with Image.open(img_path) as im:
        iw, ih = im.size
    aspect = iw / ih
    box_aspect = box_w / box_h
    if aspect > box_aspect:
        w = box_w
        h = w / aspect
    else:
        h = box_h
        w = h * aspect
    x = box_left + (box_w - w) / 2.0
    y = box_top + (box_h - h) / 2.0
    if border:
        add_rect(slide, x - 0.04, y - 0.04, w + 0.08, h + 0.08, fill_color=C_WHITE, line_color=C_RULE, line_width_pt=0.75)
    slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))


# =====================================================================
# Build all 35 slides
# =====================================================================
def build_presentation() -> None:
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    blank = prs.slide_layouts[6]

    hex_img = load_hex_image()
    bg_title = make_bg_bytes("title", hex_img)
    bg_agenda = make_bg_bytes("agenda", hex_img)
    bg_section = make_bg_bytes("section", hex_img)
    bg_content = make_bg_bytes("content", hex_img)

    # ------------------------------------------------------------------
    # Slide 1: Title
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    set_slide_bg(s, bg_title)
    add_logo(s, x_in=0.45, y_in=0.25, h_in=0.56)

    _, tf = add_textbox(s, 1.15, 0.28, 6.2, 0.55)
    p = tf.paragraphs[0]
    add_runs(p, [("ĐẠI HỌC QUỐC GIA TP. HỒ CHÍ MINH", {"size": 10.5, "color": C_NAVY})])
    p2 = tf.add_paragraph()
    add_runs(p2, [("TRƯỜNG ĐẠI HỌC CÔNG NGHỆ THÔNG TIN", {"size": 11, "bold": True, "color": C_NAVY})])

    _, tf = add_textbox(s, 1.0, 1.48, 11.33, 0.35)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    add_runs(p, [("ĐỒ ÁN CUỐI KỲ CS222 · XỬ LÍ NGÔN NGỮ TỰ NHIÊN NÂNG CAO", {"size": 11.5, "bold": True, "color": C_ACCENT})])

    _, tf = add_textbox(s, 1.0, 1.98, 11.33, 1.05)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    add_runs(p, [("SymCode", {"size": 52, "bold": True, "color": C_NAVY})])

    _, tf = add_textbox(s, 1.0, 3.12, 11.33, 0.65)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    add_runs(p, [("Suy luận toán học bằng mã có thể kiểm chứng", {"size": 21, "bold": True, "color": C_ACCENT})])

    add_rect(s, 5.92, 3.92, 1.50, 0.05, fill_color=C_ACCENT)

    # Metadata left (Paper)
    _, tf = add_textbox(s, 0.90, 4.55, 3.65, 1.55)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.RIGHT
    add_runs(p, [("BÀI BÁO GỐC", {"size": 11, "bold": True, "color": C_MUTED})])
    p.space_after = Pt(6)
    p = tf.add_paragraph()
    p.alignment = PP_ALIGN.RIGHT
    add_runs(p, [("Bagheri Nezhad et al. (2026)", {"size": 14.5, "bold": True, "color": C_NAVY})])
    p.space_after = Pt(3)
    p = tf.add_paragraph()
    p.alignment = PP_ALIGN.RIGHT
    add_runs(p, [("EACL 2026\narXiv:2510.25975v2", {"size": 11.5, "color": C_MUTED})])

    # Vertical divider
    add_rect(s, 4.92, 4.55, 0.02, 1.25, fill_color=C_RULE)

    # Metadata right (Presenters)
    _, tf = add_textbox(s, 5.28, 4.55, 7.2, 1.55)
    p = tf.paragraphs[0]
    add_runs(p, [("NGƯỜI TRÌNH BÀY", {"size": 11, "bold": True, "color": C_MUTED})])
    p.space_after = Pt(6)
    p = tf.add_paragraph()
    add_runs(p, [("Bùi Huỳnh Tây - Lê Thiên Quân - Đoàn Hồng Bảo", {"size": 16, "bold": True, "color": C_INK})])
    p.space_after = Pt(3)
    p = tf.add_paragraph()
    add_runs(p, [("Nhóm 5 - Khoa học Máy tính — UIT", {"size": 11.5, "color": C_MUTED})])

    # ------------------------------------------------------------------
    # Slide 2: Agenda
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    set_slide_bg(s, bg_agenda)
    add_logo(s, x_in=12.40, y_in=0.14, h_in=0.52)

    _, tf = add_textbox(s, 2.05, 1.45, 9.5, 0.85)
    p = tf.paragraphs[0]
    add_runs(p, [("Nội dung trình bày", {"size": 36, "bold": True, "color": C_NAVY})])

    agenda_items = [
        ("01.", "Bài toán & phương pháp"),
        ("02.", "Đóng góp của SymCode"),
        ("03.", "Thiết lập & kết quả reproduce"),
        ("04.", "Mở rộng thực nghiệm (dataset mới)"),
        ("05.", "Phương pháp cải tiến (dataset cũ & mới)"),
        ("06.", "Phân tích kết quả"),
    ]
    _, tf = add_textbox(s, 2.05, 2.45, 9.5, 4.1)
    for idx, (num, label) in enumerate(agenda_items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(14)
        add_runs(
            p,
            [
                (f"{num}   ", {"size": 18, "bold": True, "color": C_ACCENT}),
                (label, {"size": 18, "bold": True, "color": C_INK}),
            ],
        )

    _, tf_f = add_textbox(s, 3.5, 7.12, 6.33, 0.25)
    pf = tf_f.paragraphs[0]
    pf.alignment = PP_ALIGN.CENTER
    add_runs(pf, [(FOOTER_TEXT, {"size": 8.5, "color": C_FOOT_GREY})])
    add_note(s, "Giới thiệu bố cục 6 phần của bài thuyết trình về SymCode.")

    # ==================================================================
    # PART 1: PROBLEM & PHƯƠNG PHÁP
    # ==================================================================
    # Slide 3: Section 1
    add_section_slide(
        prs,
        bg_section,
        "1",
        "Problem & Phương pháp",
        "Hạn chế của suy luận văn bản và kiến trúc SymCode",
    )

    sec1 = "1. Problem & Phương pháp"

    # Slide 4 (1.1): Problem
    s = prs.slides.add_slide(blank)
    add_content_chrome(s, bg_content, sec1, "Bài toán: Hạn chế của suy luận toán học bằng văn bản", 4, "Nezhad et al., 2026 · Section 1 & 2")
    add_sub_heading(s, 0.85, 1.40, 5.6, "1. Suy luận văn bản (CoT / ToT) [Wei et al., 2022; Yao et al., 2023]")
    add_bullets(
        s, 0.85, 2.15, 5.6, 3.0,
        [
            ["Sai số số học và logic tích lũy qua nhiều bước."],
            ["Khó kiểm tra; không có tín hiệu lỗi rõ ràng."],
        ],
    )
    add_sub_heading(s, 6.85, 1.40, 5.6, "2. Hạn chế của các giải pháp thay thế")
    add_bullets(
        s, 6.85, 2.15, 5.6, 3.0,
        [
            [("Fine-tuning / RL", {"bold": True}), " (rStar-Math; Guan et al., 2025): Tốn dữ liệu và compute."],
            [("PAL", {"bold": True}), " (Gao et al., 2023): Dùng code để tính số; thiếu kiểm chứng ràng buộc."],
        ],
    )
    add_takeaway(s, ["Motivation của SymCode: biểu diễn lời giải bằng code để chạy và verify."], top=5.35, height=0.80)
    add_note(s, "Trình bày bối cảnh: LLMs gặp khó với toán phức tạp vì ngôn ngữ tự nhiên mơ hồ và không có cơ chế verify tự động.")

    # Slide 5 (1.2): Method Overview (Fig 1)
    s = prs.slides.add_slide(blank)
    add_content_chrome(s, bg_content, sec1, "Tổng quan kiến trúc SymCode & SymCode+", 5, "Figure 1 · Nezhad et al., 2026")
    fit_picture(s, FIG_DIR / "symcode" / "fig1_framework.png", 1.25, 1.25, 10.8, 4.15, border=True)

    cols = [
        ("1. Generation", "LLM chuyển đề thành script SymPy tự chứa."),
        ("2. Execution", "Python chạy script và các lệnh assert."),
        ("3. Self-Debug Loop", "Lỗi và traceback được gửi lại để model sửa code."),
    ]
    for idx, (ctitle, cbody) in enumerate(cols):
        cx = 0.85 + idx * 4.0
        _, tf = add_textbox(s, cx, 5.60, 3.65, 1.2)
        p = tf.paragraphs[0]
        add_runs(p, [(ctitle, {"size": 14.5, "bold": True, "color": C_NAVY})])
        p.space_after = Pt(4)
        p2 = tf.add_paragraph()
        add_runs(p2, [(cbody, {"size": 12.5, "color": C_INK})])
    add_note(s, "Giải thích luồng hoạt động 3 bước: Sinh code SymPy -> Chạy trong Sandbox -> Nếu lỗi thì kích hoạt vòng lặp tự gỡ lỗi SymCode+.")

    # Slide 6 (1.3): Prompt Template (Listing 1)
    s = prs.slides.add_slide(blank)
    add_content_chrome(s, bg_content, sec1, "Instruction của Prompt SymCode", 6, "Listing 1 · Section 3.1")
    fit_picture(s, FIG_DIR / "symcode" / "listing1_prompt.png", 0.85, 1.30, 5.05, 5.45, border=True)
    add_bullets(
        s, 6.20, 1.45, 6.25, 5.3,
        [
            ["Import SymPy (Meurer et al., 2017) để tính chính xác."],
            ["Trước khi viết code, viết comment từng bước mô tả hướng giải."],
            ["Khai báo biến và ràng buộc trước khi giải toán."],
            ["Đặt tên rõ cho biến trung gian."],
            ["Dùng ", ("assert", {"font": FONT_MONO}), " thế nghiệm vào đề bài và kiểm tra miền nghiệm."],
            ["In đáp án trong ", (r"\boxed{}", {"font": FONT_MONO}), " để chuẩn hóa hiển thị và so sánh."],
        ],
        size=14.5,
        space_after=11,
        numbered=True,
    )

    # ==================================================================
    # PART 2: NOVELTY
    # ==================================================================
    # Slide 7: Section 2
    add_section_slide(prs, bg_section, "2", "Novelty", "Những đóng góp cốt lõi của SymCode")
    sec2 = "2. Novelty"

    # Slide 8 (2.1): Novelty 1
    s = prs.slides.add_slide(blank)
    add_content_chrome(s, bg_content, sec2, "Novelty 1: Reasoning-as-Code", 8, "Bagheri Nezhad et al. (2026), Section 3.1.")
    add_sub_heading(s, 0.85, 1.50, 4.8, "Ý tưởng")
    add_bullets(
        s, 0.85, 2.05, 4.8, 2.8,
        [
            ["Mã chương trình là dấu vết suy luận."],
            ["SymPy giữ phép biến đổi ở dạng ký hiệu chính xác."],
        ],
    )
    add_sub_heading(s, 6.05, 1.50, 6.4, "Ví dụ: giải (x + 1)² = 9")
    add_code_panel(
        s, 6.05, 2.05, 6.40, 2.10,
        [
            ["x = sp.symbols('x')"],
            ["sp.solve((x + 1)**2 - 9, x)"],
            [("[-4, 2]", {"bold": True, "color": C_NAVY})],
        ],
    )
    add_takeaway(s, ["Model mã hóa các bước giải thành phép tính có thể chạy lại."], top=5.20, height=0.82)

    # Slide 9 (2.2): Novelty 2
    s = prs.slides.add_slide(blank)
    add_content_chrome(s, bg_content, sec2, "Novelty 2: Problem Scaffolding", 9, "Bagheri Nezhad et al. (2026), Section 3.1.")
    add_sub_heading(s, 0.85, 1.50, 4.8, "Ý tưởng")
    add_bullets(
        s, 0.85, 2.05, 4.8, 2.8,
        [
            ["Khai báo miền của biến trước khi giải."],
            ["Dùng điều kiện đề bài để lọc nghiệm."],
        ],
    )
    add_sub_heading(s, 6.05, 1.50, 6.4, "Ví dụ: x² = 4, với x là số nguyên dương")
    add_code_panel(
        s, 6.05, 2.05, 6.40, 2.25,
        [
            [("x = sp.symbols('x', integer=True, positive=True)", {"size": 12.5})],
            [("Nghiệm đại số: -2, 2", {"font": FONT_MAIN, "color": C_MUTED})],
            [("Thỏa miền x > 0: ", {"font": FONT_MAIN}), ("2", {"font": FONT_MAIN, "bold": True, "color": C_PAPER_GREEN})],
        ],
    )
    add_takeaway(s, ["Scaffolding đưa điều kiện bài toán vào biểu diễn trước khi chọn nghiệm."], top=5.20, height=0.82)

    # Slide 10 (2.3): Novelty 3
    s = prs.slides.add_slide(blank)
    add_content_chrome(s, bg_content, sec2, "Novelty 3: Assert Verification", 10, "Bagheri Nezhad et al. (2026), Section 3.1.")
    add_sub_heading(s, 0.85, 1.50, 4.8, "Ý tưởng")
    add_bullets(
        s, 0.85, 2.05, 4.8, 2.8,
        [
            ["Thế nghiệm vào phương trình gốc."],
            ["Kiểm tra thêm miền nghiệm theo đề bài."],
        ],
    )
    add_sub_heading(s, 6.05, 1.50, 6.4, "Ví dụ: 2x + 1 = 7, yêu cầu x > 0")
    add_code_panel(
        s, 6.05, 2.05, 6.40, 2.20,
        [
            ["sol = 3"],
            ["assert 2*sol + 1 == 7"],
            ["assert sol > 0    ", ("✓", {"font": FONT_MAIN, "bold": True, "color": C_PAPER_GREEN, "size": 16})],
        ],
    )
    add_takeaway(s, ["Assert bắt lỗi nếu nghiệm không thỏa phương trình hoặc điều kiện đã mã hóa."], top=5.20, height=0.82)

    # Slide 11 (2.4): Novelty 4
    s = prs.slides.add_slide(blank)
    add_content_chrome(s, bg_content, sec2, "Novelty 4: Self-Debugging", 11, "Bagheri Nezhad et al. (2026), Section 3.2; project reproduction setup.")
    add_sub_heading(s, 0.85, 1.50, 4.8, "Ý tưởng")
    add_bullets(
        s, 0.85, 2.05, 4.8, 2.8,
        [
            ["Python trả lỗi cụ thể khi script hỏng."],
            ["Model nhận traceback và thử sửa code."],
        ],
    )
    add_sub_heading(s, 6.05, 1.50, 6.4, "Ví dụ: lỗi gõ tên hàm")
    add_code_panel(
        s, 6.05, 2.05, 6.40, 2.25,
        [
            [("Lần đầu: ", {"font": FONT_MAIN}), "sp.solv(...)"],
            [("Lỗi: ", {"font": FONT_MAIN}), ("AttributeError", {"color": (190, 45, 45)}), (" — không có hàm ", {"font": FONT_MAIN}), "solv"],
            [("Sửa: ", {"font": FONT_MAIN}), "sp.solve(...)    ", ("✓", {"font": FONT_MAIN, "bold": True, "color": C_PAPER_GREEN, "size": 16})],
        ],
    )
    add_takeaway(s, ["Trong reproduce, SymCode+ cho phép tối đa hai lượt sửa từ traceback."], top=5.20, height=0.82)

    # ==================================================================
    # PART 3: REPRODUCE EXPERIMENTS
    # ==================================================================
    # Slide 12: Section 3
    add_section_slide(prs, bg_section, "3", "Reproduce Experiments", "Thiết lập tái lập thực nghiệm theo bài báo gốc")
    sec3 = "3. Reproduce Experiments"

    # Slide 13 (3.1): Reproduction Setup
    s = prs.slides.add_slide(blank)
    add_content_chrome(s, bg_content, sec3, "Thiết lập reproduce", 13, "Reproduction logs; OlympiadBench-200 lấy mẫu theo subject, seed 42.")
    add_sub_heading(s, 0.85, 1.45, 3.65, "Model & decoding")
    add_bullets(
        s, 0.85, 2.00, 3.65, 3.1,
        [
            [("gpt-oss:20b", {"font": FONT_MONO, "size": 13.5}), " qua Ollama API"],
            ["Reasoning: ", ("HIGH", {"bold": True}), " (32,768 tokens)"],
            ["Tối đa 2 lượt self-debug"],
        ],
        size=14,
    )
    add_sub_heading(s, 4.80, 1.45, 3.75, "Bộ dữ liệu")
    add_bullets(
        s, 4.80, 2.00, 3.75, 3.1,
        [
            ["MATH-500: 500 bài"],
            ["OlympiadBench-200: mẫu phân tầng 200 bài"],
            ["AIME 2024+2025: 60 bài"],
        ],
        size=14,
    )
    add_sub_heading(s, 8.85, 1.45, 3.65, "So sánh")
    add_bullets(
        s, 8.85, 2.00, 3.65, 3.1,
        [
            ["CoT, Decomposition"],
            ["SymCode: lần chạy đầu"],
            ["SymCode+: sau debug"],
        ],
        size=14,
    )
    add_takeaway(s, ["Cùng model, pipeline và grader cho toàn bộ thực nghiệm (reasoning HIGH, giới hạn 32k output tokens gồm cả thinking)."], top=5.35, height=0.85)
    add_note(s, "Báo cáo chạy thực tế của nhóm với gpt-oss:20b ở chế độ reasoning HIGH. Paper dùng full OlympiadBench; kết quả của nhóm dùng tập con 200 bài.")

    # Slide 14 (3.2): Our reproduced results
    s = prs.slides.add_slide(blank)
    add_content_chrome(
        s, bg_content, sec3,
        "Kết quả reproduce: SymCode+ cải thiện rõ trên bài khó",
        14,
        "Kết quả nhóm (gpt-oss:20b, reasoning HIGH, 32k tokens); paper dùng OlympiadBench đầy đủ (674 bài).",
    )
    add_clean_table(
        s, 1.35, 1.65, 10.6, 0.65,
        headers=["Dataset", "CoT", "Decomp.", "SymCode (1st)", "SymCode+"],
        rows=[
            ["AIME 24+25", "65.0%", "70.0%", "66.7%", ("81.7%", {"bold": True, "color": C_PAPER_GREEN})],
            ["MATH-500", "94.2%", ("96.4%", {"bold": True, "color": C_PAPER_GREEN}), "84.4%", "95.8%"],
            ["OlympiadBench-200", "71.5%", "73.5%", "61.5%", ("77.0%", {"bold": True, "color": C_PAPER_GREEN})],
        ],
        col_widths=[3.2, 1.6, 1.8, 2.2, 1.8],
        font_size=14.5,
    )
    add_takeaway(
        s,
        [
            "SymCode+ vượt baseline văn bản tốt nhất ",
            ("+11.7 pp", {"bold": True}),
            " trên AIME (p = 0.016), ",
            ("+3.5 pp", {"bold": True}),
            " trên OB-200; ngang ngửa trên MATH-500 (−0.6 pp, p = 0.63).",
        ],
        top=5.15,
        height=0.92,
    )
    add_note(s, "Nhấn mạnh xu hướng chính: SymCode chạy 1 lượt chưa vượt prose, nhưng sau tối đa 2 lượt self-debug (SymCode+) thì bứt hẳn lên trên các bài toán khó (AIME và OlympiadBench).")

    # ==================================================================
    # PART 4: MỞ RỘNG THỰC NGHIỆM (SCIBENCH PHYSICS)
    # ==================================================================
    # Slide 15: Section 4
    add_section_slide(
        prs, bg_section, "4",
        "Mở rộng thực nghiệm",
        "Đánh giá phương pháp cũ trên dataset Vật lý mới",
        "SciBench Physics · kết quả baseline · tập câu khó",
    )
    sec4 = "4. Mở rộng thực nghiệm"

    # Slide 16 (4.1): SciBench Physics introduction
    s = prs.slides.add_slide(blank)
    add_content_chrome(s, bg_content, sec4, "Dataset mới: SciBench Physics", 16, "SciBench (Wang et al., 2024) · cấu hình results/scibench_physics_*high_32768*.")
    add_sub_heading(s, 0.85, 1.45, 5.6, "Cấu trúc dữ liệu")
    add_bullets(
        s, 0.85, 2.00, 5.6, 3.2,
        [
            ["Trích từ ", ("SciBench", {"bold": True}), " (Wang et al., 2024), chọn 3 sách Vật lý: ", ("fund", {"font": FONT_MONO, "size": 13}), ", ", ("class", {"font": FONT_MONO, "size": 13}), ", ", ("thermo", {"font": FONT_MONO, "size": 13}), "."],
            ["Tổng cộng ", ("227 bài", {"bold": True}), " tính toán định lượng cấp đại học."],
            ["Đề dài, chứa nhiều đại lượng, hằng số, đơn vị và giả thiết vật lý."],
        ],
        size=14,
    )
    add_sub_heading(s, 6.85, 1.45, 5.6, "Thiết lập đánh giá")
    add_bullets(
        s, 6.85, 2.00, 5.6, 3.2,
        [
            ["Model: ", ("gpt-oss:20b", {"font": FONT_MONO, "size": 13}), " qua Ollama API."],
            [("Reasoning:", {"bold": True}), " ", ("high", {"font": FONT_MONO, "size": 13}), ", giới hạn ", ("32,768", {"bold": True}), " output tokens (gồm cả thinking)."],
            [("Chấm điểm:", {"bold": True}), " sai số tương đối ", ("5%", {"bold": True}), " đúng chuẩn SciBench."],
            [("SymCode+:", {"bold": True}), " tối đa ", ("2 lượt", {"bold": True}), " self-debug/repair."],
        ],
        size=14,
    )
    add_takeaway(s, ["Câu hỏi mở rộng: lợi thế của SymCode+ có giữ được khi chuyển từ Toán thuần sang Vật lý ứng dụng?"], top=5.45, height=0.82)
    add_note(s, "Giới thiệu SciBench Physics là phép thử out-of-domain thực tế hơn: nhiều đại lượng, hằng số và điều kiện vật lý hơn so với AIME/MATH-500.")

    # Slide 17 (4.2): Old methods on SciBench Physics
    s = prs.slides.add_slide(blank)
    add_content_chrome(s, bg_content, sec4, "Phương pháp cũ trên SciBench Physics", 17, "Kết quả nhóm · scibench_physics_gpt-oss-20b_high_32768_cot_symcode.jsonl.")
    add_sub_heading(s, 0.85, 1.35, 6.0, "Độ chính xác · Reasoning HIGH")
    add_clean_table(
        s, 2.15, 2.05, 9.0, 0.65,
        headers=["Phương pháp", "Accuracy", "So với CoT"],
        rows=[
            ["CoT", "66.1%", "--"],
            ["SymCode (lần đầu)", "63.9%", "−2.2 pp"],
            [("SymCode+ (2 lượt repair)", {"bold": True}), ("77.1%", {"bold": True, "color": C_PAPER_GREEN}), ("+11.0 pp", {"bold": True, "color": C_PAPER_GREEN})],
        ],
        col_widths=[4.4, 2.3, 2.3],
        font_size=14.5,
    )
    add_takeaway(s, ["SymCode+ vẫn thắng rõ trên Vật lý (+11.0 pp so với CoT) nhờ vòng lặp tự sửa lỗi."], top=5.30, height=0.82)
    add_note(s, "Trình bày kết quả baseline trên toàn bộ 227 bài SciBench Physics.")

    # Slide 18 (4.3): Bottleneck & 47 hard problems
    s = prs.slides.add_slide(blank)
    add_content_chrome(s, bg_content, sec4, "Nút thắt còn lại trên SciBench Physics", 18, "Tập lọc all3wrong (47 bài) từ SciBench Physics.")
    add_sub_heading(s, 0.85, 1.45, 8.0, "Phân tích lỗi từ các phương pháp cũ")
    add_bullets(
        s, 0.85, 2.05, 11.4, 3.0,
        [
            [("SymCode 1 lượt", {"bold": True}), " thấp hơn CoT nhẹ (−2.2 pp) do lỗi code và thiết lập công thức ban đầu."],
            [("Repair loop", {"bold": True}), " giúp tăng vọt ", ("+13.2 pp", {"bold": True}), " (từ 63.9% lên 77.1%)."],
            ["Tuy nhiên, vẫn còn ", ("47/227 câu (20.7%)", {"bold": True}), " mà cả CoT, SymCode và SymCode+ đều ", ("sai", {"bold": True}), "."],
        ],
        size=15,
        space_after=12,
    )
    add_takeaway(s, ["47 câu khó nhất (cả 3 baseline đều sai) được lọc ra làm phép thử khắt khe nhất cho phương pháp mới."], top=5.25, height=0.82)
    add_note(s, "Nhấn mạnh tập 47 câu all3wrong được lọc ra làm phép thử khắt khe nhất cho phương pháp mới.")

    # ==================================================================
    # PART 5: PHƯƠNG PHÁP CẢI TIẾN
    # ==================================================================
    # Slide 19: Section 5
    add_section_slide(
        prs, bg_section, "5",
        "Phương pháp cải tiến",
        "Đề xuất SymPlanner & ablation PlanOnly",
        "Kiến trúc · SciBench khó · AIME & MATH-500",
    )
    sec5 = "5. Phương pháp cải tiến"

    # Slide 20 (5.1): Proposed Method SymPlanner & PlanOnly (Native diagram!)
    s = prs.slides.add_slide(blank)
    add_content_chrome(s, bg_content, sec5, "Đề xuất: Kiến trúc SymPlanner và ablation PlanOnly", 20, "Cài đặt tại run_ollama_benchmark.py và method/paper_prompts.py.")

    # Clean, non-overlapping 3-row flowchart
    bh = 0.72
    rows_y = [1.80, 2.95, 4.10]

    # Row 1: SymCode+
    y = rows_y[0]
    _, tf = add_textbox(s, 0.90, y + 0.14, 1.85, 0.45)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.RIGHT
    add_runs(p, [("SymCode+", {"size": 15, "bold": True, "color": C_NAVY})])
    add_diagram_box(s, 3.00, y, 1.35, bh, "Đề bài", "base")
    add_arrow_right(s, 4.38, y + bh / 2, 5.15)
    add_diagram_box(s, 5.20, y, 4.45, bh, "Sinh code SymPy + Repair (≤ 2)", "base")
    add_arrow_right(s, 9.68, y + bh / 2, 10.45)
    add_diagram_box(s, 10.50, y, 1.45, bh, "Đáp án", "base")

    # Row 2: PlanOnly
    y = rows_y[1]
    _, tf = add_textbox(s, 0.90, y + 0.14, 1.85, 0.45)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.RIGHT
    add_runs(p, [("PlanOnly", {"size": 15, "bold": True, "color": C_NAVY})])
    add_diagram_box(s, 3.00, y, 1.35, bh, "Đề bài", "base")
    add_arrow_right(s, 4.38, y + bh / 2, 4.95)
    add_diagram_box(s, 5.00, y, 1.65, bh, "Plan", "new")
    add_arrow_right(s, 6.68, y + bh / 2, 7.20)
    add_diagram_box(s, 7.25, y, 2.75, bh, "Code + Repair (≤ 2)", "base")
    add_arrow_right(s, 10.03, y + bh / 2, 10.45)
    add_diagram_box(s, 10.50, y, 1.45, bh, "Đáp án", "base")

    # Row 3: SymPlanner
    y = rows_y[2]
    _, tf = add_textbox(s, 0.90, y + 0.14, 1.85, 0.45)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.RIGHT
    add_runs(p, [("SymPlanner", {"size": 15, "bold": True, "color": C_ACCENT})])
    add_diagram_box(s, 3.00, y, 1.35, bh, "Đề bài", "base")
    add_arrow_right(s, 4.38, y + bh / 2, 4.75)
    add_diagram_box(s, 4.80, y, 1.40, bh, "Extract", "main")
    add_arrow_right(s, 6.23, y + bh / 2, 6.60)
    add_diagram_box(s, 6.65, y, 1.25, bh, "Plan", "new")
    add_arrow_right(s, 7.93, y + bh / 2, 8.28)
    add_diagram_box(s, 8.33, y, 1.85, bh, "Code + Repair (≤ 2)", "base")
    add_arrow_right(s, 10.21, y + bh / 2, 10.45)
    add_diagram_box(s, 10.50, y, 1.45, bh, "Đáp án", "base")

    add_takeaway(
        s,
        [
            "PlanOnly đóng vai trò ablation: chênh lệch ",
            ("SymPlanner − PlanOnly", {"bold": True}),
            " tách riêng đúng tác dụng của bước ",
            ("Extract", {"bold": True}),
            ".",
        ],
        top=5.40,
        height=0.82,
    )

    # Slide 21 (5.2): Details of SymPlanner stages
    s = prs.slides.add_slide(blank)
    add_content_chrome(s, bg_content, sec5, "Chi tiết các bước trong SymPlanner", 21, "Thiết kế prompt trong method/paper_prompts.py.")
    add_sub_heading(s, 0.85, 1.45, 5.6, "1. Extract (chuẩn hóa dữ kiện)")
    add_bullets(
        s, 0.85, 2.00, 5.6, 3.2,
        [
            ["Tách rõ biến số, giá trị, đơn vị và hằng số vật lý ngay từ đầu."],
            ["Liệt kê tường minh giả thiết, điều kiện biên và ẩn cần tìm trước khi lập kế hoạch."],
            ["Giảm nguy cơ bỏ sót dữ kiện hoặc nhầm đơn vị ở đề bài dài."],
        ],
        size=14,
    )
    add_sub_heading(s, 6.85, 1.45, 5.6, "2. Plan & Code + Repair")
    add_bullets(
        s, 6.85, 2.00, 5.6, 3.2,
        [
            [("Plan:", {"bold": True}), " xác định hệ công thức và thứ tự tính toán trước khi sinh code."],
            [("Code:", {"bold": True}), " chuyển kế hoạch thành script SymPy có kiểm tra ", ("assert", {"font": FONT_MONO, "size": 13}), "."],
            [("Repair:", {"bold": True}), " dùng chung vòng lặp tự sửa lỗi tối đa ≤ 2 lượt như SymCode+."],
        ],
        size=14,
    )
    add_takeaway(s, ["Khóa chặt dữ kiện và kế hoạch trước khi viết code giúp hạn chế lỗi mô hình hóa sai ngay từ lượt đầu."], top=5.45, height=0.82)

    # Slide 22 (5.3): New method on SciBench hard subset
    s = prs.slides.add_slide(blank)
    add_content_chrome(
        s, bg_content, sec5,
        "Kết quả trên dataset mới: 47 câu SciBench khó nhất",
        22,
        "Truncated: chạm ngưỡng 32k output tokens (gồm cả thinking). Nguồn: scibench_all3wrong_summary.md.",
    )
    add_clean_table(
        s, 0.85, 1.45, 11.65, 0.56,
        headers=["Phương pháp", "Accuracy", "1st attempt", "Debug", "Truncated @32k", "Exec OK"],
        rows=[
            ["CoT", "0.0%", "--", "--", "36.2%", "--"],
            ["SymCode (1st)", "0.0%", "--", "--", "27.7%", "57.4%"],
            ["SymCode+", "0.0%", "--", "42.6%", "27.7%", "85.1%"],
            ["PlanOnly", "10.6%", "1/47", "40.4%", "36.2%", "89.4%"],
            [
                ("SymPlanner", {"bold": True}),
                ("17.0%", {"bold": True, "color": C_PAPER_GREEN}),
                ("6/47", {"bold": True, "color": C_PAPER_GREEN}),
                ("23.4%", {"bold": True, "color": C_PAPER_GREEN}),
                ("19.1%", {"bold": True, "color": C_PAPER_GREEN}),
                ("93.6%", {"bold": True, "color": C_PAPER_GREEN}),
            ],
        ],
        col_widths=[2.55, 1.65, 1.75, 1.55, 2.40, 1.75],
        font_size=13.5,
        midrule_after=[2],
    )
    add_takeaway(
        s,
        ["Trên 47 câu cả 3 baseline đều sai, SymPlanner cứu được 8 câu, giảm gần một nửa truncate (19.1% vs 36.2%)."],
        top=5.45,
        height=0.82,
    )
    add_note(s, "Nhấn mạnh overlap: 4 câu cả hai cùng đúng, 4 câu chỉ SymPlanner đúng, 1 câu chỉ PlanOnly đúng (union 9/47).")

    # Slide 23 (5.4): Detailed breakdown on SciBench hard subset
    s = prs.slides.add_slide(blank)
    add_content_chrome(s, bg_content, sec5, "Chi phí & tác động khi ghép lên toàn bộ SciBench", 23, "Tổng hợp từ scibench_all3wrong_summary.md.")
    add_sub_heading(s, 0.85, 1.45, 5.6, "Chi phí token & độ ổn định")
    add_bullets(
        s, 0.85, 2.00, 5.6, 3.2,
        [
            ["Trung bình token: ", ("SymPlanner", {"font": FONT_MONO, "size": 13}), " ", ("33.9k", {"bold": True}), ", thấp hơn ", ("PlanOnly", {"font": FONT_MONO, "size": 13}), " (37.4k) và ngang ", ("SymCode+", {"font": FONT_MONO, "size": 13}), " (34.1k)."],
            ["Tỉ lệ gọi debug giảm mạnh từ ", ("40.4%", {"bold": True}), " xuống ", ("23.4%", {"bold": True}), "."],
            ["Tỉ lệ chạy code thành công (Exec OK) đạt ", ("93.6%", {"bold": True}), "."],
        ],
        size=14,
    )
    add_sub_heading(s, 6.85, 1.45, 5.6, "Ghép lên full 227 câu SciBench")
    add_bullets(
        s, 6.85, 2.00, 5.6, 3.2,
        [
            ["Baseline ", ("SymCode+", {"font": FONT_MONO, "size": 13}), ": ", ("77.1%", {"bold": True}), "."],
            ["Ghép ", ("PlanOnly", {"font": FONT_MONO, "size": 13}), " cứu tập khó → ", ("79.3%", {"bold": True}), "."],
            ["Ghép ", ("SymPlanner", {"font": FONT_MONO, "size": 13}), " cứu tập khó → ", ("80.6%", {"bold": True, "color": C_PAPER_GREEN}), "."],
        ],
        size=14,
    )
    add_takeaway(s, ["SymPlanner vừa tăng độ chính xác vừa tiết kiệm token hơn PlanOnly trên bài Vật lý khó."], top=5.45, height=0.82)

    # Slide 24 (5.5): New method on old math datasets
    s = prs.slides.add_slide(blank)
    add_content_chrome(
        s, bg_content, sec5,
        "Kiểm chứng chéo trên dataset cũ (Toán)",
        24,
        "*Baseline MATH-500 tính trên đủ 60 câu subset (seed=42). AIME & MATH-500 giữ bản chạy đầu (first).",
    )
    add_clean_table(
        s, 1.05, 1.85, 11.2, 0.72,
        headers=["Dataset", "CoT", "Decomp.", "SymCode+", "PlanOnly", "SymPlanner"],
        rows=[
            ["AIME 24+25", "65.0%", "70.0%", ("81.7%", {"bold": True, "color": C_PAPER_GREEN}), "80.0%", ("81.7%", {"bold": True, "color": C_PAPER_GREEN})],
            ["MATH-500*", "96.7%*", ("98.3%*", {"bold": True, "color": C_PAPER_GREEN}), "96.7%*", "92.1%", "94.7%"],
        ],
        col_widths=[2.45, 1.55, 1.75, 1.85, 1.75, 1.85],
        font_size=14.5,
    )
    add_takeaway(
        s,
        ["Trên Toán, SymPlanner chỉ nhỉnh hơn PlanOnly +1.7 đến +2.6 pp (1 câu) và không vượt SymCode+."],
        top=5.15,
        height=0.82,
    )
    add_note(s, "Chỉ rõ: trên AIME, SymPlanner = SymCode+ (49/60) nhưng tốn thêm gần 10k token/câu; MATH-500 mới hoàn thành 38/60 câu.")

    # Slide 25 (5.6): Cost & progress on old math datasets
    s = prs.slides.add_slide(blank)
    add_content_chrome(s, bg_content, sec5, "Chi phí token & tiến độ kiểm chứng trên Toán", 25, "Logs thực nghiệm nhóm trên AIME 24+25 và MATH-500 subset.")
    add_sub_heading(s, 0.85, 1.45, 5.6, "AIME 24+25 · chi phí & độ ổn định")
    add_bullets(
        s, 0.85, 2.00, 5.6, 3.2,
        [
            ["Avg token: ", ("SymCode+", {"font": FONT_MONO, "size": 13}), " ", ("32.9k", {"bold": True}), ", ", ("PlanOnly", {"font": FONT_MONO, "size": 13}), " 35.2k, ", ("SymPlanner", {"font": FONT_MONO, "size": 13}), " ", ("42.6k", {"bold": True}), "."],
            ["Truncated: ", ("PlanOnly", {"font": FONT_MONO, "size": 13}), " 9/60, ", ("SymCode+", {"font": FONT_MONO, "size": 13}), " 14/60, ", ("SymPlanner", {"font": FONT_MONO, "size": 13}), " 15/60."],
            ["Tốn thêm gần ", ("10k token/câu", {"bold": True}), " nhưng độ chính xác chỉ ngang SymCode+."],
        ],
        size=14,
    )
    add_sub_heading(s, 6.85, 1.45, 5.6, "MATH-500 · tiến độ hiện tại")
    add_bullets(
        s, 6.85, 2.00, 5.6, 3.2,
        [
            ["Đã chạy ", ("38/60 câu", {"bold": True}), " phân tầng (", ("seed=42", {"font": FONT_MONO, "size": 13}), ")."],
            [("SymPlanner", {"font": FONT_MONO, "size": 13}), ": Exec OK 38/38, truncated 0/38, avg ", ("8.8k", {"bold": True}), " token."],
            [("OlympiadBench-60", {"font": FONT_MONO, "size": 13}), ": chưa chạy."],
        ],
        size=14,
    )
    add_takeaway(s, ["Với bài Toán ngắn và ký hiệu rõ ràng, bước Extract làm tăng chi phí token mà không tạo thêm lợi thế."], top=5.45, height=0.82)

    # ==================================================================
    # PART 6: PHÂN TÍCH KẾT QUẢ
    # ==================================================================
    # Slide 26: Section 6
    add_section_slide(
        prs, bg_section, "6",
        "Phân tích kết quả",
        "Lý do chọn dataset, độ ổn định, vai trò Extract & hạn chế",
        "Tổng hợp insight · ablation · limitations",
    )
    sec6 = "6. Phân tích kết quả"

    # Slide 27 (6.1): Why SciBench Physics
    s = prs.slides.add_slide(blank)
    add_content_chrome(s, bg_content, sec6, "Tại sao chọn SciBench Physics?", 27, "So sánh đặc trưng đề bài giữa nhóm benchmark gốc và SciBench Physics.")
    add_sub_heading(s, 0.85, 1.45, 8.0, "Động lực mở rộng sang miền Vật lý")
    add_bullets(
        s, 0.85, 2.05, 11.4, 3.1,
        [
            ["Bộ gốc (MATH-500, OlympiadBench, AIME) đều là ", ("Toán thuần", {"bold": True}), ": đề ngắn, ký hiệu tường minh."],
            [("Vật lý", {"bold": True}), " là phép thử ", ("out-of-domain", {"bold": True}), ": đề dài, nhiều đại lượng, hằng số và đơn vị cần mô hình hóa."],
            ["Giúp kiểm chứng xem SymCode+ có thực sự tổng quát sang khoa học ứng dụng hay chỉ hiệu quả trên Toán thuần."],
        ],
        size=15,
        space_after=12,
    )
    add_takeaway(s, ["SciBench Physics đặt ra bài toán mô hình hóa dữ kiện thực tế hơn hẳn các benchmark Toán thuần."], top=5.30, height=0.82)

    # Slide 28 (6.2): Stability of SymCode+ across all 4 benchmarks
    s = prs.slides.add_slide(blank)
    add_content_chrome(s, bg_content, sec6, "Tính ổn định của SymCode+ trên cả 4 benchmark", 28, "Tất cả kết quả cùng model gpt-oss:20b, reasoning HIGH, 32k tokens.")
    add_sub_heading(s, 0.85, 1.35, 8.0, "Tổng hợp độ chính xác (Reasoning HIGH)")
    add_clean_table(
        s, 1.75, 1.95, 9.8, 0.60,
        headers=["Dataset", "CoT", "SymCode+", "Δ (pp)"],
        rows=[
            ["AIME 24+25", "65.0%", ("81.7%", {"bold": True, "color": C_PAPER_GREEN}), ("+16.7", {"bold": True, "color": C_PAPER_GREEN})],
            ["OlympiadBench-200", "71.5%", ("77.0%", {"bold": True, "color": C_PAPER_GREEN}), ("+5.5", {"bold": True, "color": C_PAPER_GREEN})],
            ["SciBench Physics", "66.1%", ("77.1%", {"bold": True, "color": C_PAPER_GREEN}), ("+11.0", {"bold": True, "color": C_PAPER_GREEN})],
            ["MATH-500", "94.2%", ("95.8%", {"bold": True, "color": C_PAPER_GREEN}), "+1.6"],
        ],
        col_widths=[3.6, 2.0, 2.2, 2.0],
        font_size=14.5,
    )
    add_takeaway(s, ["SymCode+ vượt CoT ổn định trên cả 4 benchmark (Toán khó lẫn Vật lý) nhờ execution feedback + repair loop."], top=5.45, height=0.82)

    # Slide 29 (6.3): Self-debug & ablation
    s = prs.slides.add_slide(blank)
    add_content_chrome(s, bg_content, sec6, "Ablation AIME: self-debug là nhân tố quyết định", 29, "Ablation nhóm; AIME 24+25, reasoning HIGH.")
    add_sub_heading(s, 0.85, 1.45, 5.6, "Accuracy HIGH · AIME 24+25")
    add_clean_table(
        s, 0.85, 2.05, 5.55, 0.58,
        headers=["Biến thể", "Acc."],
        rows=[
            ["SymCode+ (≤ 2 lượt sửa)", ("81.7%", {"bold": True, "color": C_PAPER_GREEN})],
            ["Một lượt (SymCode)", "66.7%"],
            ["Không verification", "71.7%"],
            ["Không SymPy", "65.0%"],
        ],
        col_widths=[3.85, 1.70],
        font_size=14,
    )
    add_sub_heading(s, 6.85, 1.45, 5.6, "So sánh theo từng bài (McNemar)")
    add_bullets(
        s, 6.85, 2.05, 5.6, 3.2,
        [
            ["So với SymCode 1 lượt: SymCode+ giải thêm ", ("9 bài", {"bold": True}), ", không mất bài nào."],
            ["McNemar exact: ", ("p = 0.004", {"bold": True}), " (có ý nghĩa thống kê)."],
            ["Bỏ verification (p = 0.58) hay bỏ SymPy (p = 1.00) đều không giảm rõ."],
        ],
        size=14.5,
    )
    add_takeaway(
        s,
        ["Trên ", ("gpt-oss:20b", {"font": FONT_MONO, "size": 13.5}), ", vòng lặp self-debug/repair là thành phần duy nhất tạo khác biệt có ý nghĩa thống kê."],
        top=5.45,
        height=0.82,
    )
    add_note(s, "Các ablation không phải cùng model với paper: nhóm chạy gpt-oss:20b, còn Table 4 paper dùng GPT-5-nano.")

    # Slide 30 (6.4): Why propose SymPlanner
    s = prs.slides.add_slide(blank)
    add_content_chrome(s, bg_content, sec6, "Tại sao đề xuất SymPlanner?", 30, "Phân tích lỗi trên tập 47 câu khó của SciBench Physics.")
    add_sub_heading(s, 0.85, 1.45, 8.0, "Giới hạn của repair loop trên bài khó")
    add_bullets(
        s, 0.85, 2.05, 11.4, 3.1,
        [
            ["Ở 47 câu SciBench mà SymCode+ đều sai, repair loop chủ yếu chỉ sửa được lỗi runtime hoặc cú pháp."],
            ["Lỗi gốc nằm ở ", ("mô hình hóa sai đề bài", {"bold": True}), " (nhầm biến, thiếu công thức, sai đơn vị) → dẫn đến ", ("27.7% truncated", {"bold": True}), "."],
            ["Thêm giai đoạn ", ("Extract → Plan", {"bold": True}), " nhằm khóa chặt dữ kiện và hướng giải trước khi sinh code."],
        ],
        size=15,
        space_after=12,
    )
    add_takeaway(s, ["Khi lỗi nằm ở bước hiểu đề và lập mô hình vật lý, cần can thiệp trước lúc viết code thay vì chỉ dựa vào sửa lỗi runtime."], top=5.30, height=0.85)

    # Slide 31 (6.5): Meaning of results
    s = prs.slides.add_slide(blank)
    add_content_chrome(s, bg_content, sec6, "Ý nghĩa kết quả: khi nào Extract phát huy tác dụng?", 31, "Đối chiếu trực tiếp SymPlanner (Extract+Plan) vs PlanOnly (chỉ Plan) trên cùng repair loop.")
    add_sub_heading(s, 0.85, 1.45, 5.6, "Vật lý (đề dài, nhiều dữ kiện)")
    add_bullets(
        s, 0.85, 2.00, 5.6, 3.2,
        [
            [("Extract", {"font": FONT_MONO, "size": 13.5}), " phát huy rõ rệt: ", ("+6.4 pp", {"bold": True, "color": C_PAPER_GREEN}), " so với PlanOnly."],
            ["Lần 1 đúng tăng từ ", ("1/47 lên 6/47", {"bold": True}), "."],
            ["Truncate giảm gần một nửa: ", ("36.2% → 19.1%", {"bold": True}), "."],
        ],
        size=14.5,
    )
    add_sub_heading(s, 6.85, 1.45, 5.6, "Toán thuần (ngắn, rõ ký hiệu)")
    add_bullets(
        s, 6.85, 2.00, 5.6, 3.2,
        [
            [("Extract", {"font": FONT_MONO, "size": 13.5}), " gần như dư chi phí."],
            ["Độ chính xác ngang SymCode+ (81.7%) trên AIME."],
            ["Tốn thêm ", ("~30% token", {"bold": True}), " trên AIME."],
        ],
        size=14.5,
    )
    add_takeaway(
        s,
        [
            "Không có phương pháp tối ưu mọi miền: nên dùng ",
            ("SymPlanner", {"bold": True}),
            " cho bài dài/nhiều dữ kiện (Vật lý) và ",
            ("SymCode+", {"bold": True}),
            " cho Toán thuần.",
        ],
        top=5.40,
        height=0.85,
    )

    # Slide 32 (6.6): Limitations & future work
    s = prs.slides.add_slide(blank)
    add_content_chrome(s, bg_content, sec6, "Hạn chế & hướng phát triển", 32, "Phân tích giới hạn và lộ trình tiếp theo của nhóm 5.")
    add_sub_heading(s, 0.85, 1.45, 5.6, "Hạn chế hiện tại")
    add_bullets(
        s, 0.85, 2.00, 5.6, 3.3,
        [
            [("1 model duy nhất:", {"bold": True}), " toàn bộ thực nghiệm chỉ chạy trên ", ("gpt-oss:20b", {"font": FONT_MONO, "size": 13}), "."],
            [("Cỡ mẫu phần Plan còn nhỏ:", {"bold": True}), " SciBench khó (47 câu), AIME (60 câu), MATH-500 (38/60 câu)."],
            [("Chưa chạy OlympiadBench-60.", {"bold": True})],
            [("Truncated @32k:", {"bold": True}), " vẫn chiếm 15–36% ở các câu khó nhất."],
        ],
        size=13.5,
        space_after=7,
    )
    add_sub_heading(s, 6.85, 1.45, 5.6, "Hướng phát triển")
    add_bullets(
        s, 6.85, 2.00, 5.6, 3.3,
        [
            ["Hoàn tất 22 câu còn lại của ", ("MATH-500", {"font": FONT_MONO, "size": 13}), " và tập ", ("OlympiadBench-60", {"font": FONT_MONO, "size": 13}), "."],
            ["Kiểm chứng ", ("SymPlanner", {"font": FONT_MONO, "size": 13}), " trên thêm model khác (Qwen / DeepSeek / Llama)."],
            [("Adaptive routing:", {"bold": True}), " dùng ", ("SymPlanner", {"font": FONT_MONO, "size": 13}), " cho bài dài/nhiều dữ kiện, ", ("SymCode+", {"font": FONT_MONO, "size": 13}), " cho bài ngắn để tối ưu chi phí token."],
        ],
        size=13.5,
        space_after=7,
    )
    add_takeaway(s, ["Bước mở rộng tự nhiên nhất: định tuyến thích ứng (adaptive routing) giữa SymCode+ và SymPlanner theo độ phức tạp đề bài."], top=5.45, height=0.82)

    # ==================================================================
    # REFERENCES (Slides 33, 34, 35)
    # ==================================================================
    # Slide 33: References 1
    s = prs.slides.add_slide(blank)
    add_content_chrome(s, bg_content, sec6, "Tài liệu tham khảo", 33)
    add_bullets(
        s, 0.85, 1.45, 11.5, 5.4,
        [
            [
                "S. Bagheri Nezhad, Y. Li, and A. Agrawal. 2026. ",
                ("SymCode: A Neurosymbolic Approach to Mathematical Reasoning via Verifiable Code Generation", {"italic": True}),
                ". Findings of EACL 2026, pp. 1489–1503.\n",
                ("ACL Anthology: 2026.findings-eacl.76", {"color": C_ACCENT, "underline": True, "hyperlink": "https://aclanthology.org/2026.findings-eacl.76/"}),
            ],
            [
                "X. Wang et al. 2024. ",
                ("SciBench: Evaluating College-Level Scientific Problem-Solving Abilities of Large Language Models", {"italic": True}),
                ". ICML 2024.\n",
                ("arXiv:2307.10635", {"color": C_ACCENT, "underline": True, "hyperlink": "https://arxiv.org/abs/2307.10635"}),
            ],
            [
                "C. He et al. 2024. ",
                ("OlympiadBench: A Challenging Benchmark for Promoting AGI with Olympiad-Level Bilingual Multimodal Scientific Problems", {"italic": True}),
                ". ACL 2024.\n",
                ("ACL Anthology: 2024.acl-long.211", {"color": C_ACCENT, "underline": True, "hyperlink": "https://aclanthology.org/2024.acl-long.211/"}),
            ],
            [
                "D. Hendrycks et al. 2021. ",
                ("Measuring Mathematical Problem Solving With the MATH Dataset", {"italic": True}),
                ". NeurIPS 2021.\n",
                ("arXiv:2103.03874", {"color": C_ACCENT, "underline": True, "hyperlink": "https://arxiv.org/abs/2103.03874"}),
            ],
        ],
        size=13,
        space_after=10,
        numbered=True,
    )

    # Slide 34: References 2
    s = prs.slides.add_slide(blank)
    add_content_chrome(s, bg_content, sec6, "Tài liệu tham khảo · phương pháp", 34)
    add_bullets(
        s, 0.85, 1.45, 11.5, 5.4,
        [
            [
                "J. Wei et al. 2022. ",
                ("Chain-of-Thought Prompting Elicits Reasoning in Large Language Models", {"italic": True}),
                ". NeurIPS 2022.\n",
                ("NeurIPS proceedings", {"color": C_ACCENT, "underline": True, "hyperlink": "https://proceedings.neurips.cc/paper/2022/hash/9d5609613524ecf4f15af0f7b31abca4-Abstract-Conference.html"}),
            ],
            [
                "S. Yao et al. 2023. ",
                ("Tree of Thoughts: Deliberate Problem Solving with Large Language Models", {"italic": True}),
                ". NeurIPS 2023.\n",
                ("NeurIPS proceedings", {"color": C_ACCENT, "underline": True, "hyperlink": "https://proceedings.neurips.cc/paper_files/paper/2023/hash/271db9922b8d1f4dd7aaef84ed5ac703-Abstract-Conference.html"}),
            ],
            [
                "L. Gao et al. 2023. ",
                ("PAL: Program-aided Language Models", {"italic": True}),
                ". ICML 2023, PMLR 202.\n",
                ("PMLR proceedings", {"color": C_ACCENT, "underline": True, "hyperlink": "https://proceedings.mlr.press/v202/gao23f.html"}),
            ],
        ],
        size=13.5,
        space_after=14,
        numbered=True,
    )

    # Slide 35: References 3
    s = prs.slides.add_slide(blank)
    add_content_chrome(s, bg_content, sec6, "Tài liệu tham khảo · phương pháp và thư viện", 35)
    add_bullets(
        s, 0.85, 1.45, 11.5, 5.4,
        [
            [
                "X. Guan et al. 2025. ",
                ("rStar-Math: Small LLMs Can Master Math Reasoning with Self-Evolved Deep Thinking", {"italic": True}),
                ". ICML 2025.\n",
                ("PMLR proceedings", {"color": C_ACCENT, "underline": True, "hyperlink": "https://proceedings.mlr.press/v267/guan25f.html"}),
            ],
            [
                "A. Meurer et al. 2017. ",
                ("SymPy: Symbolic computing in Python", {"italic": True}),
                ". PeerJ Computer Science 3:e103.\n",
                ("doi:10.7717/peerj-cs.103", {"color": C_ACCENT, "underline": True, "hyperlink": "https://doi.org/10.7717/peerj-cs.103"}),
            ],
        ],
        size=13.5,
        space_after=16,
        numbered=True,
    )

    prs.save(str(OUT_PPTX))
    print(f"Saved {OUT_PPTX} with {len(prs.slides)} slides ({OUT_PPTX.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    build_presentation()
