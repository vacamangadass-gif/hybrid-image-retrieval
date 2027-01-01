"""Export report/课程设计报告.md into a Hunan University-styled Word (.docx) report.

Design & Formatting Standards:
- Strictly follows the Hunan University course design report template styling:
  - A4 page setup (21.0 x 29.7 cm), margins T=2.54 cm, B=2.54 cm, L=3.17 cm, R=3.17 cm.
  - Cover page on Page 1 ONLY featuring the official Hunan University calligraphy logo
    and grayscale crest (report/assets/hnu_logo_1.png & hnu_logo_2.png), course name,
    balanced single-line project title, clean blank student info table, college name,
    and blank advisor line. Zero leftover template student/advisor names.
  - Pure BLACK (#000000) text, borders, headers, footers, captions, and three-line tables
    on pure WHITE backgrounds (zero colored text, zero shaded boxes or zebra fills).
  - Readable Table of Contents with cached chapter/section entries inside a native Word
    TOC field (auto-updates page numbers in Microsoft Word / WPS without blank preview).
  - Clean academic Abstract page (pure black, no colored callout box).
  - Pure BLACK & WHITE (strictly monochrome R==G==B) 300-DPI vector-style architecture
    diagram (图 3-1) and end-to-end dataflow & fusion flowchart (图 3-2) saved under
    report/assets/arch_bw.png and report/assets/dataflow_bw.png.
  - Publication-grade 300-DPI Matplotlib STIX mathtext display equations (all 16 equations)
    with right-aligned equation numbering (2-1)..(4-3), plus native Word subscript /
    superscript runs for all inline math (zero raw ^ or _ in math).
  - Genuine colored experimental plots and retrieval result figures preserved in full color.
"""

from __future__ import annotations

import argparse
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Inches, Pt, RGBColor

# ---------------------------------------------------------------------------
# Strict Monochrome Academic Typography Palette (#000000 ONLY)
# ---------------------------------------------------------------------------
BLACK = RGBColor(0x00, 0x00, 0x00)
BLACK_HEX = "000000"

FONT_BODY_CN = "宋体"
FONT_HEAD_CN = "黑体"
FONT_LATIN = "Times New Roman"
FONT_MONO = "Times New Roman"  # Clean uniform academic font for inline tokens


# ---------------------------------------------------------------------------
# XML / Style Helpers
# ---------------------------------------------------------------------------
def set_run_fonts(
    run: Any,
    cn_font: str = FONT_BODY_CN,
    latin_font: str = FONT_LATIN,
    size_pt: float | None = None,
    bold: bool | None = None,
    italic: bool | None = None,
    subscript: bool = False,
    superscript: bool = False,
) -> None:
    """Configure East Asian and Latin font faces in strict pure black (#000000)."""
    run.font.name = latin_font
    run.font.color.rgb = BLACK
    rpr = run._r.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    rfonts.set(qn("w:ascii"), latin_font)
    rfonts.set(qn("w:hAnsi"), latin_font)
    rfonts.set(qn("w:eastAsia"), cn_font)
    rfonts.set(qn("w:cs"), latin_font)

    if size_pt is not None:
        run.font.size = Pt(size_pt)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    if subscript:
        run.font.subscript = True
    if superscript:
        run.font.superscript = True


def set_cell_margins(cell: Any, top: int = 55, bottom: int = 55, left: int = 65, right: int = 65) -> None:
    tcpr = cell._tc.get_or_add_tcPr()
    tc_mar = parse_xml(
        f'<w:tcMar {nsdecls("w")}>'
        f'  <w:top w:w="{top}" w:type="dxa"/>'
        f'  <w:bottom w:w="{bottom}" w:type="dxa"/>'
        f'  <w:left w:w="{left}" w:type="dxa"/>'
        f'  <w:right w:w="{right}" w:type="dxa"/>'
        f"</w:tcMar>"
    )
    tcpr.append(tc_mar)


def set_cell_borders(
    cell: Any,
    top: tuple[str, int, str] | None = None,
    bottom: tuple[str, int, str] | None = None,
    left: tuple[str, int, str] | None = None,
    right: tuple[str, int, str] | None = None,
) -> None:
    tcpr = cell._tc.get_or_add_tcPr()
    edges = []
    for side, spec in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        if spec is None:
            edges.append(f'<w:{side} w:val="none" w:sz="0" w:space="0" w:color="auto"/>')
        else:
            val, sz, color = spec
            edges.append(f'<w:{side} w:val="{val}" w:sz="{sz}" w:space="0" w:color="{color}"/>')
    tc_borders = parse_xml(f'<w:tcBorders {nsdecls("w")}>{"".join(edges)}</w:tcBorders>')
    tcpr.append(tc_borders)


def set_table_borderless(table: Any) -> None:
    tblpr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '  <w:top w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '  <w:bottom w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '  <w:left w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '  <w:right w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '  <w:insideH w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '  <w:insideV w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        "</w:tblBorders>"
    )
    tblpr.append(borders)


def _set_table_col_widths(table: Any, widths_cm: list[float]) -> None:
    """Explicitly set w:tblW, w:tblLayout=fixed, w:tblGrid/w:gridCol, and w:tcW for Word & LibreOffice."""
    twips_list = [int(round(w * 566.929)) for w in widths_cm]
    total_twips = sum(twips_list)

    tblpr = table._tbl.tblPr
    for tag in ("w:tblW", "w:tblLayout"):
        old = tblpr.find(qn(tag))
        if old is not None:
            tblpr.remove(old)
    tblpr.append(parse_xml(f'<w:tblW {nsdecls("w")} w:w="{total_twips}" w:type="dxa"/>'))
    tblpr.append(parse_xml(f'<w:tblLayout {nsdecls("w")} w:type="fixed"/>'))

    old_grid = table._tbl.find(qn("w:tblGrid"))
    if old_grid is not None:
        table._tbl.remove(old_grid)
    grid_cols = "".join(f'<w:gridCol w:w="{tw}"/>' for tw in twips_list)
    new_grid = parse_xml(f'<w:tblGrid {nsdecls("w")}>{grid_cols}</w:tblGrid>')
    tblpr.addnext(new_grid)

    for row in table.rows:
        for cell, tw in zip(row.cells, twips_list):
            tcpr = cell._tc.get_or_add_tcPr()
            old_tcw = tcpr.find(qn("w:tcW"))
            if old_tcw is not None:
                tcpr.remove(old_tcw)
            tcpr.append(parse_xml(f'<w:tcW {nsdecls("w")} w:w="{tw}" w:type="dxa"/>'))


def set_row_height(row: Any, height_cm: float, rule: str = "atLeast") -> None:
    trpr = row._tr.get_or_add_trPr()
    twips = int(round(height_cm * 566.929))
    trpr.append(parse_xml(f'<w:trHeight {nsdecls("w")} w:val="{twips}" w:hRule="{rule}"/>'))


def add_field(paragraph: Any, field_text: str, size_pt: float = 9.0) -> None:
    """Insert a native Word XML field such as PAGE or NUMPAGES in pure black."""
    run = paragraph.add_run()
    set_run_fonts(run, FONT_BODY_CN, FONT_LATIN, size_pt=size_pt)
    run._r.append(parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="begin"/>'))
    run._r.append(parse_xml(f'<w:instrText {nsdecls("w")} xml:space="preserve"> {field_text} </w:instrText>'))
    run._r.append(parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="separate"/>'))
    run._r.append(parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="end"/>'))


def enable_update_fields_on_open(doc: Document) -> None:
    """Set w:updateFields so Word refreshes TOC and page fields on open."""
    settings = doc.settings.element
    if settings.find(qn("w:updateFields")) is None:
        settings.append(parse_xml(f'<w:updateFields {nsdecls("w")} w:val="true"/>'))


# ---------------------------------------------------------------------------
# Pure-Black Inline Math Engine (Real Word Subscript / Superscript Runs)
# ---------------------------------------------------------------------------
LATEX_INLINE_SYMBOLS = {
    r"\alpha": "α",
    r"\beta": "β",
    r"\gamma": "γ",
    r"\delta": "δ",
    r"\epsilon": "ε",
    r"\varepsilon": "ε",
    r"\theta": "θ",
    r"\lambda": "λ",
    r"\mu": "μ",
    r"\sigma": "σ",
    r"\tau": "τ",
    r"\phi": "φ",
    r"\omega": "ω",
    r"\Delta": "Δ",
    r"\Sigma": "Σ",
    r"\Omega": "Ω",
    r"\sum": "∑",
    r"\prod": "∏",
    r"\int": "∫",
    r"\infty": "∞",
    r"\times": "×",
    r"\cdot": "·",
    r"\pm": "±",
    r"\leq": "≤",
    r"\le": "≤",
    r"\geq": "≥",
    r"\ge": "≥",
    r"\neq": "≠",
    r"\approx": "≈",
    r"\equiv": "≡",
    r"\sim": "~",
    r"\in": "∈",
    r"\notin": "∉",
    r"\subset": "⊂",
    r"\subseteq": "⊆",
    r"\cup": "∪",
    r"\cap": "∩",
    r"\forall": "∀",
    r"\exists": "∃",
    r"\top": "T",
    r"\rightarrow": "→",
    r"\to": "→",
    r"\Rightarrow": "⇒",
    r"\leftrightarrow": "↔",
    r"\ell": "ℓ",
    r"\ast": "*",
    r"\dots": "…",
    r"\ldots": "…",
    r"\cdots": "⋯",
    r"\lVert": "‖",
    r"\rVert": "‖",
    r"\lvert": "|",
    r"\rvert": "|",
    r"\|": "‖",
    r"\%": "%",
    r"\,": " ",
    r"\;": " ",
    r"\:": " ",
    r"\!": "",
    r"\quad": "  ",
    r"\qquad": "    ",
}


def _extract_braced(text: str, start: int) -> tuple[str, int]:
    """Extract content inside balanced {...} starting at index `start`."""
    if start >= len(text) or text[start] != "{":
        return "", start
    depth = 0
    for idx in range(start, len(text)):
        if text[idx] == "{":
            depth += 1
        elif text[idx] == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1 : idx], idx + 1
    return text[start + 1 :], len(text)


def _preprocess_inline_latex(expr: str) -> str:
    """Normalize LaTeX inline expression while keeping _ and ^ markers for rich Word runs."""
    s = expr.strip()
    s = (
        s.replace(r"\lbrace", "⟪")
        .replace(r"\rbrace", "⟫")
        .replace(r"\{", "⟪")
        .replace(r"\}", "⟫")
    )
    s = re.sub(r"\\(?:left|right|bigl|bigr|Bigl|Bigr|biggl|biggr|Biggl|Biggr|big|Big|bigg|Bigg)(?![A-Za-z])", "", s)
    s = s.replace(r"\mathbb{R}", "ℝ").replace(r"\mathbb{N}", "ℕ").replace(r"\mathbb{I}", "𝕀")
    s = s.replace(r"\mathbb{S}", "𝕊").replace(r"\mathcal{G}", "𝒢").replace(r"\mathcal{O}", "O")
    s = s.replace(r"\mathcal{F}", "F")

    # Convert \frac{a}{b} cleanly into a / b (with parens when composite)
    for _ in range(5):
        pos = s.find(r"\frac")
        if pos == -1:
            break
        cur = pos + 5
        while cur < len(s) and s[cur].isspace():
            cur += 1
        num, cur = _extract_braced(s, cur)
        while cur < len(s) and s[cur].isspace():
            cur += 1
        den, cur = _extract_braced(s, cur)
        num_c = num.strip()
        den_c = den.strip()
        if any(op in num_c for op in ("+", "-")):
            num_c = f"({num_c})"
        if any(op in den_c for op in ("+", "-", " ")):
            den_c = f"({den_c})"
        s = s[:pos] + f"{num_c}/{den_c}" + s[cur:]

    # Convert \sqrt{...}
    for _ in range(5):
        pos = s.find(r"\sqrt")
        if pos == -1:
            break
        cur = pos + 5
        while cur < len(s) and s[cur].isspace():
            cur += 1
        inner, cur = _extract_braced(s, cur)
        s = s[:pos] + f"√({inner.strip()})" + s[cur:]

    # Unwrap \text, \mathrm, \operatorname, \mathbf, \boldsymbol
    for _ in range(5):
        s = re.sub(r"\\(?:mathbf|mathrm|text|textit|textbf|operatorname|mathcal|boldsymbol)\{([^{}]*)\}", r"\1", s)

    # Accents \hat, \tilde, \bar
    s = re.sub(r"\\hat\{([^{}]+)\}", r"\1̂", s)
    s = re.sub(r"\\tilde\{([^{}]+)\}", r"\1̃", s)
    s = re.sub(r"\\bar\{([^{}]+)\}", r"\1̄", s)

    # Standard math functions
    for op in ("cos", "sin", "log", "exp", "min", "max", "arg", "dim", "diag", "Norm"):
        s = re.sub(rf"\\{op}(?![A-Za-z])", op, s)

    # Replace LaTeX commands (longest first)
    for cmd in sorted(LATEX_INLINE_SYMBOLS.keys(), key=len, reverse=True):
        s = s.replace(cmd, LATEX_INLINE_SYMBOLS[cmd])

    s = re.sub(r"\s+", " ", s).strip()
    # Tighten delimiter whitespace
    s = re.sub(r"‖\s+([^‖]+?)\s+‖", r"‖\1‖", s)
    s = re.sub(r"\|\s+([^|]+?)\s+\|", r"|\1|", s)
    s = re.sub(r"⟪\s+([^⟪⟫]+?)\s+⟫", r"⟪\1⟫", s)
    return s


def add_inline_math_runs(
    paragraph: Any,
    expr: str,
    base_size: float = 10.5,
    base_bold: bool = False,
) -> None:
    """Emit native Word runs for inline math using true subscript/superscript formatting."""
    s = _preprocess_inline_latex(expr)
    i = 0
    n = len(s)
    buf: list[str] = []

    def _flush() -> None:
        if not buf:
            return
        chunk = "".join(buf).replace("{", "").replace("}", "").replace("⟪", "{").replace("⟫", "}")
        buf.clear()
        if chunk:
            r = paragraph.add_run(chunk)
            set_run_fonts(r, FONT_BODY_CN, FONT_LATIN, size_pt=base_size, bold=base_bold)

    while i < n:
        ch = s[i]
        if ch in ("_", "^") and i + 1 < n:
            _flush()
            is_sub = ch == "_"
            i += 1
            if s[i] == "{":
                val, i = _extract_braced(s, i)
            else:
                val = s[i]
                i += 1
            # Clean nested braces / sub-markers inside script
            val_clean = val.replace("_", "").replace("^", "").replace("{", "").replace("}", "")
            val_clean = val_clean.replace("⟪", "{").replace("⟫", "}")
            if val_clean:
                r = paragraph.add_run(val_clean)
                set_run_fonts(
                    r,
                    FONT_BODY_CN,
                    FONT_LATIN,
                    size_pt=base_size,
                    bold=base_bold,
                    subscript=is_sub,
                    superscript=not is_sub,
                )
        else:
            buf.append(ch)
            i += 1
    _flush()


# ---------------------------------------------------------------------------
# 300-DPI Publication-Grade Display Math Renderer (Matplotlib STIX, Pure Black)
# ---------------------------------------------------------------------------
def _prepare_mathtext(raw_expr: str) -> str:
    """Adapt standard LaTeX math syntax to Matplotlib STIX mathtext syntax."""
    s = raw_expr.strip()
    s = s.replace(r"\lVert", r"\|").replace(r"\rVert", r"\|")
    s = s.replace(r"\lvert", r"|").replace(r"\rvert", r"|")
    s = s.replace(r"\lbrace", r"\{").replace(r"\rbrace", r"\}")
    s = re.sub(r"\\ge(?![A-Za-z])", r"\\geq", s)
    s = re.sub(r"\\le(?![A-Za-z])", r"\\leq", s)
    s = re.sub(r"\\(?:bigl|bigr|Bigl|Bigr|biggl|biggr|Biggl|Biggr)", "", s)
    s = re.sub(r"\\text\{([^{}]*)\}", r"\\mathrm{\1}", s)
    s = s.replace(r"\;", r"\ ").replace(r"\,", r"\,")
    # Matplotlib mathtext does not support \left\| directly in some versions; use \| cleanly
    s = s.replace(r"\left\|", r"\|").replace(r"\right\|", r"\|")
    return s


def render_display_equation_png(raw_latex: str, output_png: Path) -> tuple[bool, float, float]:
    """Render a display equation to 300-DPI pure black (#000000) PNG on pure white.

    Returns (success, natural_width_inches, natural_height_inches).
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    plt.rcParams["mathtext.fontset"] = "stix"
    plt.rcParams["font.family"] = "STIXGeneral"

    dpi = 300
    fontsize = 11.5

    # Special crisp two-row rendering for piecewise \begin{cases}...\end{cases} (Eq 2-2)
    cases_match = re.search(r"\\begin\{cases\}(.*?)\\end\{cases\}", raw_latex, flags=re.DOTALL)
    fig = plt.figure(figsize=(12, 1.5), dpi=dpi, facecolor="white")
    try:
        if cases_match:
            prefix = _prepare_mathtext(raw_latex[: cases_match.start()].strip())
            body = cases_match.group(1).strip()
            branches = [b.strip() for b in re.split(r"\\\\", body) if b.strip()]
            ax = fig.add_axes([0, 0, 1, 1])
            ax.axis("off")
            ax.set_xlim(0, 12)
            ax.set_ylim(0, 1.5)

            t_pre = ax.text(
                0.2,
                0.75,
                f"${prefix}$",
                fontsize=fontsize,
                color="#000000",
                va="center",
                ha="left",
            )
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            bb = t_pre.get_window_extent(renderer=renderer)
            x_brace = bb.x1 / (dpi * 12.0) * 12.0 + 0.08

            # Crisp tall curly brace
            ax.text(
                x_brace,
                0.75,
                r"$\{$",
                fontsize=fontsize * 2.15,
                color="#000000",
                va="center",
                ha="left",
            )
            x_row = x_brace + 0.28
            ys = [0.95, 0.55] if len(branches) == 2 else [1.0 - 0.25 * k for k in range(len(branches))]
            for br, yv in zip(branches, ys):
                parts = [p.strip() for p in br.split("&")]
                if len(parts) == 2:
                    row_tex = f"{_prepare_mathtext(parts[0])}\\quad {_prepare_mathtext(parts[1])}"
                else:
                    row_tex = _prepare_mathtext(br)
                ax.text(
                    x_row,
                    yv,
                    f"${row_tex}$",
                    fontsize=fontsize,
                    color="#000000",
                    va="center",
                    ha="left",
                )
        else:
            math_str = _prepare_mathtext(raw_latex)
            fig.text(
                0.5,
                0.5,
                f"${math_str}$",
                fontsize=fontsize,
                color="#000000",
                ha="center",
                va="center",
            )

        fig.savefig(output_png, dpi=dpi, bbox_inches="tight", pad_inches=0.05, facecolor="white")
    except Exception as exc:
        plt.close(fig)
        print(f"[WARN] Matplotlib mathtext failed for formula: {raw_latex!r} ({exc})", file=sys.stderr)
        return False, 0.0, 0.0
    plt.close(fig)

    # Ensure strictly monochrome grayscale/RGB white-background crop and compute natural print inches
    with Image.open(output_png) as im:
        gray = im.convert("L")
        # Tight trim white borders with small 6px padding
        bbox = gray.point(lambda p: 255 if p < 250 else 0).getbbox()
        if bbox:
            pad = 8
            x0 = max(0, bbox[0] - pad)
            y0 = max(0, bbox[1] - pad)
            x1 = min(gray.width, bbox[2] + pad)
            y1 = min(gray.height, bbox[3] + pad)
            gray = gray.crop((x0, y0, x1, y1))
        mono_rgb = gray.convert("RGB")
        mono_rgb.save(output_png)
        w_in = mono_rgb.width / float(dpi)
        h_in = mono_rgb.height / float(dpi)
    return True, w_in, h_in


# ---------------------------------------------------------------------------
# Monochrome (Pure Black & White) Architecture & Dataflow Diagram Renderers
# ---------------------------------------------------------------------------
def _setup_bw_matplotlib() -> Any:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "PingFang SC",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def _enforce_strict_monochrome_png(path: Path) -> None:
    """Guarantee every pixel has R == G == B (strictly zero hue/color)."""
    from PIL import Image

    with Image.open(path) as im:
        im.convert("L").convert("RGB").save(path)


def render_architecture_diagram_bw(output_png: Path) -> bool:
    """Render 图 3-1 系统整体架构图 in crisp pure BLACK & WHITE (#000000 on #FFFFFF)."""
    try:
        plt = _setup_bw_matplotlib()
        from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    except Exception:
        return False

    fig, ax = plt.subplots(figsize=(11.2, 6.4), dpi=300, facecolor="white")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 62)
    ax.axis("off")

    def draw_box(
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        subtitle: str = "",
        ls: str = "-",
        lw: float = 1.4,
    ) -> None:
        box = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.5,rounding_size=0.9",
            facecolor="#FFFFFF",
            edgecolor="#000000",
            linestyle=ls,
            linewidth=lw,
        )
        ax.add_patch(box)
        if subtitle:
            ax.text(
                x + w / 2,
                y + h * 0.72,
                title,
                ha="center",
                va="center",
                fontsize=9.8,
                fontweight="bold",
                color="#000000",
            )
            # Subtle horizontal black divider inside module card
            ax.plot([x + 1.5, x + w - 1.5], [y + h * 0.54, y + h * 0.54], color="#000000", lw=0.6, ls="--")
            ax.text(
                x + w / 2,
                y + h * 0.27,
                subtitle,
                ha="center",
                va="center",
                fontsize=8.1,
                color="#000000",
                linespacing=1.35,
            )
        else:
            ax.text(
                x + w / 2,
                y + h / 2,
                title,
                ha="center",
                va="center",
                fontsize=9.8,
                fontweight="bold",
                color="#000000",
            )

    def draw_arrow(x1: float, y1: float, x2: float, y2: float) -> None:
        ax.add_patch(
            FancyArrowPatch(
                (x1, y1),
                (x2, y2),
                arrowstyle="-|>,head_length=6.5,head_width=3.6",
                color="#000000",
                linewidth=1.35,
            )
        )

    ax.text(
        50,
        59.4,
        "基于传统特征与卷积神经网络融合的图像检索系统整体架构",
        ha="center",
        va="center",
        fontsize=13.0,
        fontweight="bold",
        color="#000000",
    )

    # Layer 1
    draw_box(
        3,
        46.0,
        94,
        9.6,
        "1. 数据准备、清洗与预处理模块（src/img_retrieval/data/）",
        "CIFAR-10 原始 60,000 张 → 完整性检验 + 低方差过滤 + MD5 精确去重 → 分层采样 20,000 张\n"
        "80% 数据库集 Gallery (16,000) / 20% 查询集 Query (4,000)  ｜  RGB/HSV 转换 · 几何与像素增强",
        lw=1.6,
    )

    # Layer 2
    draw_box(
        3,
        28.0,
        44,
        13.6,
        "2A. 传统手工特征提取模块（features/traditional.py）",
        "128×128 统一分辨率 · 并行提取 + L2 归一化\n"
        "• 颜色直方图：全局 HSV + 2×2 网格 HSV + RGB (864d)\n"
        "• 纹理特征：多尺度 Uniform LBP P=8,R=1 / P=16,R=2 (140d)\n"
        "• 局部特征：ORB + Gallery K-Means(256) + TF-IDF BoVW (256d)",
    )
    draw_box(
        53,
        28.0,
        44,
        13.6,
        "2B. CNN 深度特征与微调模块（features/deep.py）",
        "224×224 ImageNet 标准化 · GAP 池化 + L2 归一化\n"
        "• 预训练骨干：ResNet-18 (512d) / ResNet-50 (2048d)\n"
        "• 领域微调：RTX 4060 GPU 严格仅在 Gallery 内微调 ResNet-50\n"
        "• 降维压缩：Gallery 拟合 PCA (256d / 128d) + 再 L2 归一化",
    )

    # Layer 3
    draw_box(
        3,
        12.5,
        44,
        11.0,
        "3A. 多特征融合引擎（retrieval/fusion.py）",
        "• 特征级融合：Norm([√(1-α)·f_trad ; √α·f_cnn])\n"
        "• 分数级融合：单查询 Min-Max 归一化后 α·S_cnn + (1-α)·S_trad\n"
        "• 支持权重 α ∈ [0, 1] 灵活调节与消融实验",
    )
    draw_box(
        53,
        12.5,
        44,
        11.0,
        "3B. 相似度度量与索引加速（retrieval/metrics.py）",
        "• 距离度量：余弦相似度 / 欧氏距离 (L2) / 曼哈顿距离 (L1)\n"
        "• 精确基线：NumPy 向量化 Brute-Force 暴力检索\n"
        "• 近似加速：Faiss IndexFlatIP / IVF-Flat / HNSW",
    )

    # Layer 4
    draw_box(
        3,
        1.5,
        44,
        7.5,
        "4A. 定量评估与鲁棒性基准（retrieval/evaluator.py）",
        "Precision@K · Recall@K · mAP · 10 类别热力图 · 4 类扰动鲁棒性",
    )
    draw_box(
        53,
        1.5,
        44,
        7.5,
        "4B. 交互式系统与可视化交付（app/ & notebooks/）",
        "Streamlit 实时以图搜图 Web UI · Jupyter Notebook · 300-DPI 图表",
    )

    # Crisp Black Arrows (flush with box edges +/- 0.5 pad)
    draw_arrow(25, 45.5, 25, 42.1)
    draw_arrow(75, 45.5, 75, 42.1)
    draw_arrow(25, 27.5, 25, 24.0)
    draw_arrow(67, 27.5, 37, 24.0)
    draw_arrow(75, 27.5, 75, 24.0)
    draw_arrow(47.5, 18.0, 52.5, 18.0)
    draw_arrow(25, 12.0, 25, 9.5)
    draw_arrow(75, 12.0, 75, 9.5)
    draw_arrow(47.5, 5.2, 52.5, 5.2)

    output_png.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout(pad=0.25)
    fig.savefig(output_png, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    _enforce_strict_monochrome_png(output_png)
    return True


def render_dataflow_diagram_bw(output_png: Path) -> bool:
    """Render 图 3-2 系统数据流与多特征融合流程图 in crisp pure BLACK & WHITE with zero line crossings."""
    try:
        plt = _setup_bw_matplotlib()
        from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    except Exception:
        return False

    fig, ax = plt.subplots(figsize=(11.4, 7.6), dpi=300, facecolor="white")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 74)
    ax.axis("off")

    def box(
        x: float,
        y: float,
        w: float,
        h: float,
        text: str,
        fontsize: float = 8.2,
        bold: bool = False,
        ls: str = "-",
        lw: float = 1.25,
    ) -> None:
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.3,rounding_size=0.6",
                facecolor="#FFFFFF",
                edgecolor="#000000",
                linestyle=ls,
                linewidth=lw,
                zorder=3,
            )
        )
        ax.text(
            x + w / 2,
            y + h / 2,
            text,
            ha="center",
            va="center",
            fontsize=fontsize,
            fontweight="bold" if bold else "normal",
            color="#000000",
            linespacing=1.28,
            zorder=4,
        )

    def arrow(x1: float, y1: float, x2: float, y2: float, ls: str = "-") -> None:
        ax.add_patch(
            FancyArrowPatch(
                (x1, y1),
                (x2, y2),
                arrowstyle="-|>,head_length=5.6,head_width=3.1",
                color="#000000",
                linestyle=ls,
                linewidth=1.2,
                zorder=2,
            )
        )

    def seg(pts: list[tuple[float, float]], ls: str = "-") -> None:
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        ax.plot(xs, ys, color="#000000", linestyle=ls, linewidth=1.2, zorder=2)

    # Title
    ax.text(
        50,
        71.8,
        "系统数据流、防泄露隔离机制与多特征融合检索流程图",
        ha="center",
        va="center",
        fontsize=12.6,
        fontweight="bold",
        color="#000000",
    )

    # Row 1: Dataset -> Cleaning -> Split (y = 61.0 .. 68.5)
    box(3.0, 61.5, 21.0, 6.5, "CIFAR-10 原始图像池\n60,000 张 (32×32 RGB)\nTrain 50k + Test 10k", bold=True)
    box(28.5, 61.5, 25.0, 6.5, "数据清洗与防泄露检验\n格式/低方差(σ<2.0)过滤\nMD5 精确去重 + dHash 核查")
    box(58.0, 61.5, 17.5, 6.5, "分层均衡抽样\n20,000 张 (seed=42)\n10 类 × 2,000 张")
    box(80.5, 65.2, 16.5, 3.6, "Gallery (80%, 16,000)", fontsize=8.0, bold=True)
    box(80.5, 60.2, 16.5, 3.6, "Query (20%, 4,000 隔离)", fontsize=8.0, ls="--")

    arrow(24.3, 64.75, 28.2, 64.75)
    arrow(53.8, 64.75, 57.7, 64.75)
    # Orthogonal split from Sampling -> Gallery & Query
    seg([(75.8, 64.75), (78.0, 64.75), (78.0, 67.0)])
    arrow(78.0, 67.0, 80.2, 67.0)
    seg([(78.0, 64.75), (78.0, 62.0)])
    arrow(78.0, 62.0, 80.2, 62.0)

    # Clean Horizontal Feed Channel at y = 57.5 from Split -> Left Feed Bus at x = 1.6
    seg([(88.75, 59.9), (88.75, 57.5), (1.6, 57.5), (1.6, 33.2)])

    # Dashed Anti-Leakage Frame (y = 27.5 .. 55.6)
    ax.add_patch(
        FancyBboxPatch(
            (3.0, 27.6),
            93.2,
            27.6,
            boxstyle="round,pad=0.3,rounding_size=0.9",
            facecolor="none",
            edgecolor="#000000",
            linestyle="--",
            linewidth=1.1,
            zorder=1,
        )
    )
    ax.text(
        4.6,
        53.8,
        "并行双支路特征提取（防泄露约束：ORB 视觉词典、PCA 投影矩阵、ResNet-50 领域微调均严格仅拟合 Gallery）",
        ha="left",
        va="center",
        fontsize=8.2,
        fontweight="bold",
        color="#000000",
    )

    # Upper Lane: Traditional Features (y = 39.2 .. 51.8)
    box(5.0, 42.3, 14.5, 6.2, "传统支路预处理\n128×128 RGB\nHSV / 灰度图", bold=True)
    box(24.5, 48.2, 37.5, 3.6, "color_hist (864d)：全局 HSV + 2×2 网格 HSV + RGB", fontsize=8.0)
    box(24.5, 43.6, 37.5, 3.6, "lbp (140d)：多尺度 Uniform LBP (P=8,R=1 / P=16,R=2)", fontsize=8.0)
    box(24.5, 39.0, 37.5, 3.6, "orb_bovw (256d)：ORB + MiniBatch K-Means(仅Gallery) + TF-IDF", fontsize=7.9)
    box(67.5, 42.0, 26.5, 6.8, "trad_combined (1260d)\n三类传统特征单位 L2 归一化\n拼接 + 二次 L2 归一化", bold=True)

    # Feed from left bus x=1.6 into Upper Lane
    arrow(1.6, 45.4, 4.7, 45.4)
    # Orthogonal fan-out x = 22.0 from Preprocess -> 3 traditional boxes
    seg([(19.8, 45.4), (22.0, 45.4), (22.0, 50.0)])
    arrow(22.0, 50.0, 24.2, 50.0)
    arrow(22.0, 45.4, 24.2, 45.4)
    seg([(22.0, 45.4), (22.0, 40.8)])
    arrow(22.0, 40.8, 24.2, 40.8)
    # Orthogonal fan-in x = 64.6 from 3 traditional boxes -> trad_combined
    seg([(62.3, 50.0), (64.6, 50.0), (64.6, 40.8), (62.3, 40.8)])
    seg([(62.3, 45.4), (64.6, 45.4)])
    arrow(64.6, 45.4, 67.2, 45.4)

    # Lower Lane: Deep CNN Features (y = 29.4 .. 36.8)
    box(5.0, 29.8, 14.5, 6.8, "CNN 支路预处理\n224×224 RGB\nImageNet 标准化", bold=True)
    box(23.5, 29.8, 20.5, 6.8, "预训练骨干提取\nResNet-18 (512d)\nResNet-50 (2048d) GAP")
    box(48.0, 29.8, 21.5, 6.8, "RTX 4060 领域微调\nGallery 90/10 划分 (15轮)\nresnet50_ft (val 96.0%)")
    box(73.5, 29.8, 20.5, 6.8, "PCA 降维与归一化\nGallery PCA (256d/128d)\n二次 L2 单位球面投影", bold=True)

    # Feed from left bus x=1.6 into Lower Lane + clean horizontal arrows
    arrow(1.6, 33.2, 4.7, 33.2)
    arrow(19.8, 33.2, 23.2, 33.2)
    arrow(44.3, 33.2, 47.7, 33.2)
    arrow(69.8, 33.2, 73.2, 33.2)

    # Clean Output Bus BELOW Dashed Frame (y = 24.8) — ZERO crossings!
    # trad_combined exits right to outer vertical channel x=98.2 -> down to y=24.8
    seg([(94.3, 45.4), (98.2, 45.4), (98.2, 24.8), (25.0, 24.8)])
    # Deep CNN exits down from x=83.75 -> joins bus at y=24.8
    seg([(83.75, 29.5), (83.75, 24.8)])
    # Also label the bus cleanly
    ax.text(
        50.0,
        25.7,
        "L2 归一化特征向量输出（f_trad 与 f_cnn）",
        ha="center",
        va="bottom",
        fontsize=7.8,
        color="#000000",
    )

    # Row 3: Dual Fusion Strategies (y = 13.0 .. 22.0)
    box(
        3.5,
        13.2,
        43.0,
        8.6,
        "策略 A：特征级融合（Feature-level Fusion）\n"
        "加权拼接 f_fuse = Norm([√(1-α)·f_trad ; √α·f_cnn])\n"
        "生成单一 3308d 融合向量 → 直接构建 Faiss HNSW/IVF 索引",
        lw=1.35,
    )
    box(
        53.5,
        13.2,
        43.0,
        8.6,
        "策略 B：分数级融合（Score-level Fusion）\n"
        "双支路独立计算 S_trad 与 S_cnn → 单查询 Min-Max 归一化\n"
        "加权合成 S_final = α·S_cnn + (1-α)·S_trad (α ∈ [0, 1])",
        lw=1.35,
    )

    arrow(25.0, 24.8, 25.0, 22.1)
    arrow(75.0, 24.8, 75.0, 22.1)

    # Row 4: Retrieval Engine & Outputs (y = 1.6 .. 9.6)
    box(
        3.5,
        1.6,
        43.0,
        8.0,
        "检索引擎与相似度计算（Cosine / L2 / L1）\n"
        "Brute-Force 精确基线  vs  Faiss FlatIP / IVF-Flat / HNSW\n"
        "输出 Top-K 相似图像序列与单次查询延迟 (ms)",
        bold=True,
        lw=1.45,
    )
    box(
        53.5,
        1.6,
        43.0,
        8.0,
        "定量评测与可视化交互系统输出\n"
        "P@K / R@K / mAP / α 消融 / 10 类热力图 / 4 类扰动鲁棒性\n"
        "Streamlit 实时 Web 演示 · Jupyter Notebook · 课程设计报告",
        bold=True,
        lw=1.45,
    )

    # Clean Orthogonal Routing from Strategy A & B into Retrieval Engine -> Outputs
    arrow(25.0, 12.9, 25.0, 9.9)
    seg([(75.0, 12.9), (75.0, 11.4), (36.0, 11.4)])
    arrow(36.0, 11.4, 36.0, 9.9)
    arrow(46.8, 5.6, 53.2, 5.6)

    output_png.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout(pad=0.25)
    fig.savefig(output_png, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    _enforce_strict_monochrome_png(output_png)
    return True


# ---------------------------------------------------------------------------
# Inline Markdown Formatting Parser (Pure Black, Native Word Sub/Sup Math)
# ---------------------------------------------------------------------------
INLINE_PATTERN = re.compile(
    r"(\$`[^`\n]+?`\$|\*\*(?:(?!\*\*).)+?\*\*|`[^`]+?`|\$[^$\n]+?\$|\*[^*\n]+?\*|\[[^\]]+?\]\([^)]+?\))"
)


def add_formatted_runs(
    paragraph: Any,
    text: str,
    base_size: float = 10.5,
    base_bold: bool = False,
    cn_font: str = FONT_BODY_CN,
) -> None:
    """Parse bold, italic, inline code, inline math ($`...`$ and $...$), and links into pure-black Runs."""
    pos = 0
    for match in INLINE_PATTERN.finditer(text):
        if match.start() > pos:
            plain = text[pos : match.start()]
            run = paragraph.add_run(plain)
            set_run_fonts(run, cn_font, FONT_LATIN, size_pt=base_size, bold=base_bold)

        token = match.group(0)
        if token.startswith("$`") and token.endswith("`$"):
            add_inline_math_runs(paragraph, token[2:-2], base_size=base_size, base_bold=base_bold)
        elif token.startswith("**") and token.endswith("**"):
            add_formatted_runs(
                paragraph,
                token[2:-2],
                base_size=base_size,
                base_bold=True,
                cn_font=cn_font,
            )
        elif token.startswith("`") and token.endswith("`"):
            run = paragraph.add_run(token[1:-1])
            set_run_fonts(run, cn_font, FONT_MONO, size_pt=base_size, bold=base_bold)
        elif token.startswith("$") and token.endswith("$"):
            add_inline_math_runs(paragraph, token[1:-1], base_size=base_size, base_bold=base_bold)
        elif token.startswith("*") and token.endswith("*"):
            run = paragraph.add_run(token[1:-1])
            set_run_fonts(run, cn_font, FONT_LATIN, size_pt=base_size, bold=base_bold, italic=True)
        elif token.startswith("[") and "](" in token:
            link_label = token[1 : token.index("](")]
            run = paragraph.add_run(link_label)
            set_run_fonts(run, cn_font, FONT_LATIN, size_pt=base_size, bold=base_bold)

        pos = match.end()

    if pos < len(text):
        run = paragraph.add_run(text[pos:])
        set_run_fonts(run, cn_font, FONT_LATIN, size_pt=base_size, bold=base_bold)


# ---------------------------------------------------------------------------
# Document Scaffolding (Hunan University Template Page Setup, Cover, TOC)
# ---------------------------------------------------------------------------
def configure_document(doc: Document) -> None:
    """Apply Hunan University A4 margins, pure-black styles, and pure-black header/footer."""
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.54)
    section.bottom_margin = Cm(2.54)
    section.left_margin = Cm(3.17)
    section.right_margin = Cm(3.17)
    section.different_first_page_header_footer = True

    normal = doc.styles["Normal"]
    normal.font.name = FONT_LATIN
    normal.font.size = Pt(10.5)
    normal.font.color.rgb = BLACK
    rpr = normal.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    rfonts.set(qn("w:ascii"), FONT_LATIN)
    rfonts.set(qn("w:hAnsi"), FONT_LATIN)
    rfonts.set(qn("w:eastAsia"), FONT_BODY_CN)
    rfonts.set(qn("w:cs"), FONT_LATIN)

    # Configure Heading 1..3 in strict pure black (#000000)
    heading_specs = [
        ("Heading 1", 15.0, 14, 6),
        ("Heading 2", 12.5, 10, 4),
        ("Heading 3", 11.0, 8, 3),
    ]
    for style_name, sz, before, after in heading_specs:
        st = doc.styles[style_name]
        st.font.name = FONT_LATIN
        st.font.size = Pt(sz)
        st.font.bold = True
        st.font.color.rgb = BLACK
        st.paragraph_format.space_before = Pt(before)
        st.paragraph_format.space_after = Pt(after)
        st.paragraph_format.keep_with_next = True
        srpr = st.element.get_or_add_rPr()
        srfonts = srpr.find(qn("w:rFonts"))
        if srfonts is None:
            srfonts = OxmlElement("w:rFonts")
            srpr.insert(0, srfonts)
        srfonts.set(qn("w:ascii"), FONT_LATIN)
        srfonts.set(qn("w:hAnsi"), FONT_LATIN)
        srfonts.set(qn("w:eastAsia"), FONT_HEAD_CN)
        srfonts.set(qn("w:cs"), FONT_LATIN)

    # Pure Black Running Header (suppressed on cover page)
    header_p = section.header.paragraphs[0]
    header_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    h_run = header_p.add_run("湖南大学《智能信息处理》课程设计报告")
    set_run_fonts(h_run, FONT_BODY_CN, FONT_LATIN, size_pt=9.0)
    ppr = header_p._p.get_or_add_pPr()
    ppr.append(
        parse_xml(
            f'<w:pBdr {nsdecls("w")}>'
            f'  <w:bottom w:val="single" w:sz="4" w:space="4" w:color="{BLACK_HEX}"/>'
            f"</w:pBdr>"
        )
    )

    # Pure Black Running Footer with Page X / Y
    footer_p = section.footer.paragraphs[0]
    footer_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for txt in ("第 ",):
        r = footer_p.add_run(txt)
        set_run_fonts(r, FONT_BODY_CN, FONT_LATIN, size_pt=9.0)
    add_field(footer_p, "PAGE", size_pt=9.0)
    r_mid = footer_p.add_run(" 页 / 共 ")
    set_run_fonts(r_mid, FONT_BODY_CN, FONT_LATIN, size_pt=9.0)
    add_field(footer_p, "NUMPAGES", size_pt=9.0)
    r_end = footer_p.add_run(" 页")
    set_run_fonts(r_end, FONT_BODY_CN, FONT_LATIN, size_pt=9.0)

    enable_update_fields_on_open(doc)


def add_hnu_cover_page(doc: Document, project_root: Path, title: str) -> None:
    """Create the official Hunan University single-page cover (Page 1 ONLY, zero blank Page 2)."""
    assets_dir = project_root / "report" / "assets"
    logo_title = assets_dir / "hnu_logo_1.png"
    logo_crest = assets_dir / "hnu_logo_2.png"

    # Top Calligraphy Logo ("湖南大学")
    if logo_title.exists():
        p_logo = doc.add_paragraph()
        p_logo.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_logo.paragraph_format.space_before = Pt(4)
        p_logo.paragraph_format.space_after = Pt(4)
        p_logo.add_run().add_picture(str(logo_title), width=Inches(3.25))

    # "HUNAN UNIVERSITY" clean bold line (no overlap with crest)
    p_en = doc.add_paragraph()
    p_en.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_en.paragraph_format.space_before = Pt(2)
    p_en.paragraph_format.space_after = Pt(8)
    r_en = p_en.add_run("HUNAN   UNIVERSITY")
    set_run_fonts(r_en, FONT_HEAD_CN, FONT_LATIN, size_pt=13.5, bold=True)

    # Official Grayscale University Crest
    if logo_crest.exists():
        p_crest = doc.add_paragraph()
        p_crest.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_crest.paragraph_format.space_before = Pt(2)
        p_crest.paragraph_format.space_after = Pt(18)
        p_crest.add_run().add_picture(str(logo_crest), width=Inches(2.55))

    # Report Type Subtitle
    p_kind = doc.add_paragraph()
    p_kind.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_kind.paragraph_format.space_before = Pt(2)
    p_kind.paragraph_format.space_after = Pt(22)
    r_kind = p_kind.add_run("课程设计报告")
    set_run_fonts(r_kind, FONT_HEAD_CN, FONT_LATIN, size_pt=22.0, bold=True)

    # Course Name & Balanced Single-Line Project Title (exact template black typography)
    p_course = doc.add_paragraph()
    p_course.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p_course.paragraph_format.left_indent = Cm(0.3)
    p_course.paragraph_format.space_before = Pt(4)
    p_course.paragraph_format.space_after = Pt(10)
    r_c1 = p_course.add_run("课程名称：")
    set_run_fonts(r_c1, FONT_HEAD_CN, FONT_LATIN, size_pt=13.5, bold=True)
    r_c2 = p_course.add_run("智能信息处理")
    set_run_fonts(r_c2, FONT_HEAD_CN, FONT_LATIN, size_pt=13.0, bold=False)

    p_proj = doc.add_paragraph()
    p_proj.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p_proj.paragraph_format.left_indent = Cm(0.3)
    p_proj.paragraph_format.space_before = Pt(2)
    p_proj.paragraph_format.space_after = Pt(14)
    r_p1 = p_proj.add_run("项目题目：")
    set_run_fonts(r_p1, FONT_HEAD_CN, FONT_LATIN, size_pt=13.5, bold=True)
    # 12.0 pt ensures "项目题目：基于传统特征与卷积神经网络融合的图像检索系统" fits cleanly on ONE single line
    r_p2 = p_proj.add_run(title)
    set_run_fonts(r_p2, FONT_HEAD_CN, FONT_LATIN, size_pt=12.0, bold=False)

    # Student Information Label + Clean Black-Bordered Blank Table (matching template)
    p_stu = doc.add_paragraph()
    p_stu.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p_stu.paragraph_format.left_indent = Cm(0.3)
    p_stu.paragraph_format.space_before = Pt(2)
    p_stu.paragraph_format.space_after = Pt(8)
    r_stu = p_stu.add_run("学生信息：")
    set_run_fonts(r_stu, FONT_HEAD_CN, FONT_LATIN, size_pt=13.5, bold=True)

    tbl = doc.add_table(rows=2, cols=3)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    col_widths_cm = [4.2, 4.8, 5.0]
    headers = ["姓名", "班级", "学号"]
    for ri in range(2):
        row = tbl.rows[ri]
        set_row_height(row, 0.92 if ri == 0 else 1.05, rule="exact")
        for ci in range(3):
            cell = row.cells[ci]
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_margins(cell, top=60, bottom=60, left=80, right=80)
            b = ("single", 6, BLACK_HEX)
            set_cell_borders(cell, top=b, bottom=b, left=b, right=b)
            cp = cell.paragraphs[0]
            cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
            cp.paragraph_format.space_before = Pt(0)
            cp.paragraph_format.space_after = Pt(0)
            if ri == 0:
                rh = cp.add_run(headers[ci])
                set_run_fonts(rh, FONT_HEAD_CN, FONT_LATIN, size_pt=12.0, bold=True)
            else:
                rb = cp.add_run("")
                set_run_fonts(rb, FONT_BODY_CN, FONT_LATIN, size_pt=12.0)
    _set_table_col_widths(tbl, col_widths_cm)

    # College Name & Advisor (blank for user to fill)
    p_col = doc.add_paragraph()
    p_col.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p_col.paragraph_format.left_indent = Cm(0.3)
    p_col.paragraph_format.space_before = Pt(22)
    p_col.paragraph_format.space_after = Pt(12)
    r_col1 = p_col.add_run("学院名称：")
    set_run_fonts(r_col1, FONT_HEAD_CN, FONT_LATIN, size_pt=13.5, bold=True)
    r_col2 = p_col.add_run("电气工程与信息学院")
    set_run_fonts(r_col2, FONT_HEAD_CN, FONT_LATIN, size_pt=13.0, bold=False)

    p_adv = doc.add_paragraph()
    p_adv.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p_adv.paragraph_format.left_indent = Cm(0.3)
    p_adv.paragraph_format.space_before = Pt(2)
    p_adv.paragraph_format.space_after = Pt(0)
    r_adv1 = p_adv.add_run("指导老师：")
    set_run_fonts(r_adv1, FONT_HEAD_CN, FONT_LATIN, size_pt=13.5, bold=True)

    doc.add_page_break()


def add_toc_page(doc: Document, toc_entries: list[tuple[int, str]]) -> None:
    """Create a pure-black readable Table of Contents wrapped inside a native Word TOC field."""
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(6)
    p_title.paragraph_format.space_after = Pt(14)
    r_t = p_title.add_run("目    录")
    set_run_fonts(r_t, FONT_HEAD_CN, FONT_LATIN, size_pt=16.0, bold=True)

    # Begin Word TOC field, embed readable cached entries between separate & end so BOTH
    # Word (updateable field without duplication) and LibreOffice/PDF render a full black TOC!
    p_begin = doc.add_paragraph()
    p_begin.paragraph_format.space_before = Pt(0)
    p_begin.paragraph_format.space_after = Pt(0)
    r_beg = p_begin.add_run()
    set_run_fonts(r_beg, FONT_BODY_CN, FONT_LATIN, size_pt=10.5)
    r_beg._r.append(parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="begin"/>'))
    r_beg._r.append(
        parse_xml(f'<w:instrText {nsdecls("w")} xml:space="preserve"> TOC \\o "1-3" \\h \\z \\u </w:instrText>')
    )
    r_beg._r.append(parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="separate"/>'))

    for level, raw_heading in toc_entries:
        if level > 2:
            continue  # Keep TOC crisp on 1 single page (Chapters + X.Y sections)
        clean_text = re.sub(r"\$`([^`]+)`\$", lambda m: _preprocess_inline_latex(m.group(1)).replace("_", "").replace("^", ""), raw_heading)
        clean_text = clean_text.replace("`", "").replace("**", "")
        p_ent = doc.add_paragraph()
        if level == 1:
            p_ent.paragraph_format.left_indent = Cm(0.0)
            p_ent.paragraph_format.space_before = Pt(5)
            p_ent.paragraph_format.space_after = Pt(2)
            p_ent.paragraph_format.line_spacing = 1.25
            r_e = p_ent.add_run(clean_text)
            set_run_fonts(r_e, FONT_HEAD_CN, FONT_LATIN, size_pt=10.5, bold=True)
        else:
            p_ent.paragraph_format.left_indent = Cm(0.75)
            p_ent.paragraph_format.space_before = Pt(1)
            p_ent.paragraph_format.space_after = Pt(1)
            p_ent.paragraph_format.line_spacing = 1.2
            r_e = p_ent.add_run(clean_text)
            set_run_fonts(r_e, FONT_BODY_CN, FONT_LATIN, size_pt=10.0, bold=False)

    p_end = doc.add_paragraph()
    p_end.paragraph_format.space_before = Pt(6)
    p_end.paragraph_format.space_after = Pt(0)
    r_end = p_end.add_run()
    set_run_fonts(r_end, FONT_BODY_CN, FONT_LATIN, size_pt=9.0)
    r_end._r.append(parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="end"/>'))

    doc.add_page_break()


# ---------------------------------------------------------------------------
# Block Renderers (Pure Black Three-Line Tables, Equations, Figures, Text)
# ---------------------------------------------------------------------------
def add_three_line_table(doc: Document, headers: list[str], rows: list[list[str]], alignments: list[str]) -> None:
    """Render a classic pure-black-and-white academic three-line table (三线表, zero shading)."""
    ncols = len(headers)
    table = doc.add_table(rows=1 + len(rows), cols=ncols)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False

    # Smart proportional column widths totaling 14.66 cm (exact A4 content width with 3.17 cm margins)
    total_w_cm = 14.66
    if ncols >= 10:
        hdr_sz, cell_sz, pad_lr = 7.5, 7.2, 24
        # Give col 0 generous space for method/class names
        first_w = 3.50 if "检索方案" in headers[0] else 2.26
        rest_w = (total_w_cm - first_w) / (ncols - 1)
        col_widths_cm = [first_w] + [rest_w] * (ncols - 1)
    elif ncols == 9:
        hdr_sz, cell_sz, pad_lr = 7.8, 7.5, 28
        col_widths_cm = [2.45, 1.85] + [(total_w_cm - 4.30) / 7.0] * 7
    elif ncols == 8:
        hdr_sz, cell_sz, pad_lr = 8.0, 7.8, 34
        col_widths_cm = [2.45, 1.95] + [(total_w_cm - 4.40) / 6.0] * 6
    elif ncols == 7:
        hdr_sz, cell_sz, pad_lr = 8.2, 7.8, 38
        col_widths_cm = [2.65] + [(total_w_cm - 2.65) / 6.0] * 6
    elif ncols == 5:
        hdr_sz, cell_sz, pad_lr = 8.5, 8.2, 50
        col_widths_cm = [2.26] + [(total_w_cm - 2.26) / 4.0] * 4
    elif ncols == 3:
        hdr_sz, cell_sz, pad_lr = 9.0, 8.5, 60
        col_widths_cm = [3.60, 4.10, 6.96]
    elif ncols == 2:
        hdr_sz, cell_sz, pad_lr = 9.0, 8.5, 65
        col_widths_cm = [4.20, 10.46]
    else:
        hdr_sz, cell_sz, pad_lr = 8.8, 8.4, 55
        col_widths_cm = [total_w_cm / ncols] * ncols

    def _wd_align(spec: str) -> Any:
        if spec == "center":
            return WD_ALIGN_PARAGRAPH.CENTER
        if spec == "right":
            return WD_ALIGN_PARAGRAPH.RIGHT
        return WD_ALIGN_PARAGRAPH.LEFT

    # Header row
    hdr_row = table.rows[0]
    trpr = hdr_row._tr.get_or_add_trPr()
    trpr.append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))
    trpr.append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))

    for j, text in enumerate(headers):
        cell = hdr_row.cells[j]
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_margins(cell, top=55, bottom=55, left=pad_lr, right=pad_lr)
        set_cell_borders(
            cell,
            top=("single", 12, BLACK_HEX),
            bottom=("single", 6, BLACK_HEX),
        )
        p = cell.paragraphs[0]
        p.alignment = _wd_align(alignments[j] if j < len(alignments) else "center")
        p.paragraph_format.space_before = Pt(1)
        p.paragraph_format.space_after = Pt(1)
        p.paragraph_format.line_spacing = 1.15
        add_formatted_runs(p, text.strip(), base_size=hdr_sz, base_bold=True, cn_font=FONT_HEAD_CN)

    # Data rows (strictly pure white background, pure black bottom closing line)
    for i, rdata in enumerate(rows):
        row = table.rows[i + 1]
        r_trpr = row._tr.get_or_add_trPr()
        r_trpr.append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
        is_last = i == len(rows) - 1
        for j in range(ncols):
            val = rdata[j].strip() if j < len(rdata) else ""
            cell = row.cells[j]
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_margins(cell, top=42, bottom=42, left=pad_lr, right=pad_lr)
            bottom_border = ("single", 12, BLACK_HEX) if is_last else None
            set_cell_borders(cell, bottom=bottom_border)

            p = cell.paragraphs[0]
            p.alignment = _wd_align(alignments[j] if j < len(alignments) else "center")
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(1)
            p.paragraph_format.line_spacing = 1.15
            add_formatted_runs(p, val, base_size=cell_sz, base_bold=False, cn_font=FONT_BODY_CN)

    _set_table_col_widths(table, col_widths_cm)

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(4)


def add_image_block(
    doc: Document,
    img_path: Path,
    caption: str,
    missing_images: list[str],
    width_inches: float = 5.65,
    max_height_inches: float = 7.4,
) -> None:
    """Embed a centered PNG image with pure-black caption, bounded within A4 content width."""
    if img_path.exists():
        img_p = doc.add_paragraph()
        img_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        img_p.paragraph_format.space_before = Pt(6)
        img_p.paragraph_format.space_after = Pt(3)
        img_p.paragraph_format.keep_with_next = True
        target_w = width_inches
        try:
            from PIL import Image

            with Image.open(img_path) as im:
                px_w, px_h = im.size
            if px_w > 0 and px_h > 0:
                est_h = target_w * (px_h / px_w)
                if est_h > max_height_inches:
                    target_w = max_height_inches * (px_w / px_h)
        except Exception:
            pass
        img_p.add_run().add_picture(str(img_path), width=Inches(target_w))
    else:
        missing_images.append(str(img_path))
        box_p = doc.add_paragraph()
        box_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        box_p.paragraph_format.space_before = Pt(6)
        box_p.paragraph_format.space_after = Pt(3)
        box_p.paragraph_format.keep_with_next = True
        r = box_p.add_run(f"[图表缺失：{img_path.name}]")
        set_run_fonts(r, FONT_BODY_CN, FONT_LATIN, size_pt=9.5)

    if caption:
        cap_p = doc.add_paragraph()
        cap_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap_p.paragraph_format.space_before = Pt(2)
        cap_p.paragraph_format.space_after = Pt(8)
        add_formatted_runs(cap_p, caption, base_size=9.5, base_bold=False, cn_font=FONT_BODY_CN)


def add_display_formula_block(
    doc: Document,
    formula_lines: list[str],
    tmp_dir: Path,
    eq_counter: int,
) -> None:
    """Render a display equation as crisp 300-DPI pure-black mathtext with right-aligned tag."""
    raw = " ".join(line.strip() for line in formula_lines if line.strip())

    # Extract equation number tag (\tag{X-Y} or \qquad \text{(X-Y)})
    tag = ""
    tag_match = re.search(r"\\tag\{([^{}]+)\}", raw)
    if tag_match:
        tag = f"({tag_match.group(1)})"
        raw = (raw[: tag_match.start()] + raw[tag_match.end() :]).strip()
    else:
        qtag_match = re.search(r"\\q?quad\s*\\text\{\((\d+[-–]\d+)\)\}\s*$", raw)
        if qtag_match:
            tag = f"({qtag_match.group(1)})"
            raw = raw[: qtag_match.start()].strip()

    eq_png = tmp_dir / f"eq_{eq_counter:02d}.png"
    ok, w_in, _ = render_display_equation_png(raw, eq_png)

    # Borderless, pure-white 2-column layout table with EXPLICIT fixed tblGrid/tcW (12.86 + 1.80 = 14.66 cm)
    tbl = doc.add_table(rows=1, cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    set_table_borderless(tbl)

    row = tbl.rows[0]
    row._tr.get_or_add_trPr().append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
    c_eq, c_tag = row.cells[0], row.cells[1]
    c_eq.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
    c_tag.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
    set_cell_margins(c_eq, top=40, bottom=40, left=30, right=30)
    set_cell_margins(c_tag, top=40, bottom=40, left=15, right=15)
    set_cell_borders(c_eq)
    set_cell_borders(c_tag)
    _set_table_col_widths(tbl, [12.96, 1.70])

    p_eq = c_eq.paragraphs[0]
    p_eq.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_eq.paragraph_format.space_before = Pt(2)
    p_eq.paragraph_format.space_after = Pt(2)

    if ok and eq_png.exists():
        # Preserve exact natural print width from 300-DPI fontsize=11.5pt, cap cleanly to column width (~12.4 cm = 4.88 in)
        max_eq_w = 4.85
        use_w = min(w_in, max_eq_w)
        p_eq.add_run().add_picture(str(eq_png), width=Inches(use_w))
    else:
        add_inline_math_runs(p_eq, raw, base_size=10.5)

    p_tag = c_tag.paragraphs[0]
    p_tag.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p_tag.paragraph_format.space_before = Pt(2)
    p_tag.paragraph_format.space_after = Pt(2)
    if tag:
        r_tag = p_tag.add_run(tag)
        set_run_fonts(r_tag, FONT_BODY_CN, FONT_LATIN, size_pt=10.5)

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(2)


def add_code_block(doc: Document, code_lines: list[str]) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.left_indent = Cm(0.5)
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.line_spacing = 1.15
    run = p.add_run("\n".join(code_lines))
    set_run_fonts(run, FONT_BODY_CN, FONT_LATIN, size_pt=9.0)


# ---------------------------------------------------------------------------
# Markdown -> Docx Main Parser
# ---------------------------------------------------------------------------
def parse_table_alignment(sep_line: str) -> list[str]:
    cols = [c.strip() for c in sep_line.strip().strip("|").split("|")]
    aligns: list[str] = []
    for c in cols:
        if c.startswith(":") and c.endswith(":"):
            aligns.append("center")
        elif c.endswith(":"):
            aligns.append("right")
        elif c.startswith(":"):
            aligns.append("left")
        else:
            aligns.append("center")
    return aligns


def split_md_row(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [cell.strip() for cell in stripped.split("|")]


def resolve_image_path(raw_path: str, md_dir: Path, project_root: Path) -> Path:
    p = Path(raw_path)
    if p.is_absolute():
        return p
    cand_rel = (md_dir / p).resolve()
    if cand_rel.exists():
        return cand_rel
    cand_root = (project_root / p).resolve()
    if cand_root.exists():
        return cand_root
    return cand_rel


def _collect_toc_headings(lines: list[str], start_idx: int) -> list[tuple[int, str]]:
    """Pre-scan Markdown lines (outside code fences) to build cached TOC entries."""
    entries: list[tuple[int, str]] = []
    in_fence = False
    for line in lines[start_idx:]:
        s = line.strip()
        if s.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        m = re.match(r"^(#{2,4})\s+(.+)$", s)
        if m:
            doc_level = len(m.group(1)) - 1  # ## -> 1, ### -> 2, #### -> 3
            entries.append((doc_level, m.group(2).strip()))
    return entries


def convert_markdown_to_docx(
    md_path: Path,
    docx_path: Path,
    strict: bool = False,
) -> dict[str, Any]:
    """Convert the course design Markdown report into a Hunan University-styled Word document."""
    raw_text = md_path.read_text(encoding="utf-8")
    project_root = md_path.resolve().parent.parent
    md_dir = md_path.resolve().parent
    assets_dir = project_root / "report" / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    todo_matches = re.findall(r"<!--\s*TODO[^>]*-->", raw_text)
    if strict and todo_matches:
        raise RuntimeError(
            f"Strict mode failed: found {len(todo_matches)} unfinished TODO placeholder(s) in {md_path}."
        )

    cleaned_text = re.sub(r"<!--.*?-->", "", raw_text, flags=re.DOTALL)
    lines = cleaned_text.splitlines()

    cover_title = "基于传统特征与卷积神经网络融合的图像检索系统"
    start_idx = 0
    for idx, line in enumerate(lines):
        s = line.strip()
        if not s:
            continue
        if s.startswith("# "):
            cover_title = s[2:].strip()
            start_idx = idx + 1
            break

    # Pre-generate both crisp monochrome diagrams into report/assets/
    arch_bw_png = assets_dir / "arch_bw.png"
    dataflow_bw_png = assets_dir / "dataflow_bw.png"
    render_architecture_diagram_bw(arch_bw_png)
    render_dataflow_diagram_bw(dataflow_bw_png)

    toc_entries = _collect_toc_headings(lines, start_idx)

    doc = Document()
    configure_document(doc)
    add_hnu_cover_page(doc, project_root, cover_title)
    add_toc_page(doc, toc_entries)

    missing_images: list[str] = []
    stats = {"headings": 0, "tables": 0, "images": 0, "formulas": 0, "code_blocks": 0}
    abstract_rendered = False

    with tempfile.TemporaryDirectory(prefix="report_docx_eq_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        eq_counter = 0
        i = start_idx
        n = len(lines)

        while i < n:
            line = lines[i]
            stripped = line.strip()

            if not stripped or stripped in ("---", "***", "___"):
                i += 1
                continue

            # Fenced code / math / mermaid blocks
            if stripped.startswith("```"):
                lang = stripped[3:].strip().lower()
                i += 1
                block_lines: list[str] = []
                while i < n and not lines[i].strip().startswith("```"):
                    block_lines.append(lines[i])
                    i += 1
                i += 1  # consume closing fence

                if lang == "math":
                    eq_counter += 1
                    add_display_formula_block(doc, block_lines, tmp_path, eq_counter)
                    stats["formulas"] += 1
                elif lang == "mermaid":
                    # Embed pure black-and-white architecture diagram (图 3-1)
                    add_image_block(
                        doc,
                        arch_bw_png,
                        "图 3-1 基于传统特征与卷积神经网络融合的图像检索系统整体架构图",
                        missing_images,
                        width_inches=5.65,
                    )
                    stats["images"] += 1

                    # Immediately follow with a concise transition + pure black-and-white dataflow & fusion diagram (图 3-2)
                    p_df = doc.add_paragraph()
                    p_df.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                    p_df.paragraph_format.first_line_indent = Pt(21)
                    p_df.paragraph_format.space_before = Pt(2)
                    p_df.paragraph_format.space_after = Pt(4)
                    p_df.paragraph_format.line_spacing = 1.35
                    add_formatted_runs(
                        p_df,
                        "为进一步明晰数据在各处理节点间的流转路径、Gallery/Query 防泄露隔离边界以及特征级与分数级双路融合的执行逻辑，图 3-2 给出了本系统的端到端数据流与多特征融合流程图。",
                        base_size=10.5,
                    )
                    add_image_block(
                        doc,
                        dataflow_bw_png,
                        "图 3-2 系统数据流、防泄露隔离与多特征融合流程图",
                        missing_images,
                        width_inches=5.65,
                    )
                    stats["images"] += 1
                else:
                    add_code_block(doc, block_lines)
                    stats["code_blocks"] += 1
                continue

            # Legacy display math $$ ... $$
            if stripped.startswith("$$"):
                formula_lines: list[str] = []
                if stripped.endswith("$$") and len(stripped) > 4:
                    formula_lines.append(stripped[2:-2])
                    i += 1
                else:
                    rest = stripped[2:].strip()
                    if rest:
                        formula_lines.append(rest)
                    i += 1
                    while i < n and not lines[i].strip().endswith("$$"):
                        formula_lines.append(lines[i])
                        i += 1
                    if i < n:
                        tail = lines[i].strip()[:-2].strip()
                        if tail:
                            formula_lines.append(tail)
                        i += 1
                eq_counter += 1
                add_display_formula_block(doc, formula_lines, tmp_path, eq_counter)
                stats["formulas"] += 1
                continue

            # Headings (## -> Heading 1, ### -> Heading 2, #### -> Heading 3)
            heading_match = re.match(r"^(#{1,4})\s+(.+)$", stripped)
            if heading_match:
                hashes, h_text = heading_match.group(1), heading_match.group(2).strip()
                level = len(hashes)
                doc_level = 1 if level <= 2 else (2 if level == 3 else 3)

                # Start 第 1 章 cleanly right after Abstract page; subsequent chapters flow cleanly
                # without creating awkward sparse 3-line trailing pages!
                if doc_level == 1 and stats["headings"] == 0 and abstract_rendered:
                    doc.add_page_break()

                p = doc.add_heading(level=doc_level)
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                p.paragraph_format.keep_with_next = True
                size_map = {1: 15.0, 2: 12.5, 3: 11.0}
                add_formatted_runs(
                    p,
                    h_text,
                    base_size=size_map[doc_level],
                    base_bold=True,
                    cn_font=FONT_HEAD_CN,
                )
                stats["headings"] += 1
                i += 1
                continue

            # Standalone Markdown Image: ![caption](path)
            img_match = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", stripped)
            if img_match:
                caption = img_match.group(1).strip()
                raw_img_path = img_match.group(2).strip()
                resolved = resolve_image_path(raw_img_path, md_dir, project_root)
                add_image_block(doc, resolved, caption, missing_images, width_inches=5.65)
                stats["images"] += 1
                i += 1
                continue

            # Markdown Table
            if "|" in stripped and i + 1 < n and re.match(r"^\s*\|?[\s:-]+\|[\s|:-]*$", lines[i + 1]):
                headers = split_md_row(lines[i])
                aligns = parse_table_alignment(lines[i + 1])
                i += 2
                rows: list[list[str]] = []
                while i < n and "|" in lines[i] and lines[i].strip():
                    rows.append(split_md_row(lines[i]))
                    i += 1
                add_three_line_table(doc, headers, rows, aligns)
                stats["tables"] += 1
                continue

            # Blockquote -> Standard Clean Pure-Black Academic Paragraph (NO colored callout box!)
            if stripped.startswith(">"):
                quote_lines: list[str] = []
                while i < n and lines[i].strip().startswith(">"):
                    quote_lines.append(re.sub(r"^>\s?", "", lines[i].strip()))
                    i += 1
                q_text = " ".join(quote_lines).strip()

                # Special academic formatting for top Abstract (> **摘要**：...)
                abs_match = re.match(r"^\*\*摘要\*\*[：:]\s*(.+)$", q_text)
                if abs_match and not abstract_rendered:
                    abstract_rendered = True
                    p_abs_h = doc.add_paragraph()
                    p_abs_h.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    p_abs_h.paragraph_format.space_before = Pt(6)
                    p_abs_h.paragraph_format.space_after = Pt(12)
                    p_abs_h.paragraph_format.keep_with_next = True
                    r_ah = p_abs_h.add_run("摘    要")
                    set_run_fonts(r_ah, FONT_HEAD_CN, FONT_LATIN, size_pt=15.0, bold=True)

                    p_abs = doc.add_paragraph()
                    p_abs.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                    p_abs.paragraph_format.first_line_indent = Pt(21)
                    p_abs.paragraph_format.space_before = Pt(0)
                    p_abs.paragraph_format.space_after = Pt(10)
                    p_abs.paragraph_format.line_spacing = 1.4
                    add_formatted_runs(p_abs, abs_match.group(1).strip(), base_size=10.5)

                    p_kw = doc.add_paragraph()
                    p_kw.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                    p_kw.paragraph_format.first_line_indent = Pt(0)
                    p_kw.paragraph_format.space_before = Pt(4)
                    p_kw.paragraph_format.space_after = Pt(8)
                    p_kw.paragraph_format.line_spacing = 1.35
                    add_formatted_runs(
                        p_kw,
                        "**关键词**：图像检索；传统图像特征；卷积神经网络；特征级融合；分数级融合；Faiss 近似最近邻索引",
                        base_size=10.5,
                    )
                else:
                    # Clean standard black academic note paragraph (no background fill, no colored border)
                    q_p = doc.add_paragraph()
                    q_p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                    q_p.paragraph_format.first_line_indent = Pt(21)
                    q_p.paragraph_format.space_before = Pt(2)
                    q_p.paragraph_format.space_after = Pt(5)
                    q_p.paragraph_format.line_spacing = 1.35
                    add_formatted_runs(q_p, q_text, base_size=10.5)
                continue

            # Bullet List (- / * / •)
            bullet_match = re.match(r"^(\s*)[-*•]\s+(.+)$", line)
            if bullet_match:
                indent_spaces = len(bullet_match.group(1))
                item_text = bullet_match.group(2).strip()
                p = doc.add_paragraph()
                level = min(indent_spaces // 2, 2)
                p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                p.paragraph_format.left_indent = Cm(0.75 + level * 0.5)
                p.paragraph_format.first_line_indent = Cm(-0.35)
                p.paragraph_format.space_before = Pt(1)
                p.paragraph_format.space_after = Pt(2.5)
                p.paragraph_format.line_spacing = 1.32
                bullet_char = "• " if level == 0 else "◦ "
                r_b = p.add_run(bullet_char)
                set_run_fonts(r_b, FONT_BODY_CN, FONT_LATIN, size_pt=10.5, bold=True)
                add_formatted_runs(p, item_text, base_size=10.5)
                i += 1
                continue

            # Numbered List (1. / 2.)
            num_match = re.match(r"^(\s*)(\d+)\.\s+(.+)$", line)
            if num_match:
                indent_spaces = len(num_match.group(1))
                num_label = num_match.group(2)
                item_text = num_match.group(3).strip()
                p = doc.add_paragraph()
                level = min(indent_spaces // 2, 2)
                p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                p.paragraph_format.left_indent = Cm(0.80 + level * 0.5)
                p.paragraph_format.first_line_indent = Cm(-0.48)
                p.paragraph_format.space_before = Pt(1)
                p.paragraph_format.space_after = Pt(2.5)
                p.paragraph_format.line_spacing = 1.32
                r_num = p.add_run(f"{num_label}. ")
                set_run_fonts(r_num, FONT_BODY_CN, FONT_LATIN, size_pt=10.5, bold=False)
                add_formatted_runs(p, item_text, base_size=10.5)
                i += 1
                continue

            # Table caption line (**表 X-Y ...**)
            if re.match(r"^\*\*表\s*\d+[-–]\d+", stripped):
                cap_p = doc.add_paragraph()
                cap_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                cap_p.paragraph_format.space_before = Pt(8)
                cap_p.paragraph_format.space_after = Pt(3)
                cap_p.paragraph_format.keep_with_next = True
                add_formatted_runs(cap_p, stripped, base_size=9.5, base_bold=True, cn_font=FONT_HEAD_CN)
                i += 1
                continue

            # Standard body paragraph
            para_lines = [stripped]
            i += 1
            while i < n:
                nxt = lines[i]
                nxt_s = nxt.strip()
                if (
                    not nxt_s
                    or nxt_s.startswith(("#", "```", "$$", ">", "![", "---", "***"))
                    or re.match(r"^\s*[-*•]\s+", nxt)
                    or re.match(r"^\s*\d+\.\s+", nxt)
                    or ("|" in nxt_s and i + 1 < n and re.match(r"^\s*\|?[\s:-]+\|[\s|:-]*$", lines[i + 1]))
                ):
                    break
                para_lines.append(nxt_s)
                i += 1

            body_text = " ".join(para_lines)
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.first_line_indent = Pt(21)
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.line_spacing = 1.35
            add_formatted_runs(p, body_text, base_size=10.5)

        if strict and missing_images:
            raise FileNotFoundError(
                f"Strict mode failed: {len(missing_images)} image(s) missing:\n" + "\n".join(missing_images)
            )

        docx_path.parent.mkdir(parents=True, exist_ok=True)
        doc.save(str(docx_path))

    stats["missing_images"] = missing_images
    stats["todo_count"] = len(todo_matches)
    return stats


def main() -> int:
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Export course design Markdown report to Word (.docx).")
    parser.add_argument(
        "--input",
        type=Path,
        default=project_root / "report" / "课程设计报告.md",
        help="Path to source Markdown report.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=project_root / "report" / "课程设计报告.docx",
        help="Path to destination Word (.docx) report.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail if any TODO placeholders remain or any referenced PNG figure is missing.",
    )
    args = parser.parse_args()

    if not args.input.exists():
        print(f"[ERROR] Source markdown file not found: {args.input}", file=sys.stderr)
        return 1

    stats = convert_markdown_to_docx(args.input, args.output, strict=args.strict)
    print(f"[OK] Exported Word report -> {args.output}")
    print(
        f"     Summary: {stats['headings']} headings, {stats['tables']} tables, "
        f"{stats['images']} images, {stats['formulas']} display formulas, "
        f"{stats['todo_count']} TODOs, {len(stats['missing_images'])} missing images."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
