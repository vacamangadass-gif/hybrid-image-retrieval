"""Export report/课程设计报告.md into a formatted, submission-ready Word (.docx) document.

Features:
- A4 academic page layout with running headers and page-number footers (suppressed on cover).
- Styled Chinese/English typography (SimSun / SimHei + Times New Roman) via OpenXML rFonts.
- Academic cover page + Word native Table of Contents field (auto-updates on open).
- Academic three-line tables (三线表) with repeating header rows and clean alignment.
- Clean LaTeX-to-Unicode mathematical rendering for inline ($...$) and display ($$...$$) formulas.
- High-DPI matplotlib architecture diagram rendering for Mermaid system architecture blocks.
- Automatic PNG embedding with centered captions and strict verification mode (--strict).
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
# Color & Typography Palette
# ---------------------------------------------------------------------------
NAVY_PRIMARY = RGBColor(0x1B, 0x36, 0x5D)
SLATE_SUBHEAD = RGBColor(0x2B, 0x54, 0x7E)
BODY_DARK = RGBColor(0x22, 0x22, 0x22)
MUTED_GRAY = RGBColor(0x55, 0x55, 0x55)
CODE_COLOR = RGBColor(0x1F, 0x29, 0x37)
ACCENT_HEX = "1B365D"
HEADER_BG_HEX = "EBF1F8"
ZEBRA_BG_HEX = "F8FAFC"
CODE_BG_HEX = "F4F6F8"
QUOTE_BG_HEX = "F0F5FA"
FORMULA_BG_HEX = "FAFBFD"

FONT_BODY_CN = "宋体"
FONT_HEAD_CN = "黑体"
FONT_LATIN = "Times New Roman"
FONT_MONO = "Consolas"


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
    color: RGBColor | None = None,
) -> None:
    """Configure both East Asian and Latin font faces cleanly on a docx Run."""
    run.font.name = latin_font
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
    if color is not None:
        run.font.color.rgb = color


def set_paragraph_shading(paragraph: Any, fill_hex: str) -> None:
    ppr = paragraph._p.get_or_add_pPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    ppr.append(shd)


def set_paragraph_left_border(paragraph: Any, color_hex: str = ACCENT_HEX, size: int = 18) -> None:
    ppr = paragraph._p.get_or_add_pPr()
    pbdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}>'
        f'  <w:left w:val="single" w:sz="{size}" w:space="8" w:color="{color_hex}"/>'
        f"</w:pBdr>"
    )
    ppr.append(pbdr)


def set_paragraph_box_border(paragraph: Any, color_hex: str = "D0D7DE", size: int = 4) -> None:
    ppr = paragraph._p.get_or_add_pPr()
    pbdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}>'
        f'  <w:top w:val="single" w:sz="{size}" w:space="4" w:color="{color_hex}"/>'
        f'  <w:bottom w:val="single" w:sz="{size}" w:space="4" w:color="{color_hex}"/>'
        f'  <w:left w:val="single" w:sz="{size}" w:space="6" w:color="{color_hex}"/>'
        f'  <w:right w:val="single" w:sz="{size}" w:space="6" w:color="{color_hex}"/>'
        f"</w:pBdr>"
    )
    ppr.append(pbdr)


def set_cell_shading(cell: Any, fill_hex: str) -> None:
    tcpr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcpr.append(shd)


def set_cell_margins(cell: Any, top: int = 75, bottom: int = 75, left: int = 100, right: int = 100) -> None:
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


def add_field(paragraph: Any, field_text: str, size_pt: float = 9.0, color: RGBColor = MUTED_GRAY) -> None:
    """Insert a native Word XML field such as PAGE, NUMPAGES, or TOC."""
    run = paragraph.add_run()
    set_run_fonts(run, FONT_BODY_CN, FONT_LATIN, size_pt=size_pt, color=color)
    fld_begin = parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="begin"/>')
    instr = parse_xml(f'<w:instrText {nsdecls("w")} xml:space="preserve"> {field_text} </w:instrText>')
    fld_sep = parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="separate"/>')
    fld_end = parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="end"/>')
    run._r.append(fld_begin)
    run._r.append(instr)
    run._r.append(fld_sep)
    run._r.append(fld_end)


def enable_update_fields_on_open(doc: Document) -> None:
    """Set w:updateFields so Word refreshes TOC and page fields on open."""
    settings = doc.settings.element
    if settings.find(qn("w:updateFields")) is None:
        settings.append(parse_xml(f'<w:updateFields {nsdecls("w")} w:val="true"/>'))


# ---------------------------------------------------------------------------
# LaTeX Math -> Clean Readable Unicode Converter
# ---------------------------------------------------------------------------
LATEX_SYMBOLS = {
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
    r"\top": "ᵀ",
    r"\to": "→",
    r"\rightarrow": "→",
    r"\Rightarrow": "⇒",
    r"\leftrightarrow": "↔",
    r"\ell": "ℓ",
    r"\ast": "∗",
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

SUBSCRIPT_MAP = str.maketrans("0123456789+-=()ijkmn", "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ᵢⱼₖₘₙ")
SUPERSCRIPT_MAP = str.maketrans("0123456789+-=()nT*", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿᵀ∗")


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


def latex_to_unicode(expr: str) -> str:
    """Convert common LaTeX math syntax into clean, publication-readable Unicode text."""
    s = expr.strip()

    # Preserve literal set braces \{, \}, \lbrace, \rbrace across brace-stripping
    s = (
        s.replace(r"\lbrace", "⟪")
        .replace(r"\rbrace", "⟫")
        .replace(r"\{", "⟪")
        .replace(r"\}", "⟫")
    )

    # Convert \begin{cases} ... \end{cases} into inline piecewise notation
    def _cases_repl(m: re.Match[str]) -> str:
        body = m.group(1).strip()
        branches = [b.strip() for b in re.split(r"\\\\", body) if b.strip()]
        cleaned_branches = []
        for br in branches:
            parts = [p.strip().rstrip(",") for p in br.split("&")]
            if len(parts) == 2:
                cleaned_branches.append(f"{parts[0]} ({parts[1]})")
            else:
                cleaned_branches.append(" ".join(parts))
        return "⟪ " + "; ".join(cleaned_branches) + " ⟫"

    s = re.sub(r"\\begin\{cases\}(.*?)\\end\{cases\}", _cases_repl, s, flags=re.DOTALL)

    # Strip \left, \right, \bigl, \bigr, etc. sizing directives
    s = re.sub(r"\\(?:left|right|bigl|bigr|Bigl|Bigr|biggl|biggr|Biggl|Biggr|big|Big|bigg|Bigg)(?![A-Za-z])", "", s)

    # Replace \mathbb{R} -> ℝ, \mathcal{F} -> F
    s = s.replace(r"\mathbb{R}", "ℝ").replace(r"\mathbb{N}", "ℕ").replace(r"\mathbb{I}", "𝕀")
    s = s.replace(r"\mathbb{S}", "𝕊").replace(r"\mathcal{G}", "𝒢").replace(r"\mathcal{O}", "O")

    # Unwrap formatting commands FIRST so nested \hat{\mathbf{h}} works cleanly
    for _ in range(5):
        s = re.sub(r"\\(?:mathbf|mathrm|text|textit|textbf|operatorname|mathcal|boldsymbol)\{([^{}]*)\}", r"\1", s)

    # Handle \frac{a}{b} iteratively (supports nesting)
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
        num_clean = latex_to_unicode(num)
        den_clean = latex_to_unicode(den)
        if any(op in num_clean for op in (" + ", " - ", "∑")):
            num_clean = f"({num_clean})"
        if any(op in den_clean for op in (" + ", " - ", "·", "×", " ")):
            den_clean = f"({den_clean})"
        s = s[:pos] + f"{num_clean} / {den_clean}" + s[cur:]

    # Handle \sqrt{...}
    for _ in range(5):
        pos = s.find(r"\sqrt")
        if pos == -1:
            break
        cur = pos + 5
        while cur < len(s) and s[cur].isspace():
            cur += 1
        inner, cur = _extract_braced(s, cur)
        inner_clean = latex_to_unicode(inner)
        s = s[:pos] + f"√({inner_clean})" + s[cur:]

    # Handle \hat{x}, \tilde{x}, \bar{x}
    s = re.sub(r"\\hat\{([^{}]+)\}", r"\1̂", s)
    s = re.sub(r"\\tilde\{([^{}]+)\}", r"\1̃", s)
    s = re.sub(r"\\bar\{([^{}]+)\}", r"\1̄", s)

    # Standard operators (use lookahead instead of \b because _ is a word char!)
    for op in ("cos", "sin", "log", "exp", "min", "max", "arg", "dim", "diag"):
        s = re.sub(rf"\\{op}(?![A-Za-z])", op, s)

    # Replace LaTeX symbol commands (longest first to avoid prefix collision)
    for cmd in sorted(LATEX_SYMBOLS.keys(), key=len, reverse=True):
        s = s.replace(cmd, LATEX_SYMBOLS[cmd])

    # Convert simple short subscripts / superscripts to Unicode when all chars map cleanly
    def _sub_repl(match: re.Match[str]) -> str:
        val = match.group(1) or match.group(2)
        if val and all(ch in "0123456789+-=()ijkmn" for ch in val):
            return val.translate(SUBSCRIPT_MAP)
        return f"_{val}"

    def _sup_repl(match: re.Match[str]) -> str:
        val = match.group(1) or match.group(2)
        if val and all(ch in "0123456789+-=()nTᵀ*∗" for ch in val):
            return val.translate(SUPERSCRIPT_MAP)
        return f"^{val}"

    s = re.sub(r"_\{([^{}]+)\}|_([A-Za-z0-9])", _sub_repl, s)
    s = re.sub(r"\^\{([^{}]+)\}|\^([A-Za-z0-9ᵀ*∗])", _sup_repl, s)

    # Clean leftover grouping braces, then restore literal set braces
    s = s.replace("{", "").replace("}", "").replace("⟪", "{").replace("⟫", "}")
    s = re.sub(r"\s+", " ", s).strip()
    # Tighten spacing inside norm/abs/set delimiters (e.g. ‖ h ‖₂ -> ‖h‖₂, | Q | -> |Q|)
    s = re.sub(r"‖\s+([^‖]+?)\s+‖", r"‖\1‖", s)
    s = re.sub(r"\|\s+([^|]+?)\s+\|", r"|\1|", s)
    s = re.sub(r"\{\s+([^{};]+?)\s+\}", r"{\1}", s)
    return s


# ---------------------------------------------------------------------------
# System Architecture Diagram Renderer (for Mermaid blocks in Word export)
# ---------------------------------------------------------------------------
def render_architecture_diagram(output_png: Path) -> bool:
    """Render a crisp 300-DPI Chinese system architecture diagram via Matplotlib."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    except Exception:
        return False

    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "PingFang SC",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(11.5, 6.4), dpi=300)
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
        fc: str = "#EBF1F8",
        ec: str = "#1B365D",
        title_color: str = "#1B365D",
        title_size: float = 10.0,
    ) -> None:
        box = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.6,rounding_size=1.2",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.4,
        )
        ax.add_patch(box)
        if subtitle:
            ax.text(
                x + w / 2,
                y + h * 0.67,
                title,
                ha="center",
                va="center",
                fontsize=title_size,
                fontweight="bold",
                color=title_color,
            )
            ax.text(
                x + w / 2,
                y + h * 0.30,
                subtitle,
                ha="center",
                va="center",
                fontsize=8.2,
                color="#334155",
                linespacing=1.3,
            )
        else:
            ax.text(
                x + w / 2,
                y + h / 2,
                title,
                ha="center",
                va="center",
                fontsize=title_size,
                fontweight="bold",
                color=title_color,
            )

    def draw_arrow(x1: float, y1: float, x2: float, y2: float, color: str = "#475569") -> None:
        arrow = FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>,head_length=6,head_width=3.5",
            color=color,
            linewidth=1.4,
            connectionstyle="arc3,rad=0.0",
        )
        ax.add_patch(arrow)

    # Title banner
    ax.text(
        50,
        59.2,
        "基于传统特征与卷积神经网络融合的图像检索系统整体架构",
        ha="center",
        va="center",
        fontsize=13.5,
        fontweight="bold",
        color="#0F172A",
    )

    # Stage 1: Data Cleaning & Preprocessing
    draw_box(
        3,
        46,
        94,
        9.5,
        "1. 数据准备、清洗与预处理模块（data/dataset.py, preprocess.py）",
        "CIFAR-10 原始 60,000 张 → 完整性检验 + 低方差过滤 + MD5 精确去重 → 分层采样 20,000 张\n"
        "80% 数据库集 Gallery (16,000) / 20% 查询集 Query (4,000) ｜ RGB/HSV 转换 · 几何与像素增强",
        fc="#EEF4FB",
        ec="#1B365D",
    )

    # Stage 2: Parallel Feature Extraction Branches
    draw_box(
        3,
        28,
        44,
        13.5,
        "2A. 传统手工特征提取模块（features/traditional.py）",
        "128×128 统一分辨率 · 并行提取 + L2 归一化\n"
        "• 颜色直方图：全局 HSV + 2×2 网格 HSV + RGB\n"
        "• 纹理特征：多尺度 Uniform LBP (P=8,R=1 & P=16,R=2)\n"
        "• 局部特征：ORB + MiniBatch K-Means(256) + TF-IDF BoVW",
        fc="#F0FDF4",
        ec="#166534",
        title_color="#166534",
    )

    draw_box(
        53,
        28,
        44,
        13.5,
        "2B. CNN 深度特征与微调模块（features/deep.py）",
        "224×224 ImageNet 标准化 · GAP 池化 + L2 归一化\n"
        "• 预训练骨干：ResNet-18 (512d) / ResNet-50 (2048d)\n"
        "• 领域微调：RTX 4060 GPU 严格仅在 Gallery 内微调 ResNet-50\n"
        "• 降维压缩：Gallery 拟合 PCA (256d / 128d) + 再 L2 归一化",
        fc="#EFF6FF",
        ec="#1D4ED8",
        title_color="#1D4ED8",
    )

    # Stage 3: Fusion & Retrieval Engine
    draw_box(
        3,
        12.5,
        44,
        11.0,
        "3A. 多特征融合引擎（retrieval/fusion.py）",
        "• 特征级融合：Norm([√(1-α)·f_trad ; √α·f_cnn])\n"
        "• 分数级融合：Min-Max 归一化后 α·S_cnn + (1-α)·S_trad\n"
        "• 支持权重 α ∈ [0, 1] 灵活调节与消融实验",
        fc="#FFF7ED",
        ec="#C2410C",
        title_color="#9A3412",
    )

    draw_box(
        53,
        12.5,
        44,
        11.0,
        "3B. 相似度度量与索引加速（retrieval/metrics.py）",
        "• 距离度量：余弦相似度 / 欧氏距离 (L2) / 曼哈顿距离 (L1)\n"
        "• 检索引擎：Brute-Force 精确检索（基线）\n"
        "• 近似加速：Faiss IndexFlatIP / IVF-Flat / HNSW",
        fc="#FEFCE8",
        ec="#A16207",
        title_color="#854D0E",
    )

    # Stage 4: Evaluation & Visualization / Web UI
    draw_box(
        3,
        1.5,
        44,
        7.5,
        "4A. 定量评估与鲁棒性基准（retrieval/evaluator.py）",
        "Precision@K · Recall@K · mAP · 10 类别热力图 · 4 种扰动鲁棒性",
        fc="#F5F3FF",
        ec="#6D28D9",
        title_color="#5B21B6",
    )

    draw_box(
        53,
        1.5,
        44,
        7.5,
        "4B. 交互式系统与成果展示（app/ & notebooks/ & report/）",
        "Streamlit Web 实时检索 UI · Jupyter Notebook · 300-DPI 论文图表",
        fc="#FDF2F8",
        ec="#BE185D",
        title_color="#9D174D",
    )

    # Connecting Arrows (aligned flush to padded FancyBboxPatch edges +/- 0.6)
    draw_arrow(25, 45.4, 25, 42.1)
    draw_arrow(75, 45.4, 75, 42.1)
    draw_arrow(25, 27.4, 25, 24.1)
    draw_arrow(68, 27.4, 36, 24.1)
    draw_arrow(75, 27.4, 75, 24.1)
    draw_arrow(47.6, 18.0, 52.4, 18.0)
    draw_arrow(25, 11.9, 25, 9.6)
    draw_arrow(75, 11.9, 75, 9.6)
    draw_arrow(47.6, 5.2, 52.4, 5.2)

    plt.tight_layout(pad=0.3)
    fig.savefig(output_png, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return True


# ---------------------------------------------------------------------------
# Inline Markdown Formatting Parser
# ---------------------------------------------------------------------------
INLINE_PATTERN = re.compile(
    r"(\$`[^`\n]+?`\$|\*\*(?:(?!\*\*).)+?\*\*|`[^`]+?`|\$[^$\n]+?\$|\*[^*\n]+?\*|\[[^\]]+?\]\([^)]+?\))"
)


def add_formatted_runs(
    paragraph: Any,
    text: str,
    base_size: float = 10.5,
    base_color: RGBColor = BODY_DARK,
    base_bold: bool = False,
    cn_font: str = FONT_BODY_CN,
) -> None:
    """Parse bold, italic, inline code, inline math ($`...`$ and $...$), and links into styled Runs."""
    pos = 0
    for match in INLINE_PATTERN.finditer(text):
        if match.start() > pos:
            plain = text[pos : match.start()]
            run = paragraph.add_run(plain)
            set_run_fonts(run, cn_font, FONT_LATIN, size_pt=base_size, bold=base_bold, color=base_color)

        token = match.group(0)
        if token.startswith("$`") and token.endswith("`$"):
            math_txt = latex_to_unicode(token[2:-2])
            run = paragraph.add_run(math_txt)
            set_run_fonts(
                run,
                FONT_BODY_CN,
                FONT_LATIN,
                size_pt=base_size,
                bold=base_bold,
                italic=False,
                color=base_color,
            )
        elif token.startswith("**") and token.endswith("**"):
            inner = token[2:-2]
            add_formatted_runs(
                paragraph,
                inner,
                base_size=base_size,
                base_color=base_color,
                base_bold=True,
                cn_font=cn_font,
            )
        elif token.startswith("`") and token.endswith("`"):
            code_txt = token[1:-1]
            run = paragraph.add_run(code_txt)
            set_run_fonts(
                run,
                FONT_BODY_CN,
                FONT_MONO,
                size_pt=max(base_size - 0.8, 8.5),
                bold=base_bold,
                color=CODE_COLOR,
            )
        elif token.startswith("$") and token.endswith("$"):
            math_txt = latex_to_unicode(token[1:-1])
            run = paragraph.add_run(math_txt)
            set_run_fonts(
                run,
                FONT_BODY_CN,
                FONT_LATIN,
                size_pt=base_size,
                bold=base_bold,
                italic=False,
                color=base_color,
            )
        elif token.startswith("*") and token.endswith("*"):
            inner = token[1:-1]
            run = paragraph.add_run(inner)
            set_run_fonts(
                run,
                cn_font,
                FONT_LATIN,
                size_pt=base_size,
                bold=base_bold,
                italic=True,
                color=base_color,
            )
        elif token.startswith("[") and "](" in token:
            link_label = token[1 : token.index("](")]
            run = paragraph.add_run(link_label)
            set_run_fonts(run, cn_font, FONT_LATIN, size_pt=base_size, bold=base_bold, color=NAVY_PRIMARY)

        pos = match.end()

    if pos < len(text):
        tail = text[pos:]
        run = paragraph.add_run(tail)
        set_run_fonts(run, cn_font, FONT_LATIN, size_pt=base_size, bold=base_bold, color=base_color)


# ---------------------------------------------------------------------------
# Document Scaffolding (Page Setup, Cover, TOC, Header/Footer)
# ---------------------------------------------------------------------------
def configure_document(doc: Document) -> None:
    """Apply A4 margins, base styles, running header/footer, and TOC update flag."""
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.54)
    section.bottom_margin = Cm(2.54)
    section.left_margin = Cm(2.8)
    section.right_margin = Cm(2.8)
    section.different_first_page_header_footer = True

    normal = doc.styles["Normal"]
    normal.font.name = FONT_LATIN
    normal.font.size = Pt(10.5)
    normal.font.color.rgb = BODY_DARK
    rpr = normal.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    rfonts.set(qn("w:ascii"), FONT_LATIN)
    rfonts.set(qn("w:hAnsi"), FONT_LATIN)
    rfonts.set(qn("w:eastAsia"), FONT_BODY_CN)

    # Configure Heading 1..3 styles for Word navigation pane & TOC
    heading_specs = [
        ("Heading 1", 16.0, NAVY_PRIMARY, 16, 8),
        ("Heading 2", 13.5, SLATE_SUBHEAD, 12, 6),
        ("Heading 3", 11.5, BODY_DARK, 8, 4),
    ]
    for style_name, sz, clr, before, after in heading_specs:
        st = doc.styles[style_name]
        st.font.name = FONT_LATIN
        st.font.size = Pt(sz)
        st.font.bold = True
        st.font.color.rgb = clr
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

    # Running Header (non-cover pages)
    header_p = section.header.paragraphs[0]
    header_p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    h_run = header_p.add_run("《智能信息处理》课程设计报告 — 基于传统特征与卷积神经网络融合的图像检索系统")
    set_run_fonts(h_run, FONT_BODY_CN, FONT_LATIN, size_pt=8.5, color=MUTED_GRAY)
    ppr = header_p._p.get_or_add_pPr()
    ppr.append(
        parse_xml(
            f'<w:pBdr {nsdecls("w")}>'
            f'  <w:bottom w:val="single" w:sz="4" w:space="4" w:color="CBD5E1"/>'
            f"</w:pBdr>"
        )
    )

    # Running Footer with Page X / Y
    footer_p = section.footer.paragraphs[0]
    footer_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    f1 = footer_p.add_run("第 ")
    set_run_fonts(f1, FONT_BODY_CN, FONT_LATIN, size_pt=9.0, color=MUTED_GRAY)
    add_field(footer_p, "PAGE", size_pt=9.0, color=MUTED_GRAY)
    f2 = footer_p.add_run(" 页 / 共 ")
    set_run_fonts(f2, FONT_BODY_CN, FONT_LATIN, size_pt=9.0, color=MUTED_GRAY)
    add_field(footer_p, "NUMPAGES", size_pt=9.0, color=MUTED_GRAY)
    f3 = footer_p.add_run(" 页")
    set_run_fonts(f3, FONT_BODY_CN, FONT_LATIN, size_pt=9.0, color=MUTED_GRAY)

    enable_update_fields_on_open(doc)


def add_cover_page(doc: Document, title: str, subtitle: str) -> None:
    """Create a clean, formal university course design report cover page."""
    for _ in range(3):
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(12)

    course_p = doc.add_paragraph()
    course_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_course = course_p.add_run("《智能信息处理》课程设计报告")
    set_run_fonts(r_course, FONT_HEAD_CN, FONT_LATIN, size_pt=22, bold=True, color=NAVY_PRIMARY)
    course_p.paragraph_format.space_after = Pt(24)

    # Decorative divider bar
    bar_p = doc.add_paragraph()
    bar_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    ppr = bar_p._p.get_or_add_pPr()
    ppr.append(
        parse_xml(
            f'<w:pBdr {nsdecls("w")}>'
            f'  <w:bottom w:val="single" w:sz="18" w:space="4" w:color="{ACCENT_HEX}"/>'
            f"</w:pBdr>"
        )
    )
    bar_p.paragraph_format.space_after = Pt(28)

    title_p = doc.add_paragraph()
    title_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_title = title_p.add_run(title)
    set_run_fonts(r_title, FONT_HEAD_CN, FONT_LATIN, size_pt=20, bold=True, color=BODY_DARK)
    title_p.paragraph_format.space_after = Pt(12)

    sub_p = doc.add_paragraph()
    sub_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_sub = sub_p.add_run(subtitle)
    set_run_fonts(r_sub, FONT_BODY_CN, FONT_LATIN, size_pt=12, color=SLATE_SUBHEAD)
    sub_p.paragraph_format.space_after = Pt(54)

    # Metadata form table
    meta_rows = [
        ("课程名称", "智能信息处理"),
        ("设计题目", title),
        ("技术路线", "颜色直方图 / LBP / ORB+BoVW + ResNet-18/50 微调 + 特征/分数级融合 + Faiss"),
        ("开发环境", "Python 3.12 (uv) · PyTorch · OpenCV · scikit-image · Faiss · Streamlit"),
        ("学    院", "____________________________"),
        ("专业班级", "____________________________"),
        ("学生姓名", "____________________________"),
        ("学    号", "____________________________"),
        ("指导教师", "____________________________"),
    ]
    tbl = doc.add_table(rows=len(meta_rows), cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    col_widths = [Cm(3.6), Cm(10.6)]
    for idx, (label, value) in enumerate(meta_rows):
        row = tbl.rows[idx]
        c0, c1 = row.cells[0], row.cells[1]
        c0.width, c1.width = col_widths[0], col_widths[1]
        set_cell_margins(c0, top=70, bottom=70, left=80, right=80)
        set_cell_margins(c1, top=70, bottom=70, left=80, right=80)
        set_cell_borders(c0, bottom=("single", 4, "E2E8F0"))
        set_cell_borders(c1, bottom=("single", 4, "E2E8F0"))

        p0 = c0.paragraphs[0]
        p0.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        r0 = p0.add_run(f"{label}：")
        set_run_fonts(r0, FONT_HEAD_CN, FONT_LATIN, size_pt=11, bold=True, color=NAVY_PRIMARY)

        p1 = c1.paragraphs[0]
        p1.alignment = WD_ALIGN_PARAGRAPH.LEFT
        r1 = p1.add_run(value)
        set_run_fonts(r1, FONT_BODY_CN, FONT_LATIN, size_pt=10.5, color=BODY_DARK)

    doc.add_page_break()

    # Table of Contents Page
    toc_title = doc.add_paragraph()
    toc_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_toc = toc_title.add_run("目    录")
    set_run_fonts(r_toc, FONT_HEAD_CN, FONT_LATIN, size_pt=16, bold=True, color=NAVY_PRIMARY)
    toc_title.paragraph_format.space_after = Pt(12)

    toc_p = doc.add_paragraph()
    add_field(toc_p, r'TOC \o "1-3" \h \z \u', size_pt=10.5, color=BODY_DARK)

    hint_p = doc.add_paragraph()
    hint_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    hint_p.paragraph_format.space_before = Pt(8)
    r_hint = hint_p.add_run("（在 Microsoft Word / WPS 中打开文档时，右键目录区域选择“更新域”即可刷新精确页码）")
    set_run_fonts(r_hint, FONT_BODY_CN, FONT_LATIN, size_pt=9.0, color=MUTED_GRAY)

    doc.add_page_break()


# ---------------------------------------------------------------------------
# Block Renderers (Tables, Images, Code, Math, Headings, Lists, Paragraphs)
# ---------------------------------------------------------------------------
def add_three_line_table(doc: Document, headers: list[str], rows: list[list[str]], alignments: list[str]) -> None:
    """Render an academic three-line table (三线表) with repeating header row."""
    ncols = len(headers)
    table = doc.add_table(rows=1 + len(rows), cols=ncols)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True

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
        set_cell_shading(cell, HEADER_BG_HEX)
        set_cell_margins(cell, top=80, bottom=80, left=80, right=80)
        set_cell_borders(
            cell,
            top=("single", 12, ACCENT_HEX),
            bottom=("single", 6, ACCENT_HEX),
        )
        p = cell.paragraphs[0]
        p.alignment = _wd_align(alignments[j] if j < len(alignments) else "center")
        p.paragraph_format.space_before = Pt(1)
        p.paragraph_format.space_after = Pt(1)
        add_formatted_runs(p, text.strip(), base_size=9.5, base_color=NAVY_PRIMARY, base_bold=True, cn_font=FONT_HEAD_CN)

    # Data rows
    for i, rdata in enumerate(rows):
        row = table.rows[i + 1]
        r_trpr = row._tr.get_or_add_trPr()
        r_trpr.append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
        is_last = i == len(rows) - 1
        for j in range(ncols):
            val = rdata[j].strip() if j < len(rdata) else ""
            cell = row.cells[j]
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            if i % 2 == 1:
                set_cell_shading(cell, ZEBRA_BG_HEX)
            set_cell_margins(cell, top=60, bottom=60, left=80, right=80)
            bottom_border = ("single", 12, ACCENT_HEX) if is_last else ("single", 2, "E2E8F0")
            set_cell_borders(cell, bottom=bottom_border)

            p = cell.paragraphs[0]
            p.alignment = _wd_align(alignments[j] if j < len(alignments) else "center")
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(1)
            add_formatted_runs(p, val, base_size=9.0, base_color=BODY_DARK)

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(6)


def add_image_block(
    doc: Document,
    img_path: Path,
    caption: str,
    missing_images: list[str],
    width_inches: float = 5.9,
    max_height_inches: float = 7.8,
) -> None:
    """Embed a centered PNG image with caption, safely bounded in both width and height."""
    if img_path.exists():
        img_p = doc.add_paragraph()
        img_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        img_p.paragraph_format.space_before = Pt(8)
        img_p.paragraph_format.space_after = Pt(4)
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
        run = img_p.add_run()
        run.add_picture(str(img_path), width=Inches(target_w))
    else:
        missing_images.append(str(img_path))
        box_p = doc.add_paragraph()
        box_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        box_p.paragraph_format.space_before = Pt(8)
        box_p.paragraph_format.space_after = Pt(4)
        box_p.paragraph_format.keep_with_next = True
        set_paragraph_shading(box_p, CODE_BG_HEX)
        set_paragraph_box_border(box_p, color_hex="94A3B8", size=6)
        r = box_p.add_run(f"[实验图表待生成：{img_path.name}]")
        set_run_fonts(r, FONT_BODY_CN, FONT_LATIN, size_pt=9.5, italic=True, color=MUTED_GRAY)

    if caption:
        cap_p = doc.add_paragraph()
        cap_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap_p.paragraph_format.space_before = Pt(2)
        cap_p.paragraph_format.space_after = Pt(10)
        add_formatted_runs(cap_p, caption, base_size=9.5, base_color=MUTED_GRAY, base_bold=False, cn_font=FONT_HEAD_CN)


def add_display_formula(doc: Document, formula_lines: list[str]) -> None:
    raw = " ".join(line.strip() for line in formula_lines if line.strip())
    # Detect optional trailing equation tag: \tag{4-1} or \qquad \text{(4-1)}
    tag = ""
    tag_match = re.search(r"\\tag\{([^{}]+)\}", raw)
    if tag_match:
        tag = f"({tag_match.group(1)})"
        raw = raw[: tag_match.start()] + raw[tag_match.end() :]
    else:
        qtag_match = re.search(r"\\q?quad\s*\\text\{\((\d+[-–]\d+)\)\}\s*$", raw)
        if qtag_match:
            tag = f"({qtag_match.group(1)})"
            raw = raw[: qtag_match.start()].strip()

    pretty = latex_to_unicode(raw)
    if tag:
        pretty = f"{pretty}      {tag}"

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(6)
    set_paragraph_shading(p, FORMULA_BG_HEX)
    run = p.add_run(pretty)
    set_run_fonts(run, FONT_BODY_CN, FONT_LATIN, size_pt=10.5, color=BODY_DARK)


def add_code_block(doc: Document, code_lines: list[str]) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(8)
    p.paragraph_format.line_spacing = 1.15
    set_paragraph_shading(p, CODE_BG_HEX)
    set_paragraph_box_border(p, color_hex="CBD5E1", size=4)
    text = "\n".join(code_lines)
    run = p.add_run(text)
    set_run_fonts(run, FONT_BODY_CN, FONT_MONO, size_pt=8.5, color=CODE_COLOR)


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


def convert_markdown_to_docx(
    md_path: Path,
    docx_path: Path,
    strict: bool = False,
) -> dict[str, Any]:
    """Convert the course design Markdown report into a polished Word document."""
    raw_text = md_path.read_text(encoding="utf-8")
    project_root = md_path.resolve().parent.parent
    md_dir = md_path.resolve().parent

    # Detect TODO placeholders before stripping HTML comments
    todo_matches = re.findall(r"<!--\s*TODO[^>]*-->", raw_text)
    if strict and todo_matches:
        raise RuntimeError(
            f"Strict mode failed: found {len(todo_matches)} unfinished TODO placeholder(s) in {md_path}."
        )

    # Strip HTML comments cleanly
    cleaned_text = re.sub(r"<!--.*?-->", "", raw_text, flags=re.DOTALL)
    lines = cleaned_text.splitlines()

    # Extract cover title & optional subtitle from top H1 / blockquote
    cover_title = "基于传统特征与卷积神经网络融合的图像检索系统"
    cover_subtitle = "Course Design Report — Content-Based Image Retrieval via Traditional & CNN Feature Fusion"
    start_idx = 0
    for idx, line in enumerate(lines):
        s = line.strip()
        if not s:
            continue
        if s.startswith("# "):
            cover_title = s[2:].strip()
            start_idx = idx + 1
            break

    doc = Document()
    configure_document(doc)
    add_cover_page(doc, cover_title, cover_subtitle)

    missing_images: list[str] = []
    stats = {"headings": 0, "tables": 0, "images": 0, "formulas": 0, "code_blocks": 0}

    with tempfile.TemporaryDirectory(prefix="report_docx_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        arch_idx = 0
        i = start_idx
        n = len(lines)

        while i < n:
            line = lines[i]
            stripped = line.strip()

            # Skip empty lines and horizontal rules
            if not stripped or stripped in ("---", "***", "___"):
                i += 1
                continue

            # Fenced code / mermaid blocks
            if stripped.startswith("```"):
                lang = stripped[3:].strip().lower()
                i += 1
                block_lines: list[str] = []
                while i < n and not lines[i].strip().startswith("```"):
                    block_lines.append(lines[i])
                    i += 1
                i += 1  # consume closing fence

                if lang == "math":
                    add_display_formula(doc, block_lines)
                    stats["formulas"] += 1
                elif lang == "mermaid":
                    arch_idx += 1
                    arch_png = tmp_path / f"architecture_{arch_idx}.png"
                    if render_architecture_diagram(arch_png):
                        add_image_block(
                            doc,
                            arch_png,
                            "图 3-1 基于传统特征与卷积神经网络融合的图像检索系统整体架构图",
                            missing_images,
                            width_inches=6.0,
                        )
                        stats["images"] += 1
                    else:
                        add_code_block(doc, block_lines)
                        stats["code_blocks"] += 1
                else:
                    add_code_block(doc, block_lines)
                    stats["code_blocks"] += 1
                continue

            # Display math block $$ ... $$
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
                add_display_formula(doc, formula_lines)
                stats["formulas"] += 1
                continue

            # Headings (## -> Heading 1, ### -> Heading 2, #### -> Heading 3)
            heading_match = re.match(r"^(#{1,4})\s+(.+)$", stripped)
            if heading_match:
                hashes, h_text = heading_match.group(1), heading_match.group(2).strip()
                level = len(hashes)
                if level == 1:
                    doc_level = 1
                elif level == 2:
                    doc_level = 1
                elif level == 3:
                    doc_level = 2
                else:
                    doc_level = 3

                # Optional page break before new major chapter (except first chapter)
                if doc_level == 1 and stats["headings"] > 0 and h_text.startswith("第"):
                    doc.add_page_break()

                p = doc.add_heading(level=doc_level)
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                p.paragraph_format.keep_with_next = True
                size_map = {1: 15.5, 2: 13.0, 3: 11.5}
                color_map = {1: NAVY_PRIMARY, 2: SLATE_SUBHEAD, 3: BODY_DARK}
                add_formatted_runs(
                    p,
                    h_text,
                    base_size=size_map[doc_level],
                    base_color=color_map[doc_level],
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
                add_image_block(doc, resolved, caption, missing_images, width_inches=5.9)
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

            # Blockquote
            if stripped.startswith(">"):
                quote_lines: list[str] = []
                while i < n and lines[i].strip().startswith(">"):
                    quote_lines.append(re.sub(r"^>\s?", "", lines[i].strip()))
                    i += 1
                q_p = doc.add_paragraph()
                q_p.paragraph_format.left_indent = Cm(0.5)
                q_p.paragraph_format.right_indent = Cm(0.3)
                q_p.paragraph_format.space_before = Pt(4)
                q_p.paragraph_format.space_after = Pt(6)
                q_p.paragraph_format.line_spacing = 1.35
                set_paragraph_shading(q_p, QUOTE_BG_HEX)
                set_paragraph_left_border(q_p, ACCENT_HEX, size=18)
                add_formatted_runs(q_p, " ".join(quote_lines), base_size=10.0, base_color=SLATE_SUBHEAD)
                continue

            # Bullet List (- / * / •)
            bullet_match = re.match(r"^(\s*)[-*•]\s+(.+)$", line)
            if bullet_match:
                indent_spaces = len(bullet_match.group(1))
                item_text = bullet_match.group(2).strip()
                p = doc.add_paragraph()
                level = min(indent_spaces // 2, 2)
                p.paragraph_format.left_indent = Cm(0.7 + level * 0.55)
                p.paragraph_format.first_line_indent = Cm(-0.35)
                p.paragraph_format.space_before = Pt(1.5)
                p.paragraph_format.space_after = Pt(3)
                p.paragraph_format.line_spacing = 1.35
                bullet_char = "▪ " if level == 0 else "◦ "
                r_b = p.add_run(bullet_char)
                set_run_fonts(r_b, FONT_BODY_CN, FONT_LATIN, size_pt=10.0, bold=True, color=NAVY_PRIMARY)
                add_formatted_runs(p, item_text, base_size=10.5, base_color=BODY_DARK)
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
                p.paragraph_format.left_indent = Cm(0.75 + level * 0.55)
                p.paragraph_format.first_line_indent = Cm(-0.45)
                p.paragraph_format.space_before = Pt(1.5)
                p.paragraph_format.space_after = Pt(3)
                p.paragraph_format.line_spacing = 1.35
                r_num = p.add_run(f"{num_label}. ")
                set_run_fonts(r_num, FONT_BODY_CN, FONT_LATIN, size_pt=10.5, bold=True, color=NAVY_PRIMARY)
                add_formatted_runs(p, item_text, base_size=10.5, base_color=BODY_DARK)
                i += 1
                continue

            # Table caption line (bold line starting with **表 ...)
            if re.match(r"^\*\*表\s*\d+[-–]\d+", stripped):
                cap_p = doc.add_paragraph()
                cap_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                cap_p.paragraph_format.space_before = Pt(8)
                cap_p.paragraph_format.space_after = Pt(4)
                cap_p.paragraph_format.keep_with_next = True
                add_formatted_runs(cap_p, stripped, base_size=9.5, base_color=NAVY_PRIMARY, base_bold=True, cn_font=FONT_HEAD_CN)
                i += 1
                continue

            # Standard body paragraph (merge consecutive plain lines)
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
            p.paragraph_format.first_line_indent = Pt(21)  # 2-character Chinese indent
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(6)
            p.paragraph_format.line_spacing = 1.45
            add_formatted_runs(p, body_text, base_size=10.5, base_color=BODY_DARK)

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
