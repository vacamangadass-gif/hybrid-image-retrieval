"""Publication-quality 300-DPI figure generators with guaranteed Chinese font support."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import matplotlib
import matplotlib.font_manager as fm
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Avoid interactive backend issues during headless script execution
if matplotlib.get_backend().lower() not in {"module://matplotlib_inline.backend_inline", "agg"}:
    matplotlib.use("Agg")

CIFAR10_ZH: dict[str, str] = {
    "airplane": "飞机",
    "automobile": "汽车",
    "bird": "鸟类",
    "cat": "猫",
    "deer": "鹿",
    "dog": "狗",
    "frog": "青蛙",
    "horse": "马",
    "ship": "轮船",
    "truck": "卡车",
}

METHOD_DISPLAY_NAMES: dict[str, str] = {
    "color_hist": "颜色直方图\n(HSV+RGB)",
    "lbp": "LBP 纹理特征",
    "orb_bovw": "ORB+BoVW",
    "trad_combined": "传统特征组合",
    "resnet18": "ResNet-18\n(预训练)",
    "resnet50": "ResNet-50\n(预训练)",
    "resnet50_pca256": "ResNet-50\nPCA-256",
    "resnet50_pca128": "ResNet-50\nPCA-128",
    "resnet50_ft": "ResNet-50\n(微调)",
    "resnet50_ft_pca256": "ResNet-50 微调\nPCA-256",
    "feature_fusion": "特征级融合",
    "score_fusion": "分数级融合",
    "feature_fusion_best": "特征级融合\n(最优)",
    "score_fusion_best": "分数级融合\n(最优)",
    "feature_fusion_resnet50": "特征融合\n(传统+R50)",
    "score_fusion_resnet50": "分数融合\n(传统+R50)",
    "feature_fusion_resnet50_color": "特征融合\n(颜色+R50)",
    "score_fusion_resnet50_color": "分数融合\n(颜色+R50)",
    "feature_fusion_resnet50_ft": "特征融合\n(传统+R50微调)",
    "score_fusion_resnet50_ft": "分数融合\n(传统+R50微调)",
    "feat_fusion_trad_r50": "特征融合\n(传统+R50)",
    "score_fusion_trad_r50": "分数融合\n(传统+R50)",
    "feat_fusion_color_r50": "特征融合\n(颜色+R50)",
    "score_fusion_color_r50": "分数融合\n(颜色+R50)",
    "feat_fusion_trad_r50ft": "特征融合\n(传统+R50微调)",
    "score_fusion_trad_r50ft": "分数融合\n(传统+R50微调)",
}

METHOD_SHORT_NAMES: dict[str, str] = {
    "color_hist": "颜色直方图",
    "lbp": "LBP纹理",
    "orb_bovw": "ORB+BoVW",
    "trad_combined": "传统组合",
    "resnet18": "ResNet-18",
    "resnet50": "ResNet-50",
    "resnet50_pca256": "R50-PCA256",
    "resnet50_pca128": "R50-PCA128",
    "resnet50_ft": "ResNet-50(微调)",
    "resnet50_ft_pca256": "R50微调-PCA256",
    "feature_fusion": "特征级融合",
    "score_fusion": "分数级融合",
    "feature_fusion_best": "特征级融合",
    "score_fusion_best": "分数级融合",
}

PERTURBATION_ZH: dict[str, str] = {
    "clean": "原始图像",
    "original": "原始图像",
    "gaussian_noise": "高斯噪声",
    "gaussian_blur": "高斯模糊",
    "rotation_15": "旋转 15°",
    "rotation": "旋转 15°",
    "contrast_shift": "对比度偏移",
    "contrast": "对比度偏移",
}

METRIC_ZH: dict[str, str] = {
    "cosine": "余弦相似度 (Cosine)",
    "euclidean": "欧氏距离 (Euclidean)",
    "manhattan": "曼哈顿距离 (Manhattan)",
    "l2": "欧氏距离 (Euclidean)",
    "l1": "曼哈顿距离 (Manhattan)",
}

BACKEND_ZH: dict[str, str] = {
    "brute_force": "暴力检索 (Brute-Force)",
    "faiss_flat": "Faiss FlatIP",
    "faiss_flat_ip": "Faiss FlatIP",
    "faiss_ivf": "Faiss IVF-Flat",
    "faiss_ivf_flat": "Faiss IVF-Flat",
    "faiss_hnsw": "Faiss HNSW",
}

# Cohesive academic palette
PALETTE = {
    "trad": "#D97706",
    "trad_light": "#F59E0B",
    "cnn": "#2563EB",
    "cnn_light": "#60A5FA",
    "ft": "#059669",
    "ft_light": "#34D399",
    "fusion": "#7C3AED",
    "fusion_alt": "#DB2777",
    "slate": "#334155",
    "muted": "#64748B",
    "grid": "#E2E8F0",
    "bg_tint": "#F8FAFC",
    "hit": "#16A34A",
    "miss": "#DC2626",
    "query": "#1D4ED8",
}

_FONT_INITIALIZED: str | None = None


def setup_chinese_font() -> str:
    """Auto-detect and register a clean Chinese font so zero missing-glyph boxes appear."""
    global _FONT_INITIALIZED

    candidate_names = [
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "Noto Sans SC",
        "Source Han Sans SC",
        "PingFang SC",
        "DengXian",
        "WenQuanYi Micro Hei",
        "STHeiti",
        "SimSun",
    ]

    # On Windows, explicitly register Microsoft YaHei / SimHei if present and missing from cache
    windows_font_paths = [
        Path("C:/Windows/Fonts/msyh.ttc"),
        Path("C:/Windows/Fonts/simhei.ttf"),
        Path("C:/Windows/Fonts/Deng.ttf"),
        Path("C:/Windows/Fonts/NotoSansSC-VF.ttf"),
    ]
    installed = {f.name for f in fm.fontManager.ttflist}
    if not any(name in installed for name in candidate_names[:4]):
        for fpath in windows_font_paths:
            if fpath.exists():
                try:
                    fm.fontManager.addfont(str(fpath))
                except Exception:
                    pass
        installed = {f.name for f in fm.fontManager.ttflist}

    found = [name for name in candidate_names if name in installed]
    chosen = found[0] if found else "DejaVu Sans"
    font_stack = found + ["DejaVu Sans", "Arial", "sans-serif"]

    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = font_stack
    plt.rcParams["axes.unicode_minus"] = False
    _FONT_INITIALIZED = chosen
    return chosen


def apply_publication_style() -> str:
    """Apply clean 300-DPI publication Matplotlib styling with Chinese font support."""
    chosen = setup_chinese_font()
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "axes.labelcolor": "#1E293B",
            "axes.grid": True,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "grid.alpha": 0.85,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "legend.fontsize": 9.5,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#E2E8F0",
            "legend.framealpha": 0.94,
            "savefig.dpi": 300,
            "savefig.facecolor": "white",
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.14,
        }
    )
    return chosen


def _clean_axes(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94A3B8")
    ax.spines["bottom"].set_color("#94A3B8")
    ax.set_axisbelow(True)
    if grid_axis:
        ax.grid(True, axis=grid_axis, linestyle="--", alpha=0.75, color="#E2E8F0")
    else:
        ax.grid(False)


def format_class_label(name: str, bilingual: bool = True, newline: bool = False) -> str:
    key = str(name).strip().lower()
    zh = CIFAR10_ZH.get(key, str(name))
    if not bilingual or zh == str(name):
        return zh
    sep = "\n" if newline else " "
    return f"{zh}{sep}({key})"


def format_method_name(method: str, multiline: bool = True) -> str:
    key = str(method).strip()
    low = key.lower()
    if multiline and low in METHOD_DISPLAY_NAMES:
        return METHOD_DISPLAY_NAMES[low]
    if not multiline and low in METHOD_SHORT_NAMES:
        return METHOD_SHORT_NAMES[low]

    # Graceful fallback for composite names from 04_run_experiments.py
    label = key
    replacements = [
        ("score_fusion", "分数融合"),
        ("feature_fusion", "特征融合"),
        ("feat_fusion", "特征融合"),
        ("trad_combined", "传统组合"),
        ("color_hist", "颜色直方图"),
        ("orb_bovw", "ORB+BoVW"),
        ("resnet50_ft_pca256", "R50微调-PCA256"),
        ("resnet50_ft", "R50微调"),
        ("resnet50_pca256", "R50-PCA256"),
        ("resnet50_pca128", "R50-PCA128"),
        ("resnet50", "R50"),
        ("resnet18", "R18"),
        ("lbp", "LBP"),
    ]
    for src, dst in replacements:
        if src in low:
            label = label.replace(src, dst)
            low = label.lower()
    label = label.replace("__", " + ").replace("_+_", " + ").replace("_", " ")
    if multiline and len(label) > 12 and " " in label:
        parts = label.split(" ", 1)
        label = f"{parts[0]}\n{parts[1]}"
    return label


def _find_col(df: pd.DataFrame, candidates: Sequence[str], required: bool = True) -> str | None:
    lower_map = {str(c).strip().lower(): c for c in df.columns}
    for cand in candidates:
        if cand in df.columns:
            return cand
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    if required:
        raise KeyError(f"Cannot find any of {list(candidates)} in columns {list(df.columns)}")
    return None


def _ensure_parent(path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _upscale_rgb(img_rgb: np.ndarray, size: int = 128) -> np.ndarray:
    img = np.asarray(img_rgb)
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    if img.shape[0] == size and img.shape[1] == size:
        return img
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_CUBIC)


def _fallback_augmentations(img_128: np.ndarray) -> dict[str, np.ndarray]:
    """Compute geometric & pixel augmentations using img_retrieval.data.preprocess."""
    try:
        from img_retrieval.data.preprocess import generate_augmentation_showcase

        sc = generate_augmentation_showcase(img_128, size=int(img_128.shape[0]), seed=42)
        return {
            "rotate": sc["rotate_15"],
            "flip": sc["horizontal_flip"],
            "scale": sc["scale_zoom"],
            "noise": sc["gaussian_noise"],
            "blur": sc["gaussian_blur"],
            "contrast": sc["contrast_percentile"],
        }
    except Exception:
        pass

    h, w = img_128.shape[:2]
    M_rot = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 15.0, 1.0)
    M_scl = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 0.0, 1.2)
    rng = np.random.default_rng(42)
    noisy = np.clip(img_128.astype(np.float32) + rng.normal(0.0, 15.0, size=img_128.shape), 0, 255).astype(np.uint8)
    p2, p98 = np.percentile(img_128, (2, 98))
    stretched = (
        np.clip((img_128.astype(np.float32) - p2) * (255.0 / (p98 - p2)), 0, 255).astype(np.uint8)
        if p98 > p2
        else img_128.copy()
    )
    return {
        "rotate": cv2.warpAffine(img_128, M_rot, (w, h), borderMode=cv2.BORDER_REFLECT_101),
        "flip": cv2.flip(img_128, 1),
        "scale": cv2.warpAffine(img_128, M_scl, (w, h), borderMode=cv2.BORDER_REFLECT_101),
        "noise": noisy,
        "blur": cv2.GaussianBlur(img_128, (5, 5), sigmaX=1.5),
        "contrast": stretched,
    }


# ---------------------------------------------------------------------------
# Figure 01: Dataset Distribution + Color Spaces + Augmentations (Task 1)
# ---------------------------------------------------------------------------
def plot_dataset_and_augmentation(
    dataset_path: str | Path,
    cleaning_report_path: str | Path | None,
    save_path: str | Path,
    sample_idx: int | None = None,
) -> Path:
    """Generate fig01_dataset_and_augmentation.png."""
    apply_publication_style()
    data = np.load(dataset_path, allow_pickle=True)
    gallery_labels = data["gallery_labels"]
    query_labels = data["query_labels"]
    gallery_images = data["gallery_images"]
    class_names = [str(c) for c in data["class_names"]]

    cleaning_info = ""
    if cleaning_report_path and Path(cleaning_report_path).exists():
        with open(cleaning_report_path, "r", encoding="utf-8") as f:
            rep = json.load(f)
        raw_total = int(rep.get("total_raw", rep.get("raw_total", 60000)))
        dups = int(rep.get("exact_duplicates_removed", rep.get("duplicates_removed", 0)))
        invalid = int(rep.get("invalid_shape_or_corrupt_removed", 0)) + int(
            rep.get("low_variance_removed", rep.get("low_var_removed", 0))
        )
        cleaning_info = (
            f"（原始池 {raw_total:,} 张 → 清洗剔除无效/低方差 {invalid:,} 张与完全重复 {dups:,} 张 → "
            f"分层抽样 {len(gallery_labels) + len(query_labels):,} 张，80% Gallery / 20% Query 零泄漏划分）"
        )

    # Pick a high-contrast, colorful sample image (prefer airplane/automobile/ship/bird for clarity)
    if sample_idx is None:
        preferred_cls = [0, 1, 8, 9]  # airplane, automobile, ship, truck
        best_idx = 0
        best_score = -1.0
        for idx in range(min(500, len(gallery_images))):
            if int(gallery_labels[idx]) not in preferred_cls:
                continue
            img = gallery_images[idx]
            hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
            # Favor crisp edges + rich color saturation
            edge_score = float(cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var())
            sat_score = float(hsv[:, :, 1].mean())
            score = edge_score * 0.02 + sat_score
            if score > best_score:
                best_score = score
                best_idx = idx
        sample_idx = best_idx

    sample_img = _upscale_rgb(gallery_images[sample_idx], size=128)
    sample_cls = class_names[int(gallery_labels[sample_idx])]
    hsv_img = cv2.cvtColor(sample_img, cv2.COLOR_RGB2HSV)
    augs = _fallback_augmentations(sample_img)

    # Build red/green/blue visual channels cleanly tinted
    zeros = np.zeros_like(sample_img[:, :, 0])
    r_vis = np.stack([sample_img[:, :, 0], zeros, zeros], axis=-1)
    g_vis = np.stack([zeros, sample_img[:, :, 1], zeros], axis=-1)
    b_vis = np.stack([zeros, zeros, sample_img[:, :, 2]], axis=-1)

    fig = plt.figure(figsize=(14.6, 9.8))
    outer = gridspec.GridSpec(2, 1, height_ratios=[1.05, 1.55], hspace=0.45)

    # Top panel: Class Distribution
    ax_bar = fig.add_subplot(outer[0])
    num_classes = len(class_names)
    g_counts = [int((gallery_labels == c).sum()) for c in range(num_classes)]
    q_counts = [int((query_labels == c).sum()) for c in range(num_classes)]
    x = np.arange(num_classes)
    w = 0.37
    label_offset = max(max(g_counts), 1) * 0.022

    b1 = ax_bar.bar(x - w / 2, g_counts, width=w, color=PALETTE["cnn"], label="图像库 Gallery (80%)", edgecolor="white")
    b2 = ax_bar.bar(x + w / 2, q_counts, width=w, color=PALETTE["trad"], label="查询集 Query (20%)", edgecolor="white")

    for rect in b1:
        ax_bar.text(
            rect.get_x() + rect.get_width() / 2,
            rect.get_height() + label_offset,
            f"{int(rect.get_height())}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="#1E3A8A",
            fontweight="bold",
        )
    for rect in b2:
        ax_bar.text(
            rect.get_x() + rect.get_width() / 2,
            rect.get_height() + label_offset,
            f"{int(rect.get_height())}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="#92400E",
            fontweight="bold",
        )

    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels([format_class_label(c, bilingual=True, newline=True) for c in class_names], fontsize=9.5)
    ax_bar.set_ylabel("图像数量 (张)")
    ax_bar.set_ylim(0, max(g_counts) * 1.24)
    ax_bar.set_title(
        f"(a) CIFAR-10 分层抽样与 Gallery / Query 类别分布\n{cleaning_info}",
        fontsize=11.8,
        pad=10,
    )
    ax_bar.legend(loc="upper right", ncol=2, frameon=True)
    _clean_axes(ax_bar, grid_axis="y")

    # Bottom panel: 2 rows x 6 cols showcase (Color spaces + Geometric & Pixel Augmentations)
    inner = gridspec.GridSpecFromSubplotSpec(2, 6, subplot_spec=outer[1], wspace=0.14, hspace=0.34)
    tiles: list[tuple[str, np.ndarray, str | None, str]] = [
        (f"原始图像 (RGB 128×128)\n类别: {format_class_label(sample_cls)}", sample_img, None, "#1D4ED8"),
        ("RGB 空间: R 通道", r_vis, None, "#DC2626"),
        ("RGB 空间: G 通道", g_vis, None, "#16A34A"),
        ("RGB 空间: B 通道", b_vis, None, "#2563EB"),
        ("HSV 空间: H 色相通道", hsv_img[:, :, 0], "hsv", "#7C3AED"),
        ("HSV 空间: S 饱和度通道", hsv_img[:, :, 1], "magma", "#9333EA"),
        ("几何增强: 仿射旋转 (+15°)", augs["rotate"], None, "#0F766E"),
        ("几何增强: 水平翻转", augs["flip"], None, "#0F766E"),
        ("几何增强: 中心缩放 (1.2×)", augs["scale"], None, "#0F766E"),
        ("像素增强: 高斯噪声", augs["noise"], None, "#B45309"),
        ("像素增强: 高斯模糊", augs["blur"], None, "#B45309"),
        ("像素增强: 对比度拉伸", augs["contrast"], None, "#B45309"),
    ]

    for idx, (title, img_arr, cmap, border_col) in enumerate(tiles):
        r, c = divmod(idx, 6)
        ax = fig.add_subplot(inner[r, c])
        if cmap is None:
            ax.imshow(img_arr)
        else:
            ax.imshow(img_arr, cmap=cmap)
        ax.set_title(title, fontsize=9.0, pad=5, color="#0F172A")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor(border_col)
            spine.set_linewidth(1.8 if idx == 0 else 1.1)

    fig.text(
        0.5,
        0.558,
        "(b) 图像预处理、RGB/HSV 颜色空间分解与几何/像素级数据增强可视化示例",
        ha="center",
        va="center",
        fontsize=11.8,
        fontweight="bold",
        color="#0F172A",
    )

    out = _ensure_parent(save_path)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 02: Main Method Comparison (P@1, P@5, P@10, mAP)
# ---------------------------------------------------------------------------
def plot_method_comparison(main_df: pd.DataFrame, save_path: str | Path) -> Path:
    """Generate fig02_method_comparison.png."""
    apply_publication_style()
    df = main_df.copy()

    col_method = _find_col(df, ["method", "name", "feature", "model"])
    col_p1 = _find_col(df, ["P@1", "p@1", "precision@1", "precision_at_1"])
    col_p5 = _find_col(df, ["P@5", "p@5", "precision@5", "precision_at_5"])
    col_p10 = _find_col(df, ["P@10", "p@10", "precision@10", "precision_at_10"])
    col_map = _find_col(df, ["mAP", "map", "mean_ap"])

    # Canonical logical ordering so traditional -> pretrained CNN -> fine-tuned CNN -> fusion reads smoothly
    preferred_order = [
        "color_hist",
        "lbp",
        "orb_bovw",
        "trad_combined",
        "resnet18",
        "resnet50",
        "resnet50_pca256",
        "resnet50_pca128",
        "resnet50_ft",
        "resnet50_ft_pca256",
    ]
    raw_methods = df[col_method].astype(str).tolist()
    order_map = {m: i for i, m in enumerate(preferred_order)}

    def _sort_key(m: str) -> tuple[int, int, str]:
        low = m.lower()
        if low in order_map:
            return (0, order_map[low], low)
        if "fusion" in low:
            # Put pretrained fusion before ft fusion, feature fusion before score fusion
            is_ft = 1 if "ft" in low else 0
            is_score = 1 if "score" in low else 0
            return (1, is_ft * 10 + is_score, low)
        return (2, 0, low)

    df["_sort_key"] = df[col_method].astype(str).map(_sort_key)
    df = df.sort_values("_sort_key").drop(columns=["_sort_key"]).reset_index(drop=True)

    n = len(df)
    x = np.arange(n)
    width = 0.20

    fig, ax = plt.subplots(figsize=(max(13.5, n * 0.95), 6.5))

    metrics_spec = [
        (col_p1, "Precision@1", "#93C5FD", "#1D4ED8"),
        (col_p5, "Precision@5", "#3B82F6", "#1E40AF"),
        (col_p10, "Precision@10", "#0D9488", "#115E59"),
        (col_map, "mAP (全库平均精度均值)", "#7C3AED", "#4C1D95"),
    ]

    offsets = [-1.5 * width, -0.5 * width, 0.5 * width, 1.5 * width]
    for offset, (col, label, color, text_col) in zip(offsets, metrics_spec):
        vals = df[col].astype(float).values
        bars = ax.bar(x + offset, vals, width=width * 0.94, color=color, label=label, edgecolor="white", linewidth=0.6)
        # Annotate P@10 and mAP cleanly above bars to avoid visual clutter while remaining informative
        if col in (col_p10, col_map):
            for rect, val in zip(bars, vals):
                ax.text(
                    rect.get_x() + rect.get_width() / 2,
                    val + 0.012,
                    f"{val:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.3,
                    rotation=90 if n > 10 else 0,
                    color=text_col,
                    fontweight="bold" if col == col_map else "normal",
                )

    # Category background shading
    def _group_of(name: str) -> str:
        low = name.lower()
        if "fusion" in low:
            return "fusion"
        if "ft" in low:
            return "ft"
        if "resnet" in low or "vgg" in low or "cnn" in low:
            return "cnn"
        return "trad"

    groups = [_group_of(m) for m in df[col_method].astype(str)]
    group_meta = {
        "trad": ("传统手工特征", "#FEF3C7"),
        "cnn": ("预训练 CNN 与 PCA", "#DBEAFE"),
        "ft": ("领域微调 CNN (GPU)", "#D1FAE5"),
        "fusion": ("多特征融合策略", "#EDE9FE"),
    }
    start = 0
    ymax = min(1.16, max(1.06, float(df[[col_p1, col_p5, col_p10, col_map]].max().max()) + 0.16))
    while start < n:
        g = groups[start]
        end = start
        while end + 1 < n and groups[end + 1] == g:
            end += 1
        g_title, bg_col = group_meta[g]
        ax.axvspan(start - 0.48, end + 0.48, color=bg_col, alpha=0.28, zorder=0)
        ax.text(
            (start + end) / 2.0,
            ymax - 0.025,
            g_title,
            ha="center",
            va="top",
            fontsize=9.5,
            fontweight="bold",
            color="#334155",
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#CBD5E1", "alpha": 0.9},
        )
        start = end + 1

    ax.set_xticks(x)
    ax.set_xticklabels(
        [format_method_name(m, multiline=True) for m in df[col_method].astype(str)],
        fontsize=8.6,
        rotation=18 if n > 11 else 0,
        ha="right" if n > 11 else "center",
    )
    ax.set_ylabel("检索指标得分 (Score)")
    ax.set_ylim(0.0, ymax)
    ax.set_xlim(-0.55, n - 0.45)
    ax.set_title("各图像检索方案核心定量指标对比（Precision@1 / P@5 / P@10 / mAP）", fontsize=13.2, pad=36)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.015), ncol=4, frameon=True)
    _clean_axes(ax, grid_axis="y")

    out = _ensure_parent(save_path)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 03: Fusion Weight Alpha Curve
# ---------------------------------------------------------------------------
def plot_alpha_curve(alpha_df: pd.DataFrame, save_path: str | Path) -> Path:
    """Generate fig03_alpha_curve.png."""
    apply_publication_style()
    df = alpha_df.copy()

    col_alpha = _find_col(df, ["alpha", "weight", "fusion_alpha"])
    col_map = _find_col(df, ["mAP", "map", "mean_ap"])
    col_p10 = _find_col(df, ["P@10", "p@10", "precision@10", "precision_at_10"])
    col_strategy = _find_col(df, ["fusion_type", "strategy", "type", "fusion_mode"], required=False)
    col_pair = _find_col(df, ["pair", "combination", "combo", "method", "name"], required=False)

    # Build clean series identifier
    if col_strategy and col_pair:
        df["_series"] = df[col_strategy].astype(str) + " | " + df[col_pair].astype(str)
    elif col_pair:
        df["_series"] = df[col_pair].astype(str)
    elif col_strategy:
        df["_series"] = df[col_strategy].astype(str)
    else:
        df["_series"] = "Fusion"

    series_list = list(dict.fromkeys(df["_series"].tolist()))

    # Distinct visual styling per series
    color_cycle = ["#7C3AED", "#2563EB", "#059669", "#DB2777", "#EA580C", "#0891B2", "#4F46E5", "#CA8A04"]
    marker_cycle = ["o", "s", "^", "D", "v", "P", "X", "*"]

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.6), sharex=True)
    panels = [
        (axes[0], col_map, "(a) 融合权重 α 对全库 mAP 的影响曲线", "mAP (全库平均精度均值)"),
        (axes[1], col_p10, "(b) 融合权重 α 对 Precision@10 的影响曲线", "Precision@10"),
    ]

    for panel_idx, (ax, metric_col, title, ylabel) in enumerate(panels):
        peak_records: list[tuple[float, float, str, str]] = []
        for idx, ser in enumerate(series_list):
            sub = df[df["_series"] == ser].sort_values(col_alpha)
            alphas = sub[col_alpha].astype(float).values
            vals = sub[metric_col].astype(float).values
            low = ser.lower()
            is_feature = "feature" in low or "feat" in low
            ls = "--" if is_feature else "-"
            col = color_cycle[idx % len(color_cycle)]
            mk = marker_cycle[idx % len(marker_cycle)]

            # Readable Chinese legend label
            disp = ser
            disp = (
                disp.replace("score_fusion", "分数级融合")
                .replace("feature_fusion", "特征级融合")
                .replace("score", "分数级")
                .replace("feature", "特征级")
                .replace("trad_combined", "传统组合")
                .replace("color_hist", "颜色直方图")
                .replace("resnet50_ft", "ResNet-50(微调)")
                .replace("resnet50", "ResNet-50")
                .replace("resnet18", "ResNet-18")
            )

            ax.plot(
                alphas,
                vals,
                linestyle=ls,
                marker=mk,
                markersize=6.0,
                linewidth=2.2 if not is_feature else 1.9,
                color=col,
                label=disp,
                alpha=0.92,
            )

            # Mark strict-fusion optimal interior point (0 < alpha < 1) when present, else global max
            interior_mask = (alphas > 0.0) & (alphas < 1.0)
            if np.any(interior_mask):
                interior_idxs = np.where(interior_mask)[0]
                best_i = int(interior_idxs[int(np.argmax(vals[interior_idxs]))])
            else:
                best_i = int(np.argmax(vals))
            ax.scatter(
                [alphas[best_i]],
                [vals[best_i]],
                marker="*",
                s=190,
                color=col,
                edgecolor="white",
                linewidth=0.9,
                zorder=6,
            )
            peak_records.append((float(alphas[best_i]), float(vals[best_i]), col, disp))

        # Annotate best fine-tuned peak AND best pretrained peak (well separated vertically)
        ft_peaks = [r for r in peak_records if "微调" in r[3]]
        pre_peaks = [r for r in peak_records if "微调" not in r[3]]
        chosen_peaks: list[tuple[float, float, str, str]] = []
        if ft_peaks:
            chosen_peaks.append(max(ft_peaks, key=lambda t: t[1]))
        if pre_peaks:
            chosen_peaks.append(max(pre_peaks, key=lambda t: t[1]))
        if not chosen_peaks and peak_records:
            chosen_peaks.append(max(peak_records, key=lambda t: t[1]))

        for rank, (pa, pv, col, disp) in enumerate(chosen_peaks):
            y_off = 16 if rank == 0 else 20
            x_off = -58 if pa >= 0.7 else 14
            short_tag = "微调融合峰值" if "微调" in disp else "预训练融合峰值"
            ax.annotate(
                f"{short_tag}\nα={pa:.1f}: {pv:.4f}",
                xy=(pa, pv),
                xytext=(x_off, y_off),
                textcoords="offset points",
                fontsize=8.2,
                fontweight="bold",
                color=col,
                bbox={"boxstyle": "round,pad=0.24", "facecolor": "white", "edgecolor": col, "alpha": 0.94},
                arrowprops={"arrowstyle": "->", "color": col, "lw": 1.1},
            )

        ax.axvline(0.0, color="#94A3B8", linestyle=":", linewidth=1.0)
        ax.axvline(1.0, color="#94A3B8", linestyle=":", linewidth=1.0)
        ax.set_title(title, fontsize=11.8, pad=10)
        ax.set_xlabel("融合权重 α（α=0 纯传统特征 → α=1 纯 CNN 深度特征）")
        ax.set_ylabel(ylabel)
        ax.set_xticks(np.round(np.linspace(0.0, 1.0, 11), 1))
        ax.set_xlim(-0.04, 1.05)
        y_lo = max(0.0, float(df[metric_col].min()) - 0.05)
        y_hi = min(1.06, float(df[metric_col].max()) + 0.09)
        ax.set_ylim(y_lo, y_hi)
        _clean_axes(ax, grid_axis="both")
        if panel_idx == 1:
            ax.legend(loc="lower right", fontsize=8.4, frameon=True)
        else:
            ax.legend(loc="lower right", fontsize=8.4, frameon=True)

    fig.suptitle("传统特征与深度 CNN 融合权重 α 敏感性分析（特征级 vs 分数级）", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    out = _ensure_parent(save_path)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 04: Distance Metrics Comparison (Cosine vs Euclidean vs Manhattan)
# ---------------------------------------------------------------------------
def plot_distance_metrics(dist_df: pd.DataFrame, save_path: str | Path) -> Path:
    """Generate fig04_distance_metrics.png."""
    apply_publication_style()
    df = dist_df.copy()

    col_method = _find_col(df, ["method", "feature", "name", "model"])
    col_metric = _find_col(df, ["metric", "distance_metric", "distance"])
    col_map = _find_col(df, ["mAP", "map", "mean_ap"])
    col_p10 = _find_col(df, ["P@10", "p@10", "precision@10", "precision_at_10"])

    methods = list(dict.fromkeys(df[col_method].astype(str).tolist()))
    raw_metrics = list(dict.fromkeys(df[col_metric].astype(str).tolist()))
    canonical_order = ["cosine", "euclidean", "manhattan"]
    metrics = sorted(
        raw_metrics,
        key=lambda m: canonical_order.index(m.lower()) if m.lower() in canonical_order else 99,
    )

    colors = {
        "cosine": "#2563EB",
        "euclidean": "#059669",
        "manhattan": "#EA580C",
    }

    fig, axes = plt.subplots(1, 2, figsize=(14.8, 5.5), sharey=False)
    panels = [
        (axes[0], col_map, "(a) 不同距离度量下的全库 mAP 对比", "mAP"),
        (axes[1], col_p10, "(b) 不同距离度量下的 Precision@10 对比", "Precision@10"),
    ]

    x = np.arange(len(methods))
    width = 0.27

    for ax, score_col, title, ylabel in panels:
        for i, m in enumerate(metrics):
            sub = df[df[col_metric].astype(str) == m].set_index(df[col_method].astype(str)[df[col_metric].astype(str) == m])
            vals = [float(sub.loc[feat, score_col]) if feat in sub.index else np.nan for feat in methods]
            offset = (i - (len(metrics) - 1) / 2.0) * width
            bars = ax.bar(
                x + offset,
                vals,
                width=width * 0.88,
                color=colors.get(m.lower(), "#6366F1"),
                label=METRIC_ZH.get(m.lower(), m),
                edgecolor="white",
            )
            for rect, val in zip(bars, vals):
                if not np.isnan(val):
                    ax.text(
                        rect.get_x() + rect.get_width() / 2,
                        val + 0.014,
                        f"{val:.3f}",
                        ha="center",
                        va="bottom",
                        fontsize=7.3,
                        rotation=28,
                        color="#1E293B",
                        fontweight="bold",
                    )

        ax.set_xticks(x)
        ax.set_xticklabels([format_method_name(m, multiline=True) for m in methods], fontsize=9.0)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=11.6, pad=10)
        ax.set_ylim(0.0, min(1.08, float(df[score_col].max()) + 0.14))
        ax.legend(loc="upper left", frameon=True, fontsize=8.8)
        _clean_axes(ax, grid_axis="y")

    fig.suptitle("相似度与距离度量方式对比（余弦相似度 vs 欧氏距离 vs 曼哈顿距离）", fontsize=13.2, fontweight="bold", y=1.02)
    fig.tight_layout()
    out = _ensure_parent(save_path)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 05: Per-Class Heatmap (10 Classes x Methods + CNN vs Trad Gain)
# ---------------------------------------------------------------------------
def plot_per_class_heatmap(per_class_df: pd.DataFrame, save_path: str | Path) -> Path:
    """Generate fig05_per_class_heatmap.png."""
    apply_publication_style()
    df = per_class_df.copy()

    col_class = _find_col(df, ["class_name", "class", "category", "label_name"])
    col_method = _find_col(df, ["method", "feature", "model", "name"])
    col_map = _find_col(df, ["mAP", "map", "mean_ap"])
    col_p10 = _find_col(df, ["P@10", "p@10", "precision@10", "precision_at_10"])

    class_order = [c for c in CIFAR10_ZH.keys() if c in set(df[col_class].astype(str).str.lower())]
    if not class_order:
        class_order = list(dict.fromkeys(df[col_class].astype(str).tolist()))

    df["_cls_low"] = df[col_class].astype(str).str.lower()
    methods = list(dict.fromkeys(df[col_method].astype(str).tolist()))

    piv_map = df.pivot_table(index="_cls_low", columns=col_method, values=col_map, aggfunc="mean").reindex(
        index=class_order, columns=methods
    )
    piv_p10 = df.pivot_table(index="_cls_low", columns=col_method, values=col_p10, aggfunc="mean").reindex(
        index=class_order, columns=methods
    )

    fig = plt.figure(figsize=(max(15.2, len(methods) * 1.65), 6.8))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.18, 1.18, 0.56], wspace=0.22)

    y_labels = [format_class_label(c, bilingual=True, newline=False) for c in class_order]
    x_labels = [format_method_name(m, multiline=False) for m in methods]

    def _draw_heat(ax: plt.Axes, mat: pd.DataFrame, title: str, show_ylabels: bool) -> None:
        arr = mat.values.astype(float)
        vmin = max(0.0, float(np.nanmin(arr)) - 0.02)
        vmax = min(1.0, float(np.nanmax(arr)) + 0.02)
        im = ax.imshow(arr, cmap="YlGnBu", aspect="auto", vmin=vmin, vmax=vmax)
        ax.set_xticks(np.arange(len(methods)))
        ax.set_xticklabels(x_labels, fontsize=8.8, rotation=32, ha="right")
        ax.set_yticks(np.arange(len(class_order)))
        if show_ylabels:
            ax.set_yticklabels(y_labels, fontsize=9.5, fontweight="bold")
        else:
            ax.set_yticklabels([])
        ax.set_title(title, fontsize=11.5, pad=10)
        ax.grid(False)

        mid = (vmin + vmax) * 0.54
        for r in range(arr.shape[0]):
            for c in range(arr.shape[1]):
                val = arr[r, c]
                if np.isnan(val):
                    continue
                txt_col = "white" if val >= mid else "#0F172A"
                ax.text(c, r, f"{val:.3f}", ha="center", va="center", fontsize=8.0, color=txt_col, fontweight="bold")
        cbar = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.03)
        cbar.ax.tick_params(labelsize=8.2)

    _draw_heat(fig.add_subplot(gs[0]), piv_map, "(a) 各类别 mAP 热力图", show_ylabels=True)
    _draw_heat(fig.add_subplot(gs[1]), piv_p10, "(b) 各类别 Precision@10 热力图", show_ylabels=False)

    # Panel 3: Semantic Dependency Analysis (Best CNN/Fusion minus Traditional mAP)
    ax_gain = fig.add_subplot(gs[2])
    trad_col = next((m for m in ["trad_combined", "color_hist"] if m in piv_map.columns), methods[0])
    cnn_col = next(
        (m for m in ["resnet50_ft", "resnet50", "resnet18"] if m in piv_map.columns),
        methods[-1],
    )
    gains = (piv_map[cnn_col] - piv_map[trad_col]).values
    trad_vals = piv_map[trad_col].values

    y_pos = np.arange(len(class_order))
    median_trad = float(np.nanmedian(trad_vals))
    bar_colors = ["#0EA5E9" if tv >= median_trad else "#7C3AED" for tv in trad_vals]
    bars = ax_gain.barh(y_pos, gains, color=bar_colors, height=0.62, edgecolor="white")
    ax_gain.invert_yaxis()
    ax_gain.set_yticks(y_pos)
    ax_gain.set_yticklabels([CIFAR10_ZH.get(c, c) for c in class_order], fontsize=9.0)
    ax_gain.set_xlabel("ΔmAP (CNN − 传统)")
    ax_gain.set_title("(c) 语义增益分析\n(青:偏颜色 / 紫:偏语义)", fontsize=10.5, pad=10)
    ax_gain.set_xlim(0.0, max(0.1, float(np.nanmax(gains)) * 1.28))
    _clean_axes(ax_gain, grid_axis="x")

    for rect, gval in zip(bars, gains):
        ax_gain.text(
            gval + 0.012,
            rect.get_y() + rect.get_height() / 2,
            f"+{gval:.3f}",
            va="center",
            ha="left",
            fontsize=8.2,
            fontweight="bold",
            color="#1E293B",
        )

    fig.suptitle("CIFAR-10 十大类别精细检索性能热力图与颜色/语义敏感性对比", fontsize=13.5, fontweight="bold", y=1.01)
    out = _ensure_parent(save_path)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 06: PCA Compression & Faiss Acceleration Benchmark
# ---------------------------------------------------------------------------
def plot_pca_and_faiss_benchmark(
    main_df: pd.DataFrame,
    index_df: pd.DataFrame,
    save_path: str | Path,
) -> Path:
    """Generate fig06_pca_and_faiss_benchmark.png."""
    apply_publication_style()
    fig, (ax_pca, ax_faiss) = plt.subplots(1, 2, figsize=(14.4, 5.8))

    # --- Left Panel: PCA Dimension vs mAP, P@10 & Query Latency ---
    df_m = main_df.copy()
    col_method = _find_col(df_m, ["method", "name", "feature"])
    col_map = _find_col(df_m, ["mAP", "map"])
    col_p10 = _find_col(df_m, ["P@10", "p@10", "precision@10"])
    col_lat = _find_col(df_m, ["latency_ms", "avg_latency_ms", "query_latency_ms", "ms_per_query"], required=False)

    pca_order = ["resnet50", "resnet50_pca256", "resnet50_pca128", "resnet50_ft", "resnet50_ft_pca256"]
    df_pca = df_m[df_m[col_method].astype(str).isin(pca_order)].copy()
    if df_pca.empty:
        # Fallback: pick any resnet rows
        df_pca = df_m[df_m[col_method].astype(str).str.contains("resnet", case=False)].copy()
    else:
        df_pca["_ord"] = df_pca[col_method].astype(str).map({k: i for i, k in enumerate(pca_order)})
        df_pca = df_pca.sort_values("_ord").drop(columns=["_ord"])

    pca_labels_map = {
        "resnet50": "ResNet-50\n(2048D)",
        "resnet50_pca256": "R50+PCA\n(256D)",
        "resnet50_pca128": "R50+PCA\n(128D)",
        "resnet50_ft": "R50微调\n(2048D)",
        "resnet50_ft_pca256": "R50微调+PCA\n(256D)",
    }

    x = np.arange(len(df_pca))
    w = 0.34
    b_map = ax_pca.bar(x - w / 2, df_pca[col_map].astype(float), width=w, color=PALETTE["cnn"], label="mAP", edgecolor="white")
    b_p10 = ax_pca.bar(x + w / 2, df_pca[col_p10].astype(float), width=w, color=PALETTE["ft"], label="Precision@10", edgecolor="white")

    for rect in b_map:
        ax_pca.text(
            rect.get_x() + rect.get_width() / 2,
            rect.get_height() + 0.012,
            f"{rect.get_height():.3f}",
            ha="center",
            va="bottom",
            fontsize=8.2,
            color="#1E3A8A",
            fontweight="bold",
        )
    for rect in b_p10:
        ax_pca.text(
            rect.get_x() + rect.get_width() / 2,
            rect.get_height() + 0.012,
            f"{rect.get_height():.3f}",
            ha="center",
            va="bottom",
            fontsize=8.2,
            color="#065F46",
            fontweight="bold",
        )

    ax_pca.set_xticks(x)
    ax_pca.set_xticklabels(
        [pca_labels_map.get(str(m), format_method_name(str(m))) for m in df_pca[col_method]],
        fontsize=9.0,
    )
    ax_pca.set_ylabel("检索精度 (mAP / Precision@10)")
    ax_pca.set_ylim(0.0, min(1.12, float(df_pca[[col_map, col_p10]].max().max()) + 0.18))
    ax_pca.set_title("(a) PCA 降维对精度与单次查询延迟的影响", fontsize=11.6, pad=10)
    _clean_axes(ax_pca, grid_axis="y")

    handles1, labels1 = ax_pca.get_legend_handles_labels()
    if col_lat and df_pca[col_lat].notna().any():
        ax_lat = ax_pca.twinx()
        lat_vals = df_pca[col_lat].astype(float).values
        ln = ax_lat.plot(
            x,
            lat_vals,
            color="#DC2626",
            marker="D",
            markersize=6.5,
            linewidth=2.2,
            linestyle="-",
            label="平均查询延迟 (ms)",
        )
        for xi, lv in zip(x, lat_vals):
            x_shift = -18 if xi == 0 else 0
            y_shift = 12 if lv > max(lat_vals) * 0.5 else 10
            ax_lat.annotate(
                f"{lv:.2f}ms",
                xy=(xi, lv),
                xytext=(x_shift, y_shift),
                textcoords="offset points",
                ha="center",
                fontsize=8.0,
                fontweight="bold",
                color="#B91C1C",
                bbox={"boxstyle": "round,pad=0.16", "facecolor": "white", "edgecolor": "#FCA5A5", "alpha": 0.94},
            )
        ax_lat.set_ylabel("单次查询延迟 (ms/query)", color="#B91C1C")
        ax_lat.tick_params(axis="y", colors="#B91C1C")
        ax_lat.spines["top"].set_visible(False)
        ax_lat.set_ylim(0.0, max(lat_vals) * 1.42)
        handles2, labels2 = ax_lat.get_legend_handles_labels()
        ax_pca.legend(handles1 + handles2, labels1 + labels2, loc="upper left", fontsize=8.2, frameon=True)
    else:
        ax_pca.legend(loc="upper left", fontsize=8.6, frameon=True)

    # --- Right Panel: Brute-Force vs Faiss Index Acceleration (Grouped Horizontal Log-Scale Latency + Recall@10) ---
    df_i = index_df.copy()
    col_feat = _find_col(df_i, ["feature", "method", "model", "name"])
    col_back = _find_col(df_i, ["backend", "index", "index_type", "engine"])
    col_ilat = _find_col(df_i, ["latency_ms", "avg_latency_ms", "query_latency_ms", "ms_per_query"])
    col_rec = _find_col(df_i, ["recall@10", "Recall@10", "recall_at_10", "recall10", "exact_recall@10"])
    col_spd = _find_col(df_i, ["speedup_vs_bf", "speedup"], required=False)

    feats = list(dict.fromkeys(df_i[col_feat].astype(str).tolist()))
    backend_order = ["brute_force", "faiss_flat", "faiss_ivf", "faiss_hnsw"]
    present_backends = [b for b in backend_order if b in set(df_i[col_back].astype(str).str.lower())]
    if not present_backends:
        present_backends = list(dict.fromkeys(df_i[col_back].astype(str).str.lower().tolist()))

    bk_colors = {
        "brute_force": "#64748B",
        "faiss_flat": "#2563EB",
        "faiss_ivf": "#D97706",
        "faiss_hnsw": "#059669",
    }

    y_centers = np.arange(len(feats))
    n_bk = len(present_backends)
    bar_h = 0.76 / max(1, n_bk)
    df_i["_bk_low"] = df_i[col_back].astype(str).str.lower()
    max_lat = float(df_i[col_ilat].max())
    min_lat = max(float(df_i[col_ilat].min()), 1e-4)

    for b_idx, bk in enumerate(present_backends):
        offsets = y_centers + (b_idx - (n_bk - 1) / 2.0) * bar_h
        lats_b: list[float] = []
        recs_b: list[float] = []
        spds_b: list[float] = []
        for feat in feats:
            match = df_i[(df_i[col_feat].astype(str) == feat) & (df_i["_bk_low"] == bk)]
            if not match.empty:
                row = match.iloc[0]
                lat_v = float(row[col_ilat])
                rec_v = float(row[col_rec])
                rec_pct = rec_v * 100.0 if rec_v <= 1.05 else rec_v
                if col_spd and pd.notna(row[col_spd]):
                    spd_v = float(row[col_spd])
                else:
                    bf_m = df_i[(df_i[col_feat].astype(str) == feat) & (df_i["_bk_low"].str.contains("brute"))]
                    bf_l = float(bf_m[col_ilat].iloc[0]) if not bf_m.empty else lat_v
                    spd_v = bf_l / max(lat_v, 1e-9)
                lats_b.append(lat_v)
                recs_b.append(rec_pct)
                spds_b.append(spd_v)
            else:
                lats_b.append(np.nan)
                recs_b.append(np.nan)
                spds_b.append(np.nan)

        bars = ax_faiss.barh(
            offsets,
            lats_b,
            height=bar_h * 0.88,
            color=bk_colors.get(bk, "#7C3AED"),
            label=BACKEND_ZH.get(bk, bk),
            edgecolor="white",
            linewidth=0.6,
        )
        for rect, lv, rv, sv in zip(bars, lats_b, recs_b, spds_b):
            if np.isnan(lv):
                continue
            lbl_txt = f" {lv:.3f}ms | R@10={rv:.1f}%" if bk == "brute_force" else f" {lv:.3f}ms ({sv:.1f}×) | R@10={rv:.1f}%"
            ax_faiss.text(
                lv * 1.08,
                rect.get_y() + rect.get_height() / 2.0,
                lbl_txt,
                va="center",
                ha="left",
                fontsize=7.3,
                color="#1E293B",
                fontweight="bold" if bk == "faiss_hnsw" else "normal",
            )

    ax_faiss.set_xscale("log")
    ax_faiss.set_yticks(y_centers)
    ax_faiss.set_yticklabels([format_method_name(f, multiline=True) for f in feats], fontsize=8.8, fontweight="bold")
    ax_faiss.invert_yaxis()
    ax_faiss.set_xlim(min_lat * 0.65, max_lat * 55.0)
    ax_faiss.set_xlabel("平均单次查询延迟 (ms/query，对数坐标 ← 越靠左越快)")
    ax_faiss.set_title("(b) 暴力检索 vs Faiss 索引延迟 (对数尺度) 与 Recall@10", fontsize=11.4, pad=10)
    ax_faiss.legend(loc="upper center", bbox_to_anchor=(0.48, -0.155), ncol=4, fontsize=7.5, frameon=True, columnspacing=1.0, handletextpad=0.4)
    _clean_axes(ax_faiss, grid_axis="x")

    fig.suptitle("特征降维（PCA）与近似最近邻索引（Faiss）效率-精度综合基准", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    out = _ensure_parent(save_path)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 07: Robustness Under Image Perturbations
# ---------------------------------------------------------------------------
def plot_robustness_comparison(robust_df: pd.DataFrame, save_path: str | Path) -> Path:
    """Generate fig07_robustness_comparison.png."""
    apply_publication_style()
    df = robust_df.copy()

    col_pert = _find_col(df, ["perturbation", "condition", "attack", "noise_type", "kind"])
    col_method = _find_col(df, ["method", "feature", "model", "name"])
    col_map = _find_col(df, ["mAP", "map", "mean_ap"])
    col_p10 = _find_col(df, ["P@10", "p@10", "precision@10"], required=False)

    pert_order_pref = ["clean", "original", "gaussian_noise", "gaussian_blur", "rotation_15", "contrast_shift"]
    raw_perts = list(dict.fromkeys(df[col_pert].astype(str).tolist()))
    perts = sorted(
        raw_perts,
        key=lambda p: pert_order_pref.index(p.lower()) if p.lower() in pert_order_pref else 99,
    )
    methods = list(dict.fromkeys(df[col_method].astype(str).tolist()))

    method_colors = ["#D97706", "#EA580C", "#92400E", "#2563EB", "#059669", "#7C3AED", "#DB2777"]
    piv_map = df.pivot_table(index=col_pert, columns=col_method, values=col_map, aggfunc="mean").reindex(
        index=perts, columns=methods
    )

    clean_key = next((p for p in perts if p.lower() in {"clean", "original"}), perts[0])
    non_clean = [p for p in perts if p != clean_key]

    fig, (ax_abs, ax_ret) = plt.subplots(1, 2, figsize=(14.6, 5.6), gridspec_kw={"width_ratios": [1.22, 1.0]})

    # Left: Absolute mAP across Clean + 4 Perturbations
    x = np.arange(len(perts))
    n_m = len(methods)
    w = 0.78 / max(1, n_m)
    for i, m in enumerate(methods):
        vals = piv_map[m].values.astype(float)
        offset = (i - (n_m - 1) / 2.0) * w
        ax_abs.bar(
            x + offset,
            vals,
            width=w * 0.92,
            color=method_colors[i % len(method_colors)],
            label=format_method_name(m, multiline=False),
            edgecolor="white",
            linewidth=0.5,
        )

    ax_abs.set_xticks(x)
    ax_abs.set_xticklabels([PERTURBATION_ZH.get(p.lower(), p) for p in perts], fontsize=9.5)
    ax_abs.set_ylabel("检索 mAP")
    ax_abs.set_ylim(0.0, min(1.22, float(np.nanmax(piv_map.values)) + 0.24))
    ax_abs.set_title("(a) 图像扰动前后各检索方案 mAP 绝对表现", fontsize=11.6, pad=10)
    ax_abs.legend(loc="upper right", ncol=3, fontsize=7.8, frameon=True)
    _clean_axes(ax_abs, grid_axis="y")

    # Right: Relative Retention Rate (use retention_map_pct directly when present)
    col_ret = _find_col(df, ["retention_map_pct", "map_retention_pct"], required=False)
    piv_ret = (
        df.pivot_table(index=col_pert, columns=col_method, values=col_ret, aggfunc="mean").reindex(
            index=perts, columns=methods
        )
        if col_ret
        else None
    )
    x2 = np.arange(len(non_clean))
    markers = ["o", "s", "^", "D", "P", "*", "v"]
    for i, m in enumerate(methods):
        if piv_ret is not None:
            ret_pcts = [float(piv_ret.loc[p, m]) for p in non_clean]
        else:
            base = float(piv_map.loc[clean_key, m])
            ret_pcts = [float(piv_map.loc[p, m]) / max(base, 1e-8) * 100.0 for p in non_clean]
        col = method_colors[i % len(method_colors)]
        ax_ret.plot(
            x2,
            ret_pcts,
            marker=markers[i % len(markers)],
            markersize=6.8,
            linewidth=2.2,
            color=col,
            label=f"{format_method_name(m, multiline=False)} (均值 {np.mean(ret_pcts):.1f}%)",
        )

    ax_ret.axhline(100.0, color="#64748B", linestyle=":", linewidth=1.2, label="原始基准 (100%)")
    ax_ret.set_xticks(x2)
    ax_ret.set_xticklabels([PERTURBATION_ZH.get(p.lower(), p) for p in non_clean], fontsize=9.5)
    ax_ret.set_ylabel("mAP 性能保持率 (%)")
    ax_ret.set_ylim(0.0, 114.0)
    ax_ret.set_title("(b) 扰动条件下 mAP 相对保持率（鲁棒性对比）", fontsize=11.6, pad=10)
    ax_ret.legend(loc="lower left", fontsize=8.0, frameon=True)
    _clean_axes(ax_ret, grid_axis="both")

    fig.suptitle("常见图像退化与几何扰动下的检索鲁棒性对比实验", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    out = _ensure_parent(save_path)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 08: Qualitative Retrieval Case Studies (Success / Failure / Fusion-Win)
# ---------------------------------------------------------------------------
def _extract_case_entries(case_obj: Mapping[str, Any]) -> tuple[int, int, str, dict[str, dict[str, Any]]]:
    """Normalize a case dict produced by 04_run_experiments.py into (query_idx, query_label, desc, methods_dict)."""
    q_idx = int(case_obj.get("query_idx", case_obj.get("query_index", case_obj.get("idx", 0))))
    q_label = int(case_obj.get("query_label", case_obj.get("true_label", case_obj.get("label", -1))))
    desc = str(case_obj.get("description", case_obj.get("note", case_obj.get("title", ""))))

    # Methods may sit under "methods" / "results" or directly as sub-dicts
    raw_methods = case_obj.get("methods", case_obj.get("results", {}))
    if not isinstance(raw_methods, dict) or not raw_methods:
        raw_methods = {
            k: v
            for k, v in case_obj.items()
            if isinstance(v, dict) and any(ak in v for ak in ("indices", "top_indices", "gallery_indices", "topk_indices"))
        }

    normalized: dict[str, dict[str, Any]] = {}
    for m_name, m_val in raw_methods.items():
        if not isinstance(m_val, dict):
            continue
        inds = m_val.get(
            "indices",
            m_val.get("top_indices", m_val.get("gallery_indices", m_val.get("topk_indices", []))),
        )
        scores = m_val.get("scores", m_val.get("similarities", m_val.get("distances", m_val.get("topk_scores", []))))
        labels = m_val.get("labels", m_val.get("top_labels", m_val.get("retrieved_labels", [])))
        normalized[str(m_name)] = {
            "indices": [int(i) for i in inds],
            "scores": [float(s) for s in scores],
            "labels": [int(lb) for lb in labels],
        }
    return q_idx, q_label, desc, normalized


def plot_retrieval_case_comparison(
    query_img: np.ndarray,
    query_label: int,
    method_results: Mapping[str, Mapping[str, Sequence[Any]]],
    gallery_images: np.ndarray,
    gallery_labels: np.ndarray,
    class_names: Sequence[str],
    title: str = "单次查询三方案检索结果可视化对比",
    top_k: int = 8,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Render a reusable single-query multi-method retrieval comparison grid (ideal for Notebook & Fig 08)."""
    apply_publication_style()
    methods = list(method_results.keys())
    n_rows = len(methods)

    fig = plt.figure(figsize=(14.2, 2.35 * n_rows + 0.9))
    gs = gridspec.GridSpec(n_rows, top_k + 1, width_ratios=[1.22] + [1.0] * top_k, wspace=0.14, hspace=0.42)

    q_name = format_class_label(class_names[query_label], bilingual=True) if 0 <= query_label < len(class_names) else "未知类别"
    q_up = _upscale_rgb(query_img, 128)

    for r_idx, m_name in enumerate(methods):
        res = method_results[m_name]
        inds = list(res["indices"])[:top_k]
        scores = list(res["scores"])[:top_k]
        hits = [int(gallery_labels[g_i]) == int(query_label) for g_i in inds]
        p_at_k = sum(hits) / max(1, len(hits))

        # Column 0: Query image (shown cleanly on first row or with method KPI badge on each row)
        ax_q = fig.add_subplot(gs[r_idx, 0])
        if r_idx == 0:
            ax_q.imshow(q_up)
            ax_q.set_title(f"查询图像 (Query)\n{q_name}", fontsize=9.2, fontweight="bold", color=PALETTE["query"], pad=5)
            for sp in ax_q.spines.values():
                sp.set_edgecolor(PALETTE["query"])
                sp.set_linewidth(2.8)
            ax_q.set_xlabel(f"{format_method_name(m_name, False)}\nP@{len(inds)}={p_at_k:.2f}", fontsize=8.4, fontweight="bold", color="#0F172A")
        else:
            ax_q.set_facecolor("#F8FAFC")
            ax_q.text(
                0.5,
                0.56,
                format_method_name(m_name, multiline=True),
                ha="center",
                va="center",
                fontsize=9.6,
                fontweight="bold",
                color="#0F172A",
                transform=ax_q.transAxes,
            )
            badge_col = PALETTE["hit"] if p_at_k >= 0.75 else ("#D97706" if p_at_k >= 0.5 else PALETTE["miss"])
            ax_q.text(
                0.5,
                0.20,
                f"P@{len(inds)} = {p_at_k:.2f} ({sum(hits)}/{len(inds)})",
                ha="center",
                va="center",
                fontsize=8.6,
                fontweight="bold",
                color="white",
                bbox={"boxstyle": "round,pad=0.3", "facecolor": badge_col, "edgecolor": "none"},
                transform=ax_q.transAxes,
            )
            for sp in ax_q.spines.values():
                sp.set_edgecolor("#CBD5E1")
                sp.set_linewidth(1.1)
        ax_q.set_xticks([])
        ax_q.set_yticks([])

        # Columns 1..top_k: Retrieved gallery images
        for k_idx, (g_i, sc, is_hit) in enumerate(zip(inds, scores, hits)):
            ax = fig.add_subplot(gs[r_idx, k_idx + 1])
            ax.imshow(_upscale_rgb(gallery_images[int(g_i)], 128))
            g_lbl = int(gallery_labels[int(g_i)])
            g_zh = CIFAR10_ZH.get(str(class_names[g_lbl]).lower(), str(class_names[g_lbl]))
            border_c = PALETTE["hit"] if is_hit else PALETTE["miss"]
            for sp in ax.spines.values():
                sp.set_edgecolor(border_c)
                sp.set_linewidth(2.5)
            ax.set_xticks([])
            ax.set_yticks([])

            # Corner hit/miss badge (pure Chinese glyphs, zero missing-glyph boxes)
            mark = "命中" if is_hit else "误检"
            ax.text(
                0.95,
                0.06,
                mark,
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=7.4,
                fontweight="bold",
                color="white",
                bbox={"boxstyle": "round,pad=0.16", "facecolor": border_c, "edgecolor": "none", "alpha": 0.92},
            )
            ax.set_xlabel(f"#{k_idx + 1} {g_zh}\nSim: {sc:.3f}", fontsize=8.0, color="#1E293B", labelpad=3)

    fig.suptitle(title, fontsize=12.6, fontweight="bold", y=0.995)
    if save_path is not None:
        out = _ensure_parent(save_path)
        fig.savefig(out, dpi=300, bbox_inches="tight")
    return fig


def _render_multi_case_figure(
    case_blocks: list[tuple[str, int, int, dict[str, dict[str, Any]]]],
    query_images: np.ndarray,
    gallery_images: np.ndarray,
    gallery_labels: np.ndarray,
    class_names: Sequence[str],
    suptitle: str,
    save_path: str | Path,
    top_k: int = 8,
) -> Path:
    """Render stacked retrieval case blocks into a single crisp high-DPI figure."""
    apply_publication_style()
    total_rows = sum(max(1, len(m_dict)) for _, _, _, m_dict in case_blocks)
    fig = plt.figure(figsize=(14.6, 1.78 * total_rows + 1.25))

    outer = gridspec.GridSpec(len(case_blocks), 1, hspace=0.40)
    for b_idx, (block_title, q_idx, q_label, m_dict) in enumerate(case_blocks):
        methods = list(m_dict.keys())
        n_m = len(methods)
        inner = gridspec.GridSpecFromSubplotSpec(
            n_m,
            top_k + 1,
            subplot_spec=outer[b_idx],
            width_ratios=[1.25] + [1.0] * top_k,
            wspace=0.13,
            hspace=0.38,
        )
        q_up = _upscale_rgb(query_images[q_idx], 128)
        q_cls_str = format_class_label(class_names[q_label], bilingual=True)

        for r_idx, m_name in enumerate(methods):
            res = m_dict[m_name]
            inds = res["indices"][:top_k]
            scores = res["scores"][:top_k]
            hits = [int(gallery_labels[g_i]) == int(q_label) for g_i in inds]
            p_at_k = sum(hits) / max(1, len(hits))

            ax_q = fig.add_subplot(inner[r_idx, 0])
            if r_idx == 0:
                ax_q.imshow(q_up)
                ax_q.set_title(
                    f"Query #{q_idx}\n{q_cls_str}",
                    fontsize=8.6,
                    fontweight="bold",
                    color=PALETTE["query"],
                    pad=4,
                )
                for sp in ax_q.spines.values():
                    sp.set_edgecolor(PALETTE["query"])
                    sp.set_linewidth(2.8)
                ax_q.set_xlabel(
                    f"{format_method_name(m_name, False)} | P@{len(inds)}={p_at_k:.2f}",
                    fontsize=7.7,
                    fontweight="bold",
                    color="#0F172A",
                    labelpad=3,
                )
            else:
                ax_q.set_facecolor("#F8FAFC")
                ax_q.text(
                    0.5,
                    0.58,
                    format_method_name(m_name, multiline=True),
                    ha="center",
                    va="center",
                    fontsize=8.8,
                    fontweight="bold",
                    color="#0F172A",
                    transform=ax_q.transAxes,
                )
                badge_col = PALETTE["hit"] if p_at_k >= 0.75 else ("#D97706" if p_at_k >= 0.5 else PALETTE["miss"])
                ax_q.text(
                    0.5,
                    0.20,
                    f"P@{len(inds)} = {p_at_k:.2f} ({sum(hits)}/{len(inds)})",
                    ha="center",
                    va="center",
                    fontsize=8.0,
                    fontweight="bold",
                    color="white",
                    bbox={"boxstyle": "round,pad=0.25", "facecolor": badge_col, "edgecolor": "none"},
                    transform=ax_q.transAxes,
                )
                for sp in ax_q.spines.values():
                    sp.set_edgecolor("#CBD5E1")
                    sp.set_linewidth(1.0)
            ax_q.set_xticks([])
            ax_q.set_yticks([])

            for k_idx, (g_i, sc, is_hit) in enumerate(zip(inds, scores, hits)):
                ax = fig.add_subplot(inner[r_idx, k_idx + 1])
                ax.imshow(_upscale_rgb(gallery_images[int(g_i)], 128))
                g_lbl = int(gallery_labels[int(g_i)])
                g_zh = CIFAR10_ZH.get(str(class_names[g_lbl]).lower(), str(class_names[g_lbl]))
                border_c = PALETTE["hit"] if is_hit else PALETTE["miss"]
                for sp in ax.spines.values():
                    sp.set_edgecolor(border_c)
                    sp.set_linewidth(2.4)
                ax.set_xticks([])
                ax.set_yticks([])

                if r_idx == 0 and k_idx == 3:
                    ax.set_title(block_title, fontsize=10.0, fontweight="bold", color="#0F172A", pad=8, loc="center")

                mark = "命中" if is_hit else "误检"
                ax.text(
                    0.95,
                    0.06,
                    mark,
                    transform=ax.transAxes,
                    ha="right",
                    va="bottom",
                    fontsize=7.2,
                    fontweight="bold",
                    color="white",
                    bbox={"boxstyle": "round,pad=0.15", "facecolor": border_c, "edgecolor": "none", "alpha": 0.92},
                )
                ax.set_xlabel(f"#{k_idx + 1} {g_zh} ({sc:.2f})", fontsize=7.6, color="#1E293B", labelpad=2.5)

    # Legend strip at bottom
    legend_handles = [
        patches.Patch(facecolor="white", edgecolor=PALETTE["query"], linewidth=2.5, label="查询图像 (Query)"),
        patches.Patch(facecolor="white", edgecolor=PALETTE["hit"], linewidth=2.5, label="绿框 [命中]：同类命中"),
        patches.Patch(facecolor="white", edgecolor=PALETTE["miss"], linewidth=2.5, label="红框 [误检]：异类误检"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=3, frameon=True, fontsize=9.2, bbox_to_anchor=(0.5, 0.005))
    fig.suptitle(suptitle, fontsize=13.5, fontweight="bold", y=0.992)

    out = _ensure_parent(save_path)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def _select_three_methods(m_dict: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Pick clean 3-way comparison order: Traditional -> CNN -> Fusion."""
    keys = list(m_dict.keys())
    trad = next((k for k in keys if any(t in k.lower() for t in ("trad", "color", "lbp"))), None)
    cnn = next((k for k in keys if "resnet50_ft" in k.lower() and "fusion" not in k.lower()), None)
    if cnn is None:
        cnn = next((k for k in keys if "resnet50" in k.lower() and "fusion" not in k.lower()), None)
    fusion = next((k for k in keys if "score_fusion" in k.lower()), None)
    if fusion is None:
        fusion = next((k for k in keys if "fusion" in k.lower()), None)

    picked = [k for k in [trad, cnn, fusion] if k is not None]
    if len(picked) < 2:
        picked = keys[:3]
    return {k: m_dict[k] for k in picked}


def plot_retrieval_cases_suite(
    case_studies_path: str | Path,
    dataset_path: str | Path,
    figures_dir: str | Path,
    top_k: int = 8,
) -> list[Path]:
    """Generate fig08_retrieval_cases.png, fig08a_success_cases.png, and fig08b_failure_and_fusion_cases.png."""
    with open(case_studies_path, "r", encoding="utf-8") as f:
        cases_raw = json.load(f)

    data = np.load(dataset_path, allow_pickle=True)
    gallery_images = data["gallery_images"]
    gallery_labels = data["gallery_labels"]
    query_images = data["query_images"]
    query_labels = data["query_labels"]
    class_names = [str(c) for c in data["class_names"]]

    # Flexible parsing for different dict/list structures from 04_run_experiments.py
    def _pull_list(keys: Sequence[str]) -> list[dict[str, Any]]:
        if isinstance(cases_raw, dict):
            for k in keys:
                if k in cases_raw and isinstance(cases_raw[k], list) and cases_raw[k]:
                    return cases_raw[k]
        return []

    success_list = _pull_list(["success_cases", "success", "clear_success"])
    cnn_win_list = _pull_list(["cnn_beats_trad", "cnn_over_trad", "trad_fail_cnn_win", "semantic_cases"])
    fusion_win_list = _pull_list(["fusion_wins", "fusion_beats_both", "fusion_win_cases", "fusion_win"])
    failure_list = _pull_list(["failure_cases", "failure", "hard_failures", "clear_failure"])

    # If flat list with a "category"/"type" field
    if isinstance(cases_raw, list):
        for item in cases_raw:
            cat = str(item.get("category", item.get("case_type", item.get("type", "")))).lower()
            if "fusion" in cat:
                fusion_win_list.append(item)
            elif "fail" in cat:
                failure_list.append(item)
            elif "cnn" in cat or "trad" in cat:
                cnn_win_list.append(item)
            else:
                success_list.append(item)

    def _to_block(item: dict[str, Any], prefix: str, single_method_pref: str | None = None) -> tuple[str, int, int, dict[str, dict[str, Any]]]:
        q_idx, q_lbl, desc, m_dict = _extract_case_entries(item)
        if q_lbl < 0:
            q_lbl = int(query_labels[q_idx])
        if single_method_pref and single_method_pref in m_dict:
            chosen = {single_method_pref: m_dict[single_method_pref]}
        else:
            chosen = _select_three_methods(m_dict)
        q_zh = format_class_label(class_names[q_lbl], bilingual=True)
        title = f"{prefix}：{q_zh}" + (f"（{desc}）" if desc and len(desc) <= 28 else "")
        return (title, q_idx, q_lbl, chosen)

    out_dir = Path(figures_dir)
    generated: list[Path] = []

    # 1. Combined fig08_retrieval_cases.png: 1 Fusion-Win + 1 CNN-beats-Trad/Success + 1 Failure (3 blocks)
    main_blocks = []
    if fusion_win_list:
        main_blocks.append(_to_block(fusion_win_list[0], "案例一【融合逆转单模态】"))
    elif success_list:
        main_blocks.append(_to_block(success_list[0], "案例一【典型成功检索】"))

    if cnn_win_list:
        main_blocks.append(_to_block(cnn_win_list[0], "案例二【语义检索：CNN/融合显著胜出传统特征】"))
    elif len(success_list) > 1:
        main_blocks.append(_to_block(success_list[1], "案例二【多方案成功检索对比】"))

    if failure_list:
        main_blocks.append(_to_block(failure_list[0], "案例三【典型失败与混淆案例分析】"))

    if main_blocks:
        generated.append(
            _render_multi_case_figure(
                main_blocks,
                query_images,
                gallery_images,
                gallery_labels,
                class_names,
                suptitle="典型检索结果可视化对比：传统特征 vs 深度 CNN vs 多特征融合（Top-8）",
                save_path=out_dir / "fig08_retrieval_cases.png",
                top_k=top_k,
            )
        )

    # 2. fig08a_success_cases.png: 2–3 clean success & CNN-win cases
    succ_blocks = []
    for idx, item in enumerate(success_list[:2]):
        succ_blocks.append(_to_block(item, f"成功案例 {idx + 1}"))
    if cnn_win_list:
        succ_blocks.append(_to_block(cnn_win_list[0], "语义超越案例（传统失效 → CNN/融合命中）"))
    if succ_blocks:
        generated.append(
            _render_multi_case_figure(
                succ_blocks[:3],
                query_images,
                gallery_images,
                gallery_labels,
                class_names,
                suptitle="典型成功检索案例与传统/CNN/融合方案对比（Top-8）",
                save_path=out_dir / "fig08a_success_cases.png",
                top_k=top_k,
            )
        )

    # 3. fig08b_failure_and_fusion_cases.png: Fusion-win + Failure cases
    ff_blocks = []
    for idx, item in enumerate(fusion_win_list[:2]):
        ff_blocks.append(_to_block(item, f"融合增益案例 {idx + 1}（融合优于单一传统与单一 CNN）"))
    for idx, item in enumerate(failure_list[:2]):
        ff_blocks.append(_to_block(item, f"典型失败案例 {idx + 1}（细粒度类间混淆）"))
    if ff_blocks:
        generated.append(
            _render_multi_case_figure(
                ff_blocks[:3],
                query_images,
                gallery_images,
                gallery_labels,
                class_names,
                suptitle="多特征融合增益案例与典型检索失败案例分析（Top-8）",
                save_path=out_dir / "fig08b_failure_and_fusion_cases.png",
                top_k=top_k,
            )
        )

    return generated


# ---------------------------------------------------------------------------
# Figure 09: RTX 5060 Fine-tuning Loss & Gallery-Val Accuracy Curves
# ---------------------------------------------------------------------------
def plot_finetune_curve(history_path: str | Path, save_path: str | Path) -> Path:
    """Generate fig09_finetune_curve.png from artifacts/models/resnet50_ft_history.json."""
    apply_publication_style()
    with open(history_path, "r", encoding="utf-8") as f:
        hist = json.load(f)

    # Normalize either {"epochs": [...], "train_loss": [...]} OR {"history": [{epoch, train_loss, ...}]} OR list[...]
    if isinstance(hist, dict) and "history" in hist and isinstance(hist["history"], list):
        records = hist["history"]
    elif isinstance(hist, list):
        records = hist
    else:
        records = None

    if records is not None:
        df = pd.DataFrame(records)
        epochs = df[_find_col(df, ["epoch", "ep"], required=False)].values if _find_col(df, ["epoch", "ep"], required=False) else np.arange(1, len(df) + 1)
        train_loss = df[_find_col(df, ["train_loss", "loss"])].astype(float).values
        val_loss = df[_find_col(df, ["val_loss", "valid_loss"], required=False)].astype(float).values if _find_col(df, ["val_loss", "valid_loss"], required=False) else None
        train_acc = df[_find_col(df, ["train_acc", "train_accuracy"])].astype(float).values
        val_acc = df[_find_col(df, ["val_acc", "val_accuracy", "valid_acc"])].astype(float).values
    else:
        train_loss = np.asarray(hist.get("train_loss", []), dtype=float)
        val_loss = np.asarray(hist["val_loss"], dtype=float) if "val_loss" in hist else None
        train_acc = np.asarray(hist.get("train_acc", hist.get("train_accuracy", [])), dtype=float)
        val_acc = np.asarray(hist.get("val_acc", hist.get("val_accuracy", [])), dtype=float)
        epochs = np.asarray(hist.get("epochs", list(range(1, len(train_loss) + 1))), dtype=int)

    # Convert accuracy to percentage if recorded in [0, 1]
    if len(train_acc) and np.max(train_acc) <= 1.05:
        train_acc = train_acc * 100.0
    if len(val_acc) and np.max(val_acc) <= 1.05:
        val_acc = val_acc * 100.0

    best_idx = int(np.argmax(val_acc))
    best_ep = int(epochs[best_idx])
    best_acc = float(val_acc[best_idx])

    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(13.6, 5.2))

    # Left: Loss curves
    ax_loss.plot(epochs, train_loss, marker="o", linewidth=2.2, color=PALETTE["cnn"], label="训练集 Loss (Gallery-Train)")
    if val_loss is not None and len(val_loss) == len(epochs):
        ax_loss.plot(epochs, val_loss, marker="s", linewidth=2.2, color=PALETTE["trad"], label="验证集 Loss (Gallery-Val)")
    ax_loss.axvline(best_ep, color="#94A3B8", linestyle="--", linewidth=1.2, label=f"最佳权重轮次 (Epoch {best_ep})")
    ax_loss.set_xlabel("训练轮次 (Epoch)")
    ax_loss.set_ylabel("交叉熵损失 (Cross-Entropy Loss)")
    ax_loss.set_title("(a) ResNet-50 微调训练与验证损失曲线", fontsize=11.6, pad=10)
    ax_loss.set_xticks(epochs)
    ax_loss.legend(loc="upper right", frameon=True)
    _clean_axes(ax_loss, grid_axis="both")

    # Right: Accuracy curves
    ax_acc.plot(epochs, train_acc, marker="o", linewidth=2.2, color=PALETTE["cnn"], label="训练集准确率 (Gallery-Train)")
    ax_acc.plot(epochs, val_acc, marker="s", linewidth=2.3, color=PALETTE["ft"], label="验证集准确率 (Gallery-Val)")
    ax_acc.axvline(best_ep, color="#94A3B8", linestyle="--", linewidth=1.2)
    ax_acc.scatter([best_ep], [best_acc], marker="*", s=220, color="#DC2626", edgecolor="white", linewidth=1.0, zorder=6)
    ax_acc.annotate(
        f"最佳验证准确率\nEpoch {best_ep}: {best_acc:.2f}%",
        xy=(best_ep, best_acc),
        xytext=(-65 if best_ep > epochs[len(epochs) // 2] else 14, -34),
        textcoords="offset points",
        fontsize=9.0,
        fontweight="bold",
        color="#B91C1C",
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "white", "edgecolor": "#DC2626", "alpha": 0.94},
        arrowprops={"arrowstyle": "->", "color": "#DC2626", "lw": 1.2},
    )
    ax_acc.set_xlabel("训练轮次 (Epoch)")
    ax_acc.set_ylabel("分类准确率 (%)")
    ax_acc.set_title("(b) ResNet-50 微调训练与验证准确率曲线", fontsize=11.6, pad=10)
    ax_acc.set_xticks(epochs)
    low_acc = max(0.0, min(float(np.min(train_acc)), float(np.min(val_acc))) - 5.0)
    ax_acc.set_ylim(low_acc, min(101.5, max(float(np.max(train_acc)), best_acc) + 4.5))
    ax_acc.legend(loc="lower right", frameon=True)
    _clean_axes(ax_acc, grid_axis="both")

    dev_str = str(hist.get("device", "GPU")) if isinstance(hist, dict) else "GPU"
    subtitle = f"基于 {dev_str} 迁移学习微调（严格仅在 Gallery 内部 90%/10% 划分训练与验证，零 Query 数据泄漏）"
    fig.suptitle(f"ResNet-50 领域微调训练收敛曲线\n{subtitle}", fontsize=12.4, fontweight="bold", y=1.04)
    fig.tight_layout()
    out = _ensure_parent(save_path)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out
