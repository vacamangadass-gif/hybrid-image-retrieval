"""Interactive Streamlit Web UI for the Hybrid Traditional + CNN Image Retrieval System."""

from __future__ import annotations

import base64
import io
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from img_retrieval.config import get_paths
from img_retrieval.data.preprocess import (
    add_gaussian_noise,
    adjust_contrast_brightness,
    affine_augment,
    gaussian_blur,
    resize_image,
    rgb_to_hsv,
)
from img_retrieval.retrieval.fusion import ScoreFusionRetriever, fuse_features
from img_retrieval.retrieval.metrics import Retriever
from img_retrieval.viz.plots import (
    CIFAR10_ZH,
    apply_publication_style,
    format_class_label,
    format_method_name,
)

# ---------------------------------------------------------------------------
# Page Configuration & Polished Custom Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="基于传统特征与 CNN 融合的图像检索系统",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .stApp {
        background-color: #F8FAFC;
        color: #0F172A;
    }
    .hero-banner {
        background: linear-gradient(125deg, #0F172A 0%, #1E3A8A 55%, #4C1D95 100%);
        color: #FFFFFF;
        padding: 1.35rem 1.8rem;
        border-radius: 14px;
        margin-bottom: 1.1rem;
        box-shadow: 0 10px 25px -8px rgba(15, 23, 42, 0.28);
    }
    .hero-title {
        font-size: 1.68rem;
        font-weight: 800;
        letter-spacing: -0.01em;
        margin: 0 0 0.35rem 0;
        color: #FFFFFF;
    }
    .hero-subtitle {
        font-size: 0.94rem;
        color: #CBD5E1;
        margin: 0 0 0.7rem 0;
    }
    .pill-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
    }
    .hero-pill {
        display: inline-block;
        padding: 0.22rem 0.72rem;
        border-radius: 999px;
        background: rgba(255, 255, 255, 0.14);
        border: 1px solid rgba(255, 255, 255, 0.22);
        font-size: 0.80rem;
        font-weight: 600;
        color: #F8FAFC;
    }
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 0.85rem 1.05rem;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.05);
    }
    .kpi-label {
        font-size: 0.78rem;
        font-weight: 600;
        color: #64748B;
        margin-bottom: 0.22rem;
    }
    .kpi-value {
        font-size: 1.42rem;
        font-weight: 800;
        color: #0F172A;
        line-height: 1.2;
    }
    .kpi-sub {
        font-size: 0.76rem;
        color: #475569;
        margin-top: 0.18rem;
    }
    .result-card {
        background: #FFFFFF;
        border-radius: 11px;
        padding: 0.55rem;
        margin-bottom: 0.7rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.06);
        text-align: center;
    }
    .result-card-hit {
        border: 2.2px solid #16A34A;
        border-top: 5px solid #16A34A;
    }
    .result-card-miss {
        border: 2.2px solid #DC2626;
        border-top: 5px solid #DC2626;
    }
    .result-card-neutral {
        border: 1.6px solid #CBD5E1;
        border-top: 4px solid #2563EB;
    }
    .result-card img {
        width: 100%;
        border-radius: 7px;
        display: block;
        margin-bottom: 0.42rem;
    }
    .result-meta {
        font-size: 0.82rem;
        font-weight: 700;
        color: #0F172A;
        line-height: 1.3;
    }
    .result-score {
        font-size: 0.76rem;
        color: #475569;
        margin-top: 0.15rem;
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }
    .badge-hit {
        display: inline-block;
        margin-top: 0.25rem;
        padding: 0.12rem 0.5rem;
        border-radius: 999px;
        background: #DCFCE7;
        color: #15803D;
        font-size: 0.72rem;
        font-weight: 700;
    }
    .badge-miss {
        display: inline-block;
        margin-top: 0.25rem;
        padding: 0.12rem 0.5rem;
        border-radius: 999px;
        background: #FEE2E2;
        color: #B91C1C;
        font-size: 0.72rem;
        font-weight: 700;
    }
    .badge-rank {
        display: inline-block;
        padding: 0.08rem 0.42rem;
        border-radius: 6px;
        background: #EFF6FF;
        color: #1D4ED8;
        font-size: 0.73rem;
        font-weight: 800;
        margin-right: 0.28rem;
    }
    .compare-header {
        background: #FFFFFF;
        border-left: 4.5px solid #2563EB;
        border-top: 1px solid #E2E8F0;
        border-right: 1px solid #E2E8F0;
        border-bottom: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 0.62rem 1rem;
        margin: 0.75rem 0 0.55rem 0;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    div[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E2E8F0;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Workspace Paths & Cached Resource Loaders
# ---------------------------------------------------------------------------
_PATHS = get_paths(create=False)
DATA_DIR = _PATHS.data_processed
FEATURES_DIR = _PATHS.artifacts_features
MODELS_DIR = _PATHS.artifacts_models
CODEBOOKS_DIR = _PATHS.artifacts_codebooks
PCA_DIR = _PATHS.artifacts_pca
METRICS_DIR = _PATHS.outputs_metrics
FIGURES_DIR = _PATHS.outputs_figures

FEATURE_OPTIONS: list[tuple[str, str]] = [
    ("score_fusion", "分数级融合 (Score-level Fusion)"),
    ("feature_fusion", "特征级融合 (Feature-level Fusion)"),
    ("resnet50_ft", "ResNet-50 领域微调深度特征 (GPU)"),
    ("resnet50_ft_pca256", "ResNet-50 微调 + PCA-256"),
    ("resnet50", "ResNet-50 预训练特征 (2048D)"),
    ("resnet50_pca256", "ResNet-50 预训练 + PCA-256"),
    ("resnet18", "ResNet-18 预训练特征 (512D)"),
    ("trad_combined", "传统综合特征 (颜色+LBP+ORB)"),
    ("color_hist", "颜色直方图 (HSV+RGB)"),
    ("lbp", "LBP 多尺度纹理特征"),
    ("orb_bovw", "ORB + BoVW 局部视觉词袋"),
]


@st.cache_resource(show_spinner="正在加载图像数据集...")
def load_dataset() -> dict[str, Any] | None:
    npz_path = DATA_DIR / "dataset.npz"
    if not npz_path.exists():
        return None
    data = np.load(npz_path, allow_pickle=True)
    cleaning = {}
    clean_path = DATA_DIR / "cleaning_report.json"
    if clean_path.exists():
        with open(clean_path, "r", encoding="utf-8") as f:
            cleaning = json.load(f)
    return {
        "gallery_images": data["gallery_images"],
        "gallery_labels": data["gallery_labels"],
        "gallery_ids": data["gallery_ids"],
        "query_images": data["query_images"],
        "query_labels": data["query_labels"],
        "query_ids": data["query_ids"],
        "class_names": [str(c) for c in data["class_names"]],
        "cleaning": cleaning,
    }


@st.cache_resource(show_spinner=False)
def load_feature_bank(name: str) -> dict[str, Any] | None:
    path = FEATURES_DIR / f"{name}.npz"
    if not path.exists():
        return None
    d = np.load(path, allow_pickle=True)
    meta_raw = d["meta"].item() if "meta" in d and d["meta"].ndim == 0 else (d["meta"] if "meta" in d else "{}")
    meta = json.loads(meta_raw) if isinstance(meta_raw, (str, bytes)) else {}
    return {
        "gallery": np.asarray(d["gallery_features"], dtype=np.float32),
        "query": np.asarray(d["query_features"], dtype=np.float32),
        "meta": meta,
    }


@st.cache_resource(show_spinner=False)
def get_available_features() -> list[str]:
    if not FEATURES_DIR.exists():
        return []
    return sorted(p.stem for p in FEATURES_DIR.glob("*.npz"))


@st.cache_resource(show_spinner=False)
def get_deep_extractor(model_name: str) -> Any:
    """Lazy-load DeepFeatureExtractor for custom uploaded images."""
    from img_retrieval.features.deep import DeepFeatureExtractor

    is_ft = "ft" in model_name
    weights_path = MODELS_DIR / "resnet50_ft.pt" if is_ft else None
    pca_path = None
    if "pca256" in model_name or "pca128" in model_name:
        cand = PCA_DIR / f"{model_name}.joblib"
        if cand.exists():
            pca_path = cand

    base_arch = "resnet18" if "resnet18" in model_name else ("resnet50_ft" if is_ft else "resnet50")
    return DeepFeatureExtractor(
        model_name=base_arch,
        weights_path=weights_path if weights_path and weights_path.exists() else None,
        pca_path=pca_path,
        device="auto",
    )


def extract_uploaded_feature(img_rgb: np.ndarray, feat_name: str) -> np.ndarray:
    """Extract a single L2-normalized feature vector for an arbitrary uploaded image."""
    if feat_name in {"color_hist", "lbp", "orb_bovw", "trad_combined"}:
        from img_retrieval.features.traditional import extract_single_traditional

        cb_path = CODEBOOKS_DIR / "orb_bovw.joblib"
        vec = extract_single_traditional(
            img_rgb,
            method=feat_name,
            codebook_path=cb_path if cb_path.exists() else None,
        )
        return np.asarray(vec, dtype=np.float32).reshape(-1)
    extractor = get_deep_extractor(feat_name)
    vec = extractor.extract_single(img_rgb)
    return np.asarray(vec, dtype=np.float32).reshape(-1)


@st.cache_resource(show_spinner=False)
def build_cached_retriever(feat_key: str, metric: str, backend: str, alpha: float = 0.7, trad_name: str = "trad_combined", cnn_name: str = "resnet50_ft") -> Retriever:
    """Build and cache a Retriever for snappy <50ms UI search."""
    if feat_key == "feature_fusion":
        g_trad = load_feature_bank(trad_name)["gallery"]
        g_cnn = load_feature_bank(cnn_name)["gallery"]
        gallery = fuse_features(g_trad, g_cnn, alpha=alpha, weighted=True)
    else:
        gallery = load_feature_bank(feat_key)["gallery"]

    eff_backend = "brute_force" if (metric == "manhattan" and backend != "brute_force") else backend
    return Retriever(gallery, metric=metric, backend=eff_backend)


@st.cache_resource(show_spinner=False)
def build_cached_score_fusion_retriever(trad_name: str, cnn_name: str, metric: str = "cosine") -> ScoreFusionRetriever:
    """Build and cache a ScoreFusionRetriever with pre-normalized gallery matrices."""
    g_trad = load_feature_bank(trad_name)["gallery"]
    g_cnn = load_feature_bank(cnn_name)["gallery"]
    return ScoreFusionRetriever(g_trad, g_cnn, metric_trad=metric, metric_cnn=metric)


def _run_retriever_search(retriever: Retriever, q_vec: np.ndarray, top_k: int) -> tuple[np.ndarray, np.ndarray, float]:
    q_1d = np.asarray(q_vec, dtype=np.float32).reshape(-1)
    inds, scores, elapsed = retriever.search(q_1d, top_k=top_k)
    return np.asarray(inds, dtype=int), np.asarray(scores, dtype=float), float(elapsed)


def run_single_search(
    mode: str,
    query_idx: int | None,
    uploaded_rgb: np.ndarray | None,
    metric: str,
    backend: str,
    top_k: int,
    alpha: float,
    trad_branch: str,
    cnn_branch: str,
) -> tuple[np.ndarray, np.ndarray, float, str]:
    """Execute single-query retrieval across any traditional, CNN, or fusion mode."""
    score_label = "余弦相似度" if metric == "cosine" else ("欧氏距离" if metric == "euclidean" else "曼哈顿距离")

    if mode == "score_fusion":
        bank_t = load_feature_bank(trad_branch)
        bank_c = load_feature_bank(cnn_branch)
        if uploaded_rgb is not None:
            q_trad = extract_uploaded_feature(uploaded_rgb, trad_branch)
            q_cnn = extract_uploaded_feature(uploaded_rgb, cnn_branch)
        else:
            q_trad = bank_t["query"][query_idx]
            q_cnn = bank_c["query"][query_idx]

        sf_ret = build_cached_score_fusion_retriever(trad_branch, cnn_branch, metric=metric)
        inds, scores, elapsed = sf_ret.search(q_trad, q_cnn, alpha=alpha, top_k=top_k)
        return np.asarray(inds, dtype=int), np.asarray(scores, dtype=float), float(elapsed), "融合相似度"

    if mode == "feature_fusion":
        bank_t = load_feature_bank(trad_branch)
        bank_c = load_feature_bank(cnn_branch)
        if uploaded_rgb is not None:
            q_t = extract_uploaded_feature(uploaded_rgb, trad_branch)
            q_c = extract_uploaded_feature(uploaded_rgb, cnn_branch)
        else:
            q_t = bank_t["query"][query_idx]
            q_c = bank_c["query"][query_idx]
        q_vec = fuse_features(q_t, q_c, alpha=alpha, weighted=True)
        retriever = build_cached_retriever("feature_fusion", metric, backend, alpha=round(alpha, 2), trad_name=trad_branch, cnn_name=cnn_branch)
        inds, scores, elapsed = _run_retriever_search(retriever, q_vec, top_k)
        return inds, scores, elapsed, score_label

    # Standalone feature
    bank = load_feature_bank(mode)
    if uploaded_rgb is not None:
        q_vec = extract_uploaded_feature(uploaded_rgb, mode)
    else:
        q_vec = bank["query"][query_idx]
    retriever = build_cached_retriever(mode, metric, backend)
    inds, scores, elapsed = _run_retriever_search(retriever, q_vec, top_k)
    return inds, scores, elapsed, score_label


# ---------------------------------------------------------------------------
# Rendering Helpers
# ---------------------------------------------------------------------------
def _img_to_b64(img_rgb: np.ndarray, size: int = 160) -> str:
    up = cv2.resize(np.asarray(img_rgb, dtype=np.uint8), (size, size), interpolation=cv2.INTER_CUBIC)
    pil_im = Image.fromarray(up)
    buf = io.BytesIO()
    pil_im.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def render_kpi_card(col: Any, label: str, value: str, sub: str = "") -> None:
    col.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_result_grid(
    indices: np.ndarray,
    scores: np.ndarray,
    score_label: str,
    gallery_images: np.ndarray,
    gallery_labels: np.ndarray,
    class_names: list[str],
    gt_label: int | None,
    cols_per_row: int = 5,
) -> None:
    """Render Top-K retrieved gallery cards with green/red hit indicators."""
    n = len(indices)
    for start in range(0, n, cols_per_row):
        cols = st.columns(cols_per_row, gap="small")
        for c_i in range(cols_per_row):
            idx_pos = start + c_i
            if idx_pos >= n:
                break
            g_idx = int(indices[idx_pos])
            sc = float(scores[idx_pos])
            g_lbl = int(gallery_labels[g_idx])
            cls_disp = format_class_label(class_names[g_lbl], bilingual=True)
            b64 = _img_to_b64(gallery_images[g_idx], size=156)

            if gt_label is not None:
                is_hit = g_lbl == gt_label
                card_cls = "result-card result-card-hit" if is_hit else "result-card result-card-miss"
                badge = '<span class="badge-hit">✓ 同类命中</span>' if is_hit else '<span class="badge-miss">✗ 异类误差</span>'
            else:
                card_cls = "result-card result-card-neutral"
                badge = ""

            cols[c_i].markdown(
                f"""
                <div class="{card_cls}">
                    <img src="data:image/png;base64,{b64}" alt="Top-{idx_pos + 1}"/>
                    <div class="result-meta"><span class="badge-rank">#{idx_pos + 1}</span>{cls_disp}</div>
                    <div class="result-score">{score_label}: {sc:.4f}</div>
                    {badge}
                </div>
                """,
                unsafe_allow_html=True,
            )


def load_summary_json() -> dict[str, Any]:
    path = METRICS_DIR / "summary_results.json"
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


# ---------------------------------------------------------------------------
# Main Application Entry
# ---------------------------------------------------------------------------
def main() -> None:
    dataset = load_dataset()
    avail_feats = get_available_features()
    summary = load_summary_json()

    # Hero Header Banner
    ft_dev = "GPU"
    ft_hist_p = MODELS_DIR / "resnet50_ft_history.json"
    if ft_hist_p.exists():
        try:
            ft_dev = str(json.loads(ft_hist_p.read_text(encoding="utf-8")).get("device", "GPU"))
        except Exception:
            pass
    if dataset is not None:
        n_gal = len(dataset["gallery_labels"])
        n_qry = len(dataset["query_labels"])
        n_cls = len(dataset["class_names"])
        pill_html = (
            f'<span class="hero-pill">图像库 Gallery: {n_gal:,} 张</span>'
            f'<span class="hero-pill">查询集 Query: {n_qry:,} 张</span>'
            f'<span class="hero-pill">CIFAR-10 {n_cls} 类别</span>'
            f'<span class="hero-pill">已加载特征库: {len(avail_feats)} 组</span>'
            f'<span class="hero-pill">{ft_dev} 微调 + Faiss 索引</span>'
        )
    else:
        pill_html = '<span class="hero-pill">等待数据与特征产物生成...</span>'

    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-title">🔍 基于传统特征与卷积神经网络融合的图像检索系统</div>
            <div class="hero-subtitle">智能信息处理课程设计 · 多模态视觉特征提取 · 特征级/分数级融合 · Faiss 近似最近邻加速</div>
            <div class="pill-row">{pill_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Sidebar Configuration
    with st.sidebar:
        st.markdown("### ⚙️ 检索引擎参数配置")

        valid_modes = [
            (k, lbl)
            for k, lbl in FEATURE_OPTIONS
            if k in {"score_fusion", "feature_fusion"} or k in avail_feats
        ]
        if not valid_modes:
            valid_modes = FEATURE_OPTIONS

        mode_keys = [k for k, _ in valid_modes]
        mode_labels = {k: lbl for k, lbl in valid_modes}
        selected_mode = st.selectbox(
            "特征 / 融合方案",
            options=mode_keys,
            format_func=lambda k: mode_labels[k],
            index=0,
        )

        # Fusion sub-options
        trad_cands = [k for k in ["trad_combined", "color_hist", "lbp", "orb_bovw"] if k in avail_feats] or ["trad_combined"]
        cnn_cands = [k for k in ["resnet50_ft", "resnet50", "resnet50_pca256", "resnet18"] if k in avail_feats] or ["resnet50"]

        trad_branch = trad_cands[0]
        cnn_branch = cnn_cands[0]
        alpha = 0.70

        if selected_mode in {"score_fusion", "feature_fusion"}:
            st.markdown("#### 🔗 融合子配置")
            cnn_branch = st.selectbox(
                "CNN 深度分支",
                options=cnn_cands,
                format_func=lambda k: format_method_name(k, multiline=False),
                index=0,
            )
            trad_branch = st.selectbox(
                "传统特征分支",
                options=trad_cands,
                format_func=lambda k: format_method_name(k, multiline=False),
                index=0,
            )
            alpha = st.slider(
                "融合权重 α（CNN 占比）",
                min_value=0.0,
                max_value=1.0,
                value=0.70,
                step=0.05,
                help="α=0 表示纯传统特征，α=1 表示纯 CNN 深度特征；权重越大越侧重语义特征。",
            )
            st.caption(f"当前配比：CNN **{alpha:.0%}** + 传统特征 **{1 - alpha:.0%}**")

        metric = st.selectbox(
            "相似度 / 距离度量",
            options=["cosine", "euclidean", "manhattan"],
            format_func=lambda m: {"cosine": "余弦相似度 (Cosine)", "euclidean": "欧氏距离 (Euclidean)", "manhattan": "曼哈顿距离 (Manhattan)"}[m],
            index=0,
        )
        if selected_mode == "score_fusion":
            st.caption("注：分数级融合自动将距离映射为 [0,1] 归一化相似度后加权合并。")

        backend = st.selectbox(
            "索引加速后端",
            options=["brute_force", "faiss_flat", "faiss_hnsw"],
            format_func=lambda b: {"brute_force": "暴力精确检索 (NumPy)", "faiss_flat": "Faiss FlatIP 精确索引", "faiss_hnsw": "Faiss HNSW 图近似索引"}[b],
            index=1,
            disabled=(selected_mode == "score_fusion" or metric == "manhattan"),
        )

        top_k = st.slider("返回 Top-K 数量", min_value=1, max_value=20, value=10, step=1)

        st.divider()
        compare_mode = st.toggle(
            "⚖️ 开启三方案同屏对比",
            value=False,
            help="在同一张查询图像上同步展示【传统特征】vs【CNN 深度特征】vs【多特征融合】的 Top-K 检索差异。",
        )
        if compare_mode:
            st.caption(f"对比组合：{format_method_name(trad_branch, False)} vs {format_method_name(cnn_branch, False)} vs 分数级融合 (α={alpha:.2f})")

    # Three Main Functional Tabs
    tab_search, tab_aug, tab_dashboard = st.tabs(
        ["🔍 以图搜图检索演示", "🧪 预处理与数据增强实验室", "📊 定量实验分析看板"]
    )

    # =========================================================================
    # TAB 1: Image Retrieval Demo
    # =========================================================================
    with tab_search:
        if dataset is None or not avail_feats:
            st.warning(
                "尚未检测到 `data/processed/dataset.npz` 或 `artifacts/features/*.npz`。请先运行数据准备与特征提取脚本。"
            )
        else:
            gallery_images = dataset["gallery_images"]
            gallery_labels = dataset["gallery_labels"]
            query_images = dataset["query_images"]
            query_labels = dataset["query_labels"]
            class_names = dataset["class_names"]

            # Query Source Selection Row
            src_col, ctrl_col = st.columns([1.2, 2.8], gap="large")
            with src_col:
                query_source = st.radio(
                    "查询图像来源",
                    options=["dataset", "upload"],
                    format_func=lambda s: "📂 从查询集 (Query) 选取" if s == "dataset" else "📤 上传本地自定义图像",
                    horizontal=False,
                )

            query_idx: int | None = None
            uploaded_rgb: np.ndarray | None = None
            gt_label: int | None = None
            preview_img: np.ndarray | None = None

            with ctrl_col:
                if query_source == "dataset":
                    c1, c2, c3 = st.columns([1.3, 1.3, 0.9], gap="small")
                    class_filter_opts = ["all"] + list(range(len(class_names)))
                    chosen_cls = c1.selectbox(
                        "按类别筛选",
                        options=class_filter_opts,
                        format_func=lambda v: "全部 10 个类别" if v == "all" else format_class_label(class_names[v], bilingual=True),
                    )
                    if chosen_cls == "all":
                        valid_q_indices = np.arange(len(query_labels))
                    else:
                        valid_q_indices = np.where(query_labels == chosen_cls)[0]

                    if "selected_query_idx" not in st.session_state or st.session_state["selected_query_idx"] not in set(valid_q_indices.tolist()):
                        # Default to a clear representative sample (first interesting case if available)
                        default_q = int(valid_q_indices[0])
                        cases_file = METRICS_DIR / "case_studies.json"
                        if chosen_cls == "all" and cases_file.exists():
                            try:
                                with open(cases_file, "r", encoding="utf-8") as cf:
                                    cs = json.load(cf)
                                for k in ("fusion_wins", "fusion_beats_both", "success_cases", "success"):
                                    if isinstance(cs, dict) and cs.get(k):
                                        cand_q = int(cs[k][0].get("query_idx", cs[k][0].get("query_index", default_q)))
                                        if 0 <= cand_q < len(query_labels):
                                            default_q = cand_q
                                            break
                            except Exception:
                                pass
                        st.session_state["selected_query_idx"] = default_q

                    with c3:
                        st.markdown("<div style='height:1.72rem'></div>", unsafe_allow_html=True)
                        if st.button("🎲 随机抽取", width="stretch"):
                            st.session_state["selected_query_idx"] = int(random.choice(valid_q_indices.tolist()))

                    cur_pos = int(np.where(valid_q_indices == st.session_state["selected_query_idx"])[0][0])
                    query_idx = int(
                        c2.selectbox(
                            "查询图像索引 (Query ID)",
                            options=valid_q_indices.tolist(),
                            index=cur_pos,
                            format_func=lambda idx: f"Query #{idx} · {CIFAR10_ZH.get(class_names[int(query_labels[idx])], class_names[int(query_labels[idx])])}",
                        )
                    )
                    st.session_state["selected_query_idx"] = query_idx
                    gt_label = int(query_labels[query_idx])
                    preview_img = query_images[query_idx]
                else:
                    up_file = st.file_uploader("上传 PNG / JPG 图像进行实时以图搜图", type=["png", "jpg", "jpeg", "webp"])
                    if up_file is not None:
                        pil_img = Image.open(up_file).convert("RGB")
                        uploaded_rgb = np.array(pil_img, dtype=np.uint8)
                        preview_img = uploaded_rgb
                    else:
                        st.info("请上传一张本地图片（支持 PNG/JPG/WEBP），系统将自动实时提取传统与深度特征并检索最相似图像。")

            action_triggered = st.button("🚀 开始检索", type="primary", width="content")
            if action_triggered:
                st.session_state["has_searched"] = True

            # Auto-render immediately for dataset queries so UI is alive on load, and on upload when image is provided
            if preview_img is not None:
                st.divider()

                # Query Preview Card + HSV Visualization + Execution
                q_col, hsv_col, kpi_col = st.columns([1.05, 1.45, 2.5], gap="medium")
                up_128 = cv2.resize(preview_img, (128, 128), interpolation=cv2.INTER_CUBIC)
                hsv_128 = cv2.cvtColor(up_128, cv2.COLOR_RGB2HSV)

                with q_col:
                    st.markdown("##### 🎯 查询图像 (Query)")
                    st.image(up_128, width=156)
                    if gt_label is not None:
                        st.markdown(f"**真实标签**：`{format_class_label(class_names[gt_label], bilingual=True)}`")
                    else:
                        st.markdown("**来源**：`用户自定义上传图像`")

                with hsv_col:
                    st.markdown("##### 🎨 HSV 颜色空间分解")
                    hc1, hc2, hc3 = st.columns(3, gap="small")
                    h_rgb = cv2.cvtColor(cv2.applyColorMap((hsv_128[:, :, 0].astype(np.float32) * (255.0 / 179.0)).astype(np.uint8), cv2.COLORMAP_HSV), cv2.COLOR_BGR2RGB)
                    hc1.image(h_rgb, caption="H 色相", width="stretch")
                    hc2.image(hsv_128[:, :, 1], caption="S 饱和度", width="stretch")
                    hc3.image(hsv_128[:, :, 2], caption="V 明度", width="stretch")

                # Execute primary retrieval
                with st.spinner("正在执行特征检索..."):
                    inds, scores, elapsed_ms, sc_label = run_single_search(
                        mode=selected_mode,
                        query_idx=query_idx,
                        uploaded_rgb=uploaded_rgb,
                        metric=metric,
                        backend=backend,
                        top_k=top_k,
                        alpha=alpha,
                        trad_branch=trad_branch,
                        cnn_branch=cnn_branch,
                    )

                with kpi_col:
                    st.markdown("##### 📈 当前检索实时指标")
                    m1, m2 = st.columns(2, gap="small")
                    m3, m4 = st.columns(2, gap="small")
                    render_kpi_card(m1, "查询响应延迟", f"{elapsed_ms:.2f} ms", f"引擎: {backend} · {metric}")
                    if gt_label is not None:
                        hits = int(np.sum(gallery_labels[inds] == gt_label))
                        p_at_k = hits / max(1, len(inds))
                        render_kpi_card(m2, f"当前 Query Precision@{top_k}", f"{p_at_k:.1%}", f"同类命中 {hits} / {len(inds)} 张")
                        top1_hit = "✓ 命中" if int(gallery_labels[inds[0]]) == gt_label else "✗ 未命中"
                        render_kpi_card(m3, "Top-1 匹配状态", top1_hit, format_class_label(class_names[int(gallery_labels[inds[0]])], True))
                    else:
                        render_kpi_card(m2, f"Top-1 预测类别", format_class_label(class_names[int(gallery_labels[inds[0]])], True), "基于最相似库内样本")
                        # Majority vote among Top-K
                        vals, cnts = np.unique(gallery_labels[inds], return_counts=True)
                        maj_lbl = int(vals[int(np.argmax(cnts))])
                        render_kpi_card(m3, f"Top-{top_k} 多数投票类别", format_class_label(class_names[maj_lbl], True), f"占比 {int(cnts.max())}/{len(inds)}")
                    render_kpi_card(m4, f"Top-1 {sc_label}", f"{float(scores[0]):.4f}", f"方案: {format_method_name(selected_mode, False)}")

                st.markdown("---")

                if not compare_mode:
                    st.markdown(f"#### 🖼️ Top-{top_k} 最相似检索结果 · `{mode_labels.get(selected_mode, selected_mode)}`")
                    render_result_grid(
                        indices=inds,
                        scores=scores,
                        score_label=sc_label,
                        gallery_images=gallery_images,
                        gallery_labels=gallery_labels,
                        class_names=class_names,
                        gt_label=gt_label,
                        cols_per_row=5,
                    )
                else:
                    st.markdown(f"#### ⚖️ 三方案同屏检索对比（Top-{min(top_k, 10)}）")
                    cmp_k = min(top_k, 10)
                    plans = [
                        ("① 传统综合特征", trad_branch, "#D97706"),
                        ("② 深度 CNN 特征", cnn_branch, "#2563EB"),
                        (f"③ 多特征融合 (分数级 α={alpha:.2f})", "score_fusion", "#7C3AED"),
                    ]
                    for title_prefix, p_mode, accent in plans:
                        c_inds, c_scores, c_ms, c_slbl = run_single_search(
                            mode=p_mode,
                            query_idx=query_idx,
                            uploaded_rgb=uploaded_rgb,
                            metric="cosine",
                            backend="brute_force" if p_mode == "score_fusion" else backend,
                            top_k=cmp_k,
                            alpha=alpha,
                            trad_branch=trad_branch,
                            cnn_branch=cnn_branch,
                        )
                        if gt_label is not None:
                            c_hits = int(np.sum(gallery_labels[c_inds] == gt_label))
                            right_stat = f"Precision@{cmp_k}: <b>{c_hits / cmp_k:.1%}</b> ({c_hits}/{cmp_k}) &nbsp;|&nbsp; 延迟: <b>{c_ms:.2f} ms</b>"
                        else:
                            right_stat = f"Top-1 相似度: <b>{float(c_scores[0]):.4f}</b> &nbsp;|&nbsp; 延迟: <b>{c_ms:.2f} ms</b>"

                        st.markdown(
                            f"""
                            <div class="compare-header" style="border-left-color:{accent};">
                                <div style="font-weight:800;font-size:0.98rem;color:#0F172A;">{title_prefix} · <code>{p_mode}</code></div>
                                <div style="font-size:0.86rem;color:#334155;">{right_stat}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        render_result_grid(
                            indices=c_inds,
                            scores=c_scores,
                            score_label=c_slbl,
                            gallery_images=gallery_images,
                            gallery_labels=gallery_labels,
                            class_names=class_names,
                            gt_label=gt_label,
                            cols_per_row=5,
                        )

    # =========================================================================
    # TAB 2: Preprocessing & Data Augmentation Lab (Task 1)
    # =========================================================================
    with tab_aug:
        st.markdown("#### 🧪 图像预处理、色彩空间转换与数据增强交互实验室（任务 1）")
        st.caption("直观体验尺寸归一化、RGB/HSV 颜色空间分解，以及几何增强与像素级增强对图像特征分布的影响。")

        if dataset is None:
            st.warning("请先生成 `data/processed/dataset.npz`。")
        else:
            lab_c1, lab_c2 = st.columns([1.2, 2.8], gap="large")
            with lab_c1:
                lab_src = st.radio("样本来源", ["query", "upload"], format_func=lambda x: "查询集样本" if x == "query" else "上传图片", horizontal=True)
                if lab_src == "query":
                    lab_idx = st.number_input("查询样本编号", min_value=0, max_value=len(dataset["query_images"]) - 1, value=12, step=1)
                    base_img = dataset["query_images"][int(lab_idx)]
                    base_caption = f"Query #{int(lab_idx)} · {format_class_label(dataset['class_names'][int(dataset['query_labels'][int(lab_idx)])], True)}"
                else:
                    lab_up = st.file_uploader("上传实验图像", type=["png", "jpg", "jpeg"], key="lab_uploader")
                    if lab_up is not None:
                        base_img = np.array(Image.open(lab_up).convert("RGB"), dtype=np.uint8)
                        base_caption = "自定义上传图像"
                    else:
                        base_img = dataset["query_images"][0]
                        base_caption = "默认示例图像"

                st.markdown("##### 🎛️ 增强超参数调节")
                target_size = st.select_slider("尺寸归一化分辨率", options=[32, 64, 128, 224], value=128)
                rot_angle = st.slider("仿射旋转角度 (°)", min_value=-45, max_value=45, value=15, step=5)
                do_flip = st.checkbox("水平翻转 (Horizontal Flip)", value=True)
                scale_factor = st.slider("中心缩放倍数 (Scale)", min_value=0.80, max_value=1.50, value=1.20, step=0.05)
                noise_std = st.slider("高斯噪声标准差 (σ)", min_value=0.0, max_value=35.0, value=16.0, step=2.0)
                blur_k = st.select_slider("高斯模糊核大小 (ksize)", options=[1, 3, 5, 7, 9], value=5)
                contrast_gain = st.slider("对比度拉伸/缩放因子", min_value=0.60, max_value=1.80, value=1.35, step=0.05)

            with lab_c2:
                resized = resize_image(base_img, size=target_size)
                geo_img = affine_augment(
                    resized, angle=float(rot_angle), scale=float(scale_factor), flip_h=do_flip
                )

                pix_img = adjust_contrast_brightness(resized, alpha=float(contrast_gain), beta=0.0)
                if noise_std > 0:
                    pix_img = add_gaussian_noise(pix_img, sigma=float(noise_std), seed=42)
                if blur_k > 1:
                    pix_img = gaussian_blur(pix_img, ksize=int(blur_k), sigma=max(0.8, blur_k / 3.0))

                hsv = rgb_to_hsv(resized)
                zeros = np.zeros_like(resized[:, :, 0])
                r_ch = np.stack([resized[:, :, 0], zeros, zeros], axis=-1)
                g_ch = np.stack([zeros, resized[:, :, 1], zeros], axis=-1)
                b_ch = np.stack([zeros, zeros, resized[:, :, 2]], axis=-1)

                r1 = st.columns(4, gap="small")
                r1[0].image(resized, caption=f"归一化 RGB ({target_size}×{target_size})\n{base_caption}", width="stretch")
                r1[1].image(r_ch, caption="R 通道", width="stretch")
                r1[2].image(g_ch, caption="G 通道", width="stretch")
                r1[3].image(b_ch, caption="B 通道", width="stretch")

                r2 = st.columns(4, gap="small")
                h_vis = cv2.cvtColor(cv2.applyColorMap((hsv[:, :, 0].astype(np.float32) * (255.0 / 179.0)).astype(np.uint8), cv2.COLORMAP_HSV), cv2.COLOR_BGR2RGB)
                r2[0].image(h_vis, caption="HSV · H 色相", width="stretch")
                r2[1].image(hsv[:, :, 1], caption="HSV · S 饱和度", width="stretch")
                r2[2].image(geo_img, caption=f"几何增强 (旋{rot_angle}°/缩{scale_factor}×)", width="stretch")
                r2[3].image(pix_img, caption=f"像素增强 (噪σ={noise_std:.0f}/糊k={blur_k})", width="stretch")

                # Live Histogram Comparison
                apply_publication_style()
                fig_h, (ax_rgb, ax_hsv) = plt.subplots(1, 2, figsize=(10.5, 3.0))
                for ch_i, (col, lbl) in enumerate([("#DC2626", "R"), ("#16A34A", "G"), ("#2563EB", "B")]):
                    hist_orig = cv2.calcHist([resized], [ch_i], None, [32], [0, 256]).ravel()
                    hist_pix = cv2.calcHist([pix_img], [ch_i], None, [32], [0, 256]).ravel()
                    ax_rgb.plot(hist_orig / max(hist_orig.sum(), 1e-6), color=col, linewidth=1.8, label=f"原图 {lbl}")
                    ax_rgb.plot(hist_pix / max(hist_pix.sum(), 1e-6), color=col, linewidth=1.3, linestyle="--", alpha=0.75, label=f"增强 {lbl}")
                ax_rgb.set_title("RGB 通道归一化直方图对比", fontsize=10.5)
                ax_rgb.set_xlabel("Bin (0~31)")
                ax_rgb.set_ylabel("归一化频率")
                ax_rgb.legend(ncol=3, fontsize=7.5)

                hsv_pix = cv2.cvtColor(pix_img, cv2.COLOR_RGB2HSV)
                h_orig = cv2.calcHist([hsv], [0], None, [32], [0, 180]).ravel()
                h_pix = cv2.calcHist([hsv_pix], [0], None, [32], [0, 180]).ravel()
                s_orig = cv2.calcHist([hsv], [1], None, [32], [0, 256]).ravel()
                s_pix = cv2.calcHist([hsv_pix], [1], None, [32], [0, 256]).ravel()
                ax_hsv.plot(h_orig / max(h_orig.sum(), 1e-6), color="#7C3AED", linewidth=1.9, label="原图 H(色相)")
                ax_hsv.plot(h_pix / max(h_pix.sum(), 1e-6), color="#7C3AED", linestyle="--", linewidth=1.4, label="增强 H(色相)")
                ax_hsv.plot(s_orig / max(s_orig.sum(), 1e-6), color="#EA580C", linewidth=1.9, label="原图 S(饱和度)")
                ax_hsv.plot(s_pix / max(s_pix.sum(), 1e-6), color="#EA580C", linestyle="--", linewidth=1.4, label="增强 S(饱和度)")
                ax_hsv.set_title("HSV 色相/饱和度分布变化", fontsize=10.5)
                ax_hsv.set_xlabel("Bin (0~31)")
                ax_hsv.legend(ncol=2, fontsize=7.5)
                fig_h.tight_layout()
                st.pyplot(fig_h)
                plt.close(fig_h)

    # =========================================================================
    # TAB 3: Quantitative Experiment Dashboard (Task 7)
    # =========================================================================
    with tab_dashboard:
        st.markdown("#### 📊 全量定量实验评估看板与出版级图表（任务 7）")

        main_csv = METRICS_DIR / "main_comparison.csv"
        if not main_csv.exists():
            st.info("实验指标 CSV 尚未生成，完成 `scripts/04_run_experiments.py` 和 `scripts/05_generate_figures.py` 后将自动展示完整数据看板。")
        else:
            df_main = pd.read_csv(main_csv)
            # Top KPI Strip
            k1, k2, k3, k4 = st.columns(4, gap="small")
            col_m = next((c for c in df_main.columns if c.lower() in {"method", "name"}), df_main.columns[0])
            col_map = next((c for c in df_main.columns if c.lower() == "map"), None)
            col_p10 = next((c for c in df_main.columns if c.lower() == "p@10"), None)

            if col_map:
                best_row = df_main.loc[df_main[col_map].idxmax()]
                render_kpi_card(k1, "全场最高 mAP", f"{float(best_row[col_map]):.4f}", format_method_name(str(best_row[col_m]), False))
            if col_p10:
                best_p10 = df_main.loc[df_main[col_p10].idxmax()]
                render_kpi_card(k2, "全场最高 Precision@10", f"{float(best_p10[col_p10]):.4f}", format_method_name(str(best_p10[col_m]), False))

            trad_rows = df_main[df_main[col_m].astype(str).str.contains("trad_combined", case=False)]
            if not trad_rows.empty and col_map:
                render_kpi_card(k3, "传统综合特征基线 mAP", f"{float(trad_rows[col_map].iloc[0]):.4f}", "颜色直方图 + LBP + ORB-BoVW")
            else:
                render_kpi_card(k3, "对比检索方案总数", f"{len(df_main)} 组", "传统 / CNN / PCA / 融合")

            idx_csv = METRICS_DIR / "index_benchmark.csv"
            if idx_csv.exists():
                df_idx_tmp = pd.read_csv(idx_csv)
                lat_col = next((c for c in df_idx_tmp.columns if "latency" in c.lower()), None)
                if lat_col:
                    min_lat = float(df_idx_tmp[lat_col].min())
                    render_kpi_card(k4, "Faiss 最快查询延迟", f"{min_lat:.3f} ms", "16,000 图像库实时检索")
                else:
                    render_kpi_card(k4, "已生成图表数量", f"{len(list(FIGURES_DIR.glob('*.png')))} 张", "300-DPI 出版级分辨率")
            else:
                render_kpi_card(k4, "已生成图表数量", f"{len(list(FIGURES_DIR.glob('*.png')))} 张", "300-DPI 出版级分辨率")

            st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)

            sub1, sub2, sub3, sub4 = st.tabs(
                ["📈 主对比与融合曲线", "🔥 类别热力图与距离度量", "⚡ PCA/Faiss 与鲁棒性", "🖼️ 案例对比与微调曲线"]
            )

            def _show_fig_if_exists(fname: str, caption: str) -> None:
                p = FIGURES_DIR / fname
                if p.exists():
                    st.image(str(p), caption=caption, width="stretch")
                else:
                    st.caption(f"（尚未生成图表 `{fname}`）")

            with sub1:
                st.markdown("##### 主方法性能汇总表 (`main_comparison.csv`)")
                st.dataframe(df_main, width="stretch", hide_index=True)
                _show_fig_if_exists("fig02_method_comparison.png", "图 2：各检索方案 Precision@1 / P@5 / P@10 / mAP 综合对比")
                _show_fig_if_exists("fig03_alpha_curve.png", "图 3：融合权重 α 敏感性曲线（特征级 vs 分数级融合）")

            with sub2:
                _show_fig_if_exists("fig05_per_class_heatmap.png", "图 5：CIFAR-10 十大类别检索性能热力图与颜色/语义敏感性分析")
                _show_fig_if_exists("fig04_distance_metrics.png", "图 4：余弦相似度 vs 欧氏距离 vs 曼哈顿距离对比")
                dist_csv = METRICS_DIR / "distance_metrics.csv"
                if dist_csv.exists():
                    with st.expander("展开查看距离度量明细表 (`distance_metrics.csv`)"):
                        st.dataframe(pd.read_csv(dist_csv), width="stretch", hide_index=True)

            with sub3:
                _show_fig_if_exists("fig06_pca_and_faiss_benchmark.png", "图 6：PCA 维度压缩与 Faiss 索引加速效率-精度权衡基准")
                if idx_csv.exists():
                    with st.expander("展开查看 Faiss 索引加速明细表 (`index_benchmark.csv`)"):
                        st.dataframe(pd.read_csv(idx_csv), width="stretch", hide_index=True)
                _show_fig_if_exists("fig07_robustness_comparison.png", "图 7：高斯噪声 / 模糊 / 旋转 / 对比度偏移下的鲁棒性对比")
                rob_csv = METRICS_DIR / "robustness_metrics.csv"
                if rob_csv.exists():
                    with st.expander("展开查看鲁棒性明细表 (`robustness_metrics.csv`)"):
                        st.dataframe(pd.read_csv(rob_csv), width="stretch", hide_index=True)

            with sub4:
                _show_fig_if_exists("fig01_dataset_and_augmentation.png", "图 1：数据集类别分布与色彩空间/数据增强示例")
                _show_fig_if_exists("fig08_retrieval_cases.png", "图 8：典型检索案例（传统 vs CNN vs 融合 Top-8 可视化）")
                _show_fig_if_exists("fig09_finetune_curve.png", f"图 9：{ft_dev} ResNet-50 领域微调训练收敛曲线")


if __name__ == "__main__":
    main()
