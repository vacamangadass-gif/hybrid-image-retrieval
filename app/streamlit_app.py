"""Interactive Streamlit Web UI for the Hybrid Traditional + CNN Image Retrieval System."""

from __future__ import annotations

import base64
import io
import json
import random
import sys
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
# Page Configuration & High-Contrast Light Editorial Theme CSS
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="基于传统特征与 CNN 融合的图像检索系统",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    :root, html, body, .stApp {
        color-scheme: light !important;
        --bg-canvas: #F6F8FB;
        --bg-surface: #FFFFFF;
        --bg-rail: #EEF2F7;
        --ink-primary: #0F172A;
        --ink-secondary: #475569;
        --ink-muted: #334155;
        --accent: #1D4ED8;
        --accent-hover: #1E40AF;
        --accent-soft: #EFF6FF;
        --hit: #047857;
        --hit-bar: #059669;
        --hit-bg: #ECFDF5;
        --hit-ink: #065F46;
        --miss: #DC2626;
        --miss-bg: #FEF2F2;
        --miss-ink: #991B1B;
        --border-subtle: #E2E8F0;
        --border-control: #CBD5E1;
        font-family: "Microsoft YaHei", "PingFang SC", "Noto Sans SC", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }

    /* Root Canvas & Chrome */
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
        background-color: var(--bg-canvas) !important;
        color: var(--ink-primary) !important;
    }
    header[data-testid="stHeader"] {
        background-color: rgba(246, 248, 251, 0.92) !important;
        border-bottom: 1px solid var(--border-subtle) !important;
        color: var(--ink-primary) !important;
    }
    header[data-testid="stHeader"] * {
        color: var(--ink-muted) !important;
    }
    .block-container {
        padding-top: 2.6rem !important;
        padding-bottom: 2.2rem !important;
        max-width: 1420px !important;
    }

    /* Sidebar Instrument Rail */
    section[data-testid="stSidebar"],
    section[data-testid="stSidebar"] > div {
        background-color: var(--bg-rail) !important;
        border-right: 1px solid var(--border-control) !important;
        color: var(--ink-primary) !important;
    }
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] h4,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] span {
        color: var(--ink-primary) !important;
    }
    section[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
    section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
        color: #334155 !important;
        opacity: 1 !important;
        font-size: 0.80rem !important;
        line-height: 1.45 !important;
    }
    section[data-testid="stSidebar"] hr {
        border-color: var(--border-control) !important;
    }

    /* Universal High-Contrast Typography */
    .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6,
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li,
    [data-testid="stMarkdownContainer"] strong,
    [data-testid="stWidgetLabel"] label,
    [data-testid="stWidgetLabel"] p {
        color: var(--ink-primary) !important;
    }
    [data-testid="stWidgetLabel"] p {
        font-weight: 600 !important;
        font-size: 0.86rem !important;
        color: #1E293B !important;
    }
    [data-testid="stCaptionContainer"],
    [data-testid="stCaptionContainer"] p,
    [data-testid="stImageCaption"],
    [data-testid="stImageCaption"] p {
        color: #475569 !important;
        opacity: 1 !important;
        font-size: 0.80rem !important;
        font-weight: 500 !important;
    }
    [data-testid="stVerticalBlockBorderWrapper"] {
        background-color: var(--bg-surface) !important;
        border-color: var(--border-control) !important;
        border-radius: 10px !important;
    }
    code {
        background-color: #EFF6FF !important;
        color: #1E3A8A !important;
        border: 1px solid #DBEAFE !important;
        padding: 0.08rem 0.36rem !important;
        border-radius: 5px !important;
        font-size: 0.82rem !important;
    }

    /* Tabs Navigation */
    [data-baseweb="tab-list"] {
        background-color: transparent !important;
        border-bottom: 1.5px solid var(--border-control) !important;
        gap: 0.35rem !important;
        margin-bottom: 0.65rem !important;
    }
    [data-baseweb="tab"] {
        background-color: transparent !important;
        color: var(--ink-muted) !important;
        font-weight: 600 !important;
        font-size: 0.93rem !important;
        padding: 0.58rem 1.05rem !important;
        border-radius: 8px 8px 0 0 !important;
    }
    [data-baseweb="tab"] p,
    [data-baseweb="tab"] span {
        color: var(--ink-muted) !important;
    }
    [data-baseweb="tab"]:hover {
        background-color: #E2E8F0 !important;
        color: var(--ink-primary) !important;
    }
    [data-baseweb="tab"][aria-selected="true"] {
        background-color: var(--bg-surface) !important;
        color: var(--accent) !important;
        border-top: 1px solid var(--border-control) !important;
        border-left: 1px solid var(--border-control) !important;
        border-right: 1px solid var(--border-control) !important;
    }
    [data-baseweb="tab"][aria-selected="true"] p,
    [data-baseweb="tab"][aria-selected="true"] span {
        color: var(--accent) !important;
        font-weight: 700 !important;
    }
    [data-baseweb="tab-highlight"] {
        background-color: var(--accent) !important;
        height: 3px !important;
    }

    /* Radio, Checkbox, Toggle */
    [data-baseweb="radio"] label,
    [data-baseweb="radio"] label p,
    [data-baseweb="radio"] span,
    [data-testid="stRadio"] label p,
    [data-testid="stCheckbox"] label p,
    [data-testid="stToggle"] label p {
        color: var(--ink-primary) !important;
        font-weight: 500 !important;
    }
    [data-testid="stRadio"] [role="radiogroup"] {
        gap: 0.4rem !important;
    }

    /* Selectbox, Inputs & Dropdown Popovers (Immune to OS Dark Mode) */
    [data-baseweb="select"] > div,
    [data-baseweb="input"] > div,
    [data-testid="stNumberInput"] input {
        background-color: var(--bg-surface) !important;
        border: 1px solid var(--border-control) !important;
        border-radius: 8px !important;
        color: var(--ink-primary) !important;
    }
    [data-baseweb="select"] span,
    [data-baseweb="select"] div,
    [data-baseweb="select"] input,
    [data-baseweb="select"] svg {
        color: var(--ink-primary) !important;
        fill: var(--ink-muted) !important;
    }
    [data-baseweb="select"] > div[aria-disabled="true"] {
        background-color: #E2E8F0 !important;
        opacity: 0.78 !important;
    }
    [data-baseweb="popover"],
    [data-baseweb="popover"] > div,
    [role="listbox"],
    ul[data-baseweb="menu"] {
        background-color: var(--bg-surface) !important;
        color: var(--ink-primary) !important;
        border: 1px solid var(--border-control) !important;
        border-radius: 8px !important;
        box-shadow: 0 10px 24px -6px rgba(15, 23, 42, 0.14) !important;
    }
    [role="option"],
    ul[data-baseweb="menu"] li {
        background-color: var(--bg-surface) !important;
        color: var(--ink-primary) !important;
    }
    [role="option"]:hover,
    [role="option"][aria-selected="true"],
    ul[data-baseweb="menu"] li:hover {
        background-color: var(--accent-soft) !important;
        color: var(--accent) !important;
    }
    [data-testid="stNumberInput"] button {
        background-color: #F1F5F9 !important;
        color: var(--ink-primary) !important;
        border-color: var(--border-control) !important;
    }

    /* Buttons (Secondary & Primary) */
    button[data-testid="stBaseButton-secondary"],
    .stButton > button[kind="secondary"] {
        background-color: var(--bg-surface) !important;
        color: var(--ink-primary) !important;
        border: 1px solid var(--border-control) !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        transition: background-color 0.15s ease, border-color 0.15s ease !important;
    }
    button[data-testid="stBaseButton-secondary"] p,
    button[data-testid="stBaseButton-secondary"] span {
        color: var(--ink-primary) !important;
    }
    button[data-testid="stBaseButton-secondary"]:hover {
        background-color: #F1F5F9 !important;
        border-color: #94A3B8 !important;
        color: var(--ink-primary) !important;
    }
    button[data-testid="stBaseButton-primary"],
    .stButton > button[kind="primary"] {
        background-color: var(--accent) !important;
        color: #FFFFFF !important;
        border: 1px solid var(--accent) !important;
        border-radius: 8px !important;
        font-weight: 700 !important;
        padding: 0.45rem 1.35rem !important;
        transition: background-color 0.15s ease !important;
    }
    button[data-testid="stBaseButton-primary"] p,
    button[data-testid="stBaseButton-primary"] span {
        color: #FFFFFF !important;
    }
    button[data-testid="stBaseButton-primary"]:hover {
        background-color: var(--accent-hover) !important;
        border-color: var(--accent-hover) !important;
    }

    /* Sliders */
    [data-testid="stSlider"] [data-testid="stSliderTickBarMin"],
    [data-testid="stSlider"] [data-testid="stSliderTickBarMax"],
    [data-testid="stSlider"] [data-testid="stThumbValue"] {
        color: var(--ink-muted) !important;
        font-variant-numeric: tabular-nums !important;
        font-weight: 600 !important;
    }

    /* File Uploader & Expander & Alerts */
    [data-testid="stFileUploaderDropzone"] {
        background-color: var(--bg-surface) !important;
        border: 1.5px dashed var(--border-control) !important;
        border-radius: 10px !important;
        color: var(--ink-primary) !important;
    }
    [data-testid="stFileUploaderDropzone"] * {
        color: var(--ink-primary) !important;
    }
    [data-testid="stFileUploaderDropzone"] small {
        color: var(--ink-secondary) !important;
    }
    [data-testid="stExpander"] {
        background-color: var(--bg-surface) !important;
        border: 1px solid var(--border-subtle) !important;
        border-radius: 10px !important;
    }
    [data-testid="stExpander"] summary,
    [data-testid="stExpander"] summary p {
        color: var(--ink-primary) !important;
        font-weight: 600 !important;
    }
    [data-testid="stAlert"] {
        background-color: #EFF6FF !important;
        border: 1px solid #BFDBFE !important;
        color: #1E3A8A !important;
    }
    [data-testid="stAlert"] p {
        color: #1E3A8A !important;
    }

    /* Architectural Workbench Header */
    .wb-header {
        background: var(--bg-surface);
        border: 1px solid var(--border-subtle);
        border-left: 4.5px solid var(--accent);
        border-radius: 10px;
        padding: 1.1rem 1.45rem;
        margin-bottom: 1.0rem;
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 0.9rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    }
    .wb-title {
        font-size: 1.42rem;
        font-weight: 800;
        letter-spacing: -0.015em;
        color: var(--ink-primary);
        margin: 0 0 0.24rem 0;
        line-height: 1.28;
    }
    .wb-sub {
        font-size: 0.87rem;
        color: var(--ink-secondary);
        margin: 0;
    }
    .wb-chips {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        align-items: center;
    }
    .wb-chip {
        display: inline-flex;
        align-items: center;
        padding: 0.26rem 0.68rem;
        border-radius: 6px;
        background: #F1F5F9;
        border: 1px solid var(--border-control);
        font-size: 0.78rem;
        font-weight: 600;
        color: #1E293B;
        font-variant-numeric: tabular-nums;
    }
    .wb-chip-accent {
        background: var(--accent-soft);
        border-color: #BFDBFE;
        color: #1E3A8A;
    }

    /* Section Panel Headers */
    .sec-bar {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        border-bottom: 1px solid var(--border-subtle);
        padding-bottom: 0.42rem;
        margin: 0.3rem 0 0.8rem 0;
    }
    .sec-title {
        font-size: 1.02rem;
        font-weight: 700;
        color: var(--ink-primary);
        margin: 0;
    }
    .sec-meta {
        font-size: 0.81rem;
        color: var(--ink-secondary);
        font-variant-numeric: tabular-nums;
    }
    .rail-section {
        font-size: 0.90rem;
        font-weight: 700;
        color: var(--ink-primary);
        border-bottom: 1px solid var(--border-control);
        padding-bottom: 0.32rem;
        margin: 0.25rem 0 0.65rem 0;
    }

    /* Surface Panels (Query & KPI) */
    .surface-box {
        background: var(--bg-surface);
        border: 1px solid var(--border-subtle);
        border-radius: 10px;
        padding: 0.85rem 1.0rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
    }
    .box-label {
        font-size: 0.84rem;
        font-weight: 700;
        color: #1E293B;
        margin-bottom: 0.55rem;
    }
    .kpi-card {
        background: var(--bg-surface);
        border: 1px solid var(--border-subtle);
        border-radius: 9px;
        padding: 0.78rem 0.95rem;
        margin-bottom: 0.5rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
    }
    .kpi-label {
        font-size: 0.78rem;
        font-weight: 600;
        color: var(--ink-secondary);
        margin-bottom: 0.24rem;
    }
    .kpi-value {
        font-size: 1.38rem;
        font-weight: 800;
        color: var(--ink-primary);
        line-height: 1.18;
        font-variant-numeric: tabular-nums;
    }
    .kpi-value-hit {
        color: var(--hit);
    }
    .kpi-value-miss {
        color: var(--miss);
    }
    .kpi-sub {
        font-size: 0.77rem;
        color: var(--ink-secondary);
        margin-top: 0.22rem;
        font-variant-numeric: tabular-nums;
    }

    /* Precision Gallery Contact Sheet Cards */
    .result-card {
        background: var(--bg-surface);
        border-radius: 10px;
        padding: 0.55rem;
        margin-bottom: 0.72rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
        text-align: left;
    }
    .result-card-hit {
        border: 1.5px solid #A7F3D0;
        border-top: 3.5px solid var(--hit);
    }
    .result-card-miss {
        border: 1.5px solid #FECACA;
        border-top: 3.5px solid var(--miss);
    }
    .result-card-neutral {
        border: 1.5px solid var(--border-control);
        border-top: 3.5px solid var(--accent);
    }
    .card-top-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 0.38rem;
    }
    .badge-rank {
        display: inline-block;
        padding: 0.08rem 0.44rem;
        border-radius: 5px;
        background: #F1F5F9;
        border: 1px solid var(--border-control);
        color: #1E293B;
        font-size: 0.74rem;
        font-weight: 700;
        font-variant-numeric: tabular-nums;
    }
    .badge-hit {
        display: inline-block;
        padding: 0.08rem 0.46rem;
        border-radius: 5px;
        background: var(--hit-bg);
        border: 1px solid #A7F3D0;
        color: var(--hit-ink);
        font-size: 0.72rem;
        font-weight: 700;
    }
    .badge-miss {
        display: inline-block;
        padding: 0.08rem 0.46rem;
        border-radius: 5px;
        background: var(--miss-bg);
        border: 1px solid #FECACA;
        color: var(--miss-ink);
        font-size: 0.72rem;
        font-weight: 700;
    }
    .result-card img {
        width: 100%;
        aspect-ratio: 1 / 1;
        object-fit: cover;
        border-radius: 6px;
        display: block;
        margin-bottom: 0.46rem;
        border: 1px solid #E2E8F0;
    }
    .result-class {
        font-size: 0.84rem;
        font-weight: 700;
        color: var(--ink-primary);
        line-height: 1.25;
        margin-bottom: 0.20rem;
    }
    .result-score-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-size: 0.76rem;
        color: var(--ink-secondary);
        font-variant-numeric: tabular-nums;
        margin-bottom: 0.24rem;
    }
    .result-score-num {
        font-weight: 700;
        color: var(--ink-primary);
    }
    .sim-track {
        width: 100%;
        height: 4.5px;
        background: #E2E8F0;
        border-radius: 999px;
        overflow: hidden;
    }
    .sim-fill-hit {
        height: 100%;
        background: var(--hit-bar);
        border-radius: 999px;
    }
    .sim-fill-miss {
        height: 100%;
        background: var(--miss);
        border-radius: 999px;
    }
    .sim-fill-neutral {
        height: 100%;
        background: var(--accent);
        border-radius: 999px;
    }

    /* Comparison Mode Header */
    .compare-header {
        background: var(--bg-surface);
        border: 1px solid var(--border-subtle);
        border-left: 4px solid var(--accent);
        border-radius: 8px;
        padding: 0.62rem 1.0rem;
        margin: 0.85rem 0 0.55rem 0;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.5rem;
    }
    .compare-title {
        font-weight: 700;
        font-size: 0.94rem;
        color: var(--ink-primary);
    }
    .compare-stat {
        font-size: 0.84rem;
        color: var(--ink-muted);
        font-variant-numeric: tabular-nums;
    }

    /* Query Preview Frame */
    .query-frame {
        background: var(--bg-surface);
        border: 1.5px solid #BFDBFE;
        border-top: 3.5px solid var(--accent);
        border-radius: 10px;
        padding: 0.62rem;
    }
    .query-frame img {
        width: 100%;
        border-radius: 6px;
        display: block;
        border: 1px solid #E2E8F0;
    }
    .query-tag {
        margin-top: 0.45rem;
        font-size: 0.84rem;
        font-weight: 700;
        color: var(--ink-primary);
    }
    .query-sub {
        font-size: 0.77rem;
        color: var(--ink-secondary);
        margin-top: 0.12rem;
    }

    /* HSV Strip Tiles */
    .hsv-tile {
        background: var(--bg-surface);
        border: 1px solid var(--border-subtle);
        border-radius: 8px;
        padding: 0.42rem;
        text-align: center;
    }
    .hsv-tile img {
        width: 100%;
        border-radius: 5px;
        display: block;
        margin-bottom: 0.30rem;
    }
    .hsv-cap {
        font-size: 0.77rem;
        font-weight: 600;
        color: var(--ink-secondary);
    }

    /* High-Contrast Academic Data Tables (Tab 3) */
    .table-wrap {
        width: 100%;
        overflow-x: auto;
        background: var(--bg-surface);
        border: 1px solid var(--border-control);
        border-radius: 10px;
        margin-bottom: 0.9rem;
    }
    table.wb-table {
        width: 100%;
        border-collapse: collapse;
        font-size: 0.83rem;
        font-variant-numeric: tabular-nums;
        color: var(--ink-primary);
    }
    table.wb-table thead th {
        background: #F1F5F9;
        color: #0F172A;
        font-weight: 700;
        text-align: right;
        padding: 0.56rem 0.72rem;
        border-bottom: 1.5px solid #CBD5E1;
        white-space: nowrap;
    }
    table.wb-table thead th:first-child,
    table.wb-table thead th:nth-child(2) {
        text-align: left;
    }
    table.wb-table tbody td {
        padding: 0.46rem 0.72rem;
        border-bottom: 1px solid #E2E8F0;
        color: #0F172A;
        text-align: right;
        white-space: nowrap;
    }
    table.wb-table tbody td:first-child,
    table.wb-table tbody td:nth-child(2) {
        text-align: left;
    }
    table.wb-table tbody tr:nth-child(even) {
        background: #F8FAFC;
    }
    table.wb-table tbody tr:hover {
        background: #EFF6FF;
    }
    table.wb-table td.cell-best {
        color: #047857;
        font-weight: 700;
    }
    table.wb-table td.cell-method {
        font-weight: 600;
        color: #0F172A;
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
    ("resnet50_ft", "ResNet-50 领域微调特征 (2048D)"),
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
def build_cached_retriever(
    feat_key: str,
    metric: str,
    backend: str,
    alpha: float = 0.7,
    trad_name: str = "trad_combined",
    cnn_name: str = "resnet50_ft",
) -> Retriever:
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
def build_cached_score_fusion_retriever(
    trad_name: str, cnn_name: str, metric: str = "cosine"
) -> ScoreFusionRetriever:
    """Build and cache a ScoreFusionRetriever with pre-normalized gallery matrices."""
    g_trad = load_feature_bank(trad_name)["gallery"]
    g_cnn = load_feature_bank(cnn_name)["gallery"]
    return ScoreFusionRetriever(g_trad, g_cnn, metric_trad=metric, metric_cnn=metric)


def _run_retriever_search(
    retriever: Retriever, q_vec: np.ndarray, top_k: int
) -> tuple[np.ndarray, np.ndarray, float]:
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
) -> tuple[np.ndarray, np.ndarray, float, str, bool]:
    """Execute single-query retrieval. Returns (indices, scores, elapsed_ms, score_label, higher_is_better)."""
    score_label = "余弦相似度" if metric == "cosine" else ("欧氏距离" if metric == "euclidean" else "曼哈顿距离")
    higher_is_better = metric == "cosine"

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
        return np.asarray(inds, dtype=int), np.asarray(scores, dtype=float), float(elapsed), "融合相似度", True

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
        retriever = build_cached_retriever(
            "feature_fusion", metric, backend, alpha=round(alpha, 2), trad_name=trad_branch, cnn_name=cnn_branch
        )
        inds, scores, elapsed = _run_retriever_search(retriever, q_vec, top_k)
        return inds, scores, elapsed, score_label, higher_is_better

    bank = load_feature_bank(mode)
    if uploaded_rgb is not None:
        q_vec = extract_uploaded_feature(uploaded_rgb, mode)
    else:
        q_vec = bank["query"][query_idx]
    retriever = build_cached_retriever(mode, metric, backend)
    inds, scores, elapsed = _run_retriever_search(retriever, q_vec, top_k)
    return inds, scores, elapsed, score_label, higher_is_better


# ---------------------------------------------------------------------------
# Rendering Helpers
# ---------------------------------------------------------------------------
def _img_to_b64(img_rgb: np.ndarray, size: int = 160) -> str:
    arr = np.asarray(img_rgb, dtype=np.uint8)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    up = cv2.resize(arr, (size, size), interpolation=cv2.INTER_CUBIC)
    pil_im = Image.fromarray(up)
    buf = io.BytesIO()
    pil_im.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def render_kpi_card(col: Any, label: str, value: str, sub: str = "", tone: str = "default") -> None:
    val_cls = "kpi-value"
    if tone == "hit":
        val_cls = "kpi-value kpi-value-hit"
    elif tone == "miss":
        val_cls = "kpi-value kpi-value-miss"
    col.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="{val_cls}">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_result_grid(
    indices: np.ndarray,
    scores: np.ndarray,
    score_label: str,
    higher_is_better: bool,
    gallery_images: np.ndarray,
    gallery_labels: np.ndarray,
    class_names: list[str],
    gt_label: int | None,
    cols_per_row: int = 5,
) -> None:
    """Render Top-K precision contact-sheet cards with similarity bars & hit/miss framing."""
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
            b64 = _img_to_b64(gallery_images[g_idx], size=160)

            if higher_is_better:
                bar_pct = float(np.clip(sc, 0.0, 1.0) * 100.0)
            else:
                bar_pct = float(np.clip(1.0 / (1.0 + max(sc, 0.0)), 0.0, 1.0) * 100.0)

            if gt_label is not None:
                is_hit = g_lbl == gt_label
                card_cls = "result-card result-card-hit" if is_hit else "result-card result-card-miss"
                badge = '<span class="badge-hit">同类命中</span>' if is_hit else '<span class="badge-miss">异类误检</span>'
                fill_cls = "sim-fill-hit" if is_hit else "sim-fill-miss"
            else:
                card_cls = "result-card result-card-neutral"
                badge = ""
                fill_cls = "sim-fill-neutral"

            cols[c_i].markdown(
                f"""
                <div class="{card_cls}">
                    <div class="card-top-row">
                        <span class="badge-rank">#{idx_pos + 1}</span>
                        {badge}
                    </div>
                    <img src="data:image/png;base64,{b64}" alt="Top-{idx_pos + 1}"/>
                    <div class="result-class">{cls_disp}</div>
                    <div class="result-score-row">
                        <span>{score_label}</span>
                        <span class="result-score-num">{sc:.4f}</span>
                    </div>
                    <div class="sim-track"><div class="{fill_cls}" style="width:{bar_pct:.1f}%"></div></div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _render_hsv_tile(col: Any, img_arr: np.ndarray, caption: str) -> None:
    b64 = _img_to_b64(img_arr, size=140)
    col.markdown(
        f"""
        <div class="hsv-tile">
            <img src="data:image/png;base64,{b64}" alt="{caption}"/>
            <div class="hsv-cap">{caption}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _short_device_label(raw_dev: str) -> str:
    txt = str(raw_dev).strip()
    if "4060" in txt:
        return "RTX 4060 微调"
    if "GPU" in txt.upper() or "RTX" in txt.upper():
        return f"{txt} 微调"
    return "GPU 微调"


def render_styled_table(
    df: pd.DataFrame,
    columns: list[tuple[str, str, str]] | None = None,
    highlight_max_cols: set[str] | None = None,
    highlight_min_cols: set[str] | None = None,
) -> None:
    """Render a crisp, high-contrast HTML table immune to Glide canvas tab-switch clipping."""
    hi_max = highlight_max_cols or set()
    hi_min = highlight_min_cols or set()

    if columns is None:
        cols_spec = [(c, str(c), "auto") for c in df.columns]
    else:
        cols_spec = [(c, lbl, fmt) for c, lbl, fmt in columns if c in df.columns]

    best_vals: dict[str, float] = {}
    for col, _, _ in cols_spec:
        if col in hi_max and pd.api.types.is_numeric_dtype(df[col]):
            best_vals[col] = float(df[col].max())
        elif col in hi_min and pd.api.types.is_numeric_dtype(df[col]):
            best_vals[col] = float(df[col].min())

    headers = "".join(f"<th>{lbl}</th>" for _, lbl, _ in cols_spec)
    rows_html: list[str] = []
    for _, row in df.iterrows():
        cells: list[str] = []
        for idx_c, (col, _, fmt) in enumerate(cols_spec):
            val = row[col]
            cls_list: list[str] = []
            if idx_c == 0:
                cls_list.append("cell-method")
            if pd.isna(val):
                txt = "—"
            elif fmt == "int":
                txt = f"{int(round(float(val))):,}"
            elif fmt == "f4":
                txt = f"{float(val):.4f}"
            elif fmt == "f3":
                txt = f"{float(val):.3f}"
            elif fmt == "f2":
                txt = f"{float(val):.2f}"
            elif fmt == "f1":
                txt = f"{float(val):.1f}"
            elif fmt == "pct":
                fval = float(val)
                txt = f"{fval * 100.0:.2f}%" if fval <= 1.05 else f"{fval:.1f}%"
            elif fmt == "method":
                txt = f"{format_method_name(str(val), False)} ({val})"
            else:
                if isinstance(val, (float, np.floating)):
                    txt = f"{float(val):.4f}"
                else:
                    txt = str(val)

            if col in best_vals and not pd.isna(val):
                if abs(float(val) - best_vals[col]) <= 1e-9:
                    cls_list.append("cell-best")

            cls_attr = f' class="{" ".join(cls_list)}"' if cls_list else ""
            cells.append(f"<td{cls_attr}>{txt}</td>")
        rows_html.append("<tr>" + "".join(cells) + "</tr>")

    st.markdown(
        f"""
        <div class="table-wrap">
            <table class="wb-table">
                <thead><tr>{headers}</tr></thead>
                <tbody>{"".join(rows_html)}</tbody>
            </table>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Main Application Entry
# ---------------------------------------------------------------------------
def main() -> None:
    dataset = load_dataset()
    avail_feats = get_available_features()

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
        chips_html = (
            f'<span class="wb-chip">Gallery {n_gal:,}</span>'
            f'<span class="wb-chip">Query {n_qry:,}</span>'
            f'<span class="wb-chip">{len(avail_feats)} 组特征库</span>'
            f'<span class="wb-chip wb-chip-accent">{_short_device_label(ft_dev)} + Faiss 加速</span>'
        )
    else:
        chips_html = '<span class="wb-chip">等待数据与特征产物加载</span>'

    st.markdown(
        f"""
        <div class="wb-header">
            <div>
                <div class="wb-title">基于传统特征与卷积神经网络融合的图像检索系统</div>
                <p class="wb-sub">智能信息处理课程设计实验工作台：手工视觉特征、ResNet 深度表征、多模态融合与近似最近邻检索</p>
            </div>
            <div class="wb-chips">{chips_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Sidebar Instrument Rail
    with st.sidebar:
        st.markdown('<div class="rail-section">检索引擎参数</div>', unsafe_allow_html=True)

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

        trad_cands = [k for k in ["trad_combined", "color_hist", "lbp", "orb_bovw"] if k in avail_feats] or ["trad_combined"]
        cnn_cands = [k for k in ["resnet50_ft", "resnet50", "resnet50_pca256", "resnet18"] if k in avail_feats] or ["resnet50"]

        trad_branch = trad_cands[0]
        cnn_branch = cnn_cands[0]
        alpha = 0.70

        if selected_mode in {"score_fusion", "feature_fusion"}:
            st.markdown('<div class="rail-section" style="margin-top:0.85rem;">多模态融合配比</div>', unsafe_allow_html=True)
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
                help="α=0 仅使用传统特征，α=1 仅使用 CNN 深度特征。",
            )
            st.caption(f"当前配比：CNN {alpha:.0%} + 传统特征 {1 - alpha:.0%}")

        st.markdown('<div class="rail-section" style="margin-top:0.85rem;">度量与索引加速</div>', unsafe_allow_html=True)
        metric = st.selectbox(
            "相似度 / 距离度量",
            options=["cosine", "euclidean", "manhattan"],
            format_func=lambda m: {
                "cosine": "余弦相似度 (Cosine)",
                "euclidean": "欧氏距离 (Euclidean)",
                "manhattan": "曼哈顿距离 (Manhattan)",
            }[m],
            index=0,
        )
        if selected_mode == "score_fusion":
            st.caption("分数级融合自动将两路度量映射至 [0, 1] 后加权融合。")

        backend = st.selectbox(
            "索引加速后端",
            options=["brute_force", "faiss_flat", "faiss_hnsw"],
            format_func=lambda b: {
                "brute_force": "暴力精确检索 (NumPy)",
                "faiss_flat": "Faiss FlatIP 精确索引",
                "faiss_hnsw": "Faiss HNSW 图近似索引",
            }[b],
            index=1,
            disabled=(selected_mode == "score_fusion" or metric == "manhattan"),
        )

        top_k = st.slider("返回 Top-K 数量", min_value=1, max_value=20, value=10, step=1)

        st.divider()
        compare_mode = st.toggle(
            "开启三方案同屏对比",
            value=False,
            help="对同一查询图像并排展示传统特征、CNN 深度特征与融合检索的 Top-K 差异。",
        )
        if compare_mode:
            st.caption(
                f"对比方案：{format_method_name(trad_branch, False)} / {format_method_name(cnn_branch, False)} / 分数融合 (α={alpha:.2f})"
            )

    # Three Main Functional Tabs (zero emojis, crisp labels)
    tab_search, tab_aug, tab_dashboard = st.tabs(
        ["以图搜图检索演示", "预处理与数据增强实验室", "定量实验分析看板"]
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

            # Elevated Query Control Strip
            with st.container(border=True):
                src_col, ctrl_col, btn_col = st.columns([1.15, 2.75, 0.72], gap="medium")
                with src_col:
                    query_source = st.radio(
                        "查询图像来源",
                        options=["dataset", "upload"],
                        format_func=lambda s: "从查询集 (Query) 选取" if s == "dataset" else "上传本地自定义图像",
                        horizontal=False,
                    )

                query_idx: int | None = None
                uploaded_rgb: np.ndarray | None = None
                gt_label: int | None = None
                preview_img: np.ndarray | None = None

                with ctrl_col:
                    if query_source == "dataset":
                        c1, c2, c3 = st.columns([1.25, 1.45, 0.80], gap="small")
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
                            if st.button("随机抽取", width="stretch"):
                                st.session_state["selected_query_idx"] = int(random.choice(valid_q_indices.tolist()))

                        cur_pos = int(np.where(valid_q_indices == st.session_state["selected_query_idx"])[0][0])
                        query_idx = int(
                            c2.selectbox(
                                "查询图像索引 (Query ID)",
                                options=valid_q_indices.tolist(),
                                index=cur_pos,
                                format_func=lambda idx: f"Query #{idx} - {CIFAR10_ZH.get(class_names[int(query_labels[idx])], class_names[int(query_labels[idx])])}",
                            )
                        )
                        st.session_state["selected_query_idx"] = query_idx
                        gt_label = int(query_labels[query_idx])
                        preview_img = query_images[query_idx]
                    else:
                        up_file = st.file_uploader(
                            "上传 PNG / JPG / WEBP 图像进行实时特征提取与检索",
                            type=["png", "jpg", "jpeg", "webp"],
                        )
                        if up_file is not None:
                            pil_img = Image.open(up_file).convert("RGB")
                            uploaded_rgb = np.array(pil_img, dtype=np.uint8)
                            preview_img = uploaded_rgb
                        else:
                            st.info("上传一张本地图片后，系统将实时提取所选传统/深度特征并在 16,000 张图像库中检索最相似结果。")

                with btn_col:
                    st.markdown("<div style='height:1.72rem'></div>", unsafe_allow_html=True)
                    action_triggered = st.button("开始检索", type="primary", width="stretch")
                    if action_triggered:
                        st.session_state["has_searched"] = True

            if preview_img is not None:
                # Execute primary retrieval
                with st.spinner("正在执行特征检索..."):
                    inds, scores, elapsed_ms, sc_label, higher_better = run_single_search(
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

                st.markdown("<div style='height:0.35rem'></div>", unsafe_allow_html=True)

                # Query Inspector + HSV Channels + 4 Real-Time KPIs
                q_col, hsv_col, kpi_col = st.columns([0.92, 1.50, 2.58], gap="medium")
                up_128 = cv2.resize(preview_img, (160, 160), interpolation=cv2.INTER_CUBIC)
                hsv_128 = cv2.cvtColor(up_128, cv2.COLOR_RGB2HSV)

                with q_col:
                    q_b64 = _img_to_b64(up_128, size=180)
                    if gt_label is not None:
                        q_tag = format_class_label(class_names[gt_label], bilingual=True)
                        q_sub = f"查询集样本 Query #{query_idx}"
                    else:
                        q_tag = "自定义上传图像"
                        q_sub = f"原始尺寸 {preview_img.shape[1]}×{preview_img.shape[0]}"
                    st.markdown(
                        f"""
                        <div class="query-frame">
                            <div class="box-label">查询图像 (Query)</div>
                            <img src="data:image/png;base64,{q_b64}" alt="Query Image"/>
                            <div class="query-tag">{q_tag}</div>
                            <div class="query-sub">{q_sub}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                with hsv_col:
                    st.markdown('<div class="box-label">HSV 颜色空间分解</div>', unsafe_allow_html=True)
                    hc1, hc2, hc3 = st.columns(3, gap="small")
                    h_rgb = cv2.cvtColor(
                        cv2.applyColorMap(
                            (hsv_128[:, :, 0].astype(np.float32) * (255.0 / 179.0)).astype(np.uint8),
                            cv2.COLORMAP_HSV,
                        ),
                        cv2.COLOR_BGR2RGB,
                    )
                    _render_hsv_tile(hc1, h_rgb, "H 色相通道")
                    _render_hsv_tile(hc2, hsv_128[:, :, 1], "S 饱和度通道")
                    _render_hsv_tile(hc3, hsv_128[:, :, 2], "V 明度通道")
                    st.caption("颜色直方图特征基于 128×128 尺寸下的全局与 2×2 空间分块 HSV + RGB 统计构建。")

                with kpi_col:
                    st.markdown('<div class="box-label">当前检索实时指标</div>', unsafe_allow_html=True)
                    m1, m2 = st.columns(2, gap="small")
                    m3, m4 = st.columns(2, gap="small")
                    eff_eng = "score_fusion" if selected_mode == "score_fusion" else backend
                    render_kpi_card(m1, "查询响应延迟", f"{elapsed_ms:.2f} ms", f"引擎：{eff_eng} / {metric}")
                    if gt_label is not None:
                        hits = int(np.sum(gallery_labels[inds] == gt_label))
                        p_at_k = hits / max(1, len(inds))
                        p_tone = "hit" if p_at_k >= 0.7 else ("miss" if p_at_k < 0.4 else "default")
                        render_kpi_card(
                            m2,
                            f"当前 Query Precision@{top_k}",
                            f"{p_at_k:.1%}",
                            f"同类命中 {hits} / {len(inds)} 张",
                            tone=p_tone,
                        )
                        is_t1 = int(gallery_labels[inds[0]]) == gt_label
                        render_kpi_card(
                            m3,
                            "Top-1 匹配状态",
                            "同类命中" if is_t1 else "异类误检",
                            format_class_label(class_names[int(gallery_labels[inds[0]])], True),
                            tone="hit" if is_t1 else "miss",
                        )
                    else:
                        render_kpi_card(
                            m2,
                            "Top-1 预测类别",
                            format_class_label(class_names[int(gallery_labels[inds[0]])], True),
                            "依据库内最相似图像标签",
                        )
                        vals, cnts = np.unique(gallery_labels[inds], return_counts=True)
                        maj_lbl = int(vals[int(np.argmax(cnts))])
                        render_kpi_card(
                            m3,
                            f"Top-{top_k} 多数投票",
                            format_class_label(class_names[maj_lbl], True),
                            f"票数占比 {int(cnts.max())} / {len(inds)}",
                        )
                    render_kpi_card(
                        m4,
                        f"Top-1 {sc_label}",
                        f"{float(scores[0]):.4f}",
                        f"方案：{format_method_name(selected_mode, False)}",
                    )

                st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)

                if not compare_mode:
                    st.markdown(
                        f"""
                        <div class="sec-bar">
                            <h4 class="sec-title">Top-{top_k} 最相似检索结果</h4>
                            <span class="sec-meta">{mode_labels.get(selected_mode, selected_mode)}</span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    render_result_grid(
                        indices=inds,
                        scores=scores,
                        score_label=sc_label,
                        higher_is_better=higher_better,
                        gallery_images=gallery_images,
                        gallery_labels=gallery_labels,
                        class_names=class_names,
                        gt_label=gt_label,
                        cols_per_row=5,
                    )
                else:
                    cmp_k = min(top_k, 10)
                    st.markdown(
                        f"""
                        <div class="sec-bar">
                            <h4 class="sec-title">三方案同屏检索对比（Top-{cmp_k}）</h4>
                            <span class="sec-meta">传统特征 vs 深度 CNN vs 分数级融合 (α={alpha:.2f})</span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    plans = [
                        ("传统综合特征", trad_branch, "#B45309"),
                        ("深度 CNN 特征", cnn_branch, "#1D4ED8"),
                        (f"多特征分数级融合 (α={alpha:.2f})", "score_fusion", "#059669"),
                    ]
                    for title_prefix, p_mode, accent in plans:
                        c_inds, c_scores, c_ms, c_slbl, c_hib = run_single_search(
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
                            right_stat = f"Precision@{cmp_k}：{c_hits / cmp_k:.1%}（{c_hits}/{cmp_k}） | 延迟：{c_ms:.2f} ms"
                        else:
                            right_stat = f"Top-1 相似度：{float(c_scores[0]):.4f} | 延迟：{c_ms:.2f} ms"

                        st.markdown(
                            f"""
                            <div class="compare-header" style="border-left-color:{accent};">
                                <span class="compare-title">{title_prefix} &nbsp;<code>{p_mode}</code></span>
                                <span class="compare-stat">{right_stat}</span>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        render_result_grid(
                            indices=c_inds,
                            scores=c_scores,
                            score_label=c_slbl,
                            higher_is_better=c_hib,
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
        st.markdown(
            """
            <div class="sec-bar">
                <h4 class="sec-title">图像预处理、色彩空间转换与数据增强实验室</h4>
                <span class="sec-meta">任务 1：尺寸归一化、RGB/HSV 分解、几何仿射与像素退化实时对比</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if dataset is None:
            st.warning("请先生成 `data/processed/dataset.npz`。")
        else:
            lab_c1, lab_c2 = st.columns([1.15, 2.85], gap="large")
            with lab_c1:
                with st.container(border=True):
                    lab_src = st.radio(
                        "样本来源",
                        ["query", "upload"],
                        format_func=lambda x: "查询集样本" if x == "query" else "上传图片",
                        horizontal=True,
                    )
                    if lab_src == "query":
                        lab_idx = st.number_input(
                            "查询样本编号",
                            min_value=0,
                            max_value=len(dataset["query_images"]) - 1,
                            value=12,
                            step=1,
                        )
                        base_img = dataset["query_images"][int(lab_idx)]
                        base_caption = f"Query #{int(lab_idx)} ({format_class_label(dataset['class_names'][int(dataset['query_labels'][int(lab_idx)])], True)})"
                    else:
                        lab_up = st.file_uploader("上传实验图像", type=["png", "jpg", "jpeg"], key="lab_uploader")
                        if lab_up is not None:
                            base_img = np.array(Image.open(lab_up).convert("RGB"), dtype=np.uint8)
                            base_caption = "自定义上传图像"
                        else:
                            base_img = dataset["query_images"][0]
                            base_caption = "默认示例图像"

                    st.markdown('<div class="rail-section" style="margin-top:0.75rem;">增强超参数调节</div>', unsafe_allow_html=True)
                    target_size = st.select_slider("尺寸归一化分辨率", options=[32, 64, 128, 224], value=128)
                    rot_angle = st.slider("仿射旋转角度 (°)", min_value=-45, max_value=45, value=15, step=5)
                    do_flip = st.checkbox("水平翻转 (Horizontal Flip)", value=True)
                    scale_factor = st.slider("中心缩放倍数 (Scale)", min_value=0.80, max_value=1.50, value=1.20, step=0.05)
                    noise_std = st.slider("高斯噪声标准差 (σ)", min_value=0.0, max_value=35.0, value=16.0, step=2.0)
                    blur_k = st.select_slider("高斯模糊核大小 (ksize)", options=[1, 3, 5, 7, 9], value=5)
                    contrast_gain = st.slider("对比度缩放因子", min_value=0.60, max_value=1.80, value=1.35, step=0.05)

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
                _render_hsv_tile(r1[0], resized, f"原图 RGB ({target_size}×{target_size})")
                _render_hsv_tile(r1[1], r_ch, "RGB - R 通道")
                _render_hsv_tile(r1[2], g_ch, "RGB - G 通道")
                _render_hsv_tile(r1[3], b_ch, "RGB - B 通道")

                st.markdown("<div style='height:0.45rem'></div>", unsafe_allow_html=True)

                r2 = st.columns(4, gap="small")
                h_vis = cv2.cvtColor(
                    cv2.applyColorMap(
                        (hsv[:, :, 0].astype(np.float32) * (255.0 / 179.0)).astype(np.uint8),
                        cv2.COLORMAP_HSV,
                    ),
                    cv2.COLOR_BGR2RGB,
                )
                _render_hsv_tile(r2[0], h_vis, "HSV - H 色相")
                _render_hsv_tile(r2[1], hsv[:, :, 1], "HSV - S 饱和度")
                _render_hsv_tile(r2[2], geo_img, f"几何增强 ({rot_angle}° / {scale_factor}×)")
                _render_hsv_tile(r2[3], pix_img, f"像素增强 (σ={noise_std:.0f} / k={blur_k})")

                st.caption(f"当前展示样本：{base_caption}")

                # Live Histogram Comparison (explicit white background)
                apply_publication_style()
                fig_h, (ax_rgb, ax_hsv) = plt.subplots(1, 2, figsize=(10.5, 3.1), facecolor="#FFFFFF")
                ax_rgb.set_facecolor("#FFFFFF")
                ax_hsv.set_facecolor("#FFFFFF")
                for ch_i, (col, lbl) in enumerate([("#DC2626", "R"), ("#059669", "G"), ("#1D4ED8", "B")]):
                    hist_orig = cv2.calcHist([resized], [ch_i], None, [32], [0, 256]).ravel()
                    hist_pix = cv2.calcHist([pix_img], [ch_i], None, [32], [0, 256]).ravel()
                    ax_rgb.plot(hist_orig / max(hist_orig.sum(), 1e-6), color=col, linewidth=1.8, label=f"原图 {lbl}")
                    ax_rgb.plot(hist_pix / max(hist_pix.sum(), 1e-6), color=col, linewidth=1.3, linestyle="--", alpha=0.75, label=f"增强 {lbl}")
                ax_rgb.set_title("RGB 通道归一化直方图对比", fontsize=10.5, color="#0F172A")
                ax_rgb.set_xlabel("Bin (0~31)")
                ax_rgb.set_ylabel("归一化频率")
                ax_rgb.legend(ncol=3, fontsize=7.5)

                hsv_pix = cv2.cvtColor(pix_img, cv2.COLOR_RGB2HSV)
                h_orig = cv2.calcHist([hsv], [0], None, [32], [0, 180]).ravel()
                h_pix = cv2.calcHist([hsv_pix], [0], None, [32], [0, 180]).ravel()
                s_orig = cv2.calcHist([hsv], [1], None, [32], [0, 256]).ravel()
                s_pix = cv2.calcHist([hsv_pix], [1], None, [32], [0, 256]).ravel()
                ax_hsv.plot(h_orig / max(h_orig.sum(), 1e-6), color="#1D4ED8", linewidth=1.9, label="原图 H(色相)")
                ax_hsv.plot(h_pix / max(h_pix.sum(), 1e-6), color="#1D4ED8", linestyle="--", linewidth=1.4, label="增强 H(色相)")
                ax_hsv.plot(s_orig / max(s_orig.sum(), 1e-6), color="#D97706", linewidth=1.9, label="原图 S(饱和度)")
                ax_hsv.plot(s_pix / max(s_pix.sum(), 1e-6), color="#D97706", linestyle="--", linewidth=1.4, label="增强 S(饱和度)")
                ax_hsv.set_title("HSV 色相/饱和度分布变化", fontsize=10.5, color="#0F172A")
                ax_hsv.set_xlabel("Bin (0~31)")
                ax_hsv.legend(ncol=2, fontsize=7.5)
                fig_h.tight_layout()
                st.pyplot(fig_h)
                plt.close(fig_h)

    # =========================================================================
    # TAB 3: Quantitative Experiment Dashboard (Task 7)
    # =========================================================================
    with tab_dashboard:
        st.markdown(
            """
            <div class="sec-bar">
                <h4 class="sec-title">全量定量实验评估看板与出版级图表</h4>
                <span class="sec-meta">任务 7：4,000 Query × 16,000 Gallery 精确评测与 300-DPI 汇总</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        main_csv = METRICS_DIR / "main_comparison.csv"
        if not main_csv.exists():
            st.info("实验指标 CSV 尚未生成，完成 `scripts/04_run_experiments.py` 和 `scripts/05_generate_figures.py` 后将自动展示完整数据看板。")
        else:
            df_main = pd.read_csv(main_csv)
            k1, k2, k3, k4 = st.columns(4, gap="small")
            col_m = next((c for c in df_main.columns if c.lower() in {"method", "name"}), df_main.columns[0])
            col_map = next((c for c in df_main.columns if c.lower() == "map"), None)
            col_p10 = next((c for c in df_main.columns if c.lower() == "p@10"), None)

            if col_map:
                best_row = df_main.loc[df_main[col_map].idxmax()]
                render_kpi_card(k1, "全量最高 mAP", f"{float(best_row[col_map]):.4f}", format_method_name(str(best_row[col_m]), False), tone="hit")
            if col_p10:
                best_p10 = df_main.loc[df_main[col_p10].idxmax()]
                render_kpi_card(k2, "全量最高 Precision@10", f"{float(best_p10[col_p10]):.4f}", format_method_name(str(best_p10[col_m]), False), tone="hit")

            trad_rows = df_main[df_main[col_m].astype(str).str.contains("trad_combined", case=False)]
            if not trad_rows.empty and col_map:
                render_kpi_card(k3, "传统综合基线 mAP", f"{float(trad_rows[col_map].iloc[0]):.4f}", "颜色直方图 + LBP + ORB-BoVW")
            else:
                render_kpi_card(k3, "评测检索方案数", f"{len(df_main)} 组", "传统 / CNN / PCA / 融合")

            idx_csv = METRICS_DIR / "index_benchmark.csv"
            if idx_csv.exists():
                df_idx_tmp = pd.read_csv(idx_csv)
                lat_col = next((c for c in df_idx_tmp.columns if "latency" in c.lower()), None)
                if lat_col:
                    min_lat = float(df_idx_tmp[lat_col].min())
                    render_kpi_card(k4, "Faiss 最快查询延迟", f"{min_lat:.3f} ms", "16,000 图像库近似最近邻检索")
                else:
                    render_kpi_card(k4, "出版级图表数量", f"{len(list(FIGURES_DIR.glob('*.png')))} 张", "300-DPI 高清输出")
            else:
                render_kpi_card(k4, "出版级图表数量", f"{len(list(FIGURES_DIR.glob('*.png')))} 张", "300-DPI 高清输出")

            st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)

            sub1, sub2, sub3, sub4 = st.tabs(
                ["主对比与融合权重曲线", "类别热力图与距离度量", "PCA/Faiss 加速与鲁棒性", "典型案例与微调曲线"]
            )

            def _show_fig_if_exists(fname: str, caption: str) -> None:
                p = FIGURES_DIR / fname
                if p.exists():
                    with st.container(border=True):
                        st.image(str(p), caption=caption, width="stretch")
                else:
                    st.caption(f"（尚未生成图表 `{fname}`）")

            with sub1:
                st.markdown('<div class="box-label">主方法定量对比汇总表 (main_comparison.csv)</div>', unsafe_allow_html=True)
                render_styled_table(
                    df_main,
                    columns=[
                        ("method", "检索方法", "method"),
                        ("feature_dim", "维度", "int"),
                        ("alpha", "最优 α", "f1"),
                        ("P@1", "P@1", "f4"),
                        ("P@5", "P@5", "f4"),
                        ("P@10", "P@10", "f4"),
                        ("P@20", "P@20", "f4"),
                        ("R@10", "R@10", "f4"),
                        ("mAP", "mAP", "f4"),
                        ("avg_latency_ms", "延迟 (ms)", "f3"),
                    ],
                    highlight_max_cols={"P@1", "P@5", "P@10", "P@20", "mAP"},
                    highlight_min_cols={"avg_latency_ms"},
                )
                _show_fig_if_exists("fig02_method_comparison.png", "图 2：16 组检索方案 Precision@1 / P@5 / P@10 / mAP 综合对比")
                _show_fig_if_exists("fig03_alpha_curve.png", "图 3：融合权重 α 敏感性曲线（特征级 vs 分数级融合）")

            with sub2:
                _show_fig_if_exists("fig05_per_class_heatmap.png", "图 5：CIFAR-10 十大类别检索性能热力图与颜色/语义敏感性分析")
                _show_fig_if_exists("fig04_distance_metrics.png", "图 4：余弦相似度 vs 欧氏距离 vs 曼哈顿距离对比")
                dist_csv = METRICS_DIR / "distance_metrics.csv"
                if dist_csv.exists():
                    with st.expander("查看距离度量明细表 (distance_metrics.csv)"):
                        render_styled_table(
                            pd.read_csv(dist_csv),
                            columns=[
                                ("method", "特征方案", "method"),
                                ("metric", "距离度量", "auto"),
                                ("feature_dim", "维度", "int"),
                                ("P@1", "P@1", "f4"),
                                ("P@10", "P@10", "f4"),
                                ("mAP", "mAP", "f4"),
                                ("avg_latency_ms", "延迟 (ms)", "f3"),
                            ],
                            highlight_max_cols={"P@10", "mAP"},
                        )

            with sub3:
                _show_fig_if_exists("fig06_pca_and_faiss_benchmark.png", "图 6：PCA 维度压缩与 Faiss 索引加速效率-精度基准")
                if idx_csv.exists():
                    with st.expander("查看 Faiss 索引加速明细表 (index_benchmark.csv)"):
                        render_styled_table(
                            pd.read_csv(idx_csv),
                            columns=[
                                ("feature", "特征方案", "method"),
                                ("backend", "索引后端", "auto"),
                                ("feature_dim", "维度", "int"),
                                ("build_time_sec", "建库 (s)", "f3"),
                                ("avg_latency_ms", "延迟 (ms)", "f3"),
                                ("speedup_vs_bf", "加速比", "f2"),
                                ("Recall@10", "ANN R@10", "pct"),
                                ("P@10", "P@10", "f4"),
                                ("memory_mb", "内存 (MB)", "f1"),
                            ],
                            highlight_min_cols={"avg_latency_ms"},
                        )
                _show_fig_if_exists("fig07_robustness_comparison.png", "图 7：高斯噪声 / 模糊 / 旋转 / 对比度偏移下的鲁棒性对比")
                rob_csv = METRICS_DIR / "robustness_metrics.csv"
                if rob_csv.exists():
                    with st.expander("查看鲁棒性明细表 (robustness_metrics.csv)"):
                        render_styled_table(
                            pd.read_csv(rob_csv),
                            columns=[
                                ("perturbation", "扰动条件", "auto"),
                                ("method", "检索方法", "method"),
                                ("P@10", "P@10", "f4"),
                                ("mAP", "mAP", "f4"),
                                ("retention_p10_pct", "P@10 保持率 (%)", "f1"),
                                ("retention_map_pct", "mAP 保持率 (%)", "f1"),
                            ],
                        )

            with sub4:
                _show_fig_if_exists("fig01_dataset_and_augmentation.png", "图 1：数据集类别分布与色彩空间/数据增强示例")
                _show_fig_if_exists("fig08_retrieval_cases.png", "图 8：典型检索案例（传统 vs CNN vs 融合 Top-8 可视化）")
                _show_fig_if_exists("fig09_finetune_curve.png", f"图 9：{ft_dev} ResNet-50 领域微调训练收敛曲线")


if __name__ == "__main__":
    main()
