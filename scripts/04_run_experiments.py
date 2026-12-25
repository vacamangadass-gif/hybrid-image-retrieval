"""Task 7: Comprehensive quantitative evaluation & experiment runner.

Generates all evaluation artifacts in ``outputs/metrics/``:
  1. main_comparison.csv       - All traditional, CNN, PCA, fine-tuned, and fusion methods
  2. alpha_sweep.csv           - Fusion weight alpha sweep (0.0 -> 1.0) for feature & score fusion
  3. distance_metrics.csv      - Cosine vs Euclidean vs Manhattan comparison
  4. per_class_metrics.csv     - 10-class breakdown across 9 core methods
  5. index_benchmark.csv       - Brute-force vs Faiss FlatIP / IVF-Flat / HNSW benchmark
  6. robustness_metrics.csv    - Clean vs 4 image perturbations on 500 stratified queries
  7. case_studies.json         - Automatically curated success, failure, CNN-win, & fusion-win cases
  8. summary_results.json      - Master structured JSON summary for visualization & report
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd

from img_retrieval.config import ProjectPaths, get_paths, load_config
from img_retrieval.data.preprocess import apply_perturbation
from img_retrieval.features.deep import DeepFeatureExtractor
from img_retrieval.features.traditional import (
    ORBBoVWExtractor,
    combine_traditional_features,
    extract_color_hist_batch,
    extract_lbp_batch,
    load_feature_npz,
)
from img_retrieval.retrieval.evaluator import (
    compute_ann_recall,
    compute_per_class_metrics,
    evaluate_features,
    evaluate_ranked_indices,
    evaluate_score_fusion_sweep,
    measure_query_latency,
)
from img_retrieval.retrieval.fusion import (
    ScoreFusionRetriever,
    fuse_features,
    score_fusion_batch_search,
)
from img_retrieval.retrieval.metrics import Retriever

CIFAR10_ZH: dict[str, str] = {
    "airplane": "飞机",
    "automobile": "汽车",
    "bird": "鸟",
    "cat": "猫",
    "deer": "鹿",
    "dog": "狗",
    "frog": "青蛙",
    "horse": "马",
    "ship": "船",
    "truck": "卡车",
}

SINGLE_METHOD_SPECS: list[tuple[str, str]] = [
    ("color_hist", "traditional"),
    ("lbp", "traditional"),
    ("orb_bovw", "traditional"),
    ("trad_combined", "traditional"),
    ("resnet18", "deep_pretrained"),
    ("resnet50", "deep_pretrained"),
    ("resnet50_pca256", "deep_pca"),
    ("resnet50_pca128", "deep_pca"),
    ("resnet50_ft", "deep_finetuned"),
    ("resnet50_ft_pca256", "deep_finetuned_pca"),
]

FUSION_PAIR_SPECS: list[tuple[str, str, str, str, str]] = [
    # (pair_label, trad_key, cnn_key, feat_method_name, score_method_name)
    (
        "color_hist + resnet50",
        "color_hist",
        "resnet50",
        "feature_fusion_resnet50_color",
        "score_fusion_resnet50_color",
    ),
    (
        "trad_combined + resnet50",
        "trad_combined",
        "resnet50",
        "feature_fusion_resnet50",
        "score_fusion_resnet50",
    ),
    (
        "trad_combined + resnet50_ft",
        "trad_combined",
        "resnet50_ft",
        "feature_fusion_resnet50_ft",
        "score_fusion_resnet50_ft",
    ),
]


def _round_floats(obj: Any, ndigits: int = 6) -> Any:
    if isinstance(obj, float):
        return round(obj, ndigits)
    if isinstance(obj, (np.floating,)):
        return round(float(obj), ndigits)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return _round_floats(obj.tolist(), ndigits)
    if isinstance(obj, dict):
        return {str(k): _round_floats(v, ndigits) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_round_floats(v, ndigits) for v in obj]
    return obj


def _load_dataset(paths: ProjectPaths) -> dict[str, Any]:
    ds_path = paths.dataset_path()
    if not ds_path.is_file():
        raise FileNotFoundError(
            f"Dataset file not found at {ds_path}. Run scripts/01_prepare_data.py first."
        )
    with np.load(ds_path, allow_pickle=False) as data:
        return {
            "gallery_images": data["gallery_images"],
            "gallery_labels": data["gallery_labels"].astype(np.int64),
            "gallery_ids": data["gallery_ids"].astype(np.int64),
            "query_images": data["query_images"],
            "query_labels": data["query_labels"].astype(np.int64),
            "query_ids": data["query_ids"].astype(np.int64),
            "class_names": [str(x) for x in data["class_names"].tolist()],
        }


def _load_all_features(paths: ProjectPaths) -> dict[str, dict[str, Any]]:
    loaded: dict[str, dict[str, Any]] = {}
    for name, category in SINGLE_METHOD_SPECS:
        fpath = paths.feature_path(name)
        if not fpath.is_file():
            print(f"[warn] Missing feature file {fpath}, skipping '{name}'.", flush=True)
            continue
        g_feat, q_feat, meta = load_feature_npz(fpath)
        loaded[name] = {
            "name": name,
            "category": category,
            "gallery": g_feat,
            "query": q_feat,
            "dim": int(g_feat.shape[1]),
            "meta": meta,
        }
    if not loaded:
        raise FileNotFoundError(
            f"No feature .npz files found in {paths.artifacts_features}."
        )
    return loaded


def _measure_score_fusion_latency(
    g_trad: np.ndarray,
    g_cnn: np.ndarray,
    q_trad: np.ndarray,
    q_cnn: np.ndarray,
    alpha: float,
    top_k: int = 10,
    n_single: int = 200,
    warmup: int = 10,
    seed: int = 42,
) -> tuple[float, float]:
    retriever = ScoreFusionRetriever(g_trad, g_cnn, metric_trad="cosine", metric_cnn="cosine")
    n_q = q_trad.shape[0]
    rng = np.random.default_rng(seed)
    n_eval = min(n_single, n_q)
    sample_idx = rng.choice(n_q, size=n_eval, replace=False)

    for i in range(min(warmup, n_q)):
        retriever.search(q_trad[i], q_cnn[i], alpha=alpha, top_k=top_k)

    single_times: list[float] = []
    for idx in sample_idx:
        i = int(idx)
        _, _, ms = retriever.search(q_trad[i], q_cnn[i], alpha=alpha, top_k=top_k)
        single_times.append(ms)
    single_ms = float(np.mean(single_times))

    _, _, batch_ms = score_fusion_batch_search(
        q_trad, q_cnn, g_trad, g_cnn, alpha=alpha, top_k=top_k
    )
    return single_ms, float(batch_ms)


def _select_best_alpha(
    alpha_results: dict[float, dict[str, Any]],
    strict_fusion: bool = True,
) -> tuple[float, float]:
    """Return ``(best_strict_alpha, best_unrestricted_alpha)`` ranked by (mAP, P@10)."""
    all_alphas = sorted(alpha_results.keys())
    best_all = max(
        all_alphas,
        key=lambda a: (
            alpha_results[a]["summary"]["mAP"],
            alpha_results[a]["summary"]["P@10"],
        ),
    )
    interior = [a for a in all_alphas if 0.0 < a < 1.0]
    if strict_fusion and interior:
        best_strict = max(
            interior,
            key=lambda a: (
                alpha_results[a]["summary"]["mAP"],
                alpha_results[a]["summary"]["P@10"],
            ),
        )
    else:
        best_strict = best_all
    return float(best_strict), float(best_all)


def run_alpha_sweep(
    features: dict[str, dict[str, Any]],
    query_labels: np.ndarray,
    gallery_labels: np.ndarray,
    alphas: list[float],
    ks: tuple[int, ...],
    map_ks: tuple[int, ...],
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, dict[str, Any]]]:
    """Experiment 2: Alpha sweep for Feature-level and Score-level fusion."""
    print("\n=== [Exp 2/7] Fusion Weight Alpha Sweep ===", flush=True)
    rows: list[dict[str, Any]] = []
    best_alphas: dict[str, Any] = {}
    best_eval_cache: dict[str, dict[str, Any]] = {}

    for pair_label, trad_key, cnn_key, feat_name, score_name in FUSION_PAIR_SPECS:
        if trad_key not in features or cnn_key not in features:
            print(f"  [skip] Pair '{pair_label}' missing features.", flush=True)
            continue

        t0 = time.perf_counter()
        g_trad = features[trad_key]["gallery"]
        q_trad = features[trad_key]["query"]
        g_cnn = features[cnn_key]["gallery"]
        q_cnn = features[cnn_key]["query"]

        # Feature-level fusion across alpha grid
        feat_results: dict[float, dict[str, Any]] = {}
        for a in alphas:
            g_f = fuse_features(g_trad, g_cnn, alpha=a, weighted=True)
            q_f = fuse_features(q_trad, q_cnn, alpha=a, weighted=True)
            res = evaluate_features(
                q_f,
                g_f,
                query_labels,
                gallery_labels,
                metric="cosine",
                ks=ks,
                map_ks=map_ks,
                normalize_for_cosine=False,
                return_topk=10,
            )
            feat_results[a] = res
            s = res["summary"]
            rows.append(
                {
                    "pair": pair_label,
                    "fusion_type": "feature_fusion",
                    "alpha": round(float(a), 2),
                    "P@1": s["P@1"],
                    "P@5": s["P@5"],
                    "P@10": s["P@10"],
                    "P@20": s["P@20"],
                    "R@10": s["R@10"],
                    "mAP@10": s["mAP@10"],
                    "mAP@20": s["mAP@20"],
                    "mAP": s["mAP"],
                }
            )

        best_f_strict, best_f_all = _select_best_alpha(feat_results, strict_fusion=True)
        best_eval_cache[feat_name] = {
            **feat_results[best_f_strict],
            "alpha": best_f_strict,
            "unrestricted_best_alpha": best_f_all,
            "pair": pair_label,
            "trad_key": trad_key,
            "cnn_key": cnn_key,
            "fusion_type": "feature_fusion",
            "dim": int(g_trad.shape[1] + g_cnn.shape[1]),
        }

        # Score-level fusion across alpha grid (single chunked pass)
        score_results = evaluate_score_fusion_sweep(
            q_trad,
            q_cnn,
            g_trad,
            g_cnn,
            query_labels,
            gallery_labels,
            alphas=alphas,
            metric_trad="cosine",
            metric_cnn="cosine",
            ks=ks,
            map_ks=map_ks,
            return_topk=10,
        )
        for a in alphas:
            a_key = round(float(a), 6)
            s = score_results[a_key]["summary"]
            rows.append(
                {
                    "pair": pair_label,
                    "fusion_type": "score_fusion",
                    "alpha": round(float(a), 2),
                    "P@1": s["P@1"],
                    "P@5": s["P@5"],
                    "P@10": s["P@10"],
                    "P@20": s["P@20"],
                    "R@10": s["R@10"],
                    "mAP@10": s["mAP@10"],
                    "mAP@20": s["mAP@20"],
                    "mAP": s["mAP"],
                }
            )

        best_s_strict, best_s_all = _select_best_alpha(score_results, strict_fusion=True)
        best_eval_cache[score_name] = {
            **score_results[round(best_s_strict, 6)],
            "alpha": best_s_strict,
            "unrestricted_best_alpha": best_s_all,
            "pair": pair_label,
            "trad_key": trad_key,
            "cnn_key": cnn_key,
            "fusion_type": "score_fusion",
            "dim": int(g_trad.shape[1] + g_cnn.shape[1]),
        }

        best_alphas[pair_label] = {
            "feature_fusion": {
                "method": feat_name,
                "best_alpha": best_f_strict,
                "unrestricted_best_alpha": best_f_all,
                "mAP": feat_results[best_f_strict]["summary"]["mAP"],
                "P@10": feat_results[best_f_strict]["summary"]["P@10"],
            },
            "score_fusion": {
                "method": score_name,
                "best_alpha": best_s_strict,
                "unrestricted_best_alpha": best_s_all,
                "mAP": score_results[round(best_s_strict, 6)]["summary"]["mAP"],
                "P@10": score_results[round(best_s_strict, 6)]["summary"]["P@10"],
            },
        }
        dt = time.perf_counter() - t0
        print(
            f"  Pair '{pair_label}' ({dt:.1f}s) | "
            f"Feat best alpha={best_f_strict:.1f} (mAP={feat_results[best_f_strict]['summary']['mAP']:.4f}, "
            f"P@10={feat_results[best_f_strict]['summary']['P@10']:.4f}) | "
            f"Score best alpha={best_s_strict:.1f} (mAP={score_results[round(best_s_strict, 6)]['summary']['mAP']:.4f}, "
            f"P@10={score_results[round(best_s_strict, 6)]['summary']['P@10']:.4f})",
            flush=True,
        )

    return pd.DataFrame(rows), best_alphas, best_eval_cache


def run_main_comparison(
    features: dict[str, dict[str, Any]],
    fusion_cache: dict[str, dict[str, Any]],
    query_labels: np.ndarray,
    gallery_labels: np.ndarray,
    ks: tuple[int, ...],
    map_ks: tuple[int, ...],
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """Experiment 1: Evaluate all standalone and best fusion methods."""
    print("\n=== [Exp 1/7] Main Method Comparison ===", flush=True)
    rows: list[dict[str, Any]] = []
    eval_cache: dict[str, dict[str, Any]] = {}

    for name, category in SINGLE_METHOD_SPECS:
        if name not in features:
            continue
        finfo = features[name]
        g_feat = finfo["gallery"]
        q_feat = finfo["query"]
        meta = finfo["meta"]

        res = evaluate_features(
            q_feat,
            g_feat,
            query_labels,
            gallery_labels,
            metric="cosine",
            ks=ks,
            map_ks=map_ks,
            return_topk=10,
        )
        retriever = Retriever(g_feat, metric="cosine", backend="brute_force")
        single_ms, batch_ms = measure_query_latency(retriever, q_feat, top_k=10, n_single=300)

        eval_cache[name] = res
        s = res["summary"]
        rows.append(
            {
                "method": name,
                "category": category,
                "feature_dim": finfo["dim"],
                "metric": "cosine",
                "alpha": np.nan,
                "P@1": s["P@1"],
                "P@5": s["P@5"],
                "P@10": s["P@10"],
                "P@20": s["P@20"],
                "R@1": s["R@1"],
                "R@5": s["R@5"],
                "R@10": s["R@10"],
                "R@20": s["R@20"],
                "mAP@10": s["mAP@10"],
                "mAP@20": s["mAP@20"],
                "mAP": s["mAP"],
                "avg_latency_ms": single_ms,
                "batch_latency_ms": batch_ms,
                "extract_gallery_sec": float(meta.get("gallery_time_sec", 0.0)),
                "extract_query_sec": float(meta.get("query_time_sec", 0.0)),
            }
        )
        print(
            f"  {name:<20s} dim={finfo['dim']:<4d} | P@1={s['P@1']:.4f} P@10={s['P@10']:.4f} "
            f"mAP={s['mAP']:.4f} | lat={single_ms:.3f}ms",
            flush=True,
        )

    # Add best Feature-level and Score-level fusion methods
    for _, trad_key, cnn_key, feat_name, score_name in FUSION_PAIR_SPECS:
        for fname in (feat_name, score_name):
            if fname not in fusion_cache:
                continue
            fres = fusion_cache[fname]
            alpha = float(fres["alpha"])
            s = fres["summary"]

            t_meta = features[trad_key]["meta"]
            c_meta = features[cnn_key]["meta"]
            ext_g = float(t_meta.get("gallery_time_sec", 0.0)) + float(
                c_meta.get("gallery_time_sec", 0.0)
            )
            ext_q = float(t_meta.get("query_time_sec", 0.0)) + float(
                c_meta.get("query_time_sec", 0.0)
            )

            if fres["fusion_type"] == "feature_fusion":
                g_f = fuse_features(
                    features[trad_key]["gallery"],
                    features[cnn_key]["gallery"],
                    alpha=alpha,
                    weighted=True,
                )
                q_f = fuse_features(
                    features[trad_key]["query"],
                    features[cnn_key]["query"],
                    alpha=alpha,
                    weighted=True,
                )
                ret = Retriever(g_f, metric="cosine", backend="brute_force")
                single_ms, batch_ms = measure_query_latency(ret, q_f, top_k=10, n_single=250)
            else:
                single_ms, batch_ms = _measure_score_fusion_latency(
                    features[trad_key]["gallery"],
                    features[cnn_key]["gallery"],
                    features[trad_key]["query"],
                    features[cnn_key]["query"],
                    alpha=alpha,
                    top_k=10,
                    n_single=200,
                )

            eval_cache[fname] = fres
            rows.append(
                {
                    "method": fname,
                    "category": fres["fusion_type"],
                    "feature_dim": int(fres["dim"]),
                    "metric": "cosine",
                    "alpha": round(alpha, 2),
                    "P@1": s["P@1"],
                    "P@5": s["P@5"],
                    "P@10": s["P@10"],
                    "P@20": s["P@20"],
                    "R@1": s["R@1"],
                    "R@5": s["R@5"],
                    "R@10": s["R@10"],
                    "R@20": s["R@20"],
                    "mAP@10": s["mAP@10"],
                    "mAP@20": s["mAP@20"],
                    "mAP": s["mAP"],
                    "avg_latency_ms": single_ms,
                    "batch_latency_ms": batch_ms,
                    "extract_gallery_sec": ext_g,
                    "extract_query_sec": ext_q,
                }
            )
            print(
                f"  {fname:<30s} a={alpha:.1f} | P@1={s['P@1']:.4f} P@10={s['P@10']:.4f} "
                f"mAP={s['mAP']:.4f} | lat={single_ms:.3f}ms",
                flush=True,
            )

    return pd.DataFrame(rows), eval_cache


def run_distance_metrics_comparison(
    features: dict[str, dict[str, Any]],
    fusion_cache: dict[str, dict[str, Any]],
    query_labels: np.ndarray,
    gallery_labels: np.ndarray,
    metrics_list: list[str],
    ks: tuple[int, ...],
    map_ks: tuple[int, ...],
    skip_manhattan: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Experiment 3: Cosine vs Euclidean vs Manhattan across representative features."""
    print("\n=== [Exp 3/7] Distance Metric Comparison ===", flush=True)
    targets: list[tuple[str, np.ndarray, np.ndarray]] = []
    for key in ("color_hist", "lbp", "trad_combined", "resnet50"):
        if key in features:
            targets.append((key, features[key]["gallery"], features[key]["query"]))

    # Best pretrained feature-level fusion (trad_combined + resnet50)
    fusion_best_meta: dict[str, Any] = {}
    if "feature_fusion_resnet50" in fusion_cache:
        finfo = fusion_cache["feature_fusion_resnet50"]
        alpha = float(finfo["alpha"])
        g_f = fuse_features(
            features[finfo["trad_key"]]["gallery"],
            features[finfo["cnn_key"]]["gallery"],
            alpha=alpha,
            weighted=True,
        )
        q_f = fuse_features(
            features[finfo["trad_key"]]["query"],
            features[finfo["cnn_key"]]["query"],
            alpha=alpha,
            weighted=True,
        )
        targets.append(("feature_fusion_best", g_f, q_f))
        fusion_best_meta = {
            "source_method": "feature_fusion_resnet50",
            "pair": finfo["pair"],
            "alpha": alpha,
            "dim": int(g_f.shape[1]),
        }

    active_metrics = [m for m in metrics_list if not (skip_manhattan and m == "manhattan")]
    rows: list[dict[str, Any]] = []

    for method_name, g_feat, q_feat in targets:
        dim = int(g_feat.shape[1])
        for metric in active_metrics:
            t0 = time.perf_counter()
            chunk_sz = 128 if metric == "manhattan" else 256
            res = evaluate_features(
                q_feat,
                g_feat,
                query_labels,
                gallery_labels,
                metric=metric,
                ks=ks,
                map_ks=map_ks,
                chunk_size=chunk_sz,
            )
            ret = Retriever(g_feat, metric=metric, backend="brute_force")
            n_single = 60 if metric == "manhattan" else 250
            if metric == "manhattan":
                # Measure single-query latency directly and batch on a 400-query slice for fast accurate ms/query
                rng = np.random.default_rng(42)
                sub_idx = rng.choice(len(q_feat), size=min(400, len(q_feat)), replace=False)
                single_ms, batch_ms = measure_query_latency(
                    ret, q_feat[sub_idx], top_k=10, n_single=n_single, warmup=5
                )
            else:
                single_ms, batch_ms = measure_query_latency(
                    ret, q_feat, top_k=10, n_single=n_single, warmup=10
                )

            s = res["summary"]
            rows.append(
                {
                    "method": method_name,
                    "metric": metric,
                    "feature_dim": dim,
                    "P@1": s["P@1"],
                    "P@5": s["P@5"],
                    "P@10": s["P@10"],
                    "P@20": s["P@20"],
                    "R@10": s["R@10"],
                    "mAP@10": s["mAP@10"],
                    "mAP@20": s["mAP@20"],
                    "mAP": s["mAP"],
                    "avg_latency_ms": single_ms,
                    "batch_latency_ms": batch_ms,
                }
            )
            dt = time.perf_counter() - t0
            print(
                f"  {method_name:<20s} | {metric:<9s} | P@10={s['P@10']:.4f} "
                f"mAP={s['mAP']:.4f} | lat={single_ms:.3f}ms ({dt:.1f}s)",
                flush=True,
            )

    return pd.DataFrame(rows), fusion_best_meta


def run_per_class_analysis(
    eval_cache: dict[str, dict[str, Any]],
    query_labels: np.ndarray,
    class_names: list[str],
    ks: tuple[int, ...],
    map_ks: tuple[int, ...],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Experiment 4: Per-class breakdown across all 10 CIFAR-10 classes."""
    print("\n=== [Exp 4/7] Per-Class Performance Analysis ===", flush=True)
    # Use highest-performing fusion (fine-tuned if available, else pretrained) for the canonical fusion columns
    best_feat_key = (
        "feature_fusion_resnet50_ft"
        if "feature_fusion_resnet50_ft" in eval_cache
        else "feature_fusion_resnet50"
    )
    best_score_key = (
        "score_fusion_resnet50_ft"
        if "score_fusion_resnet50_ft" in eval_cache
        else "score_fusion_resnet50"
    )

    method_mapping: list[tuple[str, str]] = [
        ("color_hist", "color_hist"),
        ("lbp", "lbp"),
        ("orb_bovw", "orb_bovw"),
        ("trad_combined", "trad_combined"),
        ("resnet18", "resnet18"),
        ("resnet50", "resnet50"),
        ("resnet50_ft", "resnet50_ft"),
        ("feature_fusion", best_feat_key),
        ("score_fusion", best_score_key),
    ]

    rows: list[dict[str, Any]] = []
    per_method_map: dict[str, dict[str, float]] = {}

    for out_name, src_key in method_mapping:
        if src_key not in eval_cache:
            continue
        cls_rows = compute_per_class_metrics(
            eval_cache[src_key]["per_query"],
            query_labels=query_labels,
            class_names=class_names,
            ks=ks,
            map_ks=map_ks,
        )
        per_method_map[out_name] = {}
        for r in cls_rows:
            rows.append(
                {
                    "method": out_name,
                    "class_id": r["class_id"],
                    "class_name": r["class_name"],
                    "num_queries": r["num_queries"],
                    "P@1": r["P@1"],
                    "P@5": r["P@5"],
                    "P@10": r["P@10"],
                    "P@20": r["P@20"],
                    "R@10": r["R@10"],
                    "mAP@10": r["mAP@10"],
                    "mAP@20": r["mAP@20"],
                    "mAP": r["mAP"],
                }
            )
            per_method_map[out_name][r["class_name"]] = r["mAP"]

    # Also compute pretrained fusion per-class highlights for summary_results.json
    extra_pretrained: dict[str, list[dict[str, Any]]] = {}
    for extra_key in ("feature_fusion_resnet50", "score_fusion_resnet50"):
        if extra_key in eval_cache:
            extra_pretrained[extra_key] = compute_per_class_metrics(
                eval_cache[extra_key]["per_query"],
                query_labels=query_labels,
                class_names=class_names,
                ks=(10,),
                map_ks=(10,),
            )

    # Identify color-reliant vs semantic-reliant classes quantitatively
    highlights: dict[str, Any] = {
        "feature_fusion_source": best_feat_key,
        "score_fusion_source": best_score_key,
        "pretrained_fusion_per_class": extra_pretrained,
    }
    if "color_hist" in per_method_map and "resnet50" in per_method_map:
        color_sorted = sorted(
            class_names, key=lambda c: per_method_map["color_hist"].get(c, 0.0), reverse=True
        )
        cnn_gain_sorted = sorted(
            class_names,
            key=lambda c: per_method_map["resnet50"].get(c, 0.0)
            - per_method_map.get("trad_combined", per_method_map["color_hist"]).get(c, 0.0),
            reverse=True,
        )
        highlights["top_color_reliant_classes"] = [
            {
                "class_name": c,
                "color_hist_mAP": per_method_map["color_hist"][c],
                "trad_combined_mAP": per_method_map.get("trad_combined", {}).get(c, 0.0),
                "resnet50_mAP": per_method_map["resnet50"][c],
            }
            for c in color_sorted[:4]
        ]
        highlights["top_semantic_gain_classes"] = [
            {
                "class_name": c,
                "trad_combined_mAP": per_method_map.get("trad_combined", {}).get(c, 0.0),
                "resnet50_mAP": per_method_map["resnet50"][c],
                "delta_mAP": per_method_map["resnet50"][c]
                - per_method_map.get("trad_combined", {}).get(c, 0.0),
            }
            for c in cnn_gain_sorted[:4]
        ]
        print(
            f"  Top color-reliant classes: {[x['class_name'] for x in highlights['top_color_reliant_classes']]}",
            flush=True,
        )
        print(
            f"  Top semantic-gain classes: {[x['class_name'] for x in highlights['top_semantic_gain_classes']]}",
            flush=True,
        )

    return pd.DataFrame(rows), highlights


def run_index_benchmark(
    features: dict[str, dict[str, Any]],
    fusion_cache: dict[str, dict[str, Any]],
    query_labels: np.ndarray,
    gallery_labels: np.ndarray,
    faiss_cfg: dict[str, Any],
) -> pd.DataFrame:
    """Experiment 5: Brute-force vs Faiss FlatIP, IVF-Flat, and HNSW benchmark."""
    print("\n=== [Exp 5/7] Index Acceleration Benchmark (Brute-Force vs Faiss) ===", flush=True)
    nlist = int(faiss_cfg.get("ivf_nlist", 128))
    nprobe = int(faiss_cfg.get("ivf_nprobe", 16))
    hnsw_m = int(faiss_cfg.get("hnsw_m", 32))
    ef_c = int(faiss_cfg.get("hnsw_ef_construction", 200))
    ef_s = int(faiss_cfg.get("hnsw_ef_search", 64))

    bench_targets: list[tuple[str, np.ndarray, np.ndarray]] = []
    for key in ("resnet50", "resnet50_pca256", "resnet50_pca128"):
        if key in features:
            bench_targets.append((key, features[key]["gallery"], features[key]["query"]))

    if "feature_fusion_resnet50" in fusion_cache:
        finfo = fusion_cache["feature_fusion_resnet50"]
        alpha = float(finfo["alpha"])
        g_f = fuse_features(
            features[finfo["trad_key"]]["gallery"],
            features[finfo["cnn_key"]]["gallery"],
            alpha=alpha,
            weighted=True,
        )
        q_f = fuse_features(
            features[finfo["trad_key"]]["query"],
            features[finfo["cnn_key"]]["query"],
            alpha=alpha,
            weighted=True,
        )
        bench_targets.append(("feature_fusion_best", g_f, q_f))

    backends = ["brute_force", "faiss_flat", "faiss_ivf", "faiss_hnsw"]
    rows: list[dict[str, Any]] = []

    for feat_name, g_feat, q_feat in bench_targets:
        dim = int(g_feat.shape[1])
        exact_idx: np.ndarray | None = None
        bf_single_ms: float | None = None

        for backend in backends:
            retriever = Retriever(
                g_feat,
                metric="cosine",
                backend=backend,
                nlist=nlist,
                nprobe=nprobe,
                hnsw_m=hnsw_m,
                ef_construction=ef_c,
                ef_search=ef_s,
            )
            single_ms, batch_ms = measure_query_latency(
                retriever, q_feat, top_k=10, n_single=500, warmup=20, seed=42
            )
            top20_idx, _, _ = retriever.batch_search(q_feat, top_k=20)

            if backend == "brute_force":
                exact_idx = top20_idx
                bf_single_ms = single_ms
                rec10 = 1.0
                rec20 = 1.0
            else:
                assert exact_idx is not None
                rec10 = compute_ann_recall(top20_idx, exact_idx, k=10)
                rec20 = compute_ann_recall(top20_idx, exact_idx, k=20)

            cls_eval = evaluate_ranked_indices(
                top20_idx,
                query_labels=query_labels,
                gallery_labels=gallery_labels,
                ks=(10,),
                map_ks=(10,),
                compute_full_map=False,
            )
            p10 = cls_eval["summary"]["P@10"]
            map10 = cls_eval["summary"]["mAP@10"]
            speedup = (bf_single_ms / max(single_ms, 1e-9)) if bf_single_ms else 1.0

            params_str = json.dumps(retriever.effective_params, ensure_ascii=False)
            rows.append(
                {
                    "feature": feat_name,
                    "feature_dim": dim,
                    "backend": backend,
                    "index_params": params_str,
                    "build_time_sec": retriever.build_time_sec,
                    "avg_latency_ms": single_ms,
                    "batch_latency_ms": batch_ms,
                    "speedup_vs_bf": speedup,
                    "Recall@10": rec10,
                    "Recall@20": rec20,
                    "P@10": p10,
                    "mAP@10": map10,
                    "memory_mb": retriever.memory_mb,
                }
            )
            print(
                f"  {feat_name:<20s} ({dim:4d}D) | {backend:<11s} | build={retriever.build_time_sec:.3f}s "
                f"| single={single_ms:.4f}ms ({speedup:5.1f}x) | ANN R@10={rec10:.4f} "
                f"| P@10={p10:.4f} | mem={retriever.memory_mb:.1f}MB",
                flush=True,
            )

    return pd.DataFrame(rows)


def _sample_stratified_queries(
    query_labels: np.ndarray,
    samples_per_class: int = 50,
    seed: int = 42,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    chosen: list[np.ndarray] = []
    for cid in np.unique(query_labels):
        cls_indices = np.where(query_labels == cid)[0]
        take = min(int(samples_per_class), len(cls_indices))
        picked = rng.choice(cls_indices, size=take, replace=False)
        chosen.append(np.sort(picked))
    return np.concatenate(chosen, axis=0)


def run_robustness_experiment(
    dataset: dict[str, Any],
    features: dict[str, dict[str, Any]],
    fusion_cache: dict[str, dict[str, Any]],
    paths: ProjectPaths,
    cfg: dict[str, Any],
    device: str = "auto",
    cache_path: Path | None = None,
) -> pd.DataFrame:
    """Experiment 6: Evaluate retrieval robustness under 4 image perturbations on 500 stratified queries."""
    print("\n=== [Exp 6/7] Perturbation Robustness Experiment ===", flush=True)
    rob_cfg = cfg.get("retrieval", {}).get("robustness", {})
    samples_per_class = int(rob_cfg.get("samples_per_class", 50))
    seed = int(rob_cfg.get("seed", 42))
    perturbations: list[str] = list(
        rob_cfg.get(
            "perturbations",
            ["gaussian_noise", "gaussian_blur", "rotation_15", "contrast_shift"],
        )
    )
    trad_cfg = cfg.get("traditional", {})
    trad_img_size = int(trad_cfg.get("image_size", 128))
    n_jobs = int(trad_cfg.get("n_jobs", -1))
    deep_batch_size = int(cfg.get("deep", {}).get("batch_size", 128))

    query_images = dataset["query_images"]
    query_labels = dataset["query_labels"]
    gallery_labels = dataset["gallery_labels"]

    sub_idx = _sample_stratified_queries(
        query_labels, samples_per_class=samples_per_class, seed=seed
    )
    sub_labels = query_labels[sub_idx]
    n_sub = len(sub_idx)
    print(
        f"  Stratified subset: {n_sub} queries ({samples_per_class}/class, seed={seed})",
        flush=True,
    )

    # Determine which fusion configuration to evaluate
    use_ft_fusion = (
        "resnet50_ft" in features
        and "score_fusion_resnet50_ft" in fusion_cache
        and "feature_fusion_resnet50_ft" in fusion_cache
    )
    fusion_cnn_key = "resnet50_ft" if use_ft_fusion else "resnet50"
    feat_alpha = float(
        fusion_cache[
            "feature_fusion_resnet50_ft" if use_ft_fusion else "feature_fusion_resnet50"
        ]["alpha"]
    )
    score_alpha = float(
        fusion_cache[
            "score_fusion_resnet50_ft" if use_ft_fusion else "score_fusion_resnet50"
        ]["alpha"]
    )

    # Load or extract perturbed query features
    cached_data: dict[str, np.ndarray] = {}
    if cache_path is not None and cache_path.is_file():
        print(f"  Loading cached perturbed query features from {cache_path}", flush=True)
        with np.load(cache_path, allow_pickle=False) as npz:
            cached_data = {k: npz[k] for k in npz.files}

    # Initialize extractors only if needed
    need_extract = any(
        f"{kind}__{m}" not in cached_data
        for kind in perturbations
        for m in (
            ["color_hist", "lbp", "trad_combined", "resnet50"]
            + (["resnet50_ft"] if "resnet50_ft" in features else [])
        )
    )

    orb_extractor: ORBBoVWExtractor | None = None
    r50_extractor: DeepFeatureExtractor | None = None
    r50_ft_extractor: DeepFeatureExtractor | None = None

    if need_extract:
        codebook_p = paths.codebook_path("orb_bovw")
        if codebook_p.is_file():
            orb_extractor = ORBBoVWExtractor.load(codebook_p)
        if "resnet50" in features:
            r50_extractor = DeepFeatureExtractor(
                model_name="resnet50", weights_path=None, device=device
            )
            print(f"  Loaded ResNet-50 extractor on device={r50_extractor.device}", flush=True)
        weights_p = paths.model_path("resnet50_ft.pt")
        if "resnet50_ft" in features and weights_p.is_file():
            r50_ft_extractor = DeepFeatureExtractor(
                model_name="resnet50_ft", weights_path=weights_p, device=device
            )
            print(
                f"  Loaded ResNet-50 fine-tuned extractor on device={r50_ft_extractor.device}",
                flush=True,
            )

    conditions = ["clean"] + perturbations
    cond_features: dict[str, dict[str, np.ndarray]] = {}

    # Clean slice directly from pre-extracted features
    cond_features["clean"] = {
        m: features[m]["query"][sub_idx]
        for m in ("color_hist", "lbp", "orb_bovw", "trad_combined", "resnet50", "resnet50_ft")
        if m in features
    }

    for kind in perturbations:
        t0 = time.perf_counter()
        pert_dict: dict[str, np.ndarray] = {}
        expected_keys = ["color_hist", "lbp", "trad_combined", "resnet50"] + (
            ["resnet50_ft"] if "resnet50_ft" in features else []
        )
        if all(f"{kind}__{k}" in cached_data for k in expected_keys):
            for k in expected_keys:
                pert_dict[k] = cached_data[f"{kind}__{k}"].astype(np.float32, copy=False)
            cond_features[kind] = pert_dict
            print(f"  [{kind}] Loaded from cache.", flush=True)
            continue

        pert_imgs = np.stack(
            [
                apply_perturbation(query_images[int(q_i)], kind=kind, seed=seed + int(q_i))
                for q_i in sub_idx
            ],
            axis=0,
        )

        # Traditional features (single pass to also build trad_combined)
        c_cfg = trad_cfg.get("color_hist", {})
        c_feat = extract_color_hist_batch(
            pert_imgs,
            image_size=trad_img_size,
            hsv_global_bins=tuple(c_cfg.get("hsv_global_bins", (16, 4, 4))),
            hsv_grid=tuple(c_cfg.get("hsv_grid", (2, 2))),
            hsv_grid_bins=tuple(c_cfg.get("hsv_grid_bins", (8, 4, 4))),
            rgb_bins=int(c_cfg.get("rgb_bins", 32)),
            n_jobs=n_jobs,
        )
        l_cfg = trad_cfg.get("lbp", {})
        l_feat = extract_lbp_batch(
            pert_imgs,
            image_size=trad_img_size,
            scales=tuple(tuple(s) for s in l_cfg.get("scales", ((8, 1), (16, 2)))),
            grid=tuple(l_cfg.get("grid", (2, 2))),
            method=str(l_cfg.get("method", "uniform")),
            n_jobs=n_jobs,
        )
        pert_dict["color_hist"] = c_feat
        pert_dict["lbp"] = l_feat
        if orb_extractor is not None:
            o_feat = orb_extractor.transform_batch(pert_imgs, n_jobs=n_jobs)
            pert_dict["orb_bovw"] = o_feat
            pert_dict["trad_combined"] = combine_traditional_features(c_feat, l_feat, o_feat)

        # Deep CNN features
        if r50_extractor is not None:
            pert_dict["resnet50"] = r50_extractor.extract_batch(
                pert_imgs, batch_size=deep_batch_size
            )
        if r50_ft_extractor is not None:
            pert_dict["resnet50_ft"] = r50_ft_extractor.extract_batch(
                pert_imgs, batch_size=deep_batch_size
            )

        cond_features[kind] = pert_dict
        for k, arr in pert_dict.items():
            cached_data[f"{kind}__{k}"] = arr
        print(
            f"  [{kind}] Extracted features for {n_sub} perturbed images in {time.perf_counter() - t0:.1f}s",
            flush=True,
        )

    if cache_path is not None and need_extract:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache_path, sub_idx=sub_idx, **cached_data)
        print(f"  Saved robustness feature cache to {cache_path}", flush=True)

    # Evaluate every condition against the CLEAN 16,000 gallery
    eval_methods = ["color_hist", "lbp", "trad_combined", "resnet50"]
    if "resnet50_ft" in features:
        eval_methods.append("resnet50_ft")
    if "trad_combined" in features and fusion_cnn_key in features:
        eval_methods.extend(["feature_fusion", "score_fusion"])

    rows: list[dict[str, Any]] = []
    clean_baselines: dict[str, tuple[float, float]] = {}

    # Pre-build clean fused gallery once
    g_fused_clean: np.ndarray | None = None
    if "trad_combined" in features and fusion_cnn_key in features:
        g_fused_clean = fuse_features(
            features["trad_combined"]["gallery"],
            features[fusion_cnn_key]["gallery"],
            alpha=feat_alpha,
            weighted=True,
        )

    for cond in conditions:
        q_dict = cond_features[cond]
        for method in eval_methods:
            if method == "feature_fusion":
                if "trad_combined" not in q_dict or fusion_cnn_key not in q_dict or g_fused_clean is None:
                    continue
                q_f = fuse_features(
                    q_dict["trad_combined"], q_dict[fusion_cnn_key], alpha=feat_alpha, weighted=True
                )
                res = evaluate_features(
                    q_f,
                    g_fused_clean,
                    sub_labels,
                    gallery_labels,
                    metric="cosine",
                    ks=(1, 5, 10, 20),
                    map_ks=(10, 20),
                    normalize_for_cosine=False,
                )
                s = res["summary"]
            elif method == "score_fusion":
                if "trad_combined" not in q_dict or fusion_cnn_key not in q_dict:
                    continue
                s_res = evaluate_score_fusion_sweep(
                    q_dict["trad_combined"],
                    q_dict[fusion_cnn_key],
                    features["trad_combined"]["gallery"],
                    features[fusion_cnn_key]["gallery"],
                    sub_labels,
                    gallery_labels,
                    alphas=[score_alpha],
                    metric_trad="cosine",
                    metric_cnn="cosine",
                    ks=(1, 5, 10, 20),
                    map_ks=(10, 20),
                )
                s = s_res[round(score_alpha, 6)]["summary"]
            else:
                if method not in q_dict or method not in features:
                    continue
                res = evaluate_features(
                    q_dict[method],
                    features[method]["gallery"],
                    sub_labels,
                    gallery_labels,
                    metric="cosine",
                    ks=(1, 5, 10, 20),
                    map_ks=(10, 20),
                )
                s = res["summary"]

            if cond == "clean":
                clean_baselines[method] = (s["P@10"], s["mAP"])
                ret_p10 = 100.0
                ret_map = 100.0
            else:
                base_p10, base_map = clean_baselines[method]
                ret_p10 = 100.0 * s["P@10"] / max(base_p10, 1e-12)
                ret_map = 100.0 * s["mAP"] / max(base_map, 1e-12)

            rows.append(
                {
                    "perturbation": cond,
                    "method": method,
                    "num_queries": n_sub,
                    "P@1": s["P@1"],
                    "P@5": s["P@5"],
                    "P@10": s["P@10"],
                    "P@20": s["P@20"],
                    "R@10": s["R@10"],
                    "mAP@10": s["mAP@10"],
                    "mAP@20": s["mAP@20"],
                    "mAP": s["mAP"],
                    "retention_p10_pct": ret_p10,
                    "retention_map_pct": ret_map,
                }
            )
            print(
                f"  {cond:<15s} | {method:<15s} | P@10={s['P@10']:.4f} ({ret_p10:5.1f}%) "
                f"| mAP={s['mAP']:.4f} ({ret_map:5.1f}%)",
                flush=True,
            )

    return pd.DataFrame(rows)


def _pack_method_case(
    eval_obj: dict[str, Any],
    q_idx: int,
    q_label: int,
    gallery_labels: np.ndarray,
    gallery_ids: np.ndarray,
    class_names: list[str],
    top_k: int = 10,
) -> dict[str, Any]:
    inds = eval_obj["topk_indices"][q_idx, :top_k].tolist()
    scores = [round(float(x), 5) for x in eval_obj["topk_scores"][q_idx, :top_k].tolist()]
    labels = [int(gallery_labels[g_i]) for g_i in inds]
    g_ids = [int(gallery_ids[g_i]) for g_i in inds]
    classes = [class_names[lb] for lb in labels]
    is_match = [lb == q_label for lb in labels]
    return {
        "indices": [int(i) for i in inds],
        "gallery_ids": g_ids,
        "scores": scores,
        "labels": labels,
        "classes": classes,
        "is_match": is_match,
        "P@10": round(float(eval_obj["per_query"]["P@10"][q_idx]), 4),
        "AP": round(float(eval_obj["per_query"]["AP"][q_idx]), 4),
    }


def _select_diverse_indices(
    candidates: list[tuple[float, int]],
    query_labels: np.ndarray,
    used_indices: set[int],
    limit: int = 4,
) -> list[int]:
    """Select up to ``limit`` top-scoring unique queries, favoring distinct classes first."""
    candidates_sorted = sorted(candidates, key=lambda x: x[0], reverse=True)
    picked: list[int] = []
    seen_classes: set[int] = set()

    # Pass 1: unique classes
    for _, idx in candidates_sorted:
        if idx in used_indices:
            continue
        cls = int(query_labels[idx])
        if cls in seen_classes:
            continue
        picked.append(idx)
        seen_classes.add(cls)
        used_indices.add(idx)
        if len(picked) >= limit:
            return picked

    # Pass 2: fill remaining slots if needed
    for _, idx in candidates_sorted:
        if idx in used_indices:
            continue
        picked.append(idx)
        used_indices.add(idx)
        if len(picked) >= limit:
            break
    return picked


def build_case_studies(
    dataset: dict[str, Any],
    eval_cache: dict[str, dict[str, Any]],
    best_alphas: dict[str, Any],
) -> dict[str, Any]:
    """Experiment 7: Curate concrete visual retrieval case studies for analysis & plots."""
    print("\n=== [Exp 7/7] Selecting Qualitative Retrieval Case Studies ===", flush=True)
    q_labels = dataset["query_labels"]
    q_ids = dataset["query_ids"]
    g_labels = dataset["gallery_labels"]
    g_ids = dataset["gallery_ids"]
    class_names = dataset["class_names"]
    n_q = len(q_labels)

    trad_key = "trad_combined" if "trad_combined" in eval_cache else "color_hist"
    cnn_pre_key = "resnet50"
    cnn_best_key = "resnet50_ft" if "resnet50_ft" in eval_cache else "resnet50"
    fusion_pre_key = (
        "score_fusion_resnet50"
        if "score_fusion_resnet50" in eval_cache
        else "feature_fusion_resnet50"
    )
    fusion_best_key = (
        "score_fusion_resnet50_ft"
        if "score_fusion_resnet50_ft" in eval_cache
        else fusion_pre_key
    )

    all_detail_keys = [
        k
        for k in (
            "color_hist",
            "trad_combined",
            "resnet50",
            "resnet50_ft",
            "feature_fusion_resnet50",
            "score_fusion_resnet50",
            "feature_fusion_resnet50_ft",
            "score_fusion_resnet50_ft",
        )
        if k in eval_cache
    ]

    used: set[int] = set()

    def _make_record(
        q_idx: int,
        display_methods: list[tuple[str, str]],
        description: str,
    ) -> dict[str, Any]:
        q_lbl = int(q_labels[q_idx])
        methods_dict = {
            alias: _pack_method_case(
                eval_cache[src_k], q_idx, q_lbl, g_labels, g_ids, class_names, top_k=10
            )
            for alias, src_k in display_methods
            if src_k in eval_cache
        }
        all_methods_dict = {
            k: _pack_method_case(
                eval_cache[k], q_idx, q_lbl, g_labels, g_ids, class_names, top_k=10
            )
            for k in all_detail_keys
        }
        return {
            "query_idx": int(q_idx),
            "query_id": int(q_ids[q_idx]),
            "query_label": q_lbl,
            "query_class": class_names[q_lbl],
            "description": description,
            "methods": methods_dict,
            "all_methods": all_methods_dict,
        }

    # (d) Fusion beats BOTH standalone traditional AND standalone CNN (pretrained pair for clearest visual synergy)
    fusion_beats_records: list[dict[str, Any]] = []
    if trad_key in eval_cache and cnn_pre_key in eval_cache and fusion_pre_key in eval_cache:
        t_p10 = eval_cache[trad_key]["per_query"]["P@10"]
        c_p10 = eval_cache[cnn_pre_key]["per_query"]["P@10"]
        f_p10 = eval_cache[fusion_pre_key]["per_query"]["P@10"]
        t_ap = eval_cache[trad_key]["per_query"]["AP"]
        c_ap = eval_cache[cnn_pre_key]["per_query"]["AP"]
        f_ap = eval_cache[fusion_pre_key]["per_query"]["AP"]

        cands_fb: list[tuple[float, int]] = []
        for i in range(n_q):
            max_single_p10 = max(float(t_p10[i]), float(c_p10[i]))
            max_single_ap = max(float(t_ap[i]), float(c_ap[i]))
            # Require fusion to strictly beat both on P@10 (at least +0.2) AND AP, with solid final quality
            if (
                f_p10[i] >= max_single_p10 + 0.2
                and f_ap[i] > max_single_ap + 0.02
                and f_p10[i] >= 0.7
                and t_p10[i] >= 0.2
                and c_p10[i] >= 0.2
            ):
                # Prefer strong visible gain on top-8 as well
                t_hits8 = int(
                    np.sum(g_labels[eval_cache[trad_key]["topk_indices"][i, :8]] == q_labels[i])
                )
                c_hits8 = int(
                    np.sum(
                        g_labels[eval_cache[cnn_pre_key]["topk_indices"][i, :8]] == q_labels[i]
                    )
                )
                f_hits8 = int(
                    np.sum(
                        g_labels[eval_cache[fusion_pre_key]["topk_indices"][i, :8]] == q_labels[i]
                    )
                )
                gain8 = f_hits8 - max(t_hits8, c_hits8)
                if gain8 >= 1:
                    score = gain8 * 2.0 + (f_p10[i] - max_single_p10) * 3.0 + (f_ap[i] - max_single_ap)
                    cands_fb.append((float(score), i))

        # Relax slightly if few strict candidates
        if len(cands_fb) < 4:
            for i in range(n_q):
                max_single_p10 = max(float(t_p10[i]), float(c_p10[i]))
                max_single_ap = max(float(t_ap[i]), float(c_ap[i]))
                if f_p10[i] > max_single_p10 and f_ap[i] > max_single_ap:
                    cands_fb.append(
                        (float((f_p10[i] - max_single_p10) * 2.0 + (f_ap[i] - max_single_ap)), i)
                    )

        for q_idx in _select_diverse_indices(cands_fb, q_labels, used, limit=4):
            desc = (
                f"融合P@10={f_p10[q_idx]:.1f}优于单模态"
                f"({t_p10[q_idx]:.1f}/{c_p10[q_idx]:.1f})"
            )
            fusion_beats_records.append(
                _make_record(
                    q_idx,
                    [
                        ("trad_combined", trad_key),
                        ("resnet50", cnn_pre_key),
                        ("score_fusion", fusion_pre_key),
                    ],
                    description=desc,
                )
            )

    # (c) Traditional fails while CNN & Fusion succeed strongly
    trad_fail_records: list[dict[str, Any]] = []
    if trad_key in eval_cache and cnn_best_key in eval_cache and fusion_best_key in eval_cache:
        t_p10 = eval_cache[trad_key]["per_query"]["P@10"]
        c_p10 = eval_cache[cnn_best_key]["per_query"]["P@10"]
        f_p10 = eval_cache[fusion_best_key]["per_query"]["P@10"]
        f_ap = eval_cache[fusion_best_key]["per_query"]["AP"]
        cands_tf: list[tuple[float, int]] = []
        for i in range(n_q):
            if t_p10[i] <= 0.2 and c_p10[i] >= 0.9 and f_p10[i] >= 0.9:
                cands_tf.append((float((f_p10[i] - t_p10[i]) + f_ap[i]), i))
        for q_idx in _select_diverse_indices(cands_tf, q_labels, used, limit=4):
            desc = f"传统失效({t_p10[q_idx]:.1f})→融合命中({f_p10[q_idx]:.1f})"
            trad_fail_records.append(
                _make_record(
                    q_idx,
                    [
                        ("trad_combined", trad_key),
                        (cnn_best_key, cnn_best_key),
                        ("score_fusion", fusion_best_key),
                    ],
                    description=desc,
                )
            )

    # (a) Clear success cases across diverse classes
    success_records: list[dict[str, Any]] = []
    if trad_key in eval_cache and cnn_best_key in eval_cache and fusion_best_key in eval_cache:
        t_p10 = eval_cache[trad_key]["per_query"]["P@10"]
        c_p10 = eval_cache[cnn_best_key]["per_query"]["P@10"]
        f_p10 = eval_cache[fusion_best_key]["per_query"]["P@10"]
        f_ap = eval_cache[fusion_best_key]["per_query"]["AP"]
        cands_succ: list[tuple[float, int]] = []
        for i in range(n_q):
            if f_p10[i] == 1.0 and c_p10[i] == 1.0 and t_p10[i] >= 0.4:
                cands_succ.append((float(f_ap[i] + 0.3 * t_p10[i]), i))
        if len(cands_succ) < 4:
            for i in range(n_q):
                if f_p10[i] >= 0.9:
                    cands_succ.append((float(f_ap[i]), i))
        for q_idx in _select_diverse_indices(cands_succ, q_labels, used, limit=4):
            desc = f"全命中P@10={f_p10[q_idx]:.1f}, AP={f_ap[q_idx]:.2f}"
            success_records.append(
                _make_record(
                    q_idx,
                    [
                        ("trad_combined", trad_key),
                        (cnn_best_key, cnn_best_key),
                        ("score_fusion", fusion_best_key),
                    ],
                    description=desc,
                )
            )

    # (b) Clear failure cases (e.g., cat/dog, deer/horse, truck/automobile confusion)
    failure_records: list[dict[str, Any]] = []
    if trad_key in eval_cache and cnn_best_key in eval_cache and fusion_best_key in eval_cache:
        t_p10 = eval_cache[trad_key]["per_query"]["P@10"]
        c_p10 = eval_cache[cnn_best_key]["per_query"]["P@10"]
        f_p10 = eval_cache[fusion_best_key]["per_query"]["P@10"]
        f_ap = eval_cache[fusion_best_key]["per_query"]["AP"]
        # Prioritize classic semantically confusing CIFAR-10 classes (cat=3, dog=5, deer=4, bird=2, truck=9, auto=1)
        priority_classes = {3, 5, 4, 2, 9, 1}
        cands_fail: list[tuple[float, int]] = []
        for i in range(n_q):
            if f_p10[i] <= 0.3 and c_p10[i] <= 0.3:
                bonus = 0.5 if int(q_labels[i]) in priority_classes else 0.0
                cands_fail.append((float((1.0 - f_p10[i]) + (1.0 - f_ap[i]) + bonus), i))
        for q_idx in _select_diverse_indices(cands_fail, q_labels, used, limit=4):
            q_lbl = int(q_labels[q_idx])
            top_lbls = [
                int(g_labels[g_i])
                for g_i in eval_cache[fusion_best_key]["topk_indices"][q_idx, :10]
                if int(g_labels[g_i]) != q_lbl
            ]
            if top_lbls:
                vals, cnts = np.unique(top_lbls, return_counts=True)
                confused_cls = class_names[int(vals[int(np.argmax(cnts))])]
                q_zh = CIFAR10_ZH.get(class_names[q_lbl], class_names[q_lbl])
                c_zh = CIFAR10_ZH.get(confused_cls, confused_cls)
                desc = f"{q_zh}易与{c_zh}混淆"
            else:
                desc = f"低命中P@10={f_p10[q_idx]:.1f}"
            failure_records.append(
                _make_record(
                    q_idx,
                    [
                        ("trad_combined", trad_key),
                        (cnn_best_key, cnn_best_key),
                        ("score_fusion", fusion_best_key),
                    ],
                    description=desc,
                )
            )

    # Bonus (e): Cases where color/traditional beats pretrained CNN
    trad_win_records: list[dict[str, Any]] = []
    if "color_hist" in eval_cache and cnn_pre_key in eval_cache:
        ch_p10 = eval_cache["color_hist"]["per_query"]["P@10"]
        c_p10 = eval_cache[cnn_pre_key]["per_query"]["P@10"]
        ch_ap = eval_cache["color_hist"]["per_query"]["AP"]
        cands_tw: list[tuple[float, int]] = []
        for i in range(n_q):
            if ch_p10[i] >= c_p10[i] + 0.3 and ch_p10[i] >= 0.7:
                cands_tw.append((float((ch_p10[i] - c_p10[i]) + ch_ap[i]), i))
        for q_idx in _select_diverse_indices(cands_tw, q_labels, used, limit=2):
            desc = f"颜色特征({ch_p10[q_idx]:.1f})优于预训练R50({c_p10[q_idx]:.1f})"
            trad_win_records.append(
                _make_record(
                    q_idx,
                    [
                        ("color_hist", "color_hist"),
                        ("resnet50", cnn_pre_key),
                        ("score_fusion", fusion_pre_key),
                    ],
                    description=desc,
                )
            )

    print(
        f"  Selected cases: success={len(success_records)}, trad_fail_cnn_win={len(trad_fail_records)}, "
        f"fusion_beats_both={len(fusion_beats_records)}, failure={len(failure_records)}, "
        f"trad_win={len(trad_win_records)}",
        flush=True,
    )

    return {
        "meta": {
            "num_gallery": int(len(g_labels)),
            "num_query": int(len(q_labels)),
            "class_names": class_names,
            "best_alphas": _round_floats(best_alphas, 4),
        },
        "success_cases": success_records,
        "trad_fail_cnn_win": trad_fail_records,
        "fusion_beats_both": fusion_beats_records,
        "failure_cases": failure_records,
        "trad_win_cases": trad_win_records,
    }


def _summarize_best_by_category(main_df: pd.DataFrame) -> dict[str, Any]:
    out: dict[str, Any] = {}
    groups = {
        "best_traditional": main_df[main_df["category"] == "traditional"],
        "best_pretrained_cnn": main_df[main_df["category"].isin(["deep_pretrained", "deep_pca"])],
        "best_finetuned_cnn": main_df[
            main_df["category"].isin(["deep_finetuned", "deep_finetuned_pca"])
        ],
        "best_feature_fusion": main_df[main_df["category"] == "feature_fusion"],
        "best_score_fusion": main_df[main_df["category"] == "score_fusion"],
        "best_overall": main_df,
    }
    for label, sub in groups.items():
        if sub.empty:
            continue
        best_row = sub.sort_values(["mAP", "P@10"], ascending=False).iloc[0]
        out[label] = {
            "method": str(best_row["method"]),
            "feature_dim": int(best_row["feature_dim"]),
            "alpha": None if pd.isna(best_row["alpha"]) else float(best_row["alpha"]),
            "P@1": float(best_row["P@1"]),
            "P@5": float(best_row["P@5"]),
            "P@10": float(best_row["P@10"]),
            "P@20": float(best_row["P@20"]),
            "R@10": float(best_row["R@10"]),
            "mAP@10": float(best_row["mAP@10"]),
            "mAP@20": float(best_row["mAP@20"]),
            "mAP": float(best_row["mAP"]),
            "avg_latency_ms": float(best_row["avg_latency_ms"]),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run full quantitative retrieval, fusion, indexing, and robustness experiments."
    )
    parser.add_argument("--config", type=str, default=None, help="Path to configs/config.yaml")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device for CNN extraction in robustness experiment ('auto', 'cuda', 'cpu')",
    )
    parser.add_argument(
        "--skip-robustness",
        action="store_true",
        help="Skip Experiment 6 (perturbation robustness)",
    )
    parser.add_argument(
        "--skip-manhattan",
        action="store_true",
        help="Skip Manhattan distance in Experiment 3 (fast smoke test only)",
    )
    parser.add_argument(
        "--robustness-cache",
        type=str,
        default=None,
        help="Optional .npz cache path for perturbed robustness query features",
    )
    args = parser.parse_args()

    t_global = time.perf_counter()
    cfg = load_config(args.config)
    paths = get_paths(config=cfg, create=True)

    ret_cfg = cfg.get("retrieval", {})
    ks = tuple(int(k) for k in ret_cfg.get("top_k_list", [1, 5, 10, 20]))
    map_ks = (10, 20)
    alphas = [float(a) for a in ret_cfg.get("alpha_grid", [round(i * 0.1, 1) for i in range(11)])]
    distance_metrics = list(ret_cfg.get("distance_metrics", ["cosine", "euclidean", "manhattan"]))
    faiss_cfg = dict(ret_cfg.get("faiss", {}))

    print(f"Loading dataset from {paths.dataset_path()} ...", flush=True)
    dataset = _load_dataset(paths)
    gallery_labels = dataset["gallery_labels"]
    query_labels = dataset["query_labels"]
    class_names = dataset["class_names"]
    print(
        f"Dataset loaded: gallery={len(gallery_labels)}, query={len(query_labels)}, "
        f"classes={len(class_names)}",
        flush=True,
    )

    print(f"Loading pre-extracted features from {paths.artifacts_features} ...", flush=True)
    features = _load_all_features(paths)
    print(f"Loaded {len(features)} feature sets: {list(features.keys())}", flush=True)

    # Exp 2: Alpha sweep (run first to supply exact optimal alphas to Exp 1, 3, 4, 5, 6, 7)
    alpha_df, best_alphas, fusion_cache = run_alpha_sweep(
        features, query_labels, gallery_labels, alphas=alphas, ks=ks, map_ks=map_ks
    )
    alpha_path = paths.metrics_path("alpha_sweep.csv")
    alpha_df.to_csv(alpha_path, index=False, float_format="%.6f")
    print(f"  -> Saved {alpha_path} ({len(alpha_df)} rows)", flush=True)

    # Exp 1: Main method comparison
    main_df, eval_cache = run_main_comparison(
        features, fusion_cache, query_labels, gallery_labels, ks=ks, map_ks=map_ks
    )
    main_path = paths.metrics_path("main_comparison.csv")
    main_df.to_csv(main_path, index=False, float_format="%.6f")
    print(f"  -> Saved {main_path} ({len(main_df)} rows)", flush=True)

    # Exp 3: Distance metric comparison
    dist_df, fusion_best_meta = run_distance_metrics_comparison(
        features,
        fusion_cache,
        query_labels,
        gallery_labels,
        metrics_list=distance_metrics,
        ks=ks,
        map_ks=map_ks,
        skip_manhattan=args.skip_manhattan,
    )
    dist_path = paths.metrics_path("distance_metrics.csv")
    dist_df.to_csv(dist_path, index=False, float_format="%.6f")
    print(f"  -> Saved {dist_path} ({len(dist_df)} rows)", flush=True)

    # Exp 4: Per-class analysis
    per_class_df, per_class_highlights = run_per_class_analysis(
        eval_cache, query_labels, class_names, ks=ks, map_ks=map_ks
    )
    per_class_path = paths.metrics_path("per_class_metrics.csv")
    per_class_df.to_csv(per_class_path, index=False, float_format="%.6f")
    print(f"  -> Saved {per_class_path} ({len(per_class_df)} rows)", flush=True)

    # Exp 5: Index acceleration benchmark
    index_df = run_index_benchmark(
        features, fusion_cache, query_labels, gallery_labels, faiss_cfg=faiss_cfg
    )
    index_path = paths.metrics_path("index_benchmark.csv")
    index_df.to_csv(index_path, index=False, float_format="%.6f")
    print(f"  -> Saved {index_path} ({len(index_df)} rows)", flush=True)

    # Exp 6: Robustness experiment
    robust_df: pd.DataFrame | None = None
    robust_path = paths.metrics_path("robustness_metrics.csv")
    if not args.skip_robustness:
        cache_p = Path(args.robustness_cache) if args.robustness_cache else None
        robust_df = run_robustness_experiment(
            dataset=dataset,
            features=features,
            fusion_cache=fusion_cache,
            paths=paths,
            cfg=cfg,
            device=args.device,
            cache_path=cache_p,
        )
        robust_df.to_csv(robust_path, index=False, float_format="%.6f")
        print(f"  -> Saved {robust_path} ({len(robust_df)} rows)", flush=True)

    # Exp 7: Case studies
    case_studies = build_case_studies(dataset, eval_cache, best_alphas)
    cases_path = paths.metrics_path("case_studies.json")
    with cases_path.open("w", encoding="utf-8") as f:
        json.dump(_round_floats(case_studies, 5), f, indent=2, ensure_ascii=False)
    print(f"  -> Saved {cases_path}", flush=True)

    # Master summary JSON
    robust_summary: dict[str, Any] = {}
    if robust_df is not None and not robust_df.empty:
        non_clean = robust_df[robust_df["perturbation"] != "clean"]
        for m, grp in non_clean.groupby("method", sort=False):
            clean_row = robust_df[(robust_df["perturbation"] == "clean") & (robust_df["method"] == m)]
            robust_summary[str(m)] = {
                "clean_mAP": float(clean_row["mAP"].iloc[0]) if not clean_row.empty else 0.0,
                "clean_P@10": float(clean_row["P@10"].iloc[0]) if not clean_row.empty else 0.0,
                "mean_perturbed_mAP": float(grp["mAP"].mean()),
                "mean_retention_map_pct": float(grp["retention_map_pct"].mean()),
                "mean_retention_p10_pct": float(grp["retention_p10_pct"].mean()),
                "by_perturbation": {
                    str(r["perturbation"]): {
                        "P@10": float(r["P@10"]),
                        "mAP": float(r["mAP"]),
                        "retention_map_pct": float(r["retention_map_pct"]),
                    }
                    for _, r in grp.iterrows()
                },
            }

    summary_payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_runtime_sec": round(time.perf_counter() - t_global, 2),
        "dataset": {
            "num_gallery": int(len(gallery_labels)),
            "num_query": int(len(query_labels)),
            "num_classes": int(len(class_names)),
            "class_names": class_names,
        },
        "best_by_category": _summarize_best_by_category(main_df),
        "best_alphas": best_alphas,
        "feature_fusion_best_definition": fusion_best_meta,
        "main_comparison": main_df.replace({np.nan: None}).to_dict(orient="records"),
        "distance_metrics_summary": dist_df.to_dict(orient="records"),
        "per_class_highlights": per_class_highlights,
        "index_benchmark_summary": index_df.to_dict(orient="records"),
        "robustness_summary": robust_summary,
        "case_study_counts": {
            "success_cases": len(case_studies["success_cases"]),
            "trad_fail_cnn_win": len(case_studies["trad_fail_cnn_win"]),
            "fusion_beats_both": len(case_studies["fusion_beats_both"]),
            "failure_cases": len(case_studies["failure_cases"]),
            "trad_win_cases": len(case_studies["trad_win_cases"]),
        },
        "output_files": {
            "main_comparison": str(main_path),
            "alpha_sweep": str(alpha_path),
            "distance_metrics": str(dist_path),
            "per_class_metrics": str(per_class_path),
            "index_benchmark": str(index_path),
            "robustness_metrics": str(robust_path) if robust_df is not None else None,
            "case_studies": str(cases_path),
        },
    }

    summary_path = paths.metrics_path("summary_results.json")
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(_round_floats(summary_payload, 6), f, indent=2, ensure_ascii=False)
    print(f"\nAll experiments finished in {time.perf_counter() - t_global:.1f}s -> {summary_path}", flush=True)


if __name__ == "__main__":
    main()
