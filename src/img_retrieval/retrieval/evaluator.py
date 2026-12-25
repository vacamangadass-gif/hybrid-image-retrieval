"""Vectorized quantitative retrieval evaluation metrics (Task 7)."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np

from img_retrieval.retrieval.fusion import (
    combine_score_matrices,
    distance_to_similarity,
    minmax_normalize_rows,
)
from img_retrieval.retrieval.metrics import (
    Retriever,
    canonicalize_metric,
    compute_metric_matrix,
    is_higher_better,
    l2_normalize,
)


def _count_total_relevant(
    query_labels: np.ndarray,
    gallery_labels: np.ndarray,
) -> np.ndarray:
    """Count total gallery items matching each query's label."""
    q_labels = np.asarray(query_labels, dtype=np.int64)
    g_labels = np.asarray(gallery_labels, dtype=np.int64)
    unique_g, counts_g = np.unique(g_labels, return_counts=True)
    count_map = dict(zip(unique_g.tolist(), counts_g.tolist(), strict=True))
    return np.array([count_map.get(int(lbl), 0) for lbl in q_labels], dtype=np.int64)


def _eval_relevance_chunk(
    rel: np.ndarray,
    total_rel: np.ndarray,
    ks: Sequence[int],
    map_ks: Sequence[int],
    compute_full_map: bool,
) -> dict[str, np.ndarray]:
    """Compute per-query P@K, R@K, AP@K, and full AP from a boolean relevance matrix ``(B, M)``."""
    b_size, width = rel.shape
    rel_f = rel.astype(np.float64)
    cum_rel = np.cumsum(rel_f, axis=1)
    ranks = np.arange(1, width + 1, dtype=np.float64)[None, :]
    prec_at_i = cum_rel / ranks
    prec_hit = prec_at_i * rel_f

    total_rel_f = total_rel.astype(np.float64)
    has_rel = total_rel > 0
    safe_total = np.where(has_rel, total_rel_f, 1.0)

    out: dict[str, np.ndarray] = {}
    for k in ks:
        if k <= width:
            hits_k = cum_rel[:, k - 1]
            out[f"P@{k}"] = hits_k / float(k)
            out[f"R@{k}"] = np.where(has_rel, hits_k / safe_total, 0.0)

    for mk in map_ks:
        if mk <= width:
            denom = np.minimum(total_rel_f, float(mk))
            valid = denom > 0
            safe_denom = np.where(valid, denom, 1.0)
            out[f"AP@{mk}"] = np.where(
                valid, np.sum(prec_hit[:, :mk], axis=1) / safe_denom, 0.0
            )

    if compute_full_map:
        out["AP"] = np.where(has_rel, np.sum(prec_hit, axis=1) / safe_total, 0.0)

    return out


def _aggregate_per_query(
    per_query: dict[str, np.ndarray],
    ks: Sequence[int],
    map_ks: Sequence[int],
    has_full_map: bool,
) -> dict[str, float]:
    """Aggregate per-query metric arrays into scalar means."""
    summary: dict[str, float] = {}
    for k in ks:
        pk = f"P@{k}"
        if pk in per_query:
            summary[pk] = float(np.mean(per_query[pk]))
    for k in ks:
        rk = f"R@{k}"
        if rk in per_query:
            summary[rk] = float(np.mean(per_query[rk]))
    for mk in map_ks:
        apk = f"AP@{mk}"
        if apk in per_query:
            summary[f"mAP@{mk}"] = float(np.mean(per_query[apk]))
    if has_full_map and "AP" in per_query:
        summary["mAP"] = float(np.mean(per_query["AP"]))
    return summary


def evaluate_ranked_indices(
    ranked_indices: np.ndarray,
    query_labels: np.ndarray,
    gallery_labels: np.ndarray,
    ks: Sequence[int] = (1, 5, 10, 20),
    map_ks: Sequence[int] = (10, 20),
    compute_full_map: bool = True,
) -> dict[str, Any]:
    """Evaluate exact P@K, R@K, mAP@K, and optional full mAP from ranked gallery indices.

    Args:
        ranked_indices: Shape ``(N_q, M)`` int array of gallery indices sorted best-first.
            When ``M == len(gallery_labels)`` and ``compute_full_map=True``, computes exact full mAP.
        query_labels: Shape ``(N_q,)`` int labels.
        gallery_labels: Shape ``(N_g,)`` int labels.
        ks: Cutoffs for Precision@K and Recall@K.
        map_ks: Cutoffs for mAP@K.
        compute_full_map: Whether to compute full mAP (requires ``M == len(gallery_labels)``).

    Returns:
        Dict with ``"summary"`` (scalar floats) and ``"per_query"`` (1D float64 arrays).
    """
    idx = np.asarray(ranked_indices, dtype=np.int64)
    q_labels = np.asarray(query_labels, dtype=np.int64)
    g_labels = np.asarray(gallery_labels, dtype=np.int64)

    if idx.ndim != 2 or idx.shape[0] != q_labels.shape[0]:
        raise ValueError(
            f"Shape mismatch: ranked_indices={idx.shape}, query_labels={q_labels.shape}."
        )

    full_map = bool(compute_full_map and idx.shape[1] == g_labels.shape[0])
    total_rel = _count_total_relevant(q_labels, g_labels)

    # Handle invalid indices (-1 from Faiss if k > n_gallery) safely as non-relevant.
    valid_mask = (idx >= 0) & (idx < g_labels.shape[0])
    safe_idx = np.where(valid_mask, idx, 0)
    retrieved_labels = g_labels[safe_idx]
    rel = valid_mask & (retrieved_labels == q_labels[:, None])

    per_query = _eval_relevance_chunk(
        rel=rel,
        total_rel=total_rel,
        ks=ks,
        map_ks=map_ks,
        compute_full_map=full_map,
    )
    summary = _aggregate_per_query(per_query, ks=ks, map_ks=map_ks, has_full_map=full_map)
    return {"summary": summary, "per_query": per_query}


def evaluate_score_matrix(
    scores: np.ndarray,
    query_labels: np.ndarray,
    gallery_labels: np.ndarray,
    higher_better: bool = True,
    ks: Sequence[int] = (1, 5, 10, 20),
    map_ks: Sequence[int] = (10, 20),
    chunk_size: int = 512,
    return_topk: int = 0,
) -> dict[str, Any]:
    """Evaluate full exact P@K, R@K, mAP@K, and mAP from an ``(N_q, N_g)`` score/distance matrix."""
    s_mat = np.asarray(scores, dtype=np.float32)
    q_labels = np.asarray(query_labels, dtype=np.int64)
    g_labels = np.asarray(gallery_labels, dtype=np.int64)
    if s_mat.ndim != 2 or s_mat.shape != (q_labels.shape[0], g_labels.shape[0]):
        raise ValueError(
            f"Expected scores shape ({q_labels.shape[0]}, {g_labels.shape[0]}), got {s_mat.shape}."
        )

    n_q, n_g = s_mat.shape
    total_rel = _count_total_relevant(q_labels, g_labels)
    per_query: dict[str, np.ndarray] = {}
    topk_k = min(int(return_topk), n_g) if return_topk > 0 else 0
    topk_idx = np.empty((n_q, topk_k), dtype=np.int64) if topk_k > 0 else None
    topk_val = np.empty((n_q, topk_k), dtype=np.float32) if topk_k > 0 else None

    step = max(1, int(chunk_size))
    for start in range(0, n_q, step):
        end = min(start + step, n_q)
        chunk = s_mat[start:end]
        sort_key = -chunk if higher_better else chunk
        order = np.argsort(sort_key, axis=1, kind="stable")
        if topk_k > 0 and topk_idx is not None and topk_val is not None:
            topk_idx[start:end] = order[:, :topk_k]
            topk_val[start:end] = np.take_along_axis(chunk, order[:, :topk_k], axis=1)

        rel = g_labels[order] == q_labels[start:end, None]
        chunk_res = _eval_relevance_chunk(
            rel=rel,
            total_rel=total_rel[start:end],
            ks=ks,
            map_ks=map_ks,
            compute_full_map=True,
        )
        for key, vals in chunk_res.items():
            if key not in per_query:
                per_query[key] = np.empty(n_q, dtype=np.float64)
            per_query[key][start:end] = vals

    summary = _aggregate_per_query(per_query, ks=ks, map_ks=map_ks, has_full_map=True)
    result: dict[str, Any] = {"summary": summary, "per_query": per_query}
    if topk_k > 0:
        result["topk_indices"] = topk_idx
        result["topk_scores"] = topk_val
    return result


def evaluate_features(
    query_features: np.ndarray,
    gallery_features: np.ndarray,
    query_labels: np.ndarray,
    gallery_labels: np.ndarray,
    metric: str = "cosine",
    ks: Sequence[int] = (1, 5, 10, 20),
    map_ks: Sequence[int] = (10, 20),
    chunk_size: int = 256,
    normalize_for_cosine: bool = True,
    return_topk: int = 0,
    n_jobs: int | None = None,
) -> dict[str, Any]:
    """Stream-evaluate exact P@K, R@K, mAP@K, and full mAP directly from feature matrices.

    Computes similarity/distance chunks without materializing a full ``(N_q, N_g)`` matrix.
    """
    canon = canonicalize_metric(metric)
    higher = is_higher_better(canon)
    q_labels = np.asarray(query_labels, dtype=np.int64)
    g_labels = np.asarray(gallery_labels, dtype=np.int64)
    q_arr = np.asarray(query_features, dtype=np.float32)
    g_arr = np.asarray(gallery_features, dtype=np.float32)

    n_q = q_arr.shape[0]
    n_g = g_arr.shape[0]
    if n_q != q_labels.shape[0] or n_g != g_labels.shape[0]:
        raise ValueError("Feature row counts must match label lengths.")

    if canon == "cosine" and normalize_for_cosine:
        q_use = l2_normalize(q_arr)
        g_use = l2_normalize(g_arr)
    else:
        q_use = np.ascontiguousarray(q_arr, dtype=np.float32)
        g_use = np.ascontiguousarray(g_arr, dtype=np.float32)

    g_norm2: np.ndarray | None = None
    if canon == "euclidean":
        g_norm2 = np.sum(g_use.astype(np.float64) ** 2, axis=1, keepdims=True).T

    total_rel = _count_total_relevant(q_labels, g_labels)
    per_query: dict[str, np.ndarray] = {}
    topk_k = min(int(return_topk), n_g) if return_topk > 0 else 0
    topk_idx = np.empty((n_q, topk_k), dtype=np.int64) if topk_k > 0 else None
    topk_val = np.empty((n_q, topk_k), dtype=np.float32) if topk_k > 0 else None

    step = max(1, int(chunk_size))
    for start in range(0, n_q, step):
        end = min(start + step, n_q)
        q_chunk = q_use[start:end]

        if canon == "cosine":
            s_chunk = q_chunk @ g_use.T
            if normalize_for_cosine:
                np.clip(s_chunk, -1.0, 1.0, out=s_chunk)
        elif canon == "euclidean":
            q_norm2 = np.sum(q_chunk.astype(np.float64) ** 2, axis=1, keepdims=True)
            dot = (q_chunk @ g_use.T).astype(np.float64)
            dist_sq = np.maximum(q_norm2 + g_norm2 - 2.0 * dot, 0.0)  # type: ignore[operator]
            s_chunk = np.sqrt(dist_sq).astype(np.float32, copy=False)
        else:
            s_chunk = compute_metric_matrix(
                q_chunk,
                g_use,
                metric="manhattan",
                batch_size=min(step, 64),
                n_jobs=n_jobs,
            )

        sort_key = -s_chunk if higher else s_chunk
        order = np.argsort(sort_key, axis=1, kind="stable")
        if topk_k > 0 and topk_idx is not None and topk_val is not None:
            topk_idx[start:end] = order[:, :topk_k]
            topk_val[start:end] = np.take_along_axis(s_chunk, order[:, :topk_k], axis=1)

        rel = g_labels[order] == q_labels[start:end, None]
        chunk_res = _eval_relevance_chunk(
            rel=rel,
            total_rel=total_rel[start:end],
            ks=ks,
            map_ks=map_ks,
            compute_full_map=True,
        )
        for key, vals in chunk_res.items():
            if key not in per_query:
                per_query[key] = np.empty(n_q, dtype=np.float64)
            per_query[key][start:end] = vals

    summary = _aggregate_per_query(per_query, ks=ks, map_ks=map_ks, has_full_map=True)
    result: dict[str, Any] = {"summary": summary, "per_query": per_query}
    if topk_k > 0:
        result["topk_indices"] = topk_idx
        result["topk_scores"] = topk_val
    return result


def evaluate_score_fusion_sweep(
    q_trad: np.ndarray,
    q_cnn: np.ndarray,
    g_trad: np.ndarray,
    g_cnn: np.ndarray,
    query_labels: np.ndarray,
    gallery_labels: np.ndarray,
    alphas: Iterable[float],
    metric_trad: str = "cosine",
    metric_cnn: str = "cosine",
    ks: Sequence[int] = (1, 5, 10, 20),
    map_ks: Sequence[int] = (10, 20),
    chunk_size: int = 256,
    return_topk: int = 0,
) -> dict[float, dict[str, Any]]:
    """Evaluate score-level fusion across multiple ``alpha`` values in a single chunked pass.

    Computes the normalized traditional and CNN similarity matrices once per query chunk,
    then evaluates every ``alpha`` in ``alphas`` without redundant matrix multiplications.
    """
    alpha_list = [round(float(a), 6) for a in alphas]
    m_t = canonicalize_metric(metric_trad)
    m_c = canonicalize_metric(metric_cnn)

    q_labels = np.asarray(query_labels, dtype=np.int64)
    g_labels = np.asarray(gallery_labels, dtype=np.int64)
    qt = l2_normalize(q_trad) if m_t == "cosine" else np.ascontiguousarray(q_trad, dtype=np.float32)
    qc = l2_normalize(q_cnn) if m_c == "cosine" else np.ascontiguousarray(q_cnn, dtype=np.float32)
    gt = l2_normalize(g_trad) if m_t == "cosine" else np.ascontiguousarray(g_trad, dtype=np.float32)
    gc = l2_normalize(g_cnn) if m_c == "cosine" else np.ascontiguousarray(g_cnn, dtype=np.float32)

    n_q = qt.shape[0]
    n_g = gt.shape[0]
    total_rel = _count_total_relevant(q_labels, g_labels)
    topk_k = min(int(return_topk), n_g) if return_topk > 0 else 0

    per_alpha_pq: dict[float, dict[str, np.ndarray]] = {a: {} for a in alpha_list}
    per_alpha_idx: dict[float, np.ndarray] = {}
    per_alpha_val: dict[float, np.ndarray] = {}
    if topk_k > 0:
        for a in alpha_list:
            per_alpha_idx[a] = np.empty((n_q, topk_k), dtype=np.int64)
            per_alpha_val[a] = np.empty((n_q, topk_k), dtype=np.float32)

    step = max(1, int(chunk_size))
    for start in range(0, n_q, step):
        end = min(start + step, n_q)
        raw_t = compute_metric_matrix(
            qt[start:end], gt, metric=m_t, normalize_for_cosine=False, batch_size=step
        )
        raw_c = compute_metric_matrix(
            qc[start:end], gc, metric=m_c, normalize_for_cosine=False, batch_size=step
        )
        norm_t = minmax_normalize_rows(distance_to_similarity(raw_t, metric=m_t))
        norm_c = minmax_normalize_rows(distance_to_similarity(raw_c, metric=m_c))

        for a in alpha_list:
            fused = combine_score_matrices(
                norm_t, norm_c, alpha=a, metric_trad="cosine", metric_cnn="cosine", normalize=False
            )
            order = np.argsort(-fused, axis=1, kind="stable")
            if topk_k > 0:
                per_alpha_idx[a][start:end] = order[:, :topk_k]
                per_alpha_val[a][start:end] = np.take_along_axis(
                    fused, order[:, :topk_k], axis=1
                )
            rel = g_labels[order] == q_labels[start:end, None]
            chunk_res = _eval_relevance_chunk(
                rel=rel,
                total_rel=total_rel[start:end],
                ks=ks,
                map_ks=map_ks,
                compute_full_map=True,
            )
            pq = per_alpha_pq[a]
            for key, vals in chunk_res.items():
                if key not in pq:
                    pq[key] = np.empty(n_q, dtype=np.float64)
                pq[key][start:end] = vals

    results: dict[float, dict[str, Any]] = {}
    for a in alpha_list:
        pq = per_alpha_pq[a]
        entry: dict[str, Any] = {
            "summary": _aggregate_per_query(pq, ks=ks, map_ks=map_ks, has_full_map=True),
            "per_query": pq,
        }
        if topk_k > 0:
            entry["topk_indices"] = per_alpha_idx[a]
            entry["topk_scores"] = per_alpha_val[a]
        results[a] = entry
    return results


def compute_per_class_metrics(
    per_query: dict[str, np.ndarray],
    query_labels: np.ndarray,
    class_names: Sequence[str] | None = None,
    ks: Sequence[int] = (1, 5, 10, 20),
    map_ks: Sequence[int] = (10, 20),
) -> list[dict[str, Any]]:
    """Aggregate per-query evaluation results into a per-class metrics list."""
    q_labels = np.asarray(query_labels, dtype=np.int64)
    unique_classes = np.unique(q_labels)
    rows: list[dict[str, Any]] = []

    for cid in unique_classes.tolist():
        mask = q_labels == cid
        cname = (
            str(class_names[cid])
            if class_names is not None and 0 <= cid < len(class_names)
            else str(cid)
        )
        row: dict[str, Any] = {
            "class_id": int(cid),
            "class_name": cname,
            "num_queries": int(np.sum(mask)),
        }
        for k in ks:
            key = f"P@{k}"
            if key in per_query:
                row[key] = float(np.mean(per_query[key][mask]))
        for k in ks:
            key = f"R@{k}"
            if key in per_query:
                row[key] = float(np.mean(per_query[key][mask]))
        for mk in map_ks:
            key = f"AP@{mk}"
            if key in per_query:
                row[f"mAP@{mk}"] = float(np.mean(per_query[key][mask]))
        if "AP" in per_query:
            row["mAP"] = float(np.mean(per_query["AP"][mask]))
        rows.append(row)

    return rows


def compute_ann_recall(
    ann_indices: np.ndarray,
    exact_indices: np.ndarray,
    k: int = 10,
) -> float:
    """Compute Recall@K of approximate neighbors against exact top-K gallery IDs."""
    ann = np.asarray(ann_indices, dtype=np.int64)
    exact = np.asarray(exact_indices, dtype=np.int64)
    if ann.ndim != 2 or exact.ndim != 2 or ann.shape[0] != exact.shape[0]:
        raise ValueError(
            f"Expected matching 2D index arrays, got {ann.shape} vs {exact.shape}."
        )
    kk = min(int(k), ann.shape[1], exact.shape[1])
    if kk <= 0:
        return 0.0

    # Vectorized membership: (N_q, kk, 1) == (N_q, 1, kk) -> fast for kk <= 50.
    matches = np.any(ann[:, :kk, None] == exact[:, None, :kk], axis=2)
    return float(np.mean(np.sum(matches, axis=1) / float(kk)))


def measure_query_latency(
    retriever: Retriever,
    query_features: np.ndarray,
    top_k: int = 10,
    n_single: int = 300,
    warmup: int = 10,
    seed: int = 42,
) -> tuple[float, float]:
    """Measure average single-query latency (ms) and batched per-query latency (ms)."""
    n_q = query_features.shape[0]
    rng = np.random.default_rng(seed)
    n_eval = min(int(n_single), n_q)
    sample_idx = rng.choice(n_q, size=n_eval, replace=False)

    # Warmup cache / BLAS / Faiss internals.
    for i in range(min(int(warmup), n_q)):
        retriever.search(query_features[i], top_k=top_k)

    single_times: list[float] = []
    for idx in sample_idx:
        _, _, ms = retriever.search(query_features[int(idx)], top_k=top_k)
        single_times.append(ms)
    single_ms = float(np.mean(single_times))

    _, _, batch_ms = retriever.batch_search(query_features, top_k=top_k)
    return single_ms, float(batch_ms)
