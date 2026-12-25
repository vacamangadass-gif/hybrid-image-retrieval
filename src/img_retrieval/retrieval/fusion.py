"""Feature-level and Score-level multimodal fusion strategies (Task 5)."""

from __future__ import annotations

import time

import numpy as np

from img_retrieval.retrieval.metrics import (
    canonicalize_metric,
    compute_metric_matrix,
    l2_normalize,
    topk_from_scores,
)


def _validate_alpha(alpha: float) -> float:
    a = float(alpha)
    if not (0.0 <= a <= 1.0):
        raise ValueError(f"Fusion weight alpha must be in [0.0, 1.0], got {alpha}.")
    return a


def fuse_features(
    f_trad: np.ndarray,
    f_cnn: np.ndarray,
    alpha: float = 0.5,
    weighted: bool = True,
) -> np.ndarray:
    """Feature-level fusion of traditional and CNN features.

    Both modalities are independently L2-normalized before fusion:
    - If ``weighted=True`` (default):
      ``concat([sqrt(1 - alpha) * f_trad_norm, sqrt(alpha) * f_cnn_norm])`` then L2-normalized.
      Note that for unit-norm inputs, the inner product of two fused vectors equals
      ``(1 - alpha) * <t1, t2> + alpha * <c1, c2>``.
    - If ``weighted=False``:
      Unweighted concatenation ``concat([f_trad_norm, f_cnn_norm])`` followed by L2-normalization.

    Supports both single 1D vectors ``(D1,), (D2,)`` and 2D batch matrices ``(N, D1), (N, D2)``.
    """
    a = _validate_alpha(alpha)
    t_arr = np.asarray(f_trad, dtype=np.float32)
    c_arr = np.asarray(f_cnn, dtype=np.float32)

    if t_arr.ndim != c_arr.ndim or t_arr.ndim not in (1, 2):
        raise ValueError(
            f"f_trad and f_cnn must both be 1D or both be 2D; got {t_arr.shape} and {c_arr.shape}."
        )
    if t_arr.ndim == 2 and t_arr.shape[0] != c_arr.shape[0]:
        raise ValueError(
            f"Batch size mismatch: f_trad has {t_arr.shape[0]} rows vs f_cnn {c_arr.shape[0]}."
        )

    t_norm = l2_normalize(t_arr)
    c_norm = l2_normalize(c_arr)

    if weighted:
        w_trad = np.float32(np.sqrt(1.0 - a))
        w_cnn = np.float32(np.sqrt(a))
        concat = np.concatenate([w_trad * t_norm, w_cnn * c_norm], axis=-1)
    else:
        concat = np.concatenate([t_norm, c_norm], axis=-1)

    return l2_normalize(concat)


# Alias for callers referencing Task 5 by its full strategy name
feature_level_fusion = fuse_features


def distance_to_similarity(values: np.ndarray, metric: str = "cosine") -> np.ndarray:
    """Convert raw metric outputs into higher-is-better similarity scores.

    - ``cosine``: already similarity, returned as float32.
    - ``euclidean`` / ``manhattan``: distance ``d >= 0`` mapped via ``1 / (1 + d)``.
    """
    canon = canonicalize_metric(metric)
    arr = np.asarray(values, dtype=np.float32)
    if canon == "cosine":
        return arr.copy()
    return (1.0 / (1.0 + np.maximum(arr, 0.0))).astype(np.float32, copy=False)


def minmax_normalize_rows(scores: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Min-max normalize scores per query into ``[0, 1]`` (supports 1D or 2D arrays)."""
    arr = np.asarray(scores, dtype=np.float32)
    if arr.ndim == 1:
        s_min = float(np.min(arr))
        s_max = float(np.max(arr))
        denom = s_max - s_min
        if denom <= eps:
            return np.zeros_like(arr, dtype=np.float32)
        out = (arr - s_min) / denom
        return np.clip(out, 0.0, 1.0).astype(np.float32, copy=False)

    if arr.ndim == 2:
        s_min = np.min(arr, axis=1, keepdims=True)
        s_max = np.max(arr, axis=1, keepdims=True)
        denom = s_max - s_min
        valid = denom > eps
        safe_denom = np.where(valid, denom, 1.0)
        out = np.where(valid, (arr - s_min) / safe_denom, 0.0)
        return np.clip(out, 0.0, 1.0).astype(np.float32, copy=False)

    raise ValueError(f"Expected 1D or 2D array, got shape {arr.shape}.")


def combine_score_matrices(
    s_trad: np.ndarray,
    s_cnn: np.ndarray,
    alpha: float = 0.5,
    metric_trad: str = "cosine",
    metric_cnn: str = "cosine",
    normalize: bool = True,
) -> np.ndarray:
    """Combine traditional and CNN similarity/distance matrices via score-level fusion.

    Computes ``S_final = alpha * S_cnn_norm + (1 - alpha) * S_trad_norm``.
    """
    a = _validate_alpha(alpha)
    sim_t = distance_to_similarity(s_trad, metric=metric_trad)
    sim_c = distance_to_similarity(s_cnn, metric=metric_cnn)
    if sim_t.shape != sim_c.shape:
        raise ValueError(
            f"Score shape mismatch: s_trad={sim_t.shape} vs s_cnn={sim_c.shape}."
        )
    if normalize:
        sim_t = minmax_normalize_rows(sim_t)
        sim_c = minmax_normalize_rows(sim_c)
    fused = np.float32(a) * sim_c + np.float32(1.0 - a) * sim_t
    return np.asarray(fused, dtype=np.float32)


def score_fusion_search(
    q_trad: np.ndarray,
    q_cnn: np.ndarray,
    g_trad: np.ndarray,
    g_cnn: np.ndarray,
    alpha: float = 0.5,
    top_k: int = 10,
    metric_trad: str = "cosine",
    metric_cnn: str = "cosine",
) -> tuple[np.ndarray, np.ndarray, float]:
    """Single-query score-level fusion search (designed for interactive Web UI).

    Args:
        q_trad: 1D traditional query feature ``(D_t,)``.
        q_cnn: 1D CNN query feature ``(D_c,)``.
        g_trad: 2D traditional gallery matrix ``(N_g, D_t)``.
        g_cnn: 2D CNN gallery matrix ``(N_g, D_c)``.
        alpha: Weight on CNN similarity in ``[0, 1]``; traditional gets ``1 - alpha``.
        top_k: Number of top gallery results to return.
        metric_trad: Distance/similarity metric for traditional modality.
        metric_cnn: Distance/similarity metric for CNN modality.

    Returns:
        ``(indices, fused_scores, elapsed_ms)`` sorted descending by fused similarity.
    """
    _validate_alpha(alpha)
    if g_trad.shape[0] != g_cnn.shape[0]:
        raise ValueError(
            f"Gallery size mismatch: g_trad={g_trad.shape[0]} vs g_cnn={g_cnn.shape[0]}."
        )

    t0 = time.perf_counter()
    s_trad = compute_metric_matrix(q_trad, g_trad, metric=metric_trad)
    s_cnn = compute_metric_matrix(q_cnn, g_cnn, metric=metric_cnn)
    s_final = combine_score_matrices(
        s_trad,
        s_cnn,
        alpha=alpha,
        metric_trad=metric_trad,
        metric_cnn=metric_cnn,
        normalize=True,
    )
    indices, scores = topk_from_scores(s_final, top_k=top_k, higher_better=True)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return indices, scores, float(elapsed_ms)


def score_fusion_batch_search(
    q_trad: np.ndarray,
    q_cnn: np.ndarray,
    g_trad: np.ndarray,
    g_cnn: np.ndarray,
    alpha: float = 0.5,
    top_k: int = 20,
    metric_trad: str = "cosine",
    metric_cnn: str = "cosine",
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Chunked batch score-level fusion retrieval."""
    _validate_alpha(alpha)
    qt = np.asarray(q_trad, dtype=np.float32)
    qc = np.asarray(q_cnn, dtype=np.float32)
    gt = np.asarray(g_trad, dtype=np.float32)
    gc = np.asarray(g_cnn, dtype=np.float32)

    if qt.ndim != 2 or qc.ndim != 2 or qt.shape[0] != qc.shape[0]:
        raise ValueError(
            f"Expected 2D query matrices with equal rows, got {qt.shape} and {qc.shape}."
        )
    if gt.ndim != 2 or gc.ndim != 2 or gt.shape[0] != gc.shape[0]:
        raise ValueError(
            f"Expected 2D gallery matrices with equal rows, got {gt.shape} and {gc.shape}."
        )

    n_q = qt.shape[0]
    n_g = gt.shape[0]
    k = max(1, min(int(top_k), n_g))

    m_t = canonicalize_metric(metric_trad)
    m_c = canonicalize_metric(metric_cnn)

    t0 = time.perf_counter()
    gt_use = l2_normalize(gt) if m_t == "cosine" else np.ascontiguousarray(gt, dtype=np.float32)
    gc_use = l2_normalize(gc) if m_c == "cosine" else np.ascontiguousarray(gc, dtype=np.float32)

    out_idx = np.empty((n_q, k), dtype=np.int64)
    out_val = np.empty((n_q, k), dtype=np.float32)
    step = max(1, int(batch_size))

    for start in range(0, n_q, step):
        end = min(start + step, n_q)
        qt_chunk = l2_normalize(qt[start:end]) if m_t == "cosine" else qt[start:end]
        qc_chunk = l2_normalize(qc[start:end]) if m_c == "cosine" else qc[start:end]

        s_trad = compute_metric_matrix(
            qt_chunk, gt_use, metric=m_t, normalize_for_cosine=False, batch_size=step
        )
        s_cnn = compute_metric_matrix(
            qc_chunk, gc_use, metric=m_c, normalize_for_cosine=False, batch_size=step
        )
        s_final = combine_score_matrices(
            s_trad,
            s_cnn,
            alpha=alpha,
            metric_trad=m_t,
            metric_cnn=m_c,
            normalize=True,
        )
        c_idx, c_val = topk_from_scores(s_final, top_k=k, higher_better=True)
        out_idx[start:end] = c_idx
        out_val[start:end] = c_val

    avg_query_ms = (time.perf_counter() - t0) * 1000.0 / n_q
    return out_idx, out_val, float(avg_query_ms)


class ScoreFusionRetriever:
    """Stateful score-level fusion retriever that caches pre-normalized gallery matrices.

    Avoids redundant gallery normalization on interactive Web UI queries.
    """

    def __init__(
        self,
        g_trad: np.ndarray,
        g_cnn: np.ndarray,
        metric_trad: str = "cosine",
        metric_cnn: str = "cosine",
    ) -> None:
        if g_trad.ndim != 2 or g_cnn.ndim != 2 or g_trad.shape[0] != g_cnn.shape[0]:
            raise ValueError(
                f"Gallery matrices must be 2D with equal row counts, got {g_trad.shape} and {g_cnn.shape}."
            )
        self.metric_trad = canonicalize_metric(metric_trad)
        self.metric_cnn = canonicalize_metric(metric_cnn)
        self.n_gallery = int(g_trad.shape[0])
        self._g_trad = (
            l2_normalize(g_trad)
            if self.metric_trad == "cosine"
            else np.ascontiguousarray(g_trad, dtype=np.float32)
        )
        self._g_cnn = (
            l2_normalize(g_cnn)
            if self.metric_cnn == "cosine"
            else np.ascontiguousarray(g_cnn, dtype=np.float32)
        )

    def search(
        self,
        q_trad: np.ndarray,
        q_cnn: np.ndarray,
        alpha: float = 0.5,
        top_k: int = 10,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Run a fast single-query score-level fusion search."""
        _validate_alpha(alpha)
        t0 = time.perf_counter()
        qt = l2_normalize(q_trad) if self.metric_trad == "cosine" else np.asarray(q_trad, dtype=np.float32)
        qc = l2_normalize(q_cnn) if self.metric_cnn == "cosine" else np.asarray(q_cnn, dtype=np.float32)

        s_trad = compute_metric_matrix(
            qt, self._g_trad, metric=self.metric_trad, normalize_for_cosine=False
        )
        s_cnn = compute_metric_matrix(
            qc, self._g_cnn, metric=self.metric_cnn, normalize_for_cosine=False
        )
        s_final = combine_score_matrices(
            s_trad,
            s_cnn,
            alpha=alpha,
            metric_trad=self.metric_trad,
            metric_cnn=self.metric_cnn,
            normalize=True,
        )
        indices, scores = topk_from_scores(s_final, top_k=top_k, higher_better=True)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return indices, scores, float(elapsed_ms)
