"""Similarity/distance metrics and exact/ANN retrieval engines (Task 4)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
import time
from typing import Literal

import numpy as np
from scipy.spatial.distance import cdist

MetricName = Literal["cosine", "euclidean", "manhattan"]
BackendName = Literal["brute_force", "faiss_flat", "faiss_ivf", "faiss_hnsw"]

_METRIC_ALIASES: dict[str, MetricName] = {
    "cosine": "cosine",
    "cos": "cosine",
    "ip": "cosine",
    "inner_product": "cosine",
    "euclidean": "euclidean",
    "l2": "euclidean",
    "manhattan": "manhattan",
    "l1": "manhattan",
    "cityblock": "manhattan",
}

_VALID_BACKENDS: set[str] = {
    "brute_force",
    "faiss_flat",
    "faiss_ivf",
    "faiss_hnsw",
}


def canonicalize_metric(metric: str) -> MetricName:
    """Normalize metric name aliases to ``cosine``, ``euclidean``, or ``manhattan``."""
    key = metric.strip().lower()
    if key not in _METRIC_ALIASES:
        raise ValueError(
            f"Unsupported metric '{metric}'. Expected one of: cosine, euclidean, manhattan."
        )
    return _METRIC_ALIASES[key]


def is_higher_better(metric: str) -> bool:
    """Return True if larger values indicate closer matches (cosine), else False."""
    return canonicalize_metric(metric) == "cosine"


def l2_normalize(vectors: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """L2-normalize a 1D vector or 2D row-matrix safely to float32 without NaNs."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim not in (1, 2):
        raise ValueError(f"Expected 1D or 2D array for l2_normalize, got shape {arr.shape}.")
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    safe_norms = np.where(norms > eps, norms, 1.0)
    out = arr / safe_norms
    if np.any(norms <= eps):
        out = np.where(norms > eps, out, 0.0)
    return np.ascontiguousarray(out, dtype=np.float32)


def _as_2d_float32(arr: np.ndarray, name: str) -> tuple[np.ndarray, bool]:
    """Convert 1D or 2D input to contiguous float32 2D array and flag if originally 1D."""
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim == 1:
        return np.ascontiguousarray(a[None, :], dtype=np.float32), True
    if a.ndim == 2:
        return np.ascontiguousarray(a, dtype=np.float32), False
    raise ValueError(f"Expected 1D or 2D array for {name}, got shape {a.shape}.")


def _cdist_manhattan_chunked(
    queries: np.ndarray,
    gallery: np.ndarray,
    chunk_size: int = 64,
    n_jobs: int | None = None,
) -> np.ndarray:
    """Compute Manhattan (L1) distance matrix with low memory via SciPy C-level cdist."""
    n_q, dim = queries.shape
    n_g = gallery.shape[0]
    out = np.empty((n_q, n_g), dtype=np.float32)

    if n_q == 1:
        out[0] = cdist(queries, gallery, metric="cityblock")[0].astype(np.float32, copy=False)
        return out

    ranges = [(s, min(s + chunk_size, n_q)) for s in range(0, n_q, chunk_size)]
    work_ops = n_q * n_g * dim
    if n_jobs is None:
        workers = min(len(ranges), os.cpu_count() or 1) if work_ops >= 20_000_000 else 1
    else:
        workers = max(1, min(n_jobs, len(ranges)))

    if workers <= 1:
        for s, e in ranges:
            out[s:e] = cdist(queries[s:e], gallery, metric="cityblock").astype(
                np.float32, copy=False
            )
        return out

    def _run(span: tuple[int, int]) -> None:
        s, e = span
        out[s:e] = cdist(queries[s:e], gallery, metric="cityblock").astype(
            np.float32, copy=False
        )

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(_run, ranges))
    return out


def compute_metric_matrix(
    queries: np.ndarray,
    gallery: np.ndarray,
    metric: str = "cosine",
    normalize_for_cosine: bool = True,
    batch_size: int = 256,
    n_jobs: int | None = None,
) -> np.ndarray:
    """Compute pairwise similarity (cosine) or distance (euclidean/manhattan) matrix.

    Args:
        queries: Shape ``(D,)`` or ``(N_q, D)``.
        gallery: Shape ``(N_g, D)``.
        metric: ``"cosine"`` (higher=better), ``"euclidean"`` or ``"manhattan"`` (lower=better).
        normalize_for_cosine: L2-normalize inputs before dot product when ``metric == "cosine"``.
        batch_size: Chunk size for Manhattan computation.
        n_jobs: Optional worker thread count for chunked Manhattan.

    Returns:
        1D ``(N_g,)`` float32 array if ``queries`` was 1D, else 2D ``(N_q, N_g)`` float32 array.
    """
    canon = canonicalize_metric(metric)
    q_mat, was_1d = _as_2d_float32(queries, "queries")
    g_mat, g_was_1d = _as_2d_float32(gallery, "gallery")
    if g_was_1d:
        raise ValueError(f"Expected 2D gallery matrix, got shape {gallery.shape}.")
    if q_mat.shape[1] != g_mat.shape[1]:
        raise ValueError(
            f"Feature dimension mismatch: queries dim={q_mat.shape[1]} vs gallery dim={g_mat.shape[1]}."
        )

    if canon == "cosine":
        if normalize_for_cosine:
            q_use = l2_normalize(q_mat)
            g_use = l2_normalize(g_mat)
            scores = q_use @ g_use.T
            np.clip(scores, -1.0, 1.0, out=scores)
        else:
            scores = q_mat @ g_mat.T
        res = np.asarray(scores, dtype=np.float32)
    elif canon == "euclidean":
        if q_mat.shape[0] <= 4:
            # Exact double-precision C loop for single/tiny queries (avoids float32 cancellation).
            res = cdist(q_mat, g_mat, metric="euclidean").astype(np.float32, copy=False)
        else:
            q_norm2 = np.sum(q_mat.astype(np.float64) ** 2, axis=1, keepdims=True)
            g_norm2 = np.sum(g_mat.astype(np.float64) ** 2, axis=1, keepdims=True).T
            dot = (q_mat @ g_mat.T).astype(np.float64)
            dist_sq = np.maximum(q_norm2 + g_norm2 - 2.0 * dot, 0.0)
            res = np.sqrt(dist_sq).astype(np.float32, copy=False)
    else:  # manhattan
        res = _cdist_manhattan_chunked(
            q_mat,
            g_mat,
            chunk_size=max(1, min(batch_size, 64)),
            n_jobs=n_jobs,
        )

    return res[0] if was_1d else res


def topk_from_scores(
    scores: np.ndarray,
    top_k: int,
    higher_better: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Select sorted top-K indices and corresponding values along the last axis.

    Args:
        scores: Shape ``(N_g,)`` or ``(N_q, N_g)``.
        top_k: Number of results to return (clamped to ``N_g``).
        higher_better: True to sort descending (similarity), False for ascending (distance).

    Returns:
        ``(indices, values)`` with ``int64`` indices and ``float32`` values.
    """
    arr = np.asarray(scores, dtype=np.float32)
    was_1d = arr.ndim == 1
    if was_1d:
        arr = arr[None, :]
    elif arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D scores, got shape {arr.shape}.")

    n_g = arr.shape[1]
    k = max(1, min(int(top_k), n_g))
    sort_key = -arr if higher_better else arr

    if k < n_g:
        part_idx = np.argpartition(sort_key, kth=k - 1, axis=1)[:, :k]
        part_key = np.take_along_axis(sort_key, part_idx, axis=1)
        sub_order = np.argsort(part_key, axis=1, kind="stable")
        topk_idx = np.take_along_axis(part_idx, sub_order, axis=1)
    else:
        topk_idx = np.argsort(sort_key, axis=1, kind="stable")

    topk_vals = np.take_along_axis(arr, topk_idx, axis=1)
    topk_idx = topk_idx.astype(np.int64, copy=False)
    topk_vals = topk_vals.astype(np.float32, copy=False)

    if was_1d:
        return topk_idx[0], topk_vals[0]
    return topk_idx, topk_vals


class Retriever:
    """Unified exact and approximate nearest neighbor image retrieval engine.

    Supports:
    - Metrics: ``"cosine"`` (higher=better), ``"euclidean"`` (L2, lower=better),
      ``"manhattan"`` (L1, lower=better).
    - Backends: ``"brute_force"``, ``"faiss_flat"``, ``"faiss_ivf"``, ``"faiss_hnsw"``.
    """

    def __init__(
        self,
        gallery_features: np.ndarray,
        metric: str = "cosine",
        backend: str = "brute_force",
        nlist: int = 128,
        nprobe: int = 16,
        hnsw_m: int = 32,
        ef_construction: int = 200,
        ef_search: int = 64,
        normalize_for_cosine: bool = True,
    ) -> None:
        self.metric: MetricName = canonicalize_metric(metric)
        self.higher_better: bool = is_higher_better(self.metric)

        backend_key = backend.strip().lower()
        if backend_key not in _VALID_BACKENDS:
            raise ValueError(
                f"Unsupported backend '{backend}'. Expected one of: {sorted(_VALID_BACKENDS)}."
            )
        self.backend: BackendName = backend_key  # type: ignore[assignment]
        self.normalize_for_cosine = bool(normalize_for_cosine)

        gallery = np.asarray(gallery_features, dtype=np.float32)
        if gallery.ndim != 2 or gallery.shape[0] == 0:
            raise ValueError(
                f"gallery_features must be non-empty 2D array, got shape {gallery.shape}."
            )

        self.n_gallery, self.dim = gallery.shape
        self.nlist = int(nlist)
        self.nprobe = int(nprobe)
        self.hnsw_m = int(hnsw_m)
        self.ef_construction = int(ef_construction)
        self.ef_search = int(ef_search)
        self.last_batch_total_ms: float = 0.0

        t0 = time.perf_counter()
        if self.metric == "cosine" and self.normalize_for_cosine:
            self._gallery = l2_normalize(gallery)
        else:
            self._gallery = np.ascontiguousarray(gallery, dtype=np.float32)

        self._gallery_norm2: np.ndarray | None = None
        if self.backend == "brute_force" and self.metric == "euclidean":
            self._gallery_norm2 = np.sum(
                self._gallery.astype(np.float64) ** 2, axis=1, keepdims=True
            ).T

        self._faiss_index = None
        self.effective_params: dict[str, int | str] = {}
        if self.backend.startswith("faiss_"):
            self._build_faiss_index()
        else:
            self.effective_params = {"backend": "brute_force", "metric": self.metric}

        self.build_time_sec: float = float(time.perf_counter() - t0)
        self.memory_bytes: int = self._estimate_memory_bytes()

    def _build_faiss_index(self) -> None:
        if self.metric == "manhattan":
            raise ValueError(
                f"Faiss backend '{self.backend}' supports 'cosine' and 'euclidean' only, not 'manhattan'."
            )
        try:
            import faiss  # type: ignore[import-untyped]
        except ImportError as exc:
            raise ImportError(
                "faiss-cpu is required for Faiss backends. Install it via `uv sync`."
            ) from exc

        metric_type = (
            faiss.METRIC_INNER_PRODUCT if self.metric == "cosine" else faiss.METRIC_L2
        )
        d = self.dim

        if self.backend == "faiss_flat":
            index = faiss.IndexFlatIP(d) if self.metric == "cosine" else faiss.IndexFlatL2(d)
            index.add(self._gallery)
            self.effective_params = {"backend": "faiss_flat", "metric": self.metric}
        elif self.backend == "faiss_ivf":
            # Ensure nlist never exceeds available training points (for small synthetic tests).
            eff_nlist = max(1, min(self.nlist, self.n_gallery))
            if self.n_gallery < eff_nlist * 4 and self.n_gallery >= 4:
                eff_nlist = max(1, min(eff_nlist, self.n_gallery // 4))
            eff_nprobe = max(1, min(self.nprobe, eff_nlist))
            quantizer = (
                faiss.IndexFlatIP(d) if self.metric == "cosine" else faiss.IndexFlatL2(d)
            )
            index = faiss.IndexIVFFlat(quantizer, d, eff_nlist, metric_type)
            index.train(self._gallery)
            index.add(self._gallery)
            index.nprobe = eff_nprobe
            self.effective_params = {
                "backend": "faiss_ivf",
                "metric": self.metric,
                "nlist": eff_nlist,
                "nprobe": eff_nprobe,
            }
        elif self.backend == "faiss_hnsw":
            index = faiss.IndexHNSWFlat(d, self.hnsw_m, metric_type)
            index.hnsw.efConstruction = self.ef_construction
            index.hnsw.efSearch = self.ef_search
            index.add(self._gallery)
            self.effective_params = {
                "backend": "faiss_hnsw",
                "metric": self.metric,
                "M": self.hnsw_m,
                "efConstruction": self.ef_construction,
                "efSearch": self.ef_search,
            }
        else:
            raise ValueError(f"Unsupported Faiss backend: {self.backend}")

        self._faiss_index = index

    def _estimate_memory_bytes(self) -> int:
        if self._faiss_index is None:
            return int(self._gallery.nbytes)
        try:
            import faiss  # type: ignore[import-untyped]

            serialized = faiss.serialize_index(self._faiss_index)
            return int(serialized.nbytes)
        except Exception:
            # Conservative fallback estimate if serialization is unavailable.
            base = int(self._gallery.nbytes)
            if self.backend == "faiss_hnsw":
                base += int(self.n_gallery * self.hnsw_m * 2 * 4)
            elif self.backend == "faiss_ivf":
                base += int(self.nlist * self.dim * 4 + self.n_gallery * 8)
            return base

    @property
    def memory_mb(self) -> float:
        """Approximate index memory footprint in megabytes (MiB)."""
        return float(self.memory_bytes / (1024.0 * 1024.0))

    def _prepare_queries(self, query_matrix: np.ndarray) -> np.ndarray:
        q_mat, _ = _as_2d_float32(query_matrix, "query_matrix")
        if q_mat.shape[1] != self.dim:
            raise ValueError(
                f"Query feature dim={q_mat.shape[1]} does not match gallery dim={self.dim}."
            )
        if self.metric == "cosine" and self.normalize_for_cosine:
            return l2_normalize(q_mat)
        return q_mat

    def compute_scores(
        self,
        query_matrix: np.ndarray,
        batch_size: int = 256,
        n_jobs: int | None = None,
    ) -> np.ndarray:
        """Compute full exact pairwise similarity/distance matrix against the gallery."""
        q_in = np.asarray(query_matrix, dtype=np.float32)
        was_1d = q_in.ndim == 1
        q_mat = self._prepare_queries(q_in)

        if self.metric == "cosine":
            res = q_mat @ self._gallery.T
            if self.normalize_for_cosine:
                np.clip(res, -1.0, 1.0, out=res)
            res = np.asarray(res, dtype=np.float32)
        elif self.metric == "euclidean":
            if q_mat.shape[0] <= 4:
                res = cdist(q_mat, self._gallery, metric="euclidean").astype(
                    np.float32, copy=False
                )
            else:
                q_norm2 = np.sum(q_mat.astype(np.float64) ** 2, axis=1, keepdims=True)
                g_norm2 = (
                    self._gallery_norm2
                    if self._gallery_norm2 is not None
                    else np.sum(self._gallery.astype(np.float64) ** 2, axis=1, keepdims=True).T
                )
                dot = (q_mat @ self._gallery.T).astype(np.float64)
                dist_sq = np.maximum(q_norm2 + g_norm2 - 2.0 * dot, 0.0)
                res = np.sqrt(dist_sq).astype(np.float32, copy=False)
        else:
            res = _cdist_manhattan_chunked(
                q_mat,
                self._gallery,
                chunk_size=max(1, min(batch_size, 64)),
                n_jobs=n_jobs,
            )

        return res[0] if was_1d else res

    def _refine_euclidean_topk(
        self,
        q_chunk: np.ndarray,
        topk_idx: np.ndarray,
    ) -> np.ndarray:
        """Compute exact Euclidean distances for selected top-K candidates to avoid float32 drift."""
        diff = q_chunk[:, None, :] - self._gallery[topk_idx]
        return np.linalg.norm(diff, axis=-1).astype(np.float32, copy=False)

    def search(
        self,
        query_vec_1d: np.ndarray,
        top_k: int = 10,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Search top-K gallery items for a single query vector.

        Args:
            query_vec_1d: 1D query vector of shape ``(D,)`` (or ``(1, D)``).
            top_k: Number of neighbors to return.

        Returns:
            ``(indices, scores_or_distances, elapsed_ms)`` sorted best-first.
        """
        arr = np.asarray(query_vec_1d, dtype=np.float32)
        if arr.ndim == 2 and arr.shape[0] == 1:
            arr = arr[0]
        elif arr.ndim != 1:
            raise ValueError(f"Expected 1D query vector, got shape {arr.shape}.")

        k = max(1, min(int(top_k), self.n_gallery))
        t0 = time.perf_counter()
        q_mat = self._prepare_queries(arr)

        if self._faiss_index is not None:
            dists, idxs = self._faiss_index.search(q_mat, k)
            idx_1d = idxs[0].astype(np.int64, copy=False)
            val_1d = dists[0].astype(np.float32, copy=False)
            if self.metric == "euclidean":
                val_1d = np.sqrt(np.maximum(val_1d, 0.0)).astype(np.float32, copy=False)
            elif self.metric == "cosine" and self.normalize_for_cosine:
                np.clip(val_1d, -1.0, 1.0, out=val_1d)
        else:
            scores = self.compute_scores(q_mat)[0]
            idx_1d, val_1d = topk_from_scores(scores, top_k=k, higher_better=self.higher_better)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return idx_1d, val_1d, float(elapsed_ms)

    def batch_search(
        self,
        query_matrix: np.ndarray,
        top_k: int = 20,
        batch_size: int = 256,
        n_jobs: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Search top-K gallery items for a batch of queries.

        Args:
            query_matrix: 2D array of shape ``(N_q, D)``.
            top_k: Number of neighbors per query.
            batch_size: Chunk size for brute-force search (controls peak RAM).
            n_jobs: Optional thread count for Manhattan distance.

        Returns:
            ``(indices, scores_or_distances, avg_query_ms)`` where ``indices`` has
            shape ``(N_q, k)`` int64 and ``scores_or_distances`` has shape ``(N_q, k)`` float32.
        """
        q_in = np.asarray(query_matrix, dtype=np.float32)
        if q_in.ndim != 2 or q_in.shape[0] == 0:
            raise ValueError(
                f"Expected non-empty 2D query_matrix, got shape {q_in.shape}."
            )

        n_q = q_in.shape[0]
        k = max(1, min(int(top_k), self.n_gallery))

        t0 = time.perf_counter()
        q_mat = self._prepare_queries(q_in)

        if self._faiss_index is not None:
            dists, idxs = self._faiss_index.search(q_mat, k)
            out_idx = idxs.astype(np.int64, copy=False)
            out_val = dists.astype(np.float32, copy=False)
            if self.metric == "euclidean":
                out_val = np.sqrt(np.maximum(out_val, 0.0)).astype(np.float32, copy=False)
            elif self.metric == "cosine" and self.normalize_for_cosine:
                np.clip(out_val, -1.0, 1.0, out=out_val)
        else:
            out_idx = np.empty((n_q, k), dtype=np.int64)
            out_val = np.empty((n_q, k), dtype=np.float32)
            step = max(1, int(batch_size))
            for start in range(0, n_q, step):
                end = min(start + step, n_q)
                q_chunk = q_mat[start:end]
                scores = self.compute_scores(q_chunk, batch_size=step, n_jobs=n_jobs)
                c_idx, c_val = topk_from_scores(
                    scores, top_k=k, higher_better=self.higher_better
                )
                if self.metric == "euclidean" and k <= 64:
                    c_val = self._refine_euclidean_topk(q_chunk, c_idx)
                    # Re-sort in case float32 cancellation swapped two near-equal distances.
                    order = np.argsort(c_val, axis=1, kind="stable")
                    c_idx = np.take_along_axis(c_idx, order, axis=1)
                    c_val = np.take_along_axis(c_val, order, axis=1)
                out_idx[start:end] = c_idx
                out_val[start:end] = c_val

        total_ms = (time.perf_counter() - t0) * 1000.0
        self.last_batch_total_ms = float(total_ms)
        avg_query_ms = float(total_ms / n_q)
        return out_idx, out_val, avg_query_ms
