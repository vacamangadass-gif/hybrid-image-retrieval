"""Traditional image feature extractors: Color Histogram, Multi-scale Uniform LBP, and ORB+BoVW."""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

import cv2
import joblib
import numpy as np
from joblib import Parallel, delayed
from skimage.feature import local_binary_pattern
from sklearn.cluster import MiniBatchKMeans

from img_retrieval.config import get_paths, resolve_path
from img_retrieval.data.preprocess import ensure_uint8_rgb, resize_image, rgb_to_gray, rgb_to_hsv

TRADITIONAL_METHODS: Final[tuple[str, ...]] = (
    "color_hist",
    "lbp",
    "orb_bovw",
    "trad_combined",
)

DEFAULT_IMAGE_SIZE: Final[int] = 128
DEFAULT_HSV_GLOBAL_BINS: Final[tuple[int, int, int]] = (16, 4, 4)
DEFAULT_HSV_GRID: Final[tuple[int, int]] = (2, 2)
DEFAULT_HSV_GRID_BINS: Final[tuple[int, int, int]] = (8, 4, 4)
DEFAULT_RGB_BINS: Final[int] = 32
DEFAULT_LBP_SCALES: Final[tuple[tuple[int, int], ...]] = ((8, 1), (16, 2))
DEFAULT_LBP_GRID: Final[tuple[int, int]] = (2, 2)
DEFAULT_ORB_PARAMS: Final[dict[str, Any]] = {
    "nfeatures": 200,
    "scale_factor": 1.2,
    "edge_threshold": 10,
    "patch_size": 15,
    "fast_threshold": 5,
}
DEFAULT_BOVW_CLUSTERS: Final[int] = 256
DEFAULT_RANDOM_STATE: Final[int] = 42

# Module-level cache keyed by (resolved_path, mtime_ns) for fast repeated single-image extraction
_CODEBOOK_CACHE: dict[Path, tuple[int, ORBBoVWExtractor]] = {}


def l2_normalize(vectors: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """L2-normalize a 1D vector or rows of a 2D matrix into float32."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        if norm > eps:
            return (arr / norm).astype(np.float32, copy=False)
        return np.zeros_like(arr, dtype=np.float32)
    if arr.ndim == 2:
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        safe_norms = np.where(norms > eps, norms, 1.0).astype(np.float32)
        out = arr / safe_norms
        out = np.where(norms > eps, out, 0.0)
        return out.astype(np.float32, copy=False)
    raise ValueError(f"Expected 1D or 2D array for L2 normalization, got shape {arr.shape}")


def _effective_n_jobs(n_jobs: int, n_items: int, min_parallel_items: int = 256) -> int:
    if n_items < min_parallel_items or n_jobs == 1:
        return 1
    cpu_count = os.cpu_count() or 1
    if n_jobs < 0:
        return max(1, cpu_count + 1 + n_jobs)
    return max(1, min(n_jobs, cpu_count))


def _make_chunks(n_items: int, n_workers: int) -> list[tuple[int, int]]:
    n_chunks = min(n_items, max(n_workers * 4, 8))
    edges = np.linspace(0, n_items, n_chunks + 1, dtype=int)
    return [(int(edges[i]), int(edges[i + 1])) for i in range(n_chunks) if edges[i] < edges[i + 1]]


# ---------------------------------------------------------------------------
# 1. Color Histogram Feature Extractor (HSV Global + 2x2 Spatial Grid + RGB)
# ---------------------------------------------------------------------------


def extract_color_hist_single(
    img_rgb: np.ndarray,
    image_size: int = DEFAULT_IMAGE_SIZE,
    hsv_global_bins: tuple[int, int, int] = DEFAULT_HSV_GLOBAL_BINS,
    hsv_grid: tuple[int, int] = DEFAULT_HSV_GRID,
    hsv_grid_bins: tuple[int, int, int] = DEFAULT_HSV_GRID_BINS,
    rgb_bins: int = DEFAULT_RGB_BINS,
) -> np.ndarray:
    """Extract L2-normalized Global HSV + 2x2 Grid HSV + RGB color histogram (864-dim default)."""
    rgb = resize_image(ensure_uint8_rgb(img_rgb), size=image_size)
    hsv = rgb_to_hsv(rgb)

    # Global HSV 3D histogram (16 x 4 x 4 = 256)
    g_bins = [int(b) for b in hsv_global_bins]
    global_hsv = cv2.calcHist(
        [hsv],
        [0, 1, 2],
        None,
        g_bins,
        [0, 180, 0, 256, 0, 256],
    ).ravel().astype(np.float32)
    global_hsv = l2_normalize(global_hsv)

    # 2x2 Spatial Grid HSV 3D histograms (4 x 8 x 4 x 4 = 512)
    grid_rows, grid_cols = int(hsv_grid[0]), int(hsv_grid[1])
    cell_bins = [int(b) for b in hsv_grid_bins]
    h, w = hsv.shape[:2]
    row_edges = np.linspace(0, h, grid_rows + 1, dtype=int)
    col_edges = np.linspace(0, w, grid_cols + 1, dtype=int)

    grid_parts: list[np.ndarray] = []
    for r in range(grid_rows):
        for c in range(grid_cols):
            cell = hsv[row_edges[r] : row_edges[r + 1], col_edges[c] : col_edges[c + 1]]
            cell_hist = cv2.calcHist(
                [cell],
                [0, 1, 2],
                None,
                cell_bins,
                [0, 180, 0, 256, 0, 256],
            ).ravel().astype(np.float32)
            grid_parts.append(l2_normalize(cell_hist))
    grid_hsv = l2_normalize(np.concatenate(grid_parts, axis=0))

    # Global RGB channel histograms (3 x 32 = 96)
    rgb_parts = [
        cv2.calcHist([rgb], [ch], None, [int(rgb_bins)], [0, 256]).ravel().astype(np.float32)
        for ch in range(3)
    ]
    rgb_hist = l2_normalize(np.concatenate(rgb_parts, axis=0))

    combined = np.concatenate([global_hsv, grid_hsv, rgb_hist], axis=0)
    return l2_normalize(combined)


def _color_hist_chunk(
    images_chunk: np.ndarray,
    image_size: int,
    hsv_global_bins: tuple[int, int, int],
    hsv_grid: tuple[int, int],
    hsv_grid_bins: tuple[int, int, int],
    rgb_bins: int,
) -> np.ndarray:
    n = len(images_chunk)
    first = extract_color_hist_single(
        images_chunk[0],
        image_size=image_size,
        hsv_global_bins=hsv_global_bins,
        hsv_grid=hsv_grid,
        hsv_grid_bins=hsv_grid_bins,
        rgb_bins=rgb_bins,
    )
    out = np.empty((n, first.shape[0]), dtype=np.float32)
    out[0] = first
    for i in range(1, n):
        out[i] = extract_color_hist_single(
            images_chunk[i],
            image_size=image_size,
            hsv_global_bins=hsv_global_bins,
            hsv_grid=hsv_grid,
            hsv_grid_bins=hsv_grid_bins,
            rgb_bins=rgb_bins,
        )
    return out


def extract_color_hist_batch(
    images: np.ndarray,
    image_size: int = DEFAULT_IMAGE_SIZE,
    hsv_global_bins: tuple[int, int, int] = DEFAULT_HSV_GLOBAL_BINS,
    hsv_grid: tuple[int, int] = DEFAULT_HSV_GRID,
    hsv_grid_bins: tuple[int, int, int] = DEFAULT_HSV_GRID_BINS,
    rgb_bins: int = DEFAULT_RGB_BINS,
    n_jobs: int = -1,
) -> np.ndarray:
    """Batch-extract L2-normalized color histogram features for (N, H, W, 3) images."""
    n = len(images)
    if n == 0:
        dim = (
            int(np.prod(hsv_global_bins))
            + int(np.prod(hsv_grid)) * int(np.prod(hsv_grid_bins))
            + 3 * int(rgb_bins)
        )
        return np.empty((0, dim), dtype=np.float32)

    workers = _effective_n_jobs(n_jobs, n)
    if workers == 1:
        return _color_hist_chunk(
            images, image_size, hsv_global_bins, hsv_grid, hsv_grid_bins, rgb_bins
        )

    chunks = _make_chunks(n, workers)
    results = Parallel(n_jobs=workers, prefer="processes")(
        delayed(_color_hist_chunk)(
            images[s:e], image_size, hsv_global_bins, hsv_grid, hsv_grid_bins, rgb_bins
        )
        for s, e in chunks
    )
    return np.concatenate(results, axis=0).astype(np.float32, copy=False)


# ---------------------------------------------------------------------------
# 2. Multi-scale Uniform LBP Texture Feature Extractor
# ---------------------------------------------------------------------------


def extract_lbp_single(
    img_rgb: np.ndarray,
    image_size: int = DEFAULT_IMAGE_SIZE,
    scales: Sequence[tuple[int, int]] = DEFAULT_LBP_SCALES,
    grid: tuple[int, int] = DEFAULT_LBP_GRID,
    method: str = "uniform",
    hellinger: bool = True,
) -> np.ndarray:
    """Extract multi-scale Uniform LBP histograms over global + 2x2 spatial grid (140-dim default)."""
    rgb = resize_image(ensure_uint8_rgb(img_rgb), size=image_size)
    gray = rgb_to_gray(rgb)
    h, w = gray.shape
    grid_rows, grid_cols = int(grid[0]), int(grid[1])
    row_edges = np.linspace(0, h, grid_rows + 1, dtype=int)
    col_edges = np.linspace(0, w, grid_cols + 1, dtype=int)

    parts: list[np.ndarray] = []
    for p_val, r_val in scales:
        p = int(p_val)
        r = int(r_val)
        n_bins = p + 2 if method == "uniform" else (1 << p)
        lbp_map = local_binary_pattern(gray, P=p, R=r, method=method)
        lbp_int = np.clip(lbp_map.astype(np.int32, copy=False), 0, n_bins - 1)

        # Global histogram
        global_hist = np.bincount(lbp_int.ravel(), minlength=n_bins)[:n_bins].astype(np.float32)
        global_hist /= float(global_hist.sum()) + 1e-12
        if hellinger:
            global_hist = np.sqrt(global_hist)
        parts.append(l2_normalize(global_hist))

        # Spatial grid histograms
        cell_hists: list[np.ndarray] = []
        for row_i in range(grid_rows):
            for col_i in range(grid_cols):
                cell = lbp_int[
                    row_edges[row_i] : row_edges[row_i + 1],
                    col_edges[col_i] : col_edges[col_i + 1],
                ]
                chist = np.bincount(cell.ravel(), minlength=n_bins)[:n_bins].astype(np.float32)
                chist /= float(chist.sum()) + 1e-12
                if hellinger:
                    chist = np.sqrt(chist)
                cell_hists.append(l2_normalize(chist))
        parts.append(l2_normalize(np.concatenate(cell_hists, axis=0)))

    return l2_normalize(np.concatenate(parts, axis=0))


def _lbp_chunk(
    images_chunk: np.ndarray,
    image_size: int,
    scales: tuple[tuple[int, int], ...],
    grid: tuple[int, int],
    method: str,
    hellinger: bool,
) -> np.ndarray:
    n = len(images_chunk)
    first = extract_lbp_single(
        images_chunk[0],
        image_size=image_size,
        scales=scales,
        grid=grid,
        method=method,
        hellinger=hellinger,
    )
    out = np.empty((n, first.shape[0]), dtype=np.float32)
    out[0] = first
    for i in range(1, n):
        out[i] = extract_lbp_single(
            images_chunk[i],
            image_size=image_size,
            scales=scales,
            grid=grid,
            method=method,
            hellinger=hellinger,
        )
    return out


def extract_lbp_batch(
    images: np.ndarray,
    image_size: int = DEFAULT_IMAGE_SIZE,
    scales: Sequence[tuple[int, int]] = DEFAULT_LBP_SCALES,
    grid: tuple[int, int] = DEFAULT_LBP_GRID,
    method: str = "uniform",
    hellinger: bool = True,
    n_jobs: int = -1,
) -> np.ndarray:
    """Batch-extract L2-normalized multi-scale uniform LBP texture features."""
    scales_tuple = tuple((int(p), int(r)) for p, r in scales)
    n = len(images)
    if n == 0:
        n_regions = 1 + int(grid[0]) * int(grid[1])
        dim = sum((p + 2 if method == "uniform" else (1 << p)) for p, _ in scales_tuple) * n_regions
        return np.empty((0, dim), dtype=np.float32)

    workers = _effective_n_jobs(n_jobs, n)
    if workers == 1:
        return _lbp_chunk(images, image_size, scales_tuple, grid, method, hellinger)

    chunks = _make_chunks(n, workers)
    results = Parallel(n_jobs=workers, prefer="processes")(
        delayed(_lbp_chunk)(images[s:e], image_size, scales_tuple, grid, method, hellinger)
        for s, e in chunks
    )
    return np.concatenate(results, axis=0).astype(np.float32, copy=False)


# ---------------------------------------------------------------------------
# 3. ORB Local Feature + TF-IDF Bag-of-Visual-Words (BoVW) Extractor
# ---------------------------------------------------------------------------


def _create_orb(orb_params: dict[str, Any]) -> cv2.ORB:
    return cv2.ORB_create(
        nfeatures=int(orb_params.get("nfeatures", 200)),
        scaleFactor=float(orb_params.get("scale_factor", 1.2)),
        edgeThreshold=int(orb_params.get("edge_threshold", 10)),
        patchSize=int(orb_params.get("patch_size", 15)),
        fastThreshold=int(orb_params.get("fast_threshold", 5)),
    )


def _build_dense_keypoints(
    image_size: int,
    patch_size: int = 15,
    stride: int = 16,
) -> list[cv2.KeyPoint]:
    """Build deterministic interior grid keypoints as fallback when ORB detects 0 corners."""
    margin = max(patch_size + 2, 16)
    if image_size <= 2 * margin:
        center = float(image_size) / 2.0
        return [cv2.KeyPoint(x=center, y=center, size=float(patch_size))]
    coords = range(margin, image_size - margin + 1, max(4, stride))
    return [
        cv2.KeyPoint(x=float(x), y=float(y), size=float(patch_size))
        for y in coords
        for x in coords
    ]


def extract_orb_descriptors(
    img_rgb: np.ndarray,
    image_size: int = DEFAULT_IMAGE_SIZE,
    orb_params: dict[str, Any] | None = None,
    use_dense_fallback: bool = True,
    orb: cv2.ORB | None = None,
    dense_keypoints: list[cv2.KeyPoint] | None = None,
) -> tuple[np.ndarray, bool]:
    """Extract ORB binary descriptors as float32 ``(M, 32)``; returns ``(desc, used_fallback)``."""
    params = {**DEFAULT_ORB_PARAMS, **(orb_params or {})}
    detector = orb if orb is not None else _create_orb(params)

    rgb = resize_image(ensure_uint8_rgb(img_rgb), size=image_size)
    gray = rgb_to_gray(rgb)

    _, desc = detector.detectAndCompute(gray, None)
    used_fallback = False

    if (desc is None or len(desc) == 0) and use_dense_fallback:
        used_fallback = True
        kps = (
            dense_keypoints
            if dense_keypoints is not None
            else _build_dense_keypoints(image_size, patch_size=int(params["patch_size"]))
        )
        _, desc = detector.compute(gray, list(kps))

    if desc is None or len(desc) == 0:
        return np.empty((0, 32), dtype=np.float32), used_fallback

    return desc.astype(np.float32, copy=False), used_fallback


def _orb_descriptors_chunk(
    images_chunk: np.ndarray,
    image_size: int,
    orb_params: dict[str, Any],
    use_dense_fallback: bool,
) -> tuple[list[np.ndarray], int]:
    orb = _create_orb(orb_params)
    dense_kps = _build_dense_keypoints(image_size, patch_size=int(orb_params["patch_size"]))
    descriptors_list: list[np.ndarray] = []
    fallback_count = 0
    for i in range(len(images_chunk)):
        desc, used_fb = extract_orb_descriptors(
            images_chunk[i],
            image_size=image_size,
            orb_params=orb_params,
            use_dense_fallback=use_dense_fallback,
            orb=orb,
            dense_keypoints=dense_kps,
        )
        descriptors_list.append(desc)
        if used_fb:
            fallback_count += 1
    return descriptors_list, fallback_count


def _assign_visual_words(
    descriptors: np.ndarray,
    centers: np.ndarray,
    centers_sq_norm: np.ndarray,
) -> np.ndarray:
    """Assign each descriptor (M, D) to its nearest cluster center using exact L2 distance."""
    desc_sq = np.sum(descriptors * descriptors, axis=1, keepdims=True)
    # ||x - c||^2 = ||x||^2 + ||c||^2 - 2 x @ c^T
    dists = desc_sq + centers_sq_norm[None, :] - 2.0 * (descriptors @ centers.T)
    return np.argmin(dists, axis=1)


def _encode_bovw_from_descriptors(
    descriptors: np.ndarray,
    centers: np.ndarray,
    centers_sq_norm: np.ndarray,
    idf: np.ndarray,
    n_clusters: int,
    sublinear_tf: bool = True,
) -> np.ndarray:
    if descriptors.shape[0] == 0:
        return np.zeros(n_clusters, dtype=np.float32)

    words = _assign_visual_words(descriptors, centers, centers_sq_norm)
    counts = np.bincount(words, minlength=n_clusters)[:n_clusters].astype(np.float32)
    tf = counts / (float(counts.sum()) + 1e-12)
    if sublinear_tf:
        tf = np.sqrt(tf)
    tfidf = tf * idf
    return l2_normalize(tfidf)


def _orb_transform_chunk(
    images_chunk: np.ndarray,
    image_size: int,
    orb_params: dict[str, Any],
    use_dense_fallback: bool,
    centers: np.ndarray,
    centers_sq_norm: np.ndarray,
    idf: np.ndarray,
    n_clusters: int,
    sublinear_tf: bool,
) -> tuple[np.ndarray, int, int]:
    orb = _create_orb(orb_params)
    dense_kps = _build_dense_keypoints(image_size, patch_size=int(orb_params["patch_size"]))
    n = len(images_chunk)
    out = np.empty((n, n_clusters), dtype=np.float32)
    fallback_count = 0
    empty_count = 0
    for i in range(n):
        desc, used_fb = extract_orb_descriptors(
            images_chunk[i],
            image_size=image_size,
            orb_params=orb_params,
            use_dense_fallback=use_dense_fallback,
            orb=orb,
            dense_keypoints=dense_kps,
        )
        if used_fb:
            fallback_count += 1
        if desc.shape[0] == 0:
            empty_count += 1
        out[i] = _encode_bovw_from_descriptors(
            desc, centers, centers_sq_norm, idf, n_clusters, sublinear_tf
        )
    return out, fallback_count, empty_count


class ORBBoVWExtractor:
    """ORB + MiniBatchKMeans TF-IDF Bag-of-Visual-Words feature extractor.

    Codebook and IDF weights MUST be fitted strictly on gallery images to prevent data leakage.
    """

    def __init__(
        self,
        n_clusters: int = DEFAULT_BOVW_CLUSTERS,
        image_size: int = DEFAULT_IMAGE_SIZE,
        orb_params: dict[str, Any] | None = None,
        random_state: int = DEFAULT_RANDOM_STATE,
        use_dense_fallback: bool = True,
        sublinear_tf: bool = True,
        max_fit_descriptors: int = 500_000,
    ) -> None:
        self.n_clusters = int(n_clusters)
        self.image_size = int(image_size)
        self.orb_params = {**DEFAULT_ORB_PARAMS, **(orb_params or {})}
        self.random_state = int(random_state)
        self.use_dense_fallback = bool(use_dense_fallback)
        self.sublinear_tf = bool(sublinear_tf)
        self.max_fit_descriptors = int(max_fit_descriptors)

        self.kmeans_: MiniBatchKMeans | None = None
        self.cluster_centers_: np.ndarray | None = None
        self.centers_sq_norm_: np.ndarray | None = None
        self.idf_: np.ndarray | None = None
        self.fit_stats_: dict[str, Any] = {}

        self._single_orb: cv2.ORB | None = None
        self._single_dense_kps: list[cv2.KeyPoint] | None = None

    def _ensure_fitted(self) -> None:
        if self.cluster_centers_ is None or self.idf_ is None or self.centers_sq_norm_ is None:
            raise RuntimeError("ORBBoVWExtractor must be fitted or loaded before transform.")

    def _extract_all_descriptors(
        self,
        images: np.ndarray,
        n_jobs: int = -1,
    ) -> tuple[list[np.ndarray], int]:
        n = len(images)
        workers = _effective_n_jobs(n_jobs, n)
        if workers == 1:
            return _orb_descriptors_chunk(
                images, self.image_size, self.orb_params, self.use_dense_fallback
            )
        chunks = _make_chunks(n, workers)
        results = Parallel(n_jobs=workers, prefer="processes")(
            delayed(_orb_descriptors_chunk)(
                images[s:e], self.image_size, self.orb_params, self.use_dense_fallback
            )
            for s, e in chunks
        )
        all_descs: list[np.ndarray] = []
        fallback_total = 0
        for chunk_descs, fb in results:
            all_descs.extend(chunk_descs)
            fallback_total += fb
        return all_descs, fallback_total

    def fit(self, gallery_images: np.ndarray, n_jobs: int = -1) -> ORBBoVWExtractor:
        """Fit MiniBatchKMeans codebook and IDF weights STRICTLY on ``gallery_images``."""
        descs_per_img, fallback_count = self._extract_all_descriptors(gallery_images, n_jobs=n_jobs)
        self._fit_from_descriptors(descs_per_img, fallback_count)
        return self

    def fit_transform(self, gallery_images: np.ndarray, n_jobs: int = -1) -> np.ndarray:
        """Fit strictly on ``gallery_images`` and return gallery BoVW features in one pass."""
        descs_per_img, fallback_count = self._extract_all_descriptors(gallery_images, n_jobs=n_jobs)
        counts = self._fit_from_descriptors(descs_per_img, fallback_count)
        assert self.idf_ is not None

        row_sums = counts.sum(axis=1, keepdims=True)
        safe_sums = np.where(row_sums > 0.0, row_sums, 1.0)
        tf = counts / safe_sums
        if self.sublinear_tf:
            tf = np.sqrt(tf)
        tfidf = tf * self.idf_[None, :]
        return l2_normalize(tfidf)

    def _fit_from_descriptors(
        self,
        descs_per_img: list[np.ndarray],
        fallback_count: int,
    ) -> np.ndarray:
        non_empty = [d for d in descs_per_img if d.shape[0] > 0]
        if not non_empty:
            raise RuntimeError("No ORB descriptors could be extracted from gallery images.")

        pooled = np.concatenate(non_empty, axis=0).astype(np.float32, copy=False)
        total_descriptors = int(pooled.shape[0])

        rng = np.random.default_rng(self.random_state)
        if total_descriptors > self.max_fit_descriptors:
            sample_idx = rng.choice(total_descriptors, size=self.max_fit_descriptors, replace=False)
            train_descs = np.ascontiguousarray(pooled[sample_idx], dtype=np.float32)
        else:
            train_descs = pooled

        effective_k = min(self.n_clusters, int(train_descs.shape[0]))
        kmeans = MiniBatchKMeans(
            n_clusters=effective_k,
            random_state=self.random_state,
            batch_size=min(4096, max(256, effective_k * 8)),
            n_init=3,
            max_iter=100,
        )
        kmeans.fit(train_descs)

        centers = kmeans.cluster_centers_.astype(np.float32)
        if effective_k < self.n_clusters:
            # Pad unreachable centers only in degenerate tiny synthetic test suites
            pad = np.full(
                (self.n_clusters - effective_k, centers.shape[1]),
                1e6,
                dtype=np.float32,
            )
            centers = np.vstack([centers, pad])

        centers_sq_norm = np.sum(centers * centers, axis=1).astype(np.float32)

        # Compute term counts & document frequency strictly on gallery images in a single pass
        n_docs = len(descs_per_img)
        counts = np.zeros((n_docs, self.n_clusters), dtype=np.float32)
        for i, desc in enumerate(descs_per_img):
            if desc.shape[0] == 0:
                continue
            words = _assign_visual_words(desc, centers, centers_sq_norm)
            counts[i] = np.bincount(words, minlength=self.n_clusters)[: self.n_clusters]

        df = np.sum(counts > 0.0, axis=0, dtype=np.float64)
        idf = (np.log((1.0 + n_docs) / (1.0 + df)) + 1.0).astype(np.float32)

        self.kmeans_ = kmeans
        self.cluster_centers_ = centers
        self.centers_sq_norm_ = centers_sq_norm
        self.idf_ = idf
        self.fit_stats_ = {
            "n_gallery_images": n_docs,
            "total_gallery_descriptors": total_descriptors,
            "kmeans_fit_descriptors": int(train_descs.shape[0]),
            "avg_descriptors_per_image": round(total_descriptors / max(1, n_docs), 2),
            "fallback_dense_grid_images": int(fallback_count),
            "effective_clusters": int(effective_k),
        }
        return counts

    def transform_single(self, img_rgb: np.ndarray) -> np.ndarray:
        """Transform a single RGB image into an L2-normalized TF-IDF BoVW vector."""
        self._ensure_fitted()
        assert self.cluster_centers_ is not None
        assert self.centers_sq_norm_ is not None
        assert self.idf_ is not None

        if self._single_orb is None:
            self._single_orb = _create_orb(self.orb_params)
        if self._single_dense_kps is None:
            self._single_dense_kps = _build_dense_keypoints(
                self.image_size, patch_size=int(self.orb_params["patch_size"])
            )

        desc, _ = extract_orb_descriptors(
            img_rgb,
            image_size=self.image_size,
            orb_params=self.orb_params,
            use_dense_fallback=self.use_dense_fallback,
            orb=self._single_orb,
            dense_keypoints=self._single_dense_kps,
        )
        return _encode_bovw_from_descriptors(
            desc,
            self.cluster_centers_,
            self.centers_sq_norm_,
            self.idf_,
            self.n_clusters,
            self.sublinear_tf,
        )

    def transform_batch(
        self,
        images: np.ndarray,
        n_jobs: int = -1,
    ) -> np.ndarray:
        """Transform a batch of RGB images into L2-normalized TF-IDF BoVW vectors."""
        self._ensure_fitted()
        assert self.cluster_centers_ is not None
        assert self.centers_sq_norm_ is not None
        assert self.idf_ is not None

        n = len(images)
        if n == 0:
            return np.empty((0, self.n_clusters), dtype=np.float32)

        workers = _effective_n_jobs(n_jobs, n)
        if workers == 1:
            feats, _, _ = _orb_transform_chunk(
                images,
                self.image_size,
                self.orb_params,
                self.use_dense_fallback,
                self.cluster_centers_,
                self.centers_sq_norm_,
                self.idf_,
                self.n_clusters,
                self.sublinear_tf,
            )
            return feats

        chunks = _make_chunks(n, workers)
        results = Parallel(n_jobs=workers, prefer="processes")(
            delayed(_orb_transform_chunk)(
                images[s:e],
                self.image_size,
                self.orb_params,
                self.use_dense_fallback,
                self.cluster_centers_,
                self.centers_sq_norm_,
                self.idf_,
                self.n_clusters,
                self.sublinear_tf,
            )
            for s, e in chunks
        )
        return np.concatenate([r[0] for r in results], axis=0).astype(np.float32, copy=False)

    def save(self, path: str | Path) -> Path:
        """Persist fitted codebook and IDF weights using joblib."""
        self._ensure_fitted()
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "n_clusters": self.n_clusters,
            "image_size": self.image_size,
            "orb_params": self.orb_params,
            "random_state": self.random_state,
            "use_dense_fallback": self.use_dense_fallback,
            "sublinear_tf": self.sublinear_tf,
            "max_fit_descriptors": self.max_fit_descriptors,
            "kmeans": self.kmeans_,
            "cluster_centers": self.cluster_centers_,
            "idf": self.idf_,
            "fit_stats": self.fit_stats_,
        }
        joblib.dump(payload, out_path)
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> ORBBoVWExtractor:
        """Load a previously saved ORBBoVWExtractor codebook from disk."""
        src_path = Path(path)
        if not src_path.is_file():
            raise FileNotFoundError(
                f"ORB BoVW codebook not found at {src_path}. "
                "Run scripts/02_extract_traditional.py first."
            )
        payload = joblib.load(src_path)
        extractor = cls(
            n_clusters=int(payload["n_clusters"]),
            image_size=int(payload["image_size"]),
            orb_params=dict(payload["orb_params"]),
            random_state=int(payload.get("random_state", DEFAULT_RANDOM_STATE)),
            use_dense_fallback=bool(payload.get("use_dense_fallback", True)),
            sublinear_tf=bool(payload.get("sublinear_tf", True)),
            max_fit_descriptors=int(payload.get("max_fit_descriptors", 500_000)),
        )
        extractor.kmeans_ = payload.get("kmeans")
        centers = np.asarray(payload["cluster_centers"], dtype=np.float32)
        extractor.cluster_centers_ = centers
        extractor.centers_sq_norm_ = np.sum(centers * centers, axis=1).astype(np.float32)
        extractor.idf_ = np.asarray(payload["idf"], dtype=np.float32)
        extractor.fit_stats_ = dict(payload.get("fit_stats", {}))
        return extractor


def _get_cached_codebook(codebook_path: str | Path | None = None) -> ORBBoVWExtractor:
    if codebook_path is None:
        resolved = get_paths(create=False).codebook_path("orb_bovw")
    else:
        resolved = resolve_path(codebook_path)

    if not resolved.is_file():
        raise FileNotFoundError(
            f"ORB BoVW codebook not found at {resolved}. "
            "Pass codebook_path explicitly or run scripts/02_extract_traditional.py first."
        )

    mtime_ns = resolved.stat().st_mtime_ns
    cached = _CODEBOOK_CACHE.get(resolved)
    if cached is not None and cached[0] == mtime_ns:
        return cached[1]

    extractor = ORBBoVWExtractor.load(resolved)
    _CODEBOOK_CACHE[resolved] = (mtime_ns, extractor)
    return extractor


# ---------------------------------------------------------------------------
# 4. Combined Traditional Feature & Unified Single / Batch APIs
# ---------------------------------------------------------------------------


def combine_traditional_features(
    color_feat: np.ndarray,
    lbp_feat: np.ndarray,
    orb_feat: np.ndarray,
) -> np.ndarray:
    """L2-normalized concatenation of L2-normalized color_hist, lbp, and orb_bovw features."""
    c = l2_normalize(color_feat)
    l = l2_normalize(lbp_feat)
    o = l2_normalize(orb_feat)
    axis = -1
    return l2_normalize(np.concatenate([c, l, o], axis=axis))


def extract_single_traditional(
    img_rgb: np.ndarray,
    method: str,
    codebook_path: str | Path | None = None,
) -> np.ndarray:
    """Extract a single L2-normalized traditional feature vector (float32, 1D).

    Parameters
    ----------
    img_rgb:
        Input RGB image array ``(H, W, 3)`` uint8.
    method:
        One of ``"color_hist"``, ``"lbp"``, ``"orb_bovw"``, ``"trad_combined"``.
    codebook_path:
        Optional path to ``artifacts/codebooks/orb_bovw.joblib`` (used by ``orb_bovw``
        and ``trad_combined``; defaults to project config path when omitted).
    """
    norm_method = method.strip().lower()
    if norm_method == "color_hist":
        return extract_color_hist_single(img_rgb)
    if norm_method == "lbp":
        return extract_lbp_single(img_rgb)
    if norm_method == "orb_bovw":
        extractor = _get_cached_codebook(codebook_path)
        return extractor.transform_single(img_rgb)
    if norm_method == "trad_combined":
        extractor = _get_cached_codebook(codebook_path)
        c_vec = extract_color_hist_single(img_rgb, image_size=extractor.image_size)
        l_vec = extract_lbp_single(img_rgb, image_size=extractor.image_size)
        o_vec = extractor.transform_single(img_rgb)
        return combine_traditional_features(c_vec, l_vec, o_vec)

    raise ValueError(
        f"Unknown traditional method {method!r}. Expected one of {TRADITIONAL_METHODS}."
    )


def extract_batch_traditional(
    images: np.ndarray,
    method: str,
    codebook_path: str | Path | None = None,
    n_jobs: int = -1,
) -> np.ndarray:
    """Batch-extract L2-normalized traditional features for ``(N, H, W, 3)`` images."""
    norm_method = method.strip().lower()
    if norm_method == "color_hist":
        return extract_color_hist_batch(images, n_jobs=n_jobs)
    if norm_method == "lbp":
        return extract_lbp_batch(images, n_jobs=n_jobs)
    if norm_method == "orb_bovw":
        extractor = _get_cached_codebook(codebook_path)
        return extractor.transform_batch(images, n_jobs=n_jobs)
    if norm_method == "trad_combined":
        extractor = _get_cached_codebook(codebook_path)
        c_mat = extract_color_hist_batch(images, image_size=extractor.image_size, n_jobs=n_jobs)
        l_mat = extract_lbp_batch(images, image_size=extractor.image_size, n_jobs=n_jobs)
        o_mat = extractor.transform_batch(images, n_jobs=n_jobs)
        return combine_traditional_features(c_mat, l_mat, o_mat)

    raise ValueError(
        f"Unknown traditional method {method!r}. Expected one of {TRADITIONAL_METHODS}."
    )


def save_feature_npz(
    path: str | Path,
    gallery_features: np.ndarray,
    query_features: np.ndarray,
    meta: dict[str, Any],
) -> Path:
    """Validate and save a feature bundle to ``artifacts/features/<name>.npz``."""
    g_arr = np.ascontiguousarray(gallery_features, dtype=np.float32)
    q_arr = np.ascontiguousarray(query_features, dtype=np.float32)

    if g_arr.ndim != 2 or q_arr.ndim != 2 or g_arr.shape[1] != q_arr.shape[1]:
        raise ValueError(
            f"Incompatible feature shapes: gallery={g_arr.shape}, query={q_arr.shape}"
        )
    if not (np.all(np.isfinite(g_arr)) and np.all(np.isfinite(q_arr))):
        raise ValueError(f"NaN or Inf detected in feature matrix for {meta.get('name', path)}")

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta_json = json.dumps(meta, ensure_ascii=False)
    np.savez(
        out_path,
        gallery_features=g_arr,
        query_features=q_arr,
        meta=np.array(meta_json),
    )
    return out_path


def load_feature_npz(path: str | Path) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Load gallery_features, query_features, and parsed meta dict from a feature ``.npz``."""
    with np.load(path, allow_pickle=False) as data:
        gallery_features = data["gallery_features"].astype(np.float32, copy=False)
        query_features = data["query_features"].astype(np.float32, copy=False)
        raw_meta = data["meta"]
        meta_str = str(raw_meta.item() if raw_meta.ndim == 0 else raw_meta)
        meta = json.loads(meta_str)
    return gallery_features, query_features, meta


__all__ = [
    "ORBBoVWExtractor",
    "TRADITIONAL_METHODS",
    "combine_traditional_features",
    "extract_batch_traditional",
    "extract_color_hist_batch",
    "extract_color_hist_single",
    "extract_lbp_batch",
    "extract_lbp_single",
    "extract_orb_descriptors",
    "extract_single_traditional",
    "l2_normalize",
    "load_feature_npz",
    "save_feature_npz",
]
