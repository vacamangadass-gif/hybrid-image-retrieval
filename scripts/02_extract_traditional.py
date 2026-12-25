"""Task 2 CLI: Extract Color Histogram, Multi-scale Uniform LBP, ORB+BoVW, and Combined features."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

# Allow running directly even before editable install
_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from img_retrieval.config import get_paths, load_config, resolve_path
from img_retrieval.data.dataset import load_dataset
from img_retrieval.features.traditional import (
    DEFAULT_BOVW_CLUSTERS,
    DEFAULT_HSV_GLOBAL_BINS,
    DEFAULT_HSV_GRID,
    DEFAULT_HSV_GRID_BINS,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_LBP_GRID,
    DEFAULT_LBP_SCALES,
    DEFAULT_ORB_PARAMS,
    DEFAULT_RANDOM_STATE,
    DEFAULT_RGB_BINS,
    ORBBoVWExtractor,
    combine_traditional_features,
    extract_color_hist_batch,
    extract_lbp_batch,
    extract_single_traditional,
    load_feature_npz,
    save_feature_npz,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract traditional image features (color_hist, lbp, orb_bovw, trad_combined)."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to config YAML file (defaults to configs/config.yaml).",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Optional override path to processed dataset.npz.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Optional override directory for saving feature .npz files.",
    )
    parser.add_argument(
        "--codebook-path",
        type=str,
        default=None,
        help="Optional override path for saving orb_bovw.joblib codebook.",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=None,
        help="Override parallel worker count (-1 uses all CPU cores).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-extract features even if .npz files already exist.",
    )
    return parser.parse_args()


def _verify_feature_matrix(name: str, mat: np.ndarray, allow_zero_rows: bool = False) -> dict[str, float]:
    if mat.dtype != np.float32:
        raise AssertionError(f"{name}: expected float32, got {mat.dtype}")
    if not np.all(np.isfinite(mat)):
        raise AssertionError(f"{name}: NaN or Inf found!")
    norms = np.linalg.norm(mat, axis=1)
    zero_rows = int(np.sum(norms < 1e-6))
    if zero_rows > 0 and not allow_zero_rows:
        raise AssertionError(f"{name}: found {zero_rows} zero-norm feature rows!")
    non_zero = norms[norms >= 1e-6]
    max_dev = float(np.max(np.abs(non_zero - 1.0))) if len(non_zero) > 0 else 0.0
    if max_dev > 1e-4:
        raise AssertionError(f"{name}: L2 norm deviates from 1.0 by {max_dev:.6f}")
    return {
        "min_norm": float(np.min(norms)) if len(norms) else 0.0,
        "max_norm": float(np.max(norms)) if len(norms) else 0.0,
        "zero_rows": zero_rows,
    }


def run_traditional_extraction(
    cfg: dict[str, Any],
    dataset_path: Path,
    features_dir: Path,
    codebook_path: Path,
    n_jobs: int,
    force: bool = False,
) -> dict[str, dict[str, Any]]:
    trad_cfg = cfg.get("traditional", {})
    image_size = int(trad_cfg.get("image_size", DEFAULT_IMAGE_SIZE))

    ch_cfg = trad_cfg.get("color_hist", {})
    hsv_global_bins = tuple(int(x) for x in ch_cfg.get("hsv_global_bins", DEFAULT_HSV_GLOBAL_BINS))
    hsv_grid = tuple(int(x) for x in ch_cfg.get("hsv_grid", DEFAULT_HSV_GRID))
    hsv_grid_bins = tuple(int(x) for x in ch_cfg.get("hsv_grid_bins", DEFAULT_HSV_GRID_BINS))
    rgb_bins = int(ch_cfg.get("rgb_bins", DEFAULT_RGB_BINS))

    lbp_cfg = trad_cfg.get("lbp", {})
    lbp_scales = tuple(
        (int(pair[0]), int(pair[1])) for pair in lbp_cfg.get("scales", DEFAULT_LBP_SCALES)
    )
    lbp_grid = tuple(int(x) for x in lbp_cfg.get("grid", DEFAULT_LBP_GRID))
    lbp_method = str(lbp_cfg.get("method", "uniform"))

    orb_cfg = trad_cfg.get("orb_bovw", {})
    orb_params = {
        "nfeatures": int(orb_cfg.get("nfeatures", DEFAULT_ORB_PARAMS["nfeatures"])),
        "scale_factor": float(orb_cfg.get("scale_factor", DEFAULT_ORB_PARAMS["scale_factor"])),
        "edge_threshold": int(orb_cfg.get("edge_threshold", DEFAULT_ORB_PARAMS["edge_threshold"])),
        "patch_size": int(orb_cfg.get("patch_size", DEFAULT_ORB_PARAMS["patch_size"])),
        "fast_threshold": int(orb_cfg.get("fast_threshold", DEFAULT_ORB_PARAMS["fast_threshold"])),
    }
    n_clusters = int(orb_cfg.get("n_clusters", DEFAULT_BOVW_CLUSTERS))
    random_state = int(orb_cfg.get("random_state", DEFAULT_RANDOM_STATE))

    dataset = load_dataset(dataset_path)
    gallery_images = dataset["gallery_images"]
    query_images = dataset["query_images"]
    print(
        f"Loaded dataset: gallery={gallery_images.shape}, query={query_images.shape}, "
        f"image_size={image_size}, n_jobs={n_jobs}"
    )

    features_dir.mkdir(parents=True, exist_ok=True)
    codebook_path.parent.mkdir(parents=True, exist_ok=True)
    summaries: dict[str, dict[str, Any]] = {}

    # 1. color_hist
    color_path = features_dir / "color_hist.npz"
    if not force and color_path.is_file():
        g_color, q_color, color_meta = load_feature_npz(color_path)
        print(f"[skip] Loaded existing {color_path.name} dim={color_meta['dim']}")
    else:
        print("[1/4] Extracting color_hist (Global HSV + 2x2 Grid HSV + RGB)...")
        t0 = time.perf_counter()
        g_color = extract_color_hist_batch(
            gallery_images,
            image_size=image_size,
            hsv_global_bins=hsv_global_bins,
            hsv_grid=hsv_grid,
            hsv_grid_bins=hsv_grid_bins,
            rgb_bins=rgb_bins,
            n_jobs=n_jobs,
        )
        t_g = time.perf_counter() - t0

        t1 = time.perf_counter()
        q_color = extract_color_hist_batch(
            query_images,
            image_size=image_size,
            hsv_global_bins=hsv_global_bins,
            hsv_grid=hsv_grid,
            hsv_grid_bins=hsv_grid_bins,
            rgb_bins=rgb_bins,
            n_jobs=n_jobs,
        )
        t_q = time.perf_counter() - t1

        _verify_feature_matrix("color_hist.gallery", g_color)
        _verify_feature_matrix("color_hist.query", q_color)
        color_meta = {
            "name": "color_hist",
            "dim": int(g_color.shape[1]),
            "gallery_time_sec": round(t_g, 4),
            "query_time_sec": round(t_q, 4),
            "params": {
                "image_size": image_size,
                "hsv_global_bins": list(hsv_global_bins),
                "hsv_grid": list(hsv_grid),
                "hsv_grid_bins": list(hsv_grid_bins),
                "rgb_bins": rgb_bins,
                "sub_block_l2_norm": True,
            },
        }
        save_feature_npz(color_path, g_color, q_color, color_meta)
        print(
            f"      Saved {color_path.name}: dim={color_meta['dim']}, "
            f"gallery={t_g:.2f}s, query={t_q:.2f}s"
        )
    summaries["color_hist"] = color_meta

    # 2. lbp
    lbp_path = features_dir / "lbp.npz"
    if not force and lbp_path.is_file():
        g_lbp, q_lbp, lbp_meta = load_feature_npz(lbp_path)
        print(f"[skip] Loaded existing {lbp_path.name} dim={lbp_meta['dim']}")
    else:
        print("[2/4] Extracting lbp (Multi-scale Uniform LBP, Global + 2x2 Grid)...")
        t0 = time.perf_counter()
        g_lbp = extract_lbp_batch(
            gallery_images,
            image_size=image_size,
            scales=lbp_scales,
            grid=lbp_grid,
            method=lbp_method,
            hellinger=True,
            n_jobs=n_jobs,
        )
        t_g = time.perf_counter() - t0

        t1 = time.perf_counter()
        q_lbp = extract_lbp_batch(
            query_images,
            image_size=image_size,
            scales=lbp_scales,
            grid=lbp_grid,
            method=lbp_method,
            hellinger=True,
            n_jobs=n_jobs,
        )
        t_q = time.perf_counter() - t1

        _verify_feature_matrix("lbp.gallery", g_lbp)
        _verify_feature_matrix("lbp.query", q_lbp)
        lbp_meta = {
            "name": "lbp",
            "dim": int(g_lbp.shape[1]),
            "gallery_time_sec": round(t_g, 4),
            "query_time_sec": round(t_q, 4),
            "params": {
                "image_size": image_size,
                "scales": [list(s) for s in lbp_scales],
                "grid": list(lbp_grid),
                "method": lbp_method,
                "hellinger": True,
            },
        }
        save_feature_npz(lbp_path, g_lbp, q_lbp, lbp_meta)
        print(
            f"      Saved {lbp_path.name}: dim={lbp_meta['dim']}, "
            f"gallery={t_g:.2f}s, query={t_q:.2f}s"
        )
    summaries["lbp"] = lbp_meta

    # 3. orb_bovw (strictly fit codebook + IDF on gallery ONLY!)
    orb_path = features_dir / "orb_bovw.npz"
    if not force and orb_path.is_file() and codebook_path.is_file():
        g_orb, q_orb, orb_meta = load_feature_npz(orb_path)
        print(f"[skip] Loaded existing {orb_path.name} dim={orb_meta['dim']}")
    else:
        print("[3/4] Fitting ORB+BoVW codebook strictly on gallery & encoding gallery/query...")
        extractor = ORBBoVWExtractor(
            n_clusters=n_clusters,
            image_size=image_size,
            orb_params=orb_params,
            random_state=random_state,
            use_dense_fallback=True,
            sublinear_tf=True,
        )
        t0 = time.perf_counter()
        g_orb = extractor.fit_transform(gallery_images, n_jobs=n_jobs)
        t_g = time.perf_counter() - t0
        extractor.save(codebook_path)

        t1 = time.perf_counter()
        q_orb = extractor.transform_batch(query_images, n_jobs=n_jobs)
        t_q = time.perf_counter() - t1

        _verify_feature_matrix("orb_bovw.gallery", g_orb)
        _verify_feature_matrix("orb_bovw.query", q_orb)
        orb_meta = {
            "name": "orb_bovw",
            "dim": int(g_orb.shape[1]),
            "gallery_time_sec": round(t_g, 4),
            "query_time_sec": round(t_q, 4),
            "params": {
                "image_size": image_size,
                "orb": orb_params,
                "n_clusters": n_clusters,
                "random_state": random_state,
                "tfidf": True,
                "sublinear_tf": True,
                "use_dense_fallback": True,
                "codebook_path": str(codebook_path),
                "fit_stats": extractor.fit_stats_,
            },
        }
        save_feature_npz(orb_path, g_orb, q_orb, orb_meta)
        print(
            f"      Saved {orb_path.name} & {codebook_path.name}: dim={orb_meta['dim']}, "
            f"gallery(fit+enc)={t_g:.2f}s, query={t_q:.2f}s, "
            f"avg_kp={extractor.fit_stats_.get('avg_descriptors_per_image')}, "
            f"dense_fallback={extractor.fit_stats_.get('fallback_dense_grid_images')}"
        )
    summaries["orb_bovw"] = orb_meta

    # 4. trad_combined
    comb_path = features_dir / "trad_combined.npz"
    print("[4/4] Building trad_combined (L2-normalized concat of color_hist + lbp + orb_bovw)...")
    t0 = time.perf_counter()
    g_comb = combine_traditional_features(g_color, g_lbp, g_orb)
    t_g_concat = time.perf_counter() - t0

    t1 = time.perf_counter()
    q_comb = combine_traditional_features(q_color, q_lbp, q_orb)
    t_q_concat = time.perf_counter() - t1

    _verify_feature_matrix("trad_combined.gallery", g_comb)
    _verify_feature_matrix("trad_combined.query", q_comb)

    comb_gallery_time = (
        float(color_meta["gallery_time_sec"])
        + float(lbp_meta["gallery_time_sec"])
        + float(orb_meta["gallery_time_sec"])
        + t_g_concat
    )
    comb_query_time = (
        float(color_meta["query_time_sec"])
        + float(lbp_meta["query_time_sec"])
        + float(orb_meta["query_time_sec"])
        + t_q_concat
    )
    comb_meta = {
        "name": "trad_combined",
        "dim": int(g_comb.shape[1]),
        "gallery_time_sec": round(comb_gallery_time, 4),
        "query_time_sec": round(comb_query_time, 4),
        "params": {
            "components": ["color_hist", "lbp", "orb_bovw"],
            "component_dims": {
                "color_hist": int(g_color.shape[1]),
                "lbp": int(g_lbp.shape[1]),
                "orb_bovw": int(g_orb.shape[1]),
            },
            "normalization": "l2_per_component_then_concat_l2",
        },
    }
    save_feature_npz(comb_path, g_comb, q_comb, comb_meta)
    summaries["trad_combined"] = comb_meta
    print(
        f"      Saved {comb_path.name}: dim={comb_meta['dim']}, "
        f"total_gallery={comb_gallery_time:.2f}s, total_query={comb_query_time:.2f}s"
    )

    # Single-image API consistency check on first query image
    sample_img = query_images[0]
    for method_name, batch_mat in (
        ("color_hist", q_color),
        ("lbp", q_lbp),
        ("orb_bovw", q_orb),
        ("trad_combined", q_comb),
    ):
        single_vec = extract_single_traditional(
            sample_img, method=method_name, codebook_path=codebook_path
        )
        max_diff = float(np.max(np.abs(single_vec - batch_mat[0])))
        if max_diff > 1e-5:
            raise AssertionError(
                f"Single-image API mismatch for {method_name}: max_abs_diff={max_diff:.6e}"
            )
    print("Verified single-image API consistency across all 4 methods (max diff <= 1e-5).")

    return summaries


def main() -> None:
    args = parse_args()
    t_total = time.perf_counter()

    cfg = load_config(args.config)
    paths = get_paths(config=cfg, create=True)

    dataset_path = (
        Path(args.dataset).resolve() if args.dataset is not None else paths.dataset_path()
    )
    features_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir is not None
        else paths.artifacts_features
    )
    orb_cfg = cfg.get("traditional", {}).get("orb_bovw", {})
    default_cb = (
        resolve_path(orb_cfg["codebook_file"])
        if "codebook_file" in orb_cfg
        else paths.codebook_path("orb_bovw")
    )
    codebook_path = (
        Path(args.codebook_path).resolve() if args.codebook_path is not None else default_cb
    )
    n_jobs = (
        int(args.n_jobs)
        if args.n_jobs is not None
        else int(cfg.get("traditional", {}).get("n_jobs", -1))
    )

    summaries = run_traditional_extraction(
        cfg=cfg,
        dataset_path=dataset_path,
        features_dir=features_dir,
        codebook_path=codebook_path,
        n_jobs=n_jobs,
        force=args.force,
    )

    print("=" * 72)
    print(f"Task 2: Traditional Feature Extraction Complete ({time.perf_counter() - t_total:.2f}s)")
    for name, meta in summaries.items():
        print(
            f"  - {name:14s}: dim={meta['dim']:4d} | "
            f"gallery={meta['gallery_time_sec']:6.2f}s | query={meta['query_time_sec']:5.2f}s"
        )
    print("=" * 72)


if __name__ == "__main__":
    main()
