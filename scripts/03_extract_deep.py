"""Extract CNN deep features (ResNet-18, ResNet-50, PCA variants, and gallery-only fine-tuned ResNet-50)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from img_retrieval.config import get_paths, load_config
from img_retrieval.features.deep import (
    DeepFeatureExtractor,
    finetune_resnet,
    fit_and_apply_pca,
    resolve_device,
    set_seed,
)


def save_feature_npz(
    output_path: Path,
    name: str,
    gallery_features: np.ndarray,
    query_features: np.ndarray,
    gallery_time_sec: float,
    query_time_sec: float,
    params: dict[str, Any],
) -> None:
    """Save features in the shared project .npz contract."""
    gallery_f32 = np.ascontiguousarray(gallery_features, dtype=np.float32)
    query_f32 = np.ascontiguousarray(query_features, dtype=np.float32)

    if not np.all(np.isfinite(gallery_f32)) or not np.all(np.isfinite(query_f32)):
        raise ValueError(f"Non-finite values detected in feature {name}")

    meta = {
        "name": name,
        "dim": int(gallery_f32.shape[1]),
        "gallery_time_sec": round(float(gallery_time_sec), 4),
        "query_time_sec": round(float(query_time_sec), 4),
        "params": params,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output_path,
        gallery_features=gallery_f32,
        query_features=query_f32,
        meta=json.dumps(meta, ensure_ascii=False),
    )
    print(
        f"[saved] {output_path.name}: gallery={gallery_f32.shape}, query={query_f32.shape}, "
        f"gallery_t={gallery_time_sec:.2f}s, query_t={query_time_sec:.2f}s",
        flush=True,
    )


def extract_with_timing(
    extractor: DeepFeatureExtractor,
    gallery_images: np.ndarray,
    query_images: np.ndarray,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Run gallery and query feature extraction with accurate CUDA-synced wall timings."""
    if extractor.device.type == "cuda":
        # Tiny warmup so CUDA kernel compilation does not skew gallery timing
        _ = extractor.extract_batch(gallery_images[: min(8, len(gallery_images))], batch_size=8)
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    gallery_feats = extractor.extract_batch(gallery_images, batch_size=batch_size)
    if extractor.device.type == "cuda":
        torch.cuda.synchronize()
    gallery_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    query_feats = extractor.extract_batch(query_images, batch_size=batch_size)
    if extractor.device.type == "cuda":
        torch.cuda.synchronize()
    query_time = time.perf_counter() - t1

    return gallery_feats, query_feats, gallery_time, query_time


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract pretrained and fine-tuned CNN deep features + PCA projections."
    )
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    parser.add_argument("--device", type=str, default=None, help="Override device (auto/cuda/cpu)")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size")
    parser.add_argument("--epochs", type=int, default=None, help="Override fine-tuning epochs")
    parser.add_argument(
        "--skip-finetune",
        action="store_true",
        help="Reuse existing fine-tuned weights if present instead of retraining.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    paths = get_paths(cfg, create=True)

    deep_cfg = cfg.get("deep", {})
    ft_cfg = deep_cfg.get("finetune", {})
    seed = int(cfg.get("project", {}).get("seed", 42))
    set_seed(seed)

    device_str = args.device or deep_cfg.get("device", "auto")
    dev = resolve_device(device_str)
    device_label = torch.cuda.get_device_name(dev) if dev.type == "cuda" else str(dev)
    batch_size = int(args.batch_size or deep_cfg.get("batch_size", 128))
    image_size = int(deep_cfg.get("image_size", 224))
    num_workers = int(deep_cfg.get("num_workers", 4))
    pca_dims = [int(d) for d in deep_cfg.get("pca_dims", [256, 128])]

    dataset_path = paths.dataset_path()
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Processed dataset not found at {dataset_path}. Run scripts/01_prepare_data.py first."
        )

    print(f"[03_extract_deep] Loading dataset from {dataset_path} | device={device_label}", flush=True)
    with np.load(dataset_path) as data:
        gallery_images = data["gallery_images"]
        gallery_labels = data["gallery_labels"]
        query_images = data["query_images"]
        class_names = data["class_names"]

    num_classes = len(class_names)
    print(
        f"[03_extract_deep] gallery={gallery_images.shape}, query={query_images.shape}, "
        f"classes={num_classes}, batch_size={batch_size}",
        flush=True,
    )

    # 1. Pretrained ResNet-18 (512-dim)
    r18_extractor = DeepFeatureExtractor(
        model_name="resnet18",
        device=device_str,
        image_size=image_size,
    )
    g_r18, q_r18, g_t, q_t = extract_with_timing(
        r18_extractor, gallery_images, query_images, batch_size=batch_size
    )
    save_feature_npz(
        paths.feature_path("resnet18"),
        name="resnet18",
        gallery_features=g_r18,
        query_features=q_r18,
        gallery_time_sec=g_t,
        query_time_sec=q_t,
        params={
            "model_name": "resnet18",
            "weights": r18_extractor.weights_desc,
            "image_size": image_size,
            "batch_size": batch_size,
            "l2_normalized": True,
            "device": device_label,
        },
    )
    del r18_extractor
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # 2. Pretrained ResNet-50 (2048-dim)
    r50_extractor = DeepFeatureExtractor(
        model_name="resnet50",
        device=device_str,
        image_size=image_size,
    )
    g_r50, q_r50, g_t, q_t = extract_with_timing(
        r50_extractor, gallery_images, query_images, batch_size=batch_size
    )
    save_feature_npz(
        paths.feature_path("resnet50"),
        name="resnet50",
        gallery_features=g_r50,
        query_features=q_r50,
        gallery_time_sec=g_t,
        query_time_sec=q_t,
        params={
            "model_name": "resnet50",
            "weights": r50_extractor.weights_desc,
            "image_size": image_size,
            "batch_size": batch_size,
            "l2_normalized": True,
            "device": device_label,
        },
    )
    del r50_extractor
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # 3. PCA projections of pretrained ResNet-50 (fitted STRICTLY on gallery_features)
    for pca_dim in pca_dims:
        pca_name = f"resnet50_pca{pca_dim}"
        pca_file = paths.pca_path(pca_name)
        g_pca, q_pca, pca_model, g_pca_t, q_pca_t = fit_and_apply_pca(
            gallery_features=g_r50,
            query_features=q_r50,
            n_components=pca_dim,
            pca_save_path=pca_file,
            random_state=seed,
        )
        explained_var = float(np.sum(pca_model.explained_variance_ratio_))
        save_feature_npz(
            paths.feature_path(pca_name),
            name=pca_name,
            gallery_features=g_pca,
            query_features=q_pca,
            gallery_time_sec=g_pca_t,
            query_time_sec=q_pca_t,
            params={
                "source_feature": "resnet50",
                "n_components": pca_dim,
                "explained_variance_ratio_sum": round(explained_var, 6),
                "fitted_on": "gallery_only",
                "pca_path": f"artifacts/pca/{pca_name}.joblib",
                "l2_normalized": True,
            },
        )

    # 4. Fine-tune ResNet-50 STRICTLY on gallery split (90/10 train/val within gallery ONLY)
    ft_weights_path = paths.model_path("resnet50_ft.pt")
    ft_history_path = paths.model_path("resnet50_ft_history.json")
    ft_epochs = int(args.epochs or ft_cfg.get("epochs", 15))
    ft_batch_size = int(args.batch_size or ft_cfg.get("batch_size", 128))

    if args.skip_finetune and ft_weights_path.exists():
        print(f"[03_extract_deep] Skipping fine-tuning; reusing {ft_weights_path}", flush=True)
        ft_summary = (
            json.loads(ft_history_path.read_text(encoding="utf-8"))
            if ft_history_path.exists()
            else {}
        )
    else:
        ft_summary = finetune_resnet(
            gallery_images=gallery_images,
            gallery_labels=gallery_labels,
            weights_save_path=ft_weights_path,
            history_save_path=ft_history_path,
            backbone=str(ft_cfg.get("backbone", "resnet50")),
            num_classes=num_classes,
            epochs=ft_epochs,
            batch_size=ft_batch_size,
            lr=float(ft_cfg.get("lr", 3e-4)),
            weight_decay=float(ft_cfg.get("weight_decay", 1e-4)),
            val_ratio=float(ft_cfg.get("val_ratio", 0.1)),
            label_smoothing=float(ft_cfg.get("label_smoothing", 0.1)),
            image_size=image_size,
            num_workers=num_workers,
            device=device_str,
            use_amp=bool(ft_cfg.get("amp", True)),
            seed=int(ft_cfg.get("seed", seed)),
        )
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # 5. Extract features using fine-tuned ResNet-50 (2048-dim)
    r50_ft_extractor = DeepFeatureExtractor(
        model_name="resnet50_ft",
        weights_path=ft_weights_path,
        device=device_str,
        image_size=image_size,
    )
    g_ft, q_ft, g_t, q_t = extract_with_timing(
        r50_ft_extractor, gallery_images, query_images, batch_size=batch_size
    )
    save_feature_npz(
        paths.feature_path("resnet50_ft"),
        name="resnet50_ft",
        gallery_features=g_ft,
        query_features=q_ft,
        gallery_time_sec=g_t,
        query_time_sec=q_t,
        params={
            "model_name": "resnet50_ft",
            "weights_path": "artifacts/models/resnet50_ft.pt",
            "best_val_acc": ft_summary.get("best_val_acc"),
            "best_epoch": ft_summary.get("best_epoch"),
            "epochs": ft_summary.get("epochs", ft_epochs),
            "split_policy": "gallery_only_90_10_stratified",
            "image_size": image_size,
            "batch_size": batch_size,
            "l2_normalized": True,
            "device": device_label,
        },
    )
    del r50_ft_extractor
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # 6. PCA-256 of fine-tuned ResNet-50 (fitted STRICTLY on gallery_features)
    ft_pca_dim = int(ft_cfg.get("pca_dim", 256))
    ft_pca_name = f"resnet50_ft_pca{ft_pca_dim}"
    ft_pca_file = paths.pca_path(ft_pca_name)
    g_ft_pca, q_ft_pca, ft_pca_model, g_pca_t, q_pca_t = fit_and_apply_pca(
        gallery_features=g_ft,
        query_features=q_ft,
        n_components=ft_pca_dim,
        pca_save_path=ft_pca_file,
        random_state=seed,
    )
    ft_explained_var = float(np.sum(ft_pca_model.explained_variance_ratio_))
    save_feature_npz(
        paths.feature_path(ft_pca_name),
        name=ft_pca_name,
        gallery_features=g_ft_pca,
        query_features=q_ft_pca,
        gallery_time_sec=g_pca_t,
        query_time_sec=q_pca_t,
        params={
            "source_feature": "resnet50_ft",
            "n_components": ft_pca_dim,
            "explained_variance_ratio_sum": round(ft_explained_var, 6),
            "fitted_on": "gallery_only",
            "pca_path": f"artifacts/pca/{ft_pca_name}.joblib",
            "l2_normalized": True,
        },
    )

    print("[03_extract_deep] All deep features and PCA models extracted successfully!", flush=True)


if __name__ == "__main__":
    main()
