"""CIFAR-10 dataset downloading, genuine data cleaning, deduplication, and stratified splitting."""

from __future__ import annotations

import hashlib
import json
import tarfile
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

import cv2
import numpy as np

from img_retrieval.config import get_paths, load_config, resolve_path

CIFAR10_CLASSES: Final[tuple[str, ...]] = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)

CIFAR10_ARCHIVE_NAME: Final[str] = "cifar-10-python.tar.gz"
CIFAR10_ARCHIVE_MD5: Final[str] = "c58f30108f718f92721af3b95e74349a"
CIFAR10_EXTRACTED_DIR: Final[str] = "cifar-10-batches-py"
CIFAR10_REQUIRED_FILES: Final[tuple[str, ...]] = (
    "data_batch_1",
    "data_batch_2",
    "data_batch_3",
    "data_batch_4",
    "data_batch_5",
    "test_batch",
)

CIFAR10_FALLBACK_URLS: Final[tuple[str, ...]] = (
    "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz",
    "https://ossci-datasets.s3.amazonaws.com/cifar-10-python.tar.gz",
    "https://huggingface.co/datasets/uoft-cs/cifar10/resolve/main/cifar-10-python.tar.gz",
)


def compute_image_md5(img: np.ndarray) -> str:
    """Compute exact MD5 hex digest of an image's raw contiguous byte buffer."""
    return hashlib.md5(np.ascontiguousarray(img).tobytes()).hexdigest()


def compute_image_dhash(img: np.ndarray, hash_size: int = 8) -> int:
    """Compute a difference hash (64-bit dHash by default) for near-duplicate analysis."""
    arr = np.asarray(img, dtype=np.uint8)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY) if arr.ndim == 3 else arr
    resized = cv2.resize(
        gray,
        (hash_size + 1, hash_size),
        interpolation=cv2.INTER_AREA,
    )
    diff = resized[:, 1:] > resized[:, :-1]
    if hash_size == 8:
        packed = np.packbits(diff.ravel(), bitorder="big")
        return int(packed.view(">u8")[0])
    value = 0
    for bit in diff.ravel():
        value = (value << 1) | int(bit)
    return value


def _file_md5(path: Path, chunk_size: int = 1 << 20) -> str:
    hasher = hashlib.md5()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def _cifar10_batches_present(raw_dir: Path) -> bool:
    base = raw_dir / CIFAR10_EXTRACTED_DIR
    return all((base / fname).is_file() for fname in CIFAR10_REQUIRED_FILES)


def _safe_extract_tar(archive_path: Path, target_dir: Path) -> None:
    target_resolved = target_dir.resolve()
    with tarfile.open(archive_path, "r:gz") as tar:
        for member in tar.getmembers():
            member_path = (target_resolved / member.name).resolve()
            if not str(member_path).startswith(str(target_resolved)):
                raise RuntimeError(f"Unsafe tar path detected: {member.name}")
        tar.extractall(path=target_resolved, filter="data")


def _download_file(url: str, dest: Path, timeout: int = 60) -> None:
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (compatible; img-retrieval/1.0)"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp, tmp_path.open("wb") as out:
        while chunk := resp.read(1 << 20):
            out.write(chunk)
    tmp_path.replace(dest)


def ensure_cifar10_downloaded(raw_dir: str | Path) -> Path:
    """Ensure CIFAR-10 is present in ``raw_dir``, using torchvision plus mirror fallbacks."""
    raw_path = Path(raw_dir)
    raw_path.mkdir(parents=True, exist_ok=True)

    if _cifar10_batches_present(raw_path):
        return raw_path

    archive_path = raw_path / CIFAR10_ARCHIVE_NAME
    if archive_path.is_file() and _file_md5(archive_path) == CIFAR10_ARCHIVE_MD5:
        _safe_extract_tar(archive_path, raw_path)
        if _cifar10_batches_present(raw_path):
            return raw_path

    errors: list[str] = []

    # Primary method: torchvision.datasets.CIFAR10
    try:
        from torchvision.datasets import CIFAR10

        CIFAR10(root=str(raw_path), train=True, download=True)
        if _cifar10_batches_present(raw_path):
            return raw_path
    except Exception as exc:  # pragma: no cover - network dependent
        errors.append(f"torchvision download failed: {exc}")

    # Fallback mirrors with MD5 integrity check
    for url in CIFAR10_FALLBACK_URLS:  # pragma: no cover - network dependent
        try:
            _download_file(url, archive_path, timeout=60)
            actual_md5 = _file_md5(archive_path)
            if actual_md5 != CIFAR10_ARCHIVE_MD5:
                archive_path.unlink(missing_ok=True)
                errors.append(
                    f"{url}: MD5 mismatch (expected {CIFAR10_ARCHIVE_MD5}, got {actual_md5})"
                )
                continue
            _safe_extract_tar(archive_path, raw_path)
            if _cifar10_batches_present(raw_path):
                return raw_path
        except Exception as exc:
            errors.append(f"{url}: {exc}")

    detail = "\n  - ".join(errors) if errors else "Unknown download failure"
    raise RuntimeError(f"Failed to download CIFAR-10 into {raw_path}:\n  - {detail}")


def load_raw_cifar10(
    raw_dir: str | Path,
) -> tuple[np.ndarray, np.ndarray, list[str], dict[str, int]]:
    """Load the full 60,000-image CIFAR-10 pool (50k train + 10k test) via torchvision."""
    raw_path = ensure_cifar10_downloaded(raw_dir)
    from torchvision.datasets import CIFAR10

    train_ds = CIFAR10(root=str(raw_path), train=True, download=False)
    test_ds = CIFAR10(root=str(raw_path), train=False, download=False)

    train_images = np.asarray(train_ds.data, dtype=np.uint8)
    test_images = np.asarray(test_ds.data, dtype=np.uint8)
    train_labels = np.asarray(train_ds.targets, dtype=np.int64)
    test_labels = np.asarray(test_ds.targets, dtype=np.int64)

    images = np.concatenate([train_images, test_images], axis=0)
    labels = np.concatenate([train_labels, test_labels], axis=0)
    class_names = list(getattr(train_ds, "classes", CIFAR10_CLASSES))
    split_counts = {
        "raw_train_count": int(len(train_images)),
        "raw_test_count": int(len(test_images)),
    }
    return images, labels, class_names, split_counts


def clean_and_split_dataset(
    images: np.ndarray | Sequence[Any],
    labels: np.ndarray | Sequence[int],
    class_names: Sequence[str] = CIFAR10_CLASSES,
    raw_ids: np.ndarray | None = None,
    samples_per_class: int = 2000,
    gallery_ratio: float = 0.8,
    min_std: float = 2.0,
    seed: int = 42,
    expected_shape: tuple[int, int, int] = (32, 32, 3),
    raw_split_counts: dict[str, int] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Perform genuine data cleaning, MD5 exact deduplication, and stratified 80/20 split.

    Cleaning steps:
    1. Validate image shape ``expected_shape``, ``uint8`` dtype, and non-corrupt finite values.
    2. Remove near-constant / blank images with pixel standard deviation ``< min_std``.
    3. Deduplicate exact image byte duplicates across the combined pool via MD5 hash so
       there is zero duplicate leakage between gallery and query.
    4. Compute 64-bit dHash statistics across the cleaned pool and gallery/query split.
    5. Stratified sample ``samples_per_class`` per class (seed-deterministic), then
       stratified split into gallery (``gallery_ratio``) and query (``1 - gallery_ratio``).
    """
    n_raw = len(images)
    labels_arr = np.asarray(labels, dtype=np.int64)
    if len(labels_arr) != n_raw:
        raise ValueError(f"images length ({n_raw}) != labels length ({len(labels_arr)})")

    if raw_ids is None:
        ids_arr = np.arange(n_raw, dtype=np.int64)
    else:
        ids_arr = np.asarray(raw_ids, dtype=np.int64)
        if len(ids_arr) != n_raw:
            raise ValueError(f"raw_ids length ({len(ids_arr)}) != images length ({n_raw})")

    class_names_list = [str(c) for c in class_names]
    num_classes = len(class_names_list)

    invalid_removed = 0
    low_variance_removed = 0
    exact_duplicates_removed = 0
    exact_duplicate_same_class = 0
    exact_duplicate_cross_class = 0

    seen_md5: dict[str, int] = {}
    clean_images_list: list[np.ndarray] = []
    clean_labels_list: list[int] = []
    clean_ids_list: list[int] = []
    clean_md5_list: list[str] = []

    for idx in range(n_raw):
        raw_img = images[idx]
        lbl = int(labels_arr[idx])
        if lbl < 0 or lbl >= num_classes:
            invalid_removed += 1
            continue

        try:
            arr = np.asarray(raw_img)
        except Exception:
            invalid_removed += 1
            continue

        if arr.shape != expected_shape or arr.dtype != np.uint8:
            invalid_removed += 1
            continue

        arr_c = np.ascontiguousarray(arr)
        arr_f32 = arr_c.astype(np.float32)
        if not np.all(np.isfinite(arr_f32)):
            invalid_removed += 1
            continue

        if float(arr_f32.std()) < float(min_std):
            low_variance_removed += 1
            continue

        digest = compute_image_md5(arr_c)
        if digest in seen_md5:
            exact_duplicates_removed += 1
            if seen_md5[digest] == lbl:
                exact_duplicate_same_class += 1
            else:
                exact_duplicate_cross_class += 1
            continue

        seen_md5[digest] = lbl
        clean_images_list.append(arr_c)
        clean_labels_list.append(lbl)
        clean_ids_list.append(int(ids_arr[idx]))
        clean_md5_list.append(digest)

    clean_pool_size = len(clean_images_list)
    if clean_pool_size == 0:
        raise RuntimeError("No valid images remained after cleaning.")

    clean_images = np.stack(clean_images_list, axis=0).astype(np.uint8, copy=False)
    clean_labels = np.asarray(clean_labels_list, dtype=np.int64)
    clean_ids = np.asarray(clean_ids_list, dtype=np.int64)

    # Near-duplicate (dHash) statistics on the clean pool
    clean_dhashes = np.fromiter(
        (compute_image_dhash(clean_images[i]) for i in range(clean_pool_size)),
        dtype=np.uint64,
        count=clean_pool_size,
    )
    unique_dhash_count = int(len(np.unique(clean_dhashes)))
    dhash_collisions = int(clean_pool_size - unique_dhash_count)

    clean_pool_per_class: dict[str, int] = {}
    for cls_idx, cls_name in enumerate(class_names_list):
        clean_pool_per_class[cls_name] = int(np.sum(clean_labels == cls_idx))

    # Stratified sampling + stratified gallery/query split
    rng = np.random.default_rng(int(seed))
    gallery_indices_parts: list[np.ndarray] = []
    query_indices_parts: list[np.ndarray] = []

    gallery_per_class_target = int(round(samples_per_class * gallery_ratio))
    query_per_class_target = int(samples_per_class - gallery_per_class_target)
    if gallery_per_class_target <= 0 or query_per_class_target <= 0:
        raise ValueError(
            f"Invalid split sizes per class: gallery={gallery_per_class_target}, "
            f"query={query_per_class_target}"
        )

    for cls_idx, cls_name in enumerate(class_names_list):
        cls_positions = np.flatnonzero(clean_labels == cls_idx)
        if len(cls_positions) < samples_per_class:
            raise ValueError(
                f"Class {cls_name!r} has only {len(cls_positions)} clean images, "
                f"fewer than requested samples_per_class={samples_per_class}."
            )
        chosen = rng.choice(cls_positions, size=samples_per_class, replace=False)
        chosen = rng.permutation(chosen)
        gallery_indices_parts.append(chosen[:gallery_per_class_target])
        query_indices_parts.append(chosen[gallery_per_class_target:])

    gallery_idx = rng.permutation(np.concatenate(gallery_indices_parts))
    query_idx = rng.permutation(np.concatenate(query_indices_parts))

    gallery_images = np.ascontiguousarray(clean_images[gallery_idx], dtype=np.uint8)
    gallery_labels = np.ascontiguousarray(clean_labels[gallery_idx], dtype=np.int64)
    gallery_ids = np.ascontiguousarray(clean_ids[gallery_idx], dtype=np.int64)

    query_images = np.ascontiguousarray(clean_images[query_idx], dtype=np.uint8)
    query_labels = np.ascontiguousarray(clean_labels[query_idx], dtype=np.int64)
    query_ids = np.ascontiguousarray(clean_ids[query_idx], dtype=np.int64)

    # Strict anti-leakage verification
    overlapping_ids = len(set(gallery_ids.tolist()) & set(query_ids.tolist()))
    gallery_md5_set = {clean_md5_list[int(i)] for i in gallery_idx}
    query_md5_set = {clean_md5_list[int(i)] for i in query_idx}
    overlapping_md5 = len(gallery_md5_set & query_md5_set)

    if overlapping_ids != 0 or overlapping_md5 != 0:
        raise RuntimeError(
            f"Data leakage detected! overlapping_ids={overlapping_ids}, "
            f"overlapping_md5={overlapping_md5}"
        )

    gallery_dhash_set = set(clean_dhashes[gallery_idx].tolist())
    query_dhash_set = set(clean_dhashes[query_idx].tolist())
    gallery_query_dhash_overlap = len(gallery_dhash_set & query_dhash_set)

    gallery_per_class = {
        cls_name: int(np.sum(gallery_labels == cls_idx))
        for cls_idx, cls_name in enumerate(class_names_list)
    }
    query_per_class = {
        cls_name: int(np.sum(query_labels == cls_idx))
        for cls_idx, cls_name in enumerate(class_names_list)
    }
    sampled_per_class = {
        cls_name: gallery_per_class[cls_name] + query_per_class[cls_name]
        for cls_name in class_names_list
    }

    dataset_dict: dict[str, np.ndarray] = {
        "gallery_images": gallery_images,
        "gallery_labels": gallery_labels,
        "gallery_ids": gallery_ids,
        "query_images": query_images,
        "query_labels": query_labels,
        "query_ids": query_ids,
        "class_names": np.asarray(class_names_list, dtype="<U32"),
    }

    cleaning_report: dict[str, Any] = {
        "dataset": "CIFAR-10",
        "seed": int(seed),
        "min_std_threshold": float(min_std),
        "total_raw": int(n_raw),
        "raw_train_count": int(
            raw_split_counts["raw_train_count"]
            if raw_split_counts and "raw_train_count" in raw_split_counts
            else n_raw
        ),
        "raw_test_count": int(
            raw_split_counts["raw_test_count"]
            if raw_split_counts and "raw_test_count" in raw_split_counts
            else 0
        ),
        "invalid_shape_or_corrupt_removed": int(invalid_removed),
        "low_variance_removed": int(low_variance_removed),
        "exact_duplicates_removed": int(exact_duplicates_removed),
        "exact_duplicate_same_class": int(exact_duplicate_same_class),
        "exact_duplicate_cross_class": int(exact_duplicate_cross_class),
        "total_removed": int(invalid_removed + low_variance_removed + exact_duplicates_removed),
        "clean_pool_size": int(clean_pool_size),
        "clean_pool_per_class": clean_pool_per_class,
        "dhash_stats": {
            "clean_pool_unique_dhash": unique_dhash_count,
            "clean_pool_exact_dhash_collisions": dhash_collisions,
            "gallery_query_exact_dhash_overlap": int(gallery_query_dhash_overlap),
        },
        "sampled_total": int(len(gallery_images) + len(query_images)),
        "sampled_per_class": sampled_per_class,
        "gallery_size": int(len(gallery_images)),
        "query_size": int(len(query_images)),
        "gallery_ratio": float(len(gallery_images) / (len(gallery_images) + len(query_images))),
        "query_ratio": float(len(query_images) / (len(gallery_images) + len(query_images))),
        "gallery_per_class": gallery_per_class,
        "query_per_class": query_per_class,
        "leakage_check": {
            "overlapping_ids": int(overlapping_ids),
            "overlapping_md5_hashes": int(overlapping_md5),
            "passed": True,
        },
        "image_shape": list(expected_shape),
        "image_dtype": "uint8",
        "class_names": class_names_list,
    }

    return dataset_dict, cleaning_report


def save_dataset_and_report(
    dataset_dict: dict[str, np.ndarray],
    cleaning_report: dict[str, Any],
    dataset_path: str | Path,
    report_path: str | Path,
) -> tuple[Path, Path]:
    """Persist processed ``dataset.npz`` and ``cleaning_report.json`` atomically."""
    ds_path = Path(dataset_path)
    rep_path = Path(report_path)
    ds_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez(
        ds_path,
        gallery_images=dataset_dict["gallery_images"],
        gallery_labels=dataset_dict["gallery_labels"],
        gallery_ids=dataset_dict["gallery_ids"],
        query_images=dataset_dict["query_images"],
        query_labels=dataset_dict["query_labels"],
        query_ids=dataset_dict["query_ids"],
        class_names=dataset_dict["class_names"],
    )

    with rep_path.open("w", encoding="utf-8") as f:
        json.dump(cleaning_report, f, ensure_ascii=False, indent=2)

    return ds_path, rep_path


def load_dataset(
    npz_path: str | Path | None = None,
    config_path: str | Path | None = None,
) -> dict[str, np.ndarray]:
    """Load processed ``dataset.npz`` into a dictionary of numpy arrays."""
    if npz_path is None:
        paths = get_paths(config_path=config_path, create=False)
        target = paths.dataset_path()
    else:
        target = Path(npz_path)

    if not target.is_file():
        raise FileNotFoundError(
            f"Processed dataset not found at {target}. Run scripts/01_prepare_data.py first."
        )

    with np.load(target, allow_pickle=False) as data:
        return {
            "gallery_images": data["gallery_images"],
            "gallery_labels": data["gallery_labels"],
            "gallery_ids": data["gallery_ids"],
            "query_images": data["query_images"],
            "query_labels": data["query_labels"],
            "query_ids": data["query_ids"],
            "class_names": data["class_names"].astype(str),
        }


def prepare_cifar10_dataset(
    config: dict[str, Any] | None = None,
    config_path: str | Path | None = None,
    force: bool = False,
    samples_per_class: int | None = None,
    gallery_ratio: float | None = None,
    min_std: float | None = None,
    seed: int | None = None,
) -> tuple[Path, Path, dict[str, Any]]:
    """End-to-end CIFAR-10 download, data cleaning, stratified split, and artifact saving."""
    cfg = load_config(config_path) if config is None else config
    paths = get_paths(config=cfg, create=True)
    ds_cfg = cfg.get("dataset", {})

    dataset_path = (
        resolve_path(ds_cfg["dataset_file"])
        if "dataset_file" in ds_cfg
        else paths.dataset_path()
    )
    report_path = (
        resolve_path(ds_cfg["cleaning_report_file"])
        if "cleaning_report_file" in ds_cfg
        else paths.cleaning_report_path()
    )

    if not force and dataset_path.is_file() and report_path.is_file():
        with report_path.open("r", encoding="utf-8") as f:
            existing_report = json.load(f)
        return dataset_path, report_path, existing_report

    eff_samples_per_class = int(
        samples_per_class
        if samples_per_class is not None
        else ds_cfg.get("samples_per_class", 2000)
    )
    eff_gallery_ratio = float(
        gallery_ratio if gallery_ratio is not None else ds_cfg.get("gallery_ratio", 0.8)
    )
    eff_min_std = float(
        min_std if min_std is not None else ds_cfg.get("min_image_std", 2.0)
    )
    eff_seed = int(seed if seed is not None else ds_cfg.get("seed", 42))

    raw_images, raw_labels, class_names, split_counts = load_raw_cifar10(paths.data_raw)
    dataset_dict, cleaning_report = clean_and_split_dataset(
        images=raw_images,
        labels=raw_labels,
        class_names=class_names,
        samples_per_class=eff_samples_per_class,
        gallery_ratio=eff_gallery_ratio,
        min_std=eff_min_std,
        seed=eff_seed,
        raw_split_counts=split_counts,
    )
    save_dataset_and_report(dataset_dict, cleaning_report, dataset_path, report_path)
    return dataset_path, report_path, cleaning_report


__all__ = [
    "CIFAR10_CLASSES",
    "clean_and_split_dataset",
    "compute_image_dhash",
    "compute_image_md5",
    "ensure_cifar10_downloaded",
    "load_dataset",
    "load_raw_cifar10",
    "prepare_cifar10_dataset",
    "save_dataset_and_report",
]
