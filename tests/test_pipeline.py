"""Comprehensive QA, Anti-Leakage, Math Verification, and End-to-End Artifact Audit Suite.

Owned by @verifier. Covers:
  1. Project hygiene, uv/Python 3.12 compliance, and zero-hardcoded-credential security scan.
  2. Data cleaning, MD5 deduplication, anti-leakage 80/20 split, and preprocessing/perturbations.
  3. Traditional feature extractors (color_hist, lbp, orb_bovw, trad_combined) & gallery-only BoVW.
  4. Deep feature utilities, gallery-only PCA invariance proof, and gallery-only fine-tuning signature.
  5. Exact retrieval math (hand-verified P@K, R@K, mAP@K, full mAP), cosine/euclidean/manhattan,
     Faiss Flat/IVF/HNSW correctness, feature-level fusion, and score-level fusion invariants.
  6. Full end-to-end real artifact, metric, figure, notebook, and report verification (strictly
     enforced when artifacts exist or when REQUIRE_ARTIFACTS=1).
"""

from __future__ import annotations

import inspect
import json
import os
import re
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from img_retrieval.config import DEFAULT_CONFIG_PATH, PROJECT_ROOT, get_paths, load_config
from img_retrieval.data.dataset import (
    CIFAR10_CLASSES,
    clean_and_split_dataset,
    compute_image_dhash,
    compute_image_md5,
)
from img_retrieval.data.preprocess import (
    PERTURBATION_KINDS,
    add_gaussian_noise,
    apply_perturbation,
    contrast_stretch,
    gaussian_blur,
    horizontal_flip,
    hsv_to_rgb,
    resize_image,
    rgb_to_gray,
    rgb_to_hsv,
    rotate_image,
    scale_image,
)
from img_retrieval.features.deep import (
    build_resnet_classifier,
    finetune_resnet,
    fit_and_apply_pca,
    l2_normalize as deep_l2_normalize,
)
from img_retrieval.features.traditional import (
    ORBBoVWExtractor,
    combine_traditional_features,
    extract_batch_traditional,
    extract_color_hist_batch,
    extract_color_hist_single,
    extract_lbp_batch,
    extract_lbp_single,
    extract_single_traditional,
)
from img_retrieval.retrieval.evaluator import (
    compute_ann_recall,
    compute_per_class_metrics,
    evaluate_features,
    evaluate_ranked_indices,
    evaluate_score_fusion_sweep,
    evaluate_score_matrix,
)
from img_retrieval.retrieval.fusion import (
    ScoreFusionRetriever,
    combine_score_matrices,
    distance_to_similarity,
    fuse_features,
    minmax_normalize_rows,
    score_fusion_batch_search,
    score_fusion_search,
)
from img_retrieval.retrieval.metrics import (
    Retriever,
    compute_metric_matrix,
    l2_normalize as retrieval_l2_normalize,
    topk_from_scores,
)

REQUIRE_ARTIFACTS = os.environ.get("REQUIRE_ARTIFACTS", "0").strip() == "1"
DATASET_NPZ = PROJECT_ROOT / "data" / "processed" / "dataset.npz"
ARTIFACTS_READY = DATASET_NPZ.is_file()

requires_real_artifacts = pytest.mark.skipif(
    not (ARTIFACTS_READY or REQUIRE_ARTIFACTS),
    reason="Real dataset/feature artifacts not yet generated (set REQUIRE_ARTIFACTS=1 to enforce).",
)


def _make_textured_images(
    n_per_class: int,
    num_classes: int = 10,
    shape: tuple[int, int, int] = (32, 32, 3),
    seed: int = 123,
) -> tuple[np.ndarray, np.ndarray]:
    """Create distinct textured uint8 RGB images with class-correlated colors & patterns."""
    rng = np.random.default_rng(seed)
    h, w, c = shape
    images: list[np.ndarray] = []
    labels: list[int] = []
    yy, xx = np.mgrid[0:h, 0:w]
    for cls in range(num_classes):
        base_color = np.array(
            [
                (cls * 53 + 40) % 215 + 20,
                (cls * 97 + 60) % 215 + 20,
                (cls * 131 + 80) % 215 + 20,
            ],
            dtype=np.float32,
        )
        for j in range(n_per_class):
            noise = rng.normal(0.0, 28.0, size=(h, w, c))
            pattern = (
                25.0 * np.sin((xx + j + cls) * (0.35 + 0.05 * cls))
                + 25.0 * np.cos((yy - j) * (0.3 + 0.04 * cls))
            )[:, :, None]
            img = np.clip(base_color[None, None, :] + pattern + noise, 0, 255).astype(np.uint8)
            # Draw a small high-contrast rectangle so ORB corners are richly present
            r0 = int(rng.integers(4, max(5, h - 10)))
            c0 = int(rng.integers(4, max(5, w - 10)))
            img[r0 : r0 + 6, c0 : c0 + 6] = np.array(
                [255 - base_color[0], 255 - base_color[1], base_color[2]], dtype=np.uint8
            )
            images.append(img)
            labels.append(cls)
    return np.stack(images, axis=0), np.asarray(labels, dtype=np.int64)


# ===========================================================================
# 1. Project Hygiene, Python 3.12 Compliance, & Security Audit
# ===========================================================================


class TestProjectHygieneAndSecurity:
    def test_python_312_and_uv_files(self) -> None:
        assert sys.version_info[:2] == (3, 12), f"Expected Python 3.12, got {sys.version}"
        py_ver_file = PROJECT_ROOT / ".python-version"
        assert py_ver_file.is_file()
        assert py_ver_file.read_text(encoding="utf-8").strip().startswith("3.12")

        pyproject = (PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        assert '>=3.12,<3.13' in pyproject
        assert 'src/img_retrieval' in pyproject
        assert DEFAULT_CONFIG_PATH.is_file()

    def test_config_and_paths_loader(self) -> None:
        cfg = load_config()
        assert cfg["dataset"]["total_sample_size"] == 20000
        assert cfg["dataset"]["samples_per_class"] == 2000
        assert abs(float(cfg["dataset"]["gallery_ratio"]) - 0.8) < 1e-9
        assert len(cfg["dataset"]["class_names"]) == 10

        paths = get_paths(cfg, create=False)
        assert paths.root == PROJECT_ROOT
        assert paths.dataset_path() == (PROJECT_ROOT / "data" / "processed" / "dataset.npz").resolve()
        assert paths.feature_path("resnet50") == (
            PROJECT_ROOT / "artifacts" / "features" / "resnet50.npz"
        ).resolve()

    def test_zero_hardcoded_credentials_in_repo(self) -> None:
        # Generic credential, private LAN IP, and secret-key patterns (safe for public repos)
        pattern = re.compile(
            r"\b192\.168\.\d{1,3}\.\d{1,3}\b"
            r"|sshpass"
            r"|paramiko"
            r"|password\s*=\s*['\"][^'\"]+['\"]"
            r"|BEGIN [A-Z ]*PRIVATE KEY"
            r"|(?:ghp_|github_pat_|sk-)[A-Za-z0-9_]{16,}",
            re.IGNORECASE,
        )
        skip_dirs = {
            ".venv",
            ".git",
            "__pycache__",
            ".pytest_cache",
            "data",
            "artifacts",
            "tests",
        }
        skip_exts = {
            ".pdf",
            ".png",
            ".jpg",
            ".jpeg",
            ".docx",
            ".npz",
            ".pt",
            ".joblib",
            ".lock",
            ".pyc",
        }
        hits: list[str] = []
        for root, dirs, files in os.walk(PROJECT_ROOT):
            dirs[:] = [d for d in dirs if d not in skip_dirs]
            for fname in files:
                fpath = Path(root) / fname
                if fpath.suffix.lower() in skip_exts:
                    continue
                text = fpath.read_text(encoding="utf-8", errors="ignore")
                for lineno, line in enumerate(text.splitlines(), start=1):
                    if pattern.search(line):
                        hits.append(f"{fpath.relative_to(PROJECT_ROOT)}:{lineno}: {line.strip()[:100]}")
        assert not hits, "Hardcoded credentials or remote SSH secrets detected:\n" + "\n".join(hits)


# ===========================================================================
# 2. Data Cleaning, Anti-Leakage Split, & Preprocessing
# ===========================================================================


class TestDataCleaningAndPreprocessing:
    def test_cleaning_removes_invalid_lowvar_and_duplicates_without_leakage(self) -> None:
        imgs, lbls = _make_textured_images(n_per_class=12, num_classes=10, seed=7)
        raw_list: list[object] = [imgs[i] for i in range(len(imgs))]
        label_list: list[int] = lbls.tolist()

        # Inject 2 low-variance / blank images
        blank_img = np.full((32, 32, 3), 120, dtype=np.uint8)
        almost_blank = np.full((32, 32, 3), 50, dtype=np.uint8)
        almost_blank[0, 0, 0] = 51
        raw_list.extend([blank_img, almost_blank])
        label_list.extend([0, 1])

        # Inject 3 exact duplicates (2 same-class, 1 cross-class)
        raw_list.extend([imgs[0].copy(), imgs[1].copy(), imgs[2].copy()])
        label_list.extend([int(lbls[0]), int(lbls[1]), (int(lbls[2]) + 1) % 10])

        # Inject 3 invalid entries (bad shape, bad dtype, out-of-range label)
        raw_list.extend(
            [
                np.zeros((16, 16, 3), dtype=np.uint8),
                imgs[0].astype(np.float32),
                imgs[3].copy(),
            ]
        )
        label_list.extend([0, 0, 99])

        ds, rep = clean_and_split_dataset(
            images=raw_list,
            labels=label_list,
            class_names=CIFAR10_CLASSES,
            samples_per_class=10,
            gallery_ratio=0.8,
            min_std=2.0,
            seed=42,
        )

        assert rep["low_variance_removed"] == 2
        assert rep["exact_duplicates_removed"] == 3
        assert rep["exact_duplicate_same_class"] == 2
        assert rep["exact_duplicate_cross_class"] == 1
        assert rep["invalid_shape_or_corrupt_removed"] == 3
        assert rep["clean_pool_size"] == 120
        assert rep["leakage_check"]["passed"] is True
        assert rep["leakage_check"]["overlapping_ids"] == 0
        assert rep["leakage_check"]["overlapping_md5_hashes"] == 0

        assert ds["gallery_images"].shape == (80, 32, 32, 3)
        assert ds["query_images"].shape == (20, 32, 32, 3)
        assert ds["gallery_images"].dtype == np.uint8
        assert ds["gallery_labels"].dtype == np.int64
        assert ds["query_labels"].dtype == np.int64

        # Verify exact stratified counts: 8 gallery / 2 query per class
        for cid in range(10):
            assert int(np.sum(ds["gallery_labels"] == cid)) == 8
            assert int(np.sum(ds["query_labels"] == cid)) == 2

        # Independently verify zero ID overlap and zero MD5 overlap
        assert set(ds["gallery_ids"].tolist()).isdisjoint(set(ds["query_ids"].tolist()))
        g_md5 = {compute_image_md5(im) for im in ds["gallery_images"]}
        q_md5 = {compute_image_md5(im) for im in ds["query_images"]}
        assert g_md5.isdisjoint(q_md5)
        assert len(g_md5) == 80 and len(q_md5) == 20

        # Reproducibility with same seed
        ds2, _ = clean_and_split_dataset(
            images=raw_list,
            labels=label_list,
            class_names=CIFAR10_CLASSES,
            samples_per_class=10,
            gallery_ratio=0.8,
            min_std=2.0,
            seed=42,
        )
        np.testing.assert_array_equal(ds["gallery_ids"], ds2["gallery_ids"])
        np.testing.assert_array_equal(ds["query_ids"], ds2["query_ids"])

    def test_preprocess_and_deterministic_perturbations(self) -> None:
        imgs, _ = _make_textured_images(n_per_class=1, num_classes=1, seed=99)
        img = imgs[0]

        for size in (32, 64, 128, 224):
            r = resize_image(img, size=size)
            assert r.shape == (size, size, 3) and r.dtype == np.uint8

        hsv = rgb_to_hsv(img)
        assert hsv.shape == img.shape and hsv.dtype == np.uint8
        assert int(hsv[:, :, 0].max()) <= 179
        back = hsv_to_rgb(hsv)
        assert back.shape == img.shape and back.dtype == np.uint8

        gray = rgb_to_gray(img)
        assert gray.shape == (32, 32) and gray.dtype == np.uint8

        # Geometric & pixel augmentations preserve shape/dtype
        for aug in (
            rotate_image(img, 15.0),
            horizontal_flip(img),
            scale_image(img, 1.2),
            add_gaussian_noise(img, 15.0, seed=42),
            gaussian_blur(img, 3, 1.0),
            contrast_stretch(img, method="percentile"),
            contrast_stretch(img, method="clahe"),
        ):
            assert aug.shape == img.shape and aug.dtype == np.uint8

        # Deterministic perturbations across all 4 robustness types
        for kind in PERTURBATION_KINDS:
            p1 = apply_perturbation(img, kind=kind, seed=42)
            p2 = apply_perturbation(img, kind=kind, seed=42)
            assert p1.shape == img.shape and p1.dtype == np.uint8
            np.testing.assert_array_equal(p1, p2)
            assert not np.array_equal(p1, img), f"Perturbation {kind} had no effect!"

        # dHash produces deterministic 64-bit integer
        h1 = compute_image_dhash(img)
        h2 = compute_image_dhash(img)
        assert isinstance(h1, int) and h1 == h2


# ===========================================================================
# 3. Traditional Features (Color Hist, LBP, ORB+BoVW, Combined)
# ===========================================================================


class TestTraditionalFeatures:
    def test_color_lbp_orb_and_combined_pipeline(self, tmp_path: Path) -> None:
        gallery_imgs, _ = _make_textured_images(n_per_class=4, num_classes=5, seed=11)
        query_imgs, _ = _make_textured_images(n_per_class=2, num_classes=5, seed=22)

        # Color histogram (16*4*4 + 4*8*4*4 + 3*32 = 256 + 512 + 96 = 864)
        g_color = extract_color_hist_batch(gallery_imgs, n_jobs=1)
        q_color = extract_color_hist_batch(query_imgs, n_jobs=1)
        assert g_color.shape == (20, 864) and g_color.dtype == np.float32
        assert np.all(np.isfinite(g_color))
        np.testing.assert_allclose(np.linalg.norm(g_color, axis=1), 1.0, atol=1e-5)
        s_color = extract_color_hist_single(query_imgs[0])
        np.testing.assert_allclose(s_color, q_color[0], atol=1e-5)

        # Multi-scale Uniform LBP ((8+2 + 16+2) * (1 + 2*2) = 28 * 5 = 140)
        g_lbp = extract_lbp_batch(gallery_imgs, n_jobs=1)
        q_lbp = extract_lbp_batch(query_imgs, n_jobs=1)
        assert g_lbp.shape == (20, 140) and g_lbp.dtype == np.float32
        assert np.all(np.isfinite(g_lbp))
        np.testing.assert_allclose(np.linalg.norm(g_lbp, axis=1), 1.0, atol=1e-5)
        s_lbp = extract_lbp_single(query_imgs[0])
        np.testing.assert_allclose(s_lbp, q_lbp[0], atol=1e-5)

        # ORB + BoVW fitted strictly on gallery, saved/reloaded via joblib
        orb = ORBBoVWExtractor(n_clusters=32, random_state=42)
        g_orb = orb.fit_transform(gallery_imgs, n_jobs=1)
        q_orb = orb.transform_batch(query_imgs, n_jobs=1)
        assert g_orb.shape == (20, 32) and g_orb.dtype == np.float32
        assert np.all(np.isfinite(g_orb)) and np.all(np.isfinite(q_orb))
        np.testing.assert_allclose(np.linalg.norm(g_orb, axis=1), 1.0, atol=1e-5)
        np.testing.assert_allclose(np.linalg.norm(q_orb, axis=1), 1.0, atol=1e-5)

        # fit_transform must equal transform_batch on gallery
        g_orb_again = orb.transform_batch(gallery_imgs, n_jobs=1)
        np.testing.assert_allclose(g_orb, g_orb_again, atol=1e-5)

        # Save & reload consistency
        cb_path = tmp_path / "orb_bovw.joblib"
        orb.save(cb_path)
        orb_loaded = ORBBoVWExtractor.load(cb_path)
        np.testing.assert_allclose(
            orb_loaded.transform_single(query_imgs[0]), q_orb[0], atol=1e-5
        )

        # Blank/constant image with 0 ORB corners must not crash or emit NaNs
        blank = np.full((32, 32, 3), 128, dtype=np.uint8)
        blank_vec = orb_loaded.transform_single(blank)
        assert blank_vec.shape == (32,) and blank_vec.dtype == np.float32
        assert np.all(np.isfinite(blank_vec))

        # Combined traditional feature & unified single/batch API
        q_comb = combine_traditional_features(q_color, q_lbp, q_orb)
        assert q_comb.shape == (10, 864 + 140 + 32)
        np.testing.assert_allclose(np.linalg.norm(q_comb, axis=1), 1.0, atol=1e-5)

        s_comb = extract_single_traditional(
            query_imgs[0], method="trad_combined", codebook_path=cb_path
        )
        np.testing.assert_allclose(s_comb, q_comb[0], atol=1e-5)
        b_comb = extract_batch_traditional(
            query_imgs[:3], method="trad_combined", codebook_path=cb_path, n_jobs=1
        )
        np.testing.assert_allclose(b_comb, q_comb[:3], atol=1e-5)


# ===========================================================================
# 4. Deep Feature PCA Anti-Leakage & Fine-Tuning Isolation
# ===========================================================================


class TestDeepFeaturesAndAntiLeakage:
    def test_pca_is_strictly_gallery_only(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(42)
        gallery = deep_l2_normalize(rng.normal(size=(80, 64)).astype(np.float32))
        query_a = deep_l2_normalize(rng.normal(size=(20, 64)).astype(np.float32))
        query_b = deep_l2_normalize(rng.normal(loc=50.0, scale=10.0, size=(20, 64)).astype(np.float32))

        pca_path = tmp_path / "test_pca16.joblib"
        g_pca_a, q_pca_a, pca_a, _, _ = fit_and_apply_pca(
            gallery, query_a, n_components=16, pca_save_path=pca_path, random_state=42
        )
        g_pca_b, q_pca_b, pca_b, _, _ = fit_and_apply_pca(
            gallery, query_b, n_components=16, pca_save_path=None, random_state=42
        )

        # Changing query drastically MUST NOT change gallery PCA or fitted PCA parameters
        np.testing.assert_allclose(g_pca_a, g_pca_b, atol=1e-6)
        np.testing.assert_allclose(pca_a.mean_, pca_b.mean_, atol=1e-6)
        np.testing.assert_allclose(pca_a.components_, pca_b.components_, atol=1e-6)

        assert g_pca_a.shape == (80, 16) and q_pca_a.shape == (20, 16)
        assert g_pca_a.dtype == np.float32 and q_pca_a.dtype == np.float32
        np.testing.assert_allclose(np.linalg.norm(g_pca_a, axis=1), 1.0, atol=1e-5)
        np.testing.assert_allclose(np.linalg.norm(q_pca_a, axis=1), 1.0, atol=1e-5)

        loaded_pca = joblib.load(pca_path)
        reproj = deep_l2_normalize(loaded_pca.transform(query_a).astype(np.float32))
        np.testing.assert_allclose(reproj, q_pca_a, atol=1e-5)

    def test_finetune_signature_never_accepts_query(self) -> None:
        params = set(inspect.signature(finetune_resnet).parameters.keys())
        assert "gallery_images" in params and "gallery_labels" in params
        for forbidden in ("query", "query_images", "query_labels", "test_images", "test_labels"):
            assert forbidden not in params, f"Leakage risk: finetune_resnet accepts '{forbidden}'!"

    def test_resnet_classifier_builder_offline(self) -> None:
        model18, _ = build_resnet_classifier("resnet18", num_classes=10, pretrained=False)
        model50, _ = build_resnet_classifier("resnet50", num_classes=10, pretrained=False)
        assert model18.fc.in_features == 512 and model18.fc.out_features == 10
        assert model50.fc.in_features == 2048 and model50.fc.out_features == 10

    def test_deep_l2_normalize_handles_zero_vector(self) -> None:
        z = np.zeros(8, dtype=np.float32)
        out = deep_l2_normalize(z)
        assert np.all(np.isfinite(out)) and np.all(out == 0.0)


# ===========================================================================
# 5. Retrieval Metrics, Faiss, Fusion, & Evaluation Math Verification
# ===========================================================================


class TestRetrievalMathAndFusion:
    def test_exact_precision_recall_map_against_hand_calculation(self) -> None:
        # Gallery labels: 3 items of class 1 (idx 0, 2, 4), 2 items of class 0 (idx 1, 3)
        gallery_labels = np.array([1, 0, 1, 0, 1], dtype=np.int64)
        query_labels = np.array([1, 0], dtype=np.int64)

        # Query 0 (cls 1): ranked [0, 1, 2, 3, 4] -> rel = [1, 0, 1, 0, 1]
        #   P@1=1.0, P@3=2/3, P@5=3/5; R@1=1/3, R@3=2/3, R@5=1.0
        #   AP@3 = (1/1 + 2/3) / min(3,3) = 5/9
        #   AP   = (1/1 + 2/3 + 3/5) / 3  = 34/45
        # Query 1 (cls 0): ranked [0, 1, 3, 2, 4] -> rel = [0, 1, 1, 0, 0]
        #   P@1=0.0, P@3=2/3, P@5=2/5; R@1=0.0, R@3=1.0, R@5=1.0
        #   AP@3 = (1/2 + 2/3) / min(2,3) = 7/12
        #   AP   = (1/2 + 2/3) / 2        = 7/12
        ranked = np.array([[0, 1, 2, 3, 4], [0, 1, 3, 2, 4]], dtype=np.int64)
        res = evaluate_ranked_indices(
            ranked, query_labels, gallery_labels, ks=(1, 3, 5), map_ks=(3,), compute_full_map=True
        )
        s = res["summary"]
        assert s["P@1"] == pytest.approx(0.5, abs=1e-7)
        assert s["P@3"] == pytest.approx(2.0 / 3.0, abs=1e-7)
        assert s["P@5"] == pytest.approx(0.5, abs=1e-7)
        assert s["R@1"] == pytest.approx(1.0 / 6.0, abs=1e-7)
        assert s["R@3"] == pytest.approx((2.0 / 3.0 + 1.0) / 2.0, abs=1e-7)
        assert s["R@5"] == pytest.approx(1.0, abs=1e-7)
        assert s["mAP@3"] == pytest.approx((5.0 / 9.0 + 7.0 / 12.0) / 2.0, abs=1e-7)
        assert s["mAP"] == pytest.approx((34.0 / 45.0 + 7.0 / 12.0) / 2.0, abs=1e-7)

        # Verify evaluate_score_matrix yields identical result
        scores = np.array(
            [
                [0.9, 0.8, 0.7, 0.6, 0.5],  # descending order -> [0, 1, 2, 3, 4]
                [0.9, 0.8, 0.4, 0.7, 0.1],  # descending order -> [0, 1, 3, 2, 4]
            ],
            dtype=np.float32,
        )
        res_score = evaluate_score_matrix(
            scores, query_labels, gallery_labels, higher_better=True, ks=(1, 3, 5), map_ks=(3,)
        )
        for k, v in s.items():
            assert res_score["summary"][k] == pytest.approx(v, abs=1e-7)

        # Verify per-class breakdown matches each query individually
        per_cls = compute_per_class_metrics(
            res["per_query"], query_labels, class_names=["cls0", "cls1"], ks=(1, 3), map_ks=(3,)
        )
        by_cls = {r["class_name"]: r for r in per_cls}
        assert by_cls["cls1"]["mAP"] == pytest.approx(34.0 / 45.0, abs=1e-7)
        assert by_cls["cls0"]["mAP"] == pytest.approx(7.0 / 12.0, abs=1e-7)

    def test_distance_metrics_sorting_and_unit_sphere_equivalence(self) -> None:
        rng = np.random.default_rng(7)
        gallery = retrieval_l2_normalize(rng.normal(size=(100, 32)).astype(np.float32))
        queries = retrieval_l2_normalize(rng.normal(size=(15, 32)).astype(np.float32))
        # Ensure exact match for query 0 at gallery 17
        queries[0] = gallery[17].copy()

        s_cos = compute_metric_matrix(queries, gallery, metric="cosine")
        d_l2 = compute_metric_matrix(queries, gallery, metric="euclidean")
        d_l1 = compute_metric_matrix(queries, gallery, metric="manhattan")

        # Exact mathematical identity on unit sphere: ||q - g||_2^2 = 2 * (1 - cos)
        np.testing.assert_allclose(d_l2**2, 2.0 * np.maximum(1.0 - s_cos, 0.0), atol=1e-4)

        # Exact manual Manhattan check
        expected_l1 = np.sum(np.abs(queries[:, None, :] - gallery[None, :, :]), axis=-1)
        np.testing.assert_allclose(d_l1, expected_l1, atol=1e-4)

        # Sorting direction check: cosine highest first, L2 & L1 lowest first
        idx_cos, val_cos = topk_from_scores(s_cos, top_k=10, higher_better=True)
        idx_l2, val_l2 = topk_from_scores(d_l2, top_k=10, higher_better=False)
        idx_l1, val_l1 = topk_from_scores(d_l1, top_k=10, higher_better=False)

        assert idx_cos[0, 0] == 17 and val_cos[0, 0] == pytest.approx(1.0, abs=1e-5)
        # compute_metric_matrix uses float32 GEMM (sqrt(eps_fp32) ~ 5e-4 at d=0);
        # Retriever refines top-K Euclidean distances to exact 0.0
        assert idx_l2[0, 0] == 17 and val_l2[0, 0] == pytest.approx(0.0, abs=1e-3)
        assert idx_l1[0, 0] == 17 and val_l1[0, 0] == pytest.approx(0.0, abs=1e-5)

        ret_l2 = Retriever(gallery, metric="euclidean", backend="brute_force")
        r_idx, r_val, _ = ret_l2.batch_search(queries, top_k=10)
        assert r_idx[0, 0] == 17 and r_val[0, 0] == pytest.approx(0.0, abs=1e-6)

        # Monotonic sorting order
        assert np.all(np.diff(val_cos, axis=1) <= 1e-6)
        assert np.all(np.diff(val_l2, axis=1) >= -1e-6)
        assert np.all(np.diff(val_l1, axis=1) >= -1e-6)

        # Unit-norm cosine and Euclidean must produce identical top-10 rankings
        np.testing.assert_array_equal(idx_cos, idx_l2)

    def test_faiss_backends_match_exact_and_sqrt_l2(self) -> None:
        rng = np.random.default_rng(123)
        # Create clustered gallery so IVF & HNSW achieve near-1.0 recall
        centers = retrieval_l2_normalize(rng.normal(size=(8, 32)).astype(np.float32))
        gallery = np.vstack(
            [
                retrieval_l2_normalize(
                    centers[c][None, :] + 0.15 * rng.normal(size=(40, 32)).astype(np.float32)
                )
                for c in range(8)
            ]
        )
        queries = retrieval_l2_normalize(
            centers[rng.integers(0, 8, size=20)] + 0.15 * rng.normal(size=(20, 32)).astype(np.float32)
        )

        for metric in ("cosine", "euclidean"):
            bf = Retriever(gallery, metric=metric, backend="brute_force")
            ff = Retriever(gallery, metric=metric, backend="faiss_flat")
            ivf = Retriever(gallery, metric=metric, backend="faiss_ivf", nlist=16, nprobe=8)
            hnsw = Retriever(
                gallery, metric=metric, backend="faiss_hnsw", hnsw_m=16, ef_construction=100, ef_search=64
            )

            bf_idx, bf_val, _ = bf.batch_search(queries, top_k=10)
            ff_idx, ff_val, _ = ff.batch_search(queries, top_k=10)
            ivf_idx, _, _ = ivf.batch_search(queries, top_k=10)
            hnsw_idx, _, _ = hnsw.batch_search(queries, top_k=10)

            assert compute_ann_recall(ff_idx, bf_idx, k=10) == pytest.approx(1.0, abs=1e-6)
            # Crucially verify Faiss Euclidean returns true L2 distance (sqrt), NOT squared L2!
            np.testing.assert_allclose(ff_val, bf_val, atol=1e-4)
            assert compute_ann_recall(ivf_idx, bf_idx, k=10) >= 0.90
            assert compute_ann_recall(hnsw_idx, bf_idx, k=10) >= 0.90

            # Single-query search matches batch_search
            s_idx, s_val, ms = ff.search(queries[0], top_k=10)
            assert ms >= 0.0
            np.testing.assert_array_equal(s_idx, ff_idx[0])
            np.testing.assert_allclose(s_val, ff_val[0], atol=1e-5)

        with pytest.raises(ValueError):
            Retriever(gallery, metric="manhattan", backend="faiss_flat")

    def test_feature_and_score_fusion_math_invariants(self) -> None:
        rng = np.random.default_rng(55)
        g_trad = retrieval_l2_normalize(rng.normal(size=(60, 24)).astype(np.float32))
        g_cnn = retrieval_l2_normalize(rng.normal(size=(60, 48)).astype(np.float32))
        q_trad = retrieval_l2_normalize(rng.normal(size=(10, 24)).astype(np.float32))
        q_cnn = retrieval_l2_normalize(rng.normal(size=(10, 48)).astype(np.float32))
        g_labels = np.repeat(np.arange(6, dtype=np.int64), 10)
        q_labels = np.arange(10, dtype=np.int64) % 6

        # 1. Weighted feature fusion inner-product identity: <f(q), f(g)> = (1-a)<qt,gt> + a<qc,gc>
        for alpha in (0.0, 0.3, 0.5, 0.8, 1.0):
            gf = fuse_features(g_trad, g_cnn, alpha=alpha, weighted=True)
            qf = fuse_features(q_trad, q_cnn, alpha=alpha, weighted=True)
            assert gf.shape == (60, 72) and qf.shape == (10, 72)
            np.testing.assert_allclose(np.linalg.norm(gf, axis=1), 1.0, atol=1e-5)
            np.testing.assert_allclose(np.linalg.norm(qf, axis=1), 1.0, atol=1e-5)

            expected_dot = (1.0 - alpha) * (q_trad @ g_trad.T) + alpha * (q_cnn @ g_cnn.T)
            np.testing.assert_allclose(qf @ gf.T, expected_dot, atol=1e-5)

        # Unweighted concat equals alpha=0.5 weighted fusion
        gf_unw = fuse_features(g_trad, g_cnn, weighted=False)
        gf_half = fuse_features(g_trad, g_cnn, alpha=0.5, weighted=True)
        np.testing.assert_allclose(gf_unw, gf_half, atol=1e-5)

        # 2. Score-level fusion consistency across single, stateful, batch, and sweep APIs
        s_idx, s_val, _ = score_fusion_search(q_trad[0], q_cnn[0], g_trad, g_cnn, alpha=0.7, top_k=10)
        sf_ret = ScoreFusionRetriever(g_trad, g_cnn)
        r_idx, r_val, _ = sf_ret.search(q_trad[0], q_cnn[0], alpha=0.7, top_k=10)
        b_idx, b_val, _ = score_fusion_batch_search(q_trad, q_cnn, g_trad, g_cnn, alpha=0.7, top_k=10)

        np.testing.assert_array_equal(s_idx, r_idx)
        np.testing.assert_allclose(s_val, r_val, atol=1e-5)
        np.testing.assert_array_equal(s_idx, b_idx[0])
        np.testing.assert_allclose(s_val, b_val[0], atol=1e-5)

        # 3. Boundary alpha=0.0 matches standalone traditional; alpha=1.0 matches standalone CNN
        sweep = evaluate_score_fusion_sweep(
            q_trad, q_cnn, g_trad, g_cnn, q_labels, g_labels, alphas=[0.0, 0.6, 1.0], ks=(1, 5, 10)
        )
        trad_eval = evaluate_features(q_trad, g_trad, q_labels, g_labels, metric="cosine", ks=(1, 5, 10))
        cnn_eval = evaluate_features(q_cnn, g_cnn, q_labels, g_labels, metric="cosine", ks=(1, 5, 10))
        assert sweep[0.0]["summary"]["mAP"] == pytest.approx(trad_eval["summary"]["mAP"], abs=1e-6)
        assert sweep[1.0]["summary"]["mAP"] == pytest.approx(cnn_eval["summary"]["mAP"], abs=1e-6)

        # Cross-check alpha=0.6 against explicit combine_score_matrices + evaluate_score_matrix
        s_t = compute_metric_matrix(q_trad, g_trad, metric="cosine")
        s_c = compute_metric_matrix(q_cnn, g_cnn, metric="cosine")
        s_comb = combine_score_matrices(s_t, s_c, alpha=0.6)
        direct_eval = evaluate_score_matrix(s_comb, q_labels, g_labels, higher_better=True, ks=(1, 5, 10))
        assert sweep[0.6]["summary"]["mAP"] == pytest.approx(direct_eval["summary"]["mAP"], abs=1e-6)

        # Distance-to-similarity and minmax row normalization safety
        assert np.all(distance_to_similarity(np.array([0.0, 1.0, 3.0]), metric="euclidean") == np.array([1.0, 0.5, 0.25], dtype=np.float32))
        const_norm = minmax_normalize_rows(np.full((3, 5), 0.42, dtype=np.float32))
        assert np.all(const_norm == 0.0)


# ===========================================================================
# 6. Full End-to-End Real Artifact Acceptance Audit (Phase 2)
# ===========================================================================


@requires_real_artifacts
class TestRealArtifactsAcceptanceAudit:
    def test_dataset_and_cleaning_report(self) -> None:
        paths = get_paths(create=False)
        assert paths.dataset_path().is_file(), "Missing data/processed/dataset.npz"
        assert paths.cleaning_report_path().is_file(), "Missing data/processed/cleaning_report.json"

        report = json.loads(paths.cleaning_report_path().read_text(encoding="utf-8"))
        assert report["total_raw"] == 60000
        assert report["sampled_total"] == 20000
        assert report["gallery_size"] == 16000
        assert report["query_size"] == 4000
        assert report["leakage_check"]["passed"] is True
        assert report["leakage_check"]["overlapping_ids"] == 0
        assert report["leakage_check"]["overlapping_md5_hashes"] == 0

        with np.load(paths.dataset_path(), allow_pickle=False) as d:
            g_img = d["gallery_images"]
            q_img = d["query_images"]
            g_lbl = d["gallery_labels"]
            q_lbl = d["query_labels"]
            g_ids = d["gallery_ids"]
            q_ids = d["query_ids"]
            classes = d["class_names"].astype(str).tolist()

        assert g_img.shape == (16000, 32, 32, 3) and g_img.dtype == np.uint8
        assert q_img.shape == (4000, 32, 32, 3) and q_img.dtype == np.uint8
        assert len(classes) == 10
        assert set(g_ids.tolist()).isdisjoint(set(q_ids.tolist()))

        # Balanced stratified counts
        for cid in range(10):
            assert int(np.sum(g_lbl == cid)) == 1600
            assert int(np.sum(q_lbl == cid)) == 400

        # Strict MD5 zero-leakage check across all 20,000 real images
        g_md5 = {compute_image_md5(im) for im in g_img}
        q_md5 = {compute_image_md5(im) for im in q_img}
        assert len(g_md5) == 16000
        assert len(q_md5) == 4000
        assert g_md5.isdisjoint(q_md5), "MD5 duplicate leakage detected between real gallery and query!"

    @pytest.mark.parametrize(
        "name,expected_dim",
        [
            ("color_hist", 864),
            ("lbp", 140),
            ("orb_bovw", 256),
            ("trad_combined", 1260),
            ("resnet18", 512),
            ("resnet50", 2048),
            ("resnet50_pca256", 256),
            ("resnet50_pca128", 128),
            ("resnet50_ft", 2048),
            ("resnet50_ft_pca256", 256),
        ],
    )
    def test_feature_npz_integrity(self, name: str, expected_dim: int) -> None:
        paths = get_paths(create=False)
        fpath = paths.feature_path(name)
        assert fpath.is_file(), f"Missing feature artifact: {fpath}"

        with np.load(fpath, allow_pickle=False) as data:
            g = data["gallery_features"]
            q = data["query_features"]
            raw_meta = data["meta"]
            meta = json.loads(str(raw_meta.item() if raw_meta.ndim == 0 else raw_meta))

        assert g.shape == (16000, expected_dim), f"{name}: gallery shape {g.shape}"
        assert q.shape == (4000, expected_dim), f"{name}: query shape {q.shape}"
        assert g.dtype == np.float32 and q.dtype == np.float32
        assert np.all(np.isfinite(g)) and np.all(np.isfinite(q))

        g_norms = np.linalg.norm(g, axis=1)
        q_norms = np.linalg.norm(q, axis=1)
        assert float(np.max(np.abs(g_norms - 1.0))) < 1e-3, f"{name}: gallery not L2-normalized"
        assert float(np.max(np.abs(q_norms - 1.0))) < 1e-3, f"{name}: query not L2-normalized"

        assert meta["name"] == name
        assert int(meta["dim"]) == expected_dim
        assert "gallery_time_sec" in meta and "query_time_sec" in meta

    def test_models_pca_and_codebook_artifacts(self) -> None:
        paths = get_paths(create=False)
        assert paths.codebook_path("orb_bovw").is_file()
        for pca_name in ("resnet50_pca256", "resnet50_pca128", "resnet50_ft_pca256"):
            assert paths.pca_path(pca_name).is_file(), f"Missing PCA model {pca_name}"

        assert paths.model_path("resnet50_ft.pt").is_file()
        hist_path = paths.model_path("resnet50_ft_history.json")
        assert hist_path.is_file()
        hist = json.loads(hist_path.read_text(encoding="utf-8"))
        assert hist["split_policy"] == "gallery_only_90_10_stratified"
        assert hist["train_size"] + hist["val_size"] == 16000
        assert hist["best_val_acc"] > 0.70

    def test_metrics_csv_and_json_sanity(self) -> None:
        paths = get_paths(create=False)
        required_csvs = [
            "main_comparison.csv",
            "alpha_sweep.csv",
            "distance_metrics.csv",
            "per_class_metrics.csv",
            "index_benchmark.csv",
            "robustness_metrics.csv",
        ]
        for fname in required_csvs:
            p = paths.metrics_path(fname)
            if not p.is_file() and not REQUIRE_ARTIFACTS:
                pytest.skip(f"Metrics file {fname} not yet generated")
            assert p.is_file(), f"Missing metrics file: {p}"
            df = pd.read_csv(p)
            assert len(df) > 0, f"Empty metrics CSV: {fname}"
            for col in ("P@1", "P@5", "P@10", "P@20", "R@10", "mAP", "mAP@10"):
                if col in df.columns:
                    assert df[col].notna().all(), f"NaN in {fname}:{col}"
                    assert (df[col] >= 0.0).all() and (df[col] <= 1.0 + 1e-6).all()

        # Verify Recall@10 == P@10 * 10 / 1600 on balanced 1600/class gallery
        main_df = pd.read_csv(paths.metrics_path("main_comparison.csv"))
        np.testing.assert_allclose(
            main_df["R@10"].to_numpy(),
            main_df["P@10"].to_numpy() * (10.0 / 1600.0),
            atol=1e-5,
        )

        # Verify case studies and master summary JSON exist & valid
        for jf in ("case_studies.json", "summary_results.json"):
            jp = paths.metrics_path(jf)
            assert jp.is_file(), f"Missing {jp}"
            parsed = json.loads(jp.read_text(encoding="utf-8"))
            assert isinstance(parsed, dict) and len(parsed) > 0

    def test_figures_notebook_and_report_deliverables(self) -> None:
        paths = get_paths(create=False)
        if not REQUIRE_ARTIFACTS and not paths.figure_path("fig02_method_comparison.png").is_file():
            pytest.skip("Phase 2 figures/report not yet generated")

        expected_figs = [
            "fig01_dataset_and_augmentation.png",
            "fig02_method_comparison.png",
            "fig03_alpha_curve.png",
            "fig04_distance_metrics.png",
            "fig05_per_class_heatmap.png",
            "fig06_pca_and_faiss_benchmark.png",
            "fig07_robustness_comparison.png",
            "fig08_retrieval_cases.png",
            "fig09_finetune_curve.png",
            "fig10_web_ui_demo.png",
        ]
        for fig in expected_figs:
            fp = paths.figure_path(fig)
            assert fp.is_file() and fp.stat().st_size > 10_000, f"Missing or tiny figure: {fp}"

        # Executed Jupyter notebook without tracebacks
        nb_path = PROJECT_ROOT / "notebooks" / "retrieval_demo.ipynb"
        assert nb_path.is_file()
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        code_cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
        assert len(code_cells) > 0
        for idx, cell in enumerate(code_cells):
            assert cell.get("execution_count") is not None, f"Notebook code cell {idx} not executed!"
            for out in cell.get("outputs", []):
                assert out.get("output_type") != "error", f"Notebook cell {idx} raised error: {out.get('ename')}"

        # Report MD & DOCX completeness
        md_path = paths.report / "课程设计报告.md"
        docx_path = paths.report / "课程设计报告.docx"
        assert md_path.is_file() and docx_path.is_file()
        md_text = md_path.read_text(encoding="utf-8")
        assert "TODO" not in md_text, "Unresolved TODO placeholders found in report/课程设计报告.md!"
        for chapter in ("第 1 章", "第 2 章", "第 3 章", "第 4 章", "第 5 章", "第 6 章"):
            assert chapter in md_text, f"Missing chapter heading {chapter} in report!"

        import docx

        doc = docx.Document(str(docx_path))
        assert len(doc.paragraphs) > 50
        assert len(doc.tables) >= 5
