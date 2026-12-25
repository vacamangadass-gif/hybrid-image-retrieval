"""Generate all 300-DPI publication figures for the image retrieval course design report."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from img_retrieval.viz.plots import (
    plot_alpha_curve,
    plot_dataset_and_augmentation,
    plot_distance_metrics,
    plot_finetune_curve,
    plot_method_comparison,
    plot_pca_and_faiss_benchmark,
    plot_per_class_heatmap,
    plot_retrieval_cases_suite,
    plot_robustness_comparison,
    setup_chinese_font,
)


def _resolve_paths(config_path: str | None = None) -> dict[str, Path]:
    """Resolve standard workspace paths via img_retrieval.config.get_paths."""
    try:
        from img_retrieval.config import get_paths

        p = get_paths(config_path=config_path, create=True)
        return {
            "processed_dir": p.data_processed,
            "models_dir": p.artifacts_models,
            "metrics_dir": p.outputs_metrics,
            "figures_dir": p.outputs_figures,
        }
    except Exception:
        return {
            "processed_dir": PROJECT_ROOT / "data" / "processed",
            "models_dir": PROJECT_ROOT / "artifacts" / "models",
            "metrics_dir": PROJECT_ROOT / "outputs" / "metrics",
            "figures_dir": PROJECT_ROOT / "outputs" / "figures",
        }


def generate_all_figures(config_path: str | None = None, skip_missing: bool = False) -> list[Path]:
    font_used = setup_chinese_font()
    print(f"[05_generate_figures] Active Chinese font: {font_used}")

    paths = _resolve_paths(config_path)
    processed_dir = paths["processed_dir"]
    models_dir = paths["models_dir"]
    metrics_dir = paths["metrics_dir"]
    figures_dir = paths["figures_dir"]
    figures_dir.mkdir(parents=True, exist_ok=True)

    generated: list[Path] = []
    missing: list[str] = []

    def _require(p: Path) -> bool:
        if p.exists():
            return True
        if skip_missing:
            print(f"  [SKIP] Missing input: {p}")
            missing.append(str(p))
            return False
        raise FileNotFoundError(f"Required artifact not found: {p}")

    # Fig 01: Dataset distribution & augmentation showcase
    dataset_npz = processed_dir / "dataset.npz"
    cleaning_json = processed_dir / "cleaning_report.json"
    if _require(dataset_npz):
        out = plot_dataset_and_augmentation(
            dataset_path=dataset_npz,
            cleaning_report_path=cleaning_json if cleaning_json.exists() else None,
            save_path=figures_dir / "fig01_dataset_and_augmentation.png",
        )
        print(f"  [OK] {out}")
        generated.append(out)

    # Fig 02: Main method comparison
    main_csv = metrics_dir / "main_comparison.csv"
    main_df = None
    if _require(main_csv):
        main_df = pd.read_csv(main_csv)
        out = plot_method_comparison(main_df, figures_dir / "fig02_method_comparison.png")
        print(f"  [OK] {out}")
        generated.append(out)

    # Fig 03: Fusion weight alpha curve
    alpha_csv = metrics_dir / "alpha_sweep.csv"
    if _require(alpha_csv):
        alpha_df = pd.read_csv(alpha_csv)
        out = plot_alpha_curve(alpha_df, figures_dir / "fig03_alpha_curve.png")
        print(f"  [OK] {out}")
        generated.append(out)

    # Fig 04: Distance metrics comparison
    dist_csv = metrics_dir / "distance_metrics.csv"
    if _require(dist_csv):
        dist_df = pd.read_csv(dist_csv)
        out = plot_distance_metrics(dist_df, figures_dir / "fig04_distance_metrics.png")
        print(f"  [OK] {out}")
        generated.append(out)

    # Fig 05: Per-class heatmap
    per_class_csv = metrics_dir / "per_class_metrics.csv"
    if _require(per_class_csv):
        pc_df = pd.read_csv(per_class_csv)
        out = plot_per_class_heatmap(pc_df, figures_dir / "fig05_per_class_heatmap.png")
        print(f"  [OK] {out}")
        generated.append(out)

    # Fig 06: PCA & Faiss benchmark
    index_csv = metrics_dir / "index_benchmark.csv"
    if main_df is not None and _require(index_csv):
        idx_df = pd.read_csv(index_csv)
        out = plot_pca_and_faiss_benchmark(main_df, idx_df, figures_dir / "fig06_pca_and_faiss_benchmark.png")
        print(f"  [OK] {out}")
        generated.append(out)

    # Fig 07: Robustness comparison
    robust_csv = metrics_dir / "robustness_metrics.csv"
    if _require(robust_csv):
        rob_df = pd.read_csv(robust_csv)
        out = plot_robustness_comparison(rob_df, figures_dir / "fig07_robustness_comparison.png")
        print(f"  [OK] {out}")
        generated.append(out)

    # Fig 08 (suite): Retrieval cases (fig08, fig08a, fig08b)
    cases_json = metrics_dir / "case_studies.json"
    if _require(cases_json) and dataset_npz.exists():
        outs = plot_retrieval_cases_suite(
            case_studies_path=cases_json,
            dataset_path=dataset_npz,
            figures_dir=figures_dir,
            top_k=8,
        )
        for out in outs:
            print(f"  [OK] {out}")
        generated.extend(outs)

    # Fig 09: RTX 5060 fine-tuning training curves
    ft_hist = models_dir / "resnet50_ft_history.json"
    if _require(ft_hist):
        out = plot_finetune_curve(ft_hist, figures_dir / "fig09_finetune_curve.png")
        print(f"  [OK] {out}")
        generated.append(out)

    print(f"[05_generate_figures] Generated {len(generated)} figures in {figures_dir}")
    if missing:
        print(f"[05_generate_figures] Skipped {len(missing)} missing inputs.")
    return generated


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate all 300-DPI figures for the image retrieval system.")
    parser.add_argument("--config", type=str, default=None, help="Optional path to configs/config.yaml")
    parser.add_argument(
        "--skip-missing",
        action="store_true",
        help="Skip figures whose upstream metrics/artifacts do not exist yet instead of raising.",
    )
    args = parser.parse_args()
    generate_all_figures(config_path=args.config, skip_missing=args.skip_missing)


if __name__ == "__main__":
    main()
