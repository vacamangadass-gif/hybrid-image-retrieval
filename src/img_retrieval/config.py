"""Configuration loader and resolved project path helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH: Path = PROJECT_ROOT / "configs" / "config.yaml"


def resolve_path(path: str | Path, root: Path = PROJECT_ROOT) -> Path:
    """Resolve a path relative to project root unless already absolute."""
    p = Path(path)
    return p if p.is_absolute() else (root / p).resolve()


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML configuration from ``config_path`` (defaults to ``configs/config.yaml``)."""
    cfg_path = DEFAULT_CONFIG_PATH if config_path is None else resolve_path(config_path)
    with cfg_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data


@dataclass(frozen=True)
class ProjectPaths:
    """Resolved absolute paths for all project data, artifacts, and outputs."""

    root: Path
    data_raw: Path
    data_processed: Path
    artifacts_features: Path
    artifacts_models: Path
    artifacts_codebooks: Path
    artifacts_pca: Path
    outputs_metrics: Path
    outputs_figures: Path
    report: Path

    def ensure_dirs(self) -> ProjectPaths:
        """Create all managed project directories if they do not exist."""
        for directory in (
            self.data_raw,
            self.data_processed,
            self.artifacts_features,
            self.artifacts_models,
            self.artifacts_codebooks,
            self.artifacts_pca,
            self.outputs_metrics,
            self.outputs_figures,
            self.report,
        ):
            directory.mkdir(parents=True, exist_ok=True)
        return self

    def dataset_path(self) -> Path:
        return self.data_processed / "dataset.npz"

    def cleaning_report_path(self) -> Path:
        return self.data_processed / "cleaning_report.json"

    def feature_path(self, name: str) -> Path:
        filename = name if name.endswith(".npz") else f"{name}.npz"
        return self.artifacts_features / filename

    def pca_path(self, name: str) -> Path:
        filename = name if name.endswith(".joblib") else f"{name}.joblib"
        return self.artifacts_pca / filename

    def codebook_path(self, name: str = "orb_bovw") -> Path:
        filename = name if name.endswith(".joblib") else f"{name}.joblib"
        return self.artifacts_codebooks / filename

    def model_path(self, filename: str = "resnet50_ft.pt") -> Path:
        return self.artifacts_models / filename

    def metrics_path(self, filename: str) -> Path:
        return self.outputs_metrics / filename

    def figure_path(self, filename: str) -> Path:
        return self.outputs_figures / filename


def get_paths(
    config: dict[str, Any] | None = None,
    config_path: str | Path | None = None,
    create: bool = True,
) -> ProjectPaths:
    """Build a :class:`ProjectPaths` instance from config (optionally creating dirs)."""
    cfg = load_config(config_path) if config is None else config
    p_cfg = cfg.get("paths", {})
    paths = ProjectPaths(
        root=PROJECT_ROOT,
        data_raw=resolve_path(p_cfg.get("data_raw", "data/raw")),
        data_processed=resolve_path(p_cfg.get("data_processed", "data/processed")),
        artifacts_features=resolve_path(
            p_cfg.get("artifacts_features", "artifacts/features")
        ),
        artifacts_models=resolve_path(p_cfg.get("artifacts_models", "artifacts/models")),
        artifacts_codebooks=resolve_path(
            p_cfg.get("artifacts_codebooks", "artifacts/codebooks")
        ),
        artifacts_pca=resolve_path(p_cfg.get("artifacts_pca", "artifacts/pca")),
        outputs_metrics=resolve_path(p_cfg.get("outputs_metrics", "outputs/metrics")),
        outputs_figures=resolve_path(p_cfg.get("outputs_figures", "outputs/figures")),
        report=resolve_path(p_cfg.get("report", "report")),
    )
    if create:
        paths.ensure_dirs()
    return paths
