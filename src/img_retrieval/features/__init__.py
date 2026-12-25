"""Feature extractors (traditional and deep CNN)."""

from __future__ import annotations

__all__ = ["DeepFeatureExtractor"]


def __getattr__(name: str):
    if name == "DeepFeatureExtractor":
        from img_retrieval.features.deep import DeepFeatureExtractor

        return DeepFeatureExtractor
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
