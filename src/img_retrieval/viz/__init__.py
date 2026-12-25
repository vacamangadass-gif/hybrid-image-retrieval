"""Visualization and publication-grade plotting utilities for the image retrieval system."""

from img_retrieval.viz.plots import (
    CIFAR10_ZH,
    METHOD_DISPLAY_NAMES,
    apply_publication_style,
    format_class_label,
    format_method_name,
    plot_alpha_curve,
    plot_dataset_and_augmentation,
    plot_distance_metrics,
    plot_finetune_curve,
    plot_method_comparison,
    plot_pca_and_faiss_benchmark,
    plot_per_class_heatmap,
    plot_retrieval_case_comparison,
    plot_retrieval_cases_suite,
    plot_robustness_comparison,
    setup_chinese_font,
)

__all__ = [
    "CIFAR10_ZH",
    "METHOD_DISPLAY_NAMES",
    "setup_chinese_font",
    "apply_publication_style",
    "format_class_label",
    "format_method_name",
    "plot_dataset_and_augmentation",
    "plot_method_comparison",
    "plot_alpha_curve",
    "plot_distance_metrics",
    "plot_per_class_heatmap",
    "plot_pca_and_faiss_benchmark",
    "plot_robustness_comparison",
    "plot_retrieval_case_comparison",
    "plot_retrieval_cases_suite",
    "plot_finetune_curve",
]
