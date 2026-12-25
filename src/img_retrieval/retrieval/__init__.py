"""Retrieval engines, fusion strategies, and quantitative evaluation metrics."""

from img_retrieval.retrieval.evaluator import (
    compute_ann_recall,
    compute_per_class_metrics,
    evaluate_features,
    evaluate_ranked_indices,
    evaluate_score_fusion_sweep,
    evaluate_score_matrix,
    measure_query_latency,
)
from img_retrieval.retrieval.fusion import (
    ScoreFusionRetriever,
    combine_score_matrices,
    distance_to_similarity,
    feature_level_fusion,
    fuse_features,
    minmax_normalize_rows,
    score_fusion_batch_search,
    score_fusion_search,
)
from img_retrieval.retrieval.metrics import (
    Retriever,
    canonicalize_metric,
    compute_metric_matrix,
    is_higher_better,
    l2_normalize,
    topk_from_scores,
)

__all__ = [
    "Retriever",
    "ScoreFusionRetriever",
    "canonicalize_metric",
    "combine_score_matrices",
    "compute_ann_recall",
    "compute_metric_matrix",
    "compute_per_class_metrics",
    "distance_to_similarity",
    "evaluate_features",
    "evaluate_ranked_indices",
    "evaluate_score_fusion_sweep",
    "evaluate_score_matrix",
    "feature_level_fusion",
    "fuse_features",
    "is_higher_better",
    "l2_normalize",
    "measure_query_latency",
    "minmax_normalize_rows",
    "score_fusion_batch_search",
    "score_fusion_search",
    "topk_from_scores",
]
