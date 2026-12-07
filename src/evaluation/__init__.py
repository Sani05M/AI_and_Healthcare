"""Evaluation modules: structured Teacher rubric, NLG metrics, clinical metrics, and aggregation."""

from src.evaluation.aggregate_metrics import (
    bootstrap_confidence_interval,
    export_comparison_table,
    paired_comparison,
    plot_federated_figures,
)
from src.evaluation.clinical_metrics import CHEXPERT_14_LABELS, compute_clinical_metrics
from src.evaluation.teacher_rubric import (
    RUBRIC_VERSION,
    build_teacher_rubric_prompt,
    compute_normalized_quality_score,
    evaluate_candidates_with_teacher,
    parse_teacher_json,
)
from src.evaluation.text_metrics import compute_text_metrics

__all__ = [
    "CHEXPERT_14_LABELS",
    "RUBRIC_VERSION",
    "bootstrap_confidence_interval",
    "build_teacher_rubric_prompt",
    "compute_clinical_metrics",
    "compute_normalized_quality_score",
    "compute_text_metrics",
    "evaluate_candidates_with_teacher",
    "export_comparison_table",
    "paired_comparison",
    "parse_teacher_json",
    "plot_federated_figures",
]
