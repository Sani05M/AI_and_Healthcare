"""Clinical report evaluation wrappers (CheXbert, RadGraph F1, RadCliQ)."""

from __future__ import annotations

import importlib.util
from typing import Any, Sequence

CHEXPERT_14_LABELS: tuple[str, ...] = (
    "Enlarged Cardiomediastinum",
    "Cardiomegaly",
    "Lung Opacity",
    "Lung Lesion",
    "Edema",
    "Consolidation",
    "Pneumonia",
    "Atelectasis",
    "Pneumothorax",
    "Pleural Effusion",
    "Pleural Other",
    "Fracture",
    "Support Devices",
    "No Finding",
)


def compute_clinical_metrics(
    references: Sequence[str],
    hypotheses: Sequence[str],
) -> dict[str, Any]:
    """Evaluate clinical fidelity using validated CheXbert/RadGraph packages if installed.

    Never fabricates clinical scores when external clinical scorers are absent.
    """
    if len(references) != len(hypotheses):
        raise ValueError("references and hypotheses must have equal length.")

    has_radgraph = importlib.util.find_spec("radgraph") is not None
    has_chexbert = importlib.util.find_spec("f1chexbert") is not None

    results: dict[str, Any] = {
        "num_samples": len(references),
        "label_set": list(CHEXPERT_14_LABELS),
        "chexbert": {"status": "unavailable", "macro_f1": None, "micro_f1": None},
        "radgraph": {"status": "unavailable", "f1": None},
        "radcliq": {"status": "unavailable", "score": None, "note": "Requires validated RadCliQ implementation + CheXbert + RadGraph."},
    }

    if has_chexbert:
        try:
            from f1chexbert import F1CheXbert

            scorer = F1CheXbert()
            _, _, class_report, _ = scorer(hyps=list(hypotheses), refs=list(references))
            results["chexbert"] = {
                "status": "ok",
                "macro_f1": class_report.get("macro avg", {}).get("f1-score"),
                "micro_f1": class_report.get("micro avg", {}).get("f1-score"),
            }
        except Exception as exc:
            results["chexbert"] = {"status": f"error: {exc}", "macro_f1": None, "micro_f1": None}

    if has_radgraph:
        try:
            from radgraph import F1RadGraph

            rg = F1RadGraph(reward_level="partial")
            mean_reward, _, _, _ = rg(hyps=list(hypotheses), refs=list(references))
            results["radgraph"] = {"status": "ok", "f1": float(mean_reward)}
        except Exception as exc:
            results["radgraph"] = {"status": f"error: {exc}", "f1": None}

    return results
