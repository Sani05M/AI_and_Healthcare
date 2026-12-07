"""Versioned structured JSON rubric for frozen text-only Teacher evaluation."""

from __future__ import annotations

import json
import re
from typing import Any

from src.models.teacher import generate_teacher_text

RUBRIC_VERSION = "v1.0"

RUBRIC_DIRECTIONS: dict[str, str] = {
    "coverage_score": "higher_is_better",
    "omission_severity": "higher_is_worse",
    "unsupported_claim_severity": "higher_is_worse",
    "consistency_score": "higher_is_better",
    "coherence_score": "higher_is_better",
    "overall_score": "higher_is_better",
}

TEACHER_SYSTEM_INSTRUCTIONS = """You are a senior board-certified thoracic radiologist evaluating a candidate radiology report against an authorized reference report.
Important: You are text-only and cannot see the chest X-ray image. Evaluate strictly by comparing the Candidate Report against the Reference Report.

Scoring scale (0 to 10 for every numeric field):
- coverage_score (0-10, higher is better): how completely the candidate captures findings in the reference report.
- omission_severity (0-10, higher is WORSE): severity of important reference findings omitted by the candidate (0 = none omitted, 10 = critical omissions).
- unsupported_claim_severity (0-10, higher is WORSE): severity of claims/hallucinations not supported by the reference report (0 = none unsupported, 10 = severe hallucinations).
- consistency_score (0-10, higher is better): internal medical consistency between findings and impression.
- coherence_score (0-10, higher is better): clarity, structure, and standard radiology phrasing.
- overall_score (0-10, higher is better): holistic clinical fidelity to the reference report.

Return ONLY valid JSON matching this exact schema (no markdown fences, no extra text):
{
  "coverage_score": 0,
  "omission_severity": 0,
  "unsupported_claim_severity": 0,
  "consistency_score": 0,
  "coherence_score": 0,
  "overall_score": 0,
  "feedback": {
    "missing_findings": [],
    "unsupported_claims": [],
    "suggested_improvements": []
  }
}"""


def build_teacher_rubric_prompt(ground_truth: str, candidate_report: str) -> str:
    """Build the versioned evaluation prompt for the frozen text-only Teacher."""
    return (
        f"{TEACHER_SYSTEM_INSTRUCTIONS}\n\n"
        f"REFERENCE REPORT:\n{ground_truth.strip()}\n\n"
        f"CANDIDATE REPORT:\n{candidate_report.strip()}\n\n"
        f"JSON EVALUATION:"
    )


def _clamp_score(val: Any, default: float = 0.0) -> float:
    try:
        num = float(val)
    except (TypeError, ValueError):
        return default
    return max(0.0, min(10.0, num))


def _default_evaluation(parse_valid: bool = False, raw_text: str = "") -> dict[str, Any]:
    return {
        "rubric_version": RUBRIC_VERSION,
        "parse_valid": parse_valid,
        "coverage_score": 0.0,
        "omission_severity": 10.0,
        "unsupported_claim_severity": 10.0,
        "consistency_score": 0.0,
        "coherence_score": 0.0,
        "overall_score": 0.0,
        "feedback": {
            "missing_findings": [],
            "unsupported_claims": [],
            "suggested_improvements": [],
        },
        "raw_response": raw_text,
    }


def parse_teacher_json(raw_text: str) -> dict[str, Any]:
    """Extract and validate structured Teacher JSON evaluation, handling malformed output."""
    text = raw_text.strip()
    # Strip optional markdown code fences
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fence_match:
        text = fence_match.group(1)
    else:
        brace_match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if brace_match:
            text = brace_match.group(0)

    try:
        parsed = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return _default_evaluation(parse_valid=False, raw_text=raw_text)

    if not isinstance(parsed, dict):
        return _default_evaluation(parse_valid=False, raw_text=raw_text)

    fb = parsed.get("feedback", {})
    if not isinstance(fb, dict):
        fb = {}

    return {
        "rubric_version": RUBRIC_VERSION,
        "parse_valid": True,
        "coverage_score": _clamp_score(parsed.get("coverage_score")),
        "omission_severity": _clamp_score(parsed.get("omission_severity"), default=10.0),
        "unsupported_claim_severity": _clamp_score(parsed.get("unsupported_claim_severity"), default=10.0),
        "consistency_score": _clamp_score(parsed.get("consistency_score")),
        "coherence_score": _clamp_score(parsed.get("coherence_score")),
        "overall_score": _clamp_score(parsed.get("overall_score")),
        "feedback": {
            "missing_findings": list(fb.get("missing_findings", [])) if isinstance(fb.get("missing_findings"), list) else [],
            "unsupported_claims": list(fb.get("unsupported_claims", [])) if isinstance(fb.get("unsupported_claims"), list) else [],
            "suggested_improvements": list(fb.get("suggested_improvements", [])) if isinstance(fb.get("suggested_improvements"), list) else [],
        },
        "raw_response": raw_text,
    }


def compute_normalized_quality_score(evaluation: dict[str, Any]) -> float:
    """Convert directional rubric scores (0-10) into a single normalized quality score in [0, 1].

    Positive dimensions: coverage_score (0.25), consistency_score (0.15),
    coherence_score (0.10), overall_score (0.20).
    Penalty dimensions (inverted as 10 - severity): omission_severity (0.15),
    unsupported_claim_severity (0.15).
    """
    if not evaluation.get("parse_valid", False):
        return 0.0

    weighted = (
        0.25 * (evaluation["coverage_score"] / 10.0)
        + 0.15 * ((10.0 - evaluation["omission_severity"]) / 10.0)
        + 0.15 * ((10.0 - evaluation["unsupported_claim_severity"]) / 10.0)
        + 0.15 * (evaluation["consistency_score"] / 10.0)
        + 0.10 * (evaluation["coherence_score"] / 10.0)
        + 0.20 * (evaluation["overall_score"] / 10.0)
    )
    return max(0.0, min(1.0, float(weighted)))


def evaluate_candidates_with_teacher(
    teacher_model: Any,
    teacher_tokenizer: Any,
    ground_truth: str,
    candidates: list[dict[str, Any]],
    max_new_tokens: int = 512,
) -> tuple[list[dict[str, Any]], list[float]]:
    """Evaluate all candidate reports with the frozen Teacher and return scores."""
    evaluations: list[dict[str, Any]] = []
    scores: list[float] = []

    for cand in candidates:
        if not cand.get("is_valid", True):
            ev = _default_evaluation(parse_valid=False, raw_text="skipped_invalid_candidate")
            ev["skipped_reason"] = cand.get("rejection_reason")
            evaluations.append(ev)
            scores.append(0.0)
            continue

        prompt = build_teacher_rubric_prompt(ground_truth, cand["text"])
        raw = generate_teacher_text(
            teacher_model,
            teacher_tokenizer,
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            do_sample=False,
        )
        ev = parse_teacher_json(raw)
        evaluations.append(ev)
        scores.append(compute_normalized_quality_score(ev))

    return evaluations, scores
