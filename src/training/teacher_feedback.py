"""Teacher-feedback optimization step combining SFT and KL distribution alignment."""

from __future__ import annotations

from typing import Any, Callable

import torch

from src.training.losses import (
    compute_candidate_log_likelihood,
    compute_combined_loss,
    compute_kl_feedback_loss,
    compute_student_distribution,
    compute_teacher_preference_distribution,
)
from src.training.sft import compute_sft_loss


def compute_teacher_feedback_step(
    student_model: torch.nn.Module,
    image: Any,
    prompt: str,
    ground_truth: str,
    candidates: list[dict[str, Any]],
    teacher_scores: list[float],
    input_preparer: Callable[[Any, str, str], dict[str, Any]],
    teacher_temperature: float = 1.0,
    student_temperature: float = 1.0,
    lambda_feedback: float = 0.5,
    length_normalize: bool = True,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Compute L_total = L_SFT + lambda * KL(P_teacher || P_student) for one sample."""
    valid_mask = [bool(c.get("is_valid", True)) for c in candidates]
    p_teacher = compute_teacher_preference_distribution(
        teacher_scores,
        temperature=teacher_temperature,
        valid_mask=valid_mask,
    )

    # 1. Supervised SFT loss on ground-truth reference report
    sft_inputs = input_preparer(image, prompt, ground_truth)
    sft_loss = compute_sft_loss(student_model, sft_inputs)

    # 2. Differentiable Student candidate sequence log-likelihoods
    cand_scores: list[torch.Tensor] = []
    for cand, is_valid in zip(candidates, valid_mask):
        if not is_valid:
            # Keep graph-consistent low score for invalid/refusal candidates
            cand_scores.append(torch.tensor(-1e4, device=sft_loss.device, dtype=torch.float32))
            continue
        cand_inputs = input_preparer(image, prompt, cand["text"])
        seq_score = compute_candidate_log_likelihood(
            student_model, cand_inputs, length_normalize=length_normalize
        ).squeeze(0)
        cand_scores.append(seq_score)

    student_score_tensor = torch.stack(cand_scores)
    p_teacher = p_teacher.to(student_score_tensor.device)
    p_student = compute_student_distribution(
        student_score_tensor, temperature=student_temperature
    )
    feedback_loss = compute_kl_feedback_loss(p_teacher, p_student)
    total_loss = compute_combined_loss(
        sft_loss, feedback_loss, lambda_feedback=lambda_feedback
    )

    metrics = {
        "sft_loss": float(sft_loss.detach().item()),
        "feedback_loss": float(feedback_loss.detach().item()),
        "total_loss": float(total_loss.detach().item()),
        "p_teacher": [round(float(x), 6) for x in p_teacher.detach().cpu().tolist()],
        "p_student": [round(float(x), 6) for x in p_student.detach().cpu().tolist()],
        "student_candidate_scores": [
            round(float(x), 6) for x in student_score_tensor.detach().cpu().tolist()
        ],
        "teacher_scores": [round(float(x), 6) for x in teacher_scores],
    }
    return total_loss, metrics
