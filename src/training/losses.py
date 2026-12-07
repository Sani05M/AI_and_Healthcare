"""Differentiable Teacher-Student preference alignment and combined SFT+KL losses."""

from __future__ import annotations

from typing import Any, Sequence

import torch
import torch.nn.functional as F


def compute_teacher_preference_distribution(
    scores: Sequence[float] | torch.Tensor,
    temperature: float = 1.0,
    valid_mask: Sequence[bool] | torch.Tensor | None = None,
) -> torch.Tensor:
    """Convert normalized Teacher scores into a detached preference distribution."""
    if temperature <= 0.0:
        raise ValueError(f"teacher_temperature must be > 0, got {temperature}")

    tensor_scores = torch.as_tensor(scores, dtype=torch.float32).detach().clone()
    if tensor_scores.ndim != 1 or tensor_scores.numel() == 0:
        raise ValueError("scores must be a non-empty 1D sequence.")

    if valid_mask is not None:
        mask = torch.as_tensor(valid_mask, dtype=torch.bool, device=tensor_scores.device)
        if mask.shape != tensor_scores.shape:
            raise ValueError("valid_mask shape must match scores shape.")
        if bool(mask.any()):
            masked = tensor_scores.masked_fill(~mask, -1e9)
            return F.softmax(masked / temperature, dim=-1).detach()
        return torch.full_like(tensor_scores, 1.0 / tensor_scores.numel()).detach()

    return F.softmax(tensor_scores / temperature, dim=-1).detach()


def compute_candidate_log_likelihood(
    model: torch.nn.Module,
    model_inputs: dict[str, Any],
    length_normalize: bool = True,
) -> torch.Tensor:
    """Compute differentiable sequence log-likelihood over unmasked candidate tokens."""
    if "labels" not in model_inputs:
        raise ValueError("model_inputs must include 'labels' with prompt/image/pad masked to -100.")

    forward_inputs = {k: v for k, v in model_inputs.items() if k != "labels"}
    outputs = model(**forward_inputs)
    logits = outputs.logits[:, :-1, :].float()
    labels = model_inputs["labels"][:, 1:]

    valid_mask = labels != -100
    safe_labels = labels.masked_fill(~valid_mask, 0)

    log_probs = F.log_softmax(logits, dim=-1)
    token_log_probs = torch.gather(log_probs, dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1)
    masked_log_probs = token_log_probs * valid_mask.float()
    seq_log_prob = masked_log_probs.sum(dim=-1)

    if length_normalize:
        token_counts = valid_mask.sum(dim=-1).clamp(min=1).float()
        seq_log_prob = seq_log_prob / token_counts

    return seq_log_prob


def compute_student_distribution(
    candidate_scores: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Normalize Student candidate sequence scores into a differentiable probability distribution."""
    if temperature <= 0.0:
        raise ValueError(f"student_temperature must be > 0, got {temperature}")
    return F.softmax(candidate_scores.float() / temperature, dim=-1)


def compute_kl_feedback_loss(
    p_teacher: torch.Tensor,
    p_student: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Compute KL(P_teacher || P_student) with detached P_teacher and gradient flow through P_student."""
    if p_teacher.requires_grad:
        raise ValueError("p_teacher must be detached (requires_grad=False).")

    p_t = p_teacher.detach().float().clamp(min=eps)
    p_t = p_t / p_t.sum(dim=-1, keepdim=True)

    p_s = p_student.float().clamp(min=eps)
    p_s = p_s / p_s.sum(dim=-1, keepdim=True)

    kl = (p_t * (torch.log(p_t) - torch.log(p_s))).sum(dim=-1)
    return kl.mean()


def compute_combined_loss(
    sft_loss: torch.Tensor,
    feedback_loss: torch.Tensor,
    lambda_feedback: float = 0.5,
) -> torch.Tensor:
    """Combine supervised loss and Teacher-feedback KL alignment loss."""
    return sft_loss + float(lambda_feedback) * feedback_loss
