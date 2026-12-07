"""Unit tests for Phase 4 Teacher rubric, refusal filtering, KL loss, and gradient flow."""

from __future__ import annotations

import unittest

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from src.evaluation.teacher_rubric import (
    compute_normalized_quality_score,
    parse_teacher_json,
)
from src.generation.trajectories import is_refusal_or_empty
from src.models import LoRAConfigSpec, apply_lora_to_student, lora_weight_diff, snapshot_lora_weights
from src.training.losses import (
    compute_kl_feedback_loss,
    compute_teacher_preference_distribution,
)
from src.training.teacher_feedback import compute_teacher_feedback_step


def _tiny_student():
    cfg = Qwen2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    return apply_lora_to_student(Qwen2ForCausalLM(cfg), LoRAConfigSpec(r=4, lora_alpha=8))


class TestTeacherFeedback(unittest.TestCase):
    def test_refusal_and_empty_detection(self) -> None:
        self.assertTrue(is_refusal_or_empty("")[0])
        self.assertTrue(
            is_refusal_or_empty("I am unable to provide an interpretation of the image as I cannot see it.")[0]
        )
        self.assertFalse(
            is_refusal_or_empty("Findings: Lungs are clear. Impression: No acute cardiopulmonary process.")[0]
        )

    def test_teacher_json_parsing_and_directionality(self) -> None:
        good_json = """```json
        {
          "coverage_score": 9,
          "omission_severity": 1,
          "unsupported_claim_severity": 0,
          "consistency_score": 9,
          "coherence_score": 8,
          "overall_score": 9,
          "feedback": {"missing_findings": [], "unsupported_claims": [], "suggested_improvements": []}
        }
        ```"""
        bad_json = "Score: 5/10 not valid json"
        parsed_good = parse_teacher_json(good_json)
        parsed_bad = parse_teacher_json(bad_json)
        self.assertTrue(parsed_good["parse_valid"])
        self.assertFalse(parsed_bad["parse_valid"])
        self.assertGreater(compute_normalized_quality_score(parsed_good), 0.8)
        self.assertEqual(compute_normalized_quality_score(parsed_bad), 0.0)

    def test_teacher_distribution_and_kl_gradient_flow(self) -> None:
        p_t = compute_teacher_preference_distribution([0.9, 0.4, 0.2, 0.0, 0.0], valid_mask=[True, True, True, False, False])
        self.assertFalse(p_t.requires_grad)
        self.assertAlmostEqual(float(p_t.sum()), 1.0, places=5)
        self.assertLess(float(p_t[3]), 1e-6)

        logits = torch.tensor([1.0, 0.5, 0.2, -5.0, -5.0], requires_grad=True)
        p_s = torch.softmax(logits, dim=-1)
        kl = compute_kl_feedback_loss(p_t, p_s)
        kl.backward()
        self.assertIsNotNone(logits.grad)
        self.assertTrue(torch.isfinite(kl))

    def test_combined_optimization_updates_lora(self) -> None:
        student = _tiny_student()
        before = snapshot_lora_weights(student)

        def mock_preparer(_image, _prompt, target_text: str):
            torch.manual_seed(abs(hash(target_text)) % (2**31))
            ids = torch.randint(0, 64, (1, 10))
            labels = ids.clone()
            labels[:, :4] = -100
            return {"input_ids": ids, "labels": labels}

        candidates = [
            {"index": i, "text": f"Candidate report {i} lungs clear", "is_valid": i < 4}
            for i in range(5)
        ]
        scores = [0.85, 0.65, 0.45, 0.25, 0.0]

        student.train()
        total_loss, metrics = compute_teacher_feedback_step(
            student_model=student,
            image=None,
            prompt="prompt",
            ground_truth="Reference report lungs clear",
            candidates=candidates,
            teacher_scores=scores,
            input_preparer=mock_preparer,
            lambda_feedback=0.5,
        )
        self.assertTrue(torch.isfinite(total_loss))
        total_loss.backward()

        trainable = [p for p in student.parameters() if p.requires_grad]
        has_grad = any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in trainable)
        self.assertTrue(has_grad)

        opt = torch.optim.AdamW(trainable, lr=1e-2)
        opt.step()
        after = snapshot_lora_weights(student)
        diff = lora_weight_diff(before, after)
        self.assertGreater(diff["l2_norm"], 0.0)
        self.assertIn("sft_loss", metrics)
        self.assertIn("feedback_loss", metrics)


if __name__ == "__main__":
    unittest.main()
