"""End-to-end Phase 5 acceptance tests for SingleClientTeacherStudentTrainer."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from PIL import Image
from transformers import Qwen2Config, Qwen2ForCausalLM

from src.models import (
    LoRAConfigSpec,
    apply_lora_to_student,
    freeze_model,
    load_student_adapter,
)
from src.training.local_trainer import SingleClientTeacherStudentTrainer
from src.training.sft import TrainingConfig


class _DummyTokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def __call__(self, text, return_tensors="pt", truncation=True, max_length=128):
        ids = torch.randint(2, 64, (1, 8))
        return {"input_ids": ids}

    def decode(self, ids, skip_special_tokens=True):
        return json.dumps(
            {
                "coverage_score": 8,
                "omission_severity": 2,
                "unsupported_claim_severity": 1,
                "consistency_score": 8,
                "coherence_score": 9,
                "overall_score": 8,
                "feedback": {
                    "missing_findings": ["mild cardiomegaly"],
                    "unsupported_claims": [],
                    "suggested_improvements": ["mention heart size"],
                },
            }
        )


def _tiny_qwen2():
    cfg = Qwen2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    return Qwen2ForCausalLM(cfg)


class TestLocalTrainerAcceptance(unittest.TestCase):
    def test_single_client_11_point_acceptance(self) -> None:
        base_student = _tiny_qwen2()
        student = apply_lora_to_student(base_student, LoRAConfigSpec(r=4, lora_alpha=8))
        teacher = freeze_model(_tiny_qwen2())
        teacher_tok = _DummyTokenizer()

        def mock_traj_gen(_model, _proc, _image, _prompt, sample_id, ground_truth):
            return {
                "sample_id": sample_id,
                "model_name": "tiny-student",
                "model_revision": None,
                "generation_config": {"num_trajectories": 5},
                "ground_truth": ground_truth,
                "candidates": [
                    {
                        "index": i,
                        "text": f"Findings: Lungs clear candidate {i}. Impression: Normal.",
                        "is_valid": i < 4,
                        "rejection_reason": None if i < 4 else "refusal_phrase",
                    }
                    for i in range(5)
                ],
            }

        def mock_input_preparer(_image, _prompt, target_text: str):
            torch.manual_seed(abs(hash(target_text)) % (2**31))
            ids = torch.randint(2, 64, (1, 10))
            labels = ids.clone()
            labels[:, :4] = -100
            return {"input_ids": ids, "labels": labels}

        with TemporaryDirectory() as tmp:
            cfg = TrainingConfig(
                seed=42,
                learning_rate=5e-3,
                max_steps=2,
                output_dir=str(Path(tmp) / "outputs"),
            )
            trainer = SingleClientTeacherStudentTrainer(
                student_model=student,
                student_processor=None,
                teacher_model=teacher,
                teacher_tokenizer=teacher_tok,
                cfg=cfg,
                experiment_id="smoke_test",
                trajectory_generator=mock_traj_gen,
                input_preparer=mock_input_preparer,
            )
            samples = [
                {
                    "sample_id": f"dev_{i:06d}",
                    "image": Image.new("RGB", (32, 32)),
                    "report": f"Reference report {i}: Clear lungs, normal heart.",
                }
                for i in range(2)
            ]
            summary = trainer.train(samples, max_samples=2)

            self.assertEqual(summary["steps_completed"], 2)
            self.assertTrue(summary["teacher_frozen_verified"])
            self.assertGreater(summary["lora_weight_diff"]["l2_norm"], 0.0)
            self.assertTrue(Path(summary["final_checkpoint"]).exists())
            self.assertTrue((Path(tmp) / "outputs" / "trajectories" / "smoke_test" / "dev_000000.json").exists())
            self.assertTrue((Path(tmp) / "outputs" / "teacher_feedback" / "smoke_test" / "dev_000000.json").exists())
            self.assertTrue((Path(tmp) / "outputs" / "metrics" / "smoke_test_metrics.json").exists())
            self.assertTrue((Path(tmp) / "outputs" / "logs" / "smoke_test.jsonl").exists())

            # Reload saved adapter onto a fresh base model and verify inference works
            reloaded = load_student_adapter(_tiny_qwen2(), summary["final_checkpoint"], is_trainable=False)
            reloaded.eval()
            with torch.no_grad():
                gen_out = reloaded.generate(input_ids=torch.randint(2, 64, (1, 4)), max_new_tokens=4)
            self.assertEqual(gen_out.shape[0], 1)


if __name__ == "__main__":
    unittest.main()
