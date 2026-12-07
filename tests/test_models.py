"""Unit tests for Phase 2 standardized Student and Teacher model utilities."""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from src.models import (
    LoRAConfigSpec,
    StudentConfig,
    TeacherConfig,
    apply_lora_to_student,
    assert_model_frozen,
    count_parameters,
    freeze_model,
    load_student_adapter,
    lora_weight_diff,
    save_student_adapter,
    snapshot_lora_weights,
    snapshot_teacher_checksum,
    verify_target_modules,
)


def _tiny_qwen2_model() -> Qwen2ForCausalLM:
    cfg = Qwen2Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    return Qwen2ForCausalLM(cfg)


class TestModels(unittest.TestCase):
    def test_yaml_configs(self) -> None:
        s_cfg = StudentConfig.from_yaml("configs/model.yaml")
        t_cfg = TeacherConfig.from_yaml("configs/model.yaml")
        self.assertEqual(s_cfg.model_name, "Qwen/Qwen2.5-VL-3B-Instruct")
        self.assertEqual(s_cfg.lora.r, 16)
        self.assertEqual(s_cfg.lora.lora_alpha, 32)
        self.assertEqual(len(s_cfg.lora.target_modules), 7)
        self.assertEqual(t_cfg.model_name, "Qwen/Qwen2.5-7B-Instruct")
        self.assertTrue(t_cfg.frozen)

    def test_verify_target_modules_rejects_missing(self) -> None:
        base = _tiny_qwen2_model()
        with self.assertRaises(ValueError):
            verify_target_modules(base, ["q_proj", "nonexistent_proj"])

    def test_lora_apply_save_reload_and_weight_diff(self) -> None:
        base = _tiny_qwen2_model()
        spec = LoRAConfigSpec(r=4, lora_alpha=8)
        peft_model = apply_lora_to_student(base, spec)
        counts = count_parameters(peft_model)
        self.assertGreater(counts["trainable_params"], 0)
        self.assertLess(counts["trainable_params"], counts["total_params"])

        before = snapshot_lora_weights(peft_model)
        # Simulate one optimization step on a dummy batch
        x = torch.randint(0, 128, (2, 8))
        out = peft_model(input_ids=x, labels=x)
        out.loss.backward()
        with torch.no_grad():
            for p in peft_model.parameters():
                if p.requires_grad and p.grad is not None:
                    p -= 0.01 * p.grad
        after = snapshot_lora_weights(peft_model)
        diff = lora_weight_diff(before, after)
        self.assertGreater(diff["l2_norm"], 0.0)
        self.assertGreater(diff["changed_tensors"], 0)

        with TemporaryDirectory() as tmp:
            save_dir = save_student_adapter(peft_model, Path(tmp) / "adapter", metadata={"step": 1})
            self.assertTrue((save_dir / "adapter_metadata.json").exists())
            reloaded_base = _tiny_qwen2_model()
            # Copy base weights so only adapter is tested
            reloaded_base.load_state_dict(base.base_model.state_dict(), strict=False)
            reloaded = load_student_adapter(reloaded_base, save_dir, is_trainable=True)
            reloaded_snap = snapshot_lora_weights(reloaded)
            for k in after:
                self.assertTrue(torch.allclose(after[k], reloaded_snap[k], atol=1e-6))

    def test_teacher_freeze_and_checksum(self) -> None:
        teacher = _tiny_qwen2_model()
        freeze_model(teacher)
        assert_model_frozen(teacher)
        c1 = snapshot_teacher_checksum(teacher)
        x = torch.randint(0, 128, (1, 6))
        with torch.no_grad():
            _ = teacher(input_ids=x)
        c2 = snapshot_teacher_checksum(teacher)
        self.assertEqual(c1, c2)


if __name__ == "__main__":
    unittest.main()
