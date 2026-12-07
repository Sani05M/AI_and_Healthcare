"""Unit tests for Phase 3 Student SFT training loop and checkpoint resumption."""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import Qwen2Config, Qwen2ForCausalLM

from src.models import LoRAConfigSpec, apply_lora_to_student, lora_weight_diff, snapshot_lora_weights
from src.training.sft import TrainingConfig, load_training_checkpoint, run_sft_training


class _DummyTokenDataset(Dataset):
    def __init__(self, n: int = 4, seq_len: int = 12) -> None:
        torch.manual_seed(0)
        self.data = torch.randint(0, 64, (n, seq_len))

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        ids = self.data[idx]
        labels = ids.clone()
        labels[:4] = -100  # mask prompt tokens
        return {"input_ids": ids, "labels": labels}


def _tiny_peft_student():
    cfg = Qwen2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    base = Qwen2ForCausalLM(cfg)
    return apply_lora_to_student(base, LoRAConfigSpec(r=4, lora_alpha=8))


class TestSFT(unittest.TestCase):
    def test_sft_training_and_resume(self) -> None:
        model = _tiny_peft_student()
        before = snapshot_lora_weights(model)

        train_loader = DataLoader(_DummyTokenDataset(4), batch_size=2, shuffle=False)
        val_loader = DataLoader(_DummyTokenDataset(2), batch_size=2, shuffle=False)
        cfg = TrainingConfig(
            seed=42,
            learning_rate=1e-3,
            gradient_accumulation_steps=1,
            num_epochs=2,
            max_steps=3,
            save_every_steps=2,
            eval_every_steps=2,
        )

        with TemporaryDirectory() as tmp:
            summary = run_sft_training(
                model=model,
                train_loader=train_loader,
                batch_preparer=lambda b: {"input_ids": b["input_ids"], "labels": b["labels"]},
                cfg=cfg,
                val_loader=val_loader,
                checkpoint_dir=Path(tmp) / "sft",
            )
            self.assertEqual(summary["steps_completed"], 3)
            self.assertTrue(Path(summary["final_checkpoint"]).exists())
            self.assertTrue(all(torch.isfinite(torch.tensor(h["sft_loss"])) for h in summary["history"]))

            after = snapshot_lora_weights(model)
            diff = lora_weight_diff(before, after)
            self.assertGreater(diff["l2_norm"], 0.0)

            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
            state = load_training_checkpoint(summary["final_checkpoint"], optimizer=opt)
            self.assertEqual(state["step"], 3)


if __name__ == "__main__":
    unittest.main()
