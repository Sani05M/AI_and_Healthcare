"""Integration tests for Phase 7 SecAgg+ protocol, dropout, threshold, and adapter compatibility."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from PIL import Image
from transformers import Qwen2Config, Qwen2ForCausalLM

from src.federated import (
    FederatedCheckpointManager,
    SecAggConfig,
    adapter_state_hash,
    run_federated_simulation,
    validate_secagg_config,
)
from src.federated.secagg import simulate_secagg_round
from src.models import LoRAConfigSpec, apply_lora_to_student, freeze_model
from src.training.sft import TrainingConfig


class _DummyTokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def __call__(self, text, return_tensors="pt", truncation=True, max_length=128):
        return {"input_ids": torch.randint(2, 64, (1, 8))}

    def decode(self, ids, skip_special_tokens=True):
        return json.dumps(
            {
                "coverage_score": 8,
                "omission_severity": 2,
                "unsupported_claim_severity": 1,
                "consistency_score": 8,
                "coherence_score": 8,
                "overall_score": 8,
                "feedback": {"missing_findings": [], "unsupported_claims": [], "suggested_improvements": []},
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
    torch.manual_seed(0)
    return Qwen2ForCausalLM(cfg)


class TestSecAggIntegration(unittest.TestCase):
    def test_secagg_yaml_and_validation(self) -> None:
        cfg = SecAggConfig.from_yaml("configs/secaggplus.yaml")
        validate_secagg_config(cfg)
        self.assertEqual(cfg.num_clients, 3)
        self.assertEqual(cfg.reconstruction_threshold, 2)

        bad_cfg = SecAggConfig(num_clients=3, num_shares=3, reconstruction_threshold=4)
        with self.assertRaises(ValueError):
            validate_secagg_config(bad_cfg)

    def test_secagg_numerical_equivalence_and_dropout(self) -> None:
        cfg = SecAggConfig.from_yaml("configs/secaggplus.yaml")
        rng = np.random.default_rng(42)
        c1 = [rng.uniform(-0.5, 0.5, size=(4, 4)).astype(np.float32)]
        c2 = [rng.uniform(-0.5, 0.5, size=(4, 4)).astype(np.float32)]
        c3 = [rng.uniform(-0.5, 0.5, size=(4, 4)).astype(np.float32)]
        weights = [10, 20, 30]

        # Full 3-client reconstruction vs plaintext weighted average
        reconstructed, info = simulate_secagg_round([c1, c2, c3], weights, cfg)
        expected = (10 * c1[0] + 20 * c2[0] + 30 * c3[0]) / 60.0
        max_err = float(np.max(np.abs(reconstructed[0] - expected)))
        self.assertLess(max_err, 1e-4)
        self.assertEqual(info["surviving_clients"], 3)

        # 1 client drops out (2 surviving >= threshold 2) -> succeeds
        rec_drop1, info_drop1 = simulate_secagg_round([c1, c2, c3], weights, cfg, dropped_indices=[1])
        expected_drop1 = (10 * c1[0] + 30 * c3[0]) / 40.0
        self.assertLess(float(np.max(np.abs(rec_drop1[0] - expected_drop1))), 1e-4)
        self.assertEqual(info_drop1["surviving_clients"], 2)

        # 2 clients drop out (1 surviving < threshold 2) -> aborts safely
        with self.assertRaises(RuntimeError):
            simulate_secagg_round([c1, c2, c3], weights, cfg, dropped_indices=[0, 2])

    def test_three_client_two_round_with_secagg(self) -> None:
        sec_cfg = SecAggConfig.from_yaml("configs/secaggplus.yaml")

        def student_factory():
            torch.manual_seed(99)
            return apply_lora_to_student(_tiny_qwen2(), LoRAConfigSpec(r=4, lora_alpha=8)), None

        def teacher_factory():
            return freeze_model(_tiny_qwen2()), _DummyTokenizer()

        def mock_traj(_m, _p, _img, _pr, sid, gt):
            return {
                "sample_id": sid,
                "ground_truth": gt,
                "candidates": [
                    {"index": i, "text": f"Findings: normal {i}", "is_valid": True, "rejection_reason": None}
                    for i in range(5)
                ],
            }

        def mock_prep(_img, _pr, text: str):
            torch.manual_seed(abs(hash(text)) % (2**31))
            ids = torch.randint(2, 64, (1, 10))
            labels = ids.clone()
            labels[:, :4] = -100
            return {"input_ids": ids, "labels": labels}

        with TemporaryDirectory() as tmp:
            clients = {
                f"client_{k}": [{"sample_id": f"c{k}_0", "image": Image.new("RGB", (16, 16)), "report": "Clear."}]
                for k in (1, 2, 3)
            }
            cfg = TrainingConfig(seed=42, learning_rate=5e-3, max_steps=1, output_dir=tmp)
            summary = run_federated_simulation(
                client_datasets=clients,
                student_factory=student_factory,
                teacher_factory=teacher_factory,
                train_cfg=cfg,
                num_rounds=2,
                secagg_cfg=sec_cfg,
                output_dir=Path(tmp) / "secagg_run",
                trajectory_generator=mock_traj,
                input_preparer=mock_prep,
            )
            self.assertEqual(summary["num_rounds"], 2)
            self.assertEqual(summary["num_clients"], 3)
            self.assertTrue(summary["secagg_enabled"])
            ckpt_mgr = FederatedCheckpointManager(Path(tmp) / "secagg_run" / "checkpoints")
            r2_state = ckpt_mgr.load_round(2)
            self.assertEqual(adapter_state_hash(r2_state), summary["final_adapter_hash"])


if __name__ == "__main__":
    unittest.main()
