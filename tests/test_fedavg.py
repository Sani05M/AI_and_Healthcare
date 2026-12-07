"""Unit and smoke tests for Phase 6 adapter state handling and FedAvg baseline."""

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
    adapter_state_hash,
    extract_lora_state_dict,
    fedavg_aggregate,
    load_lora_state_dict,
    numpy_to_state_dict,
    run_federated_simulation,
    state_dict_to_numpy,
)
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
                "coherence_score": 9,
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


class TestFedAvgBaseline(unittest.TestCase):
    def test_adapter_serialization_and_mismatch_rejection(self) -> None:
        m = apply_lora_to_student(_tiny_qwen2(), LoRAConfigSpec(r=4, lora_alpha=8))
        state = extract_lora_state_dict(m)
        keys, arrs = state_dict_to_numpy(state)
        restored = numpy_to_state_dict(keys, arrs, template=state)
        self.assertEqual(adapter_state_hash(state), adapter_state_hash(restored))

        bad_state = dict(state)
        first_k = keys[0]
        bad_state[first_k] = torch.zeros((1, 1))
        with self.assertRaises(ValueError):
            load_lora_state_dict(m, bad_state, strict_shapes=True)

    def test_sample_weighted_fedavg_numerical(self) -> None:
        w1 = {"a": torch.tensor([1.0, 2.0]), "b": torch.tensor([[3.0]])}
        w2 = {"a": torch.tensor([4.0, 5.0]), "b": torch.tensor([[9.0]])}
        # n1=1, n2=2 -> (1*w1 + 2*w2) / 3 = a:[3.0, 4.0], b:[[7.0]]
        agg = fedavg_aggregate([(w1, 1), (w2, 2)])
        self.assertTrue(torch.allclose(agg["a"], torch.tensor([3.0, 4.0])))
        self.assertTrue(torch.allclose(agg["b"], torch.tensor([[7.0]])))

        with self.assertRaises(ValueError):
            fedavg_aggregate([(w1, 0), (w2, 2)])

    def test_two_client_one_round_fedavg_smoke(self) -> None:
        def student_factory():
            torch.manual_seed(123)
            m = apply_lora_to_student(_tiny_qwen2(), LoRAConfigSpec(r=4, lora_alpha=8))
            return m, None

        def teacher_factory():
            return freeze_model(_tiny_qwen2()), _DummyTokenizer()

        def mock_traj(_m, _p, _img, _pr, sid, gt):
            return {
                "sample_id": sid,
                "ground_truth": gt,
                "candidates": [
                    {"index": i, "text": f"Findings: clear {i}", "is_valid": True, "rejection_reason": None}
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
                "client_1": [{"sample_id": "c1_0", "image": Image.new("RGB", (16, 16)), "report": "Normal CXR."}],
                "client_2": [
                    {"sample_id": "c2_0", "image": Image.new("RGB", (16, 16)), "report": "Clear lungs."},
                    {"sample_id": "c2_1", "image": Image.new("RGB", (16, 16)), "report": "No effusion."},
                ],
            }
            cfg = TrainingConfig(seed=42, learning_rate=5e-3, max_steps=2, output_dir=tmp)
            summary = run_federated_simulation(
                client_datasets=clients,
                student_factory=student_factory,
                teacher_factory=teacher_factory,
                train_cfg=cfg,
                num_rounds=1,
                secagg_cfg=None,
                output_dir=Path(tmp) / "fed_run",
                trajectory_generator=mock_traj,
                input_preparer=mock_prep,
            )
            self.assertEqual(summary["num_rounds"], 1)
            self.assertEqual(summary["num_clients"], 2)
            self.assertFalse(summary["secagg_enabled"])
            self.assertGreater(summary["rounds"][0]["clients"]["client_1"]["lora_l2_diff"], 0.0)

            ckpt_mgr = FederatedCheckpointManager(Path(tmp) / "fed_run" / "checkpoints")
            reloaded_state = ckpt_mgr.load_round(1)
            self.assertEqual(adapter_state_hash(reloaded_state), summary["final_adapter_hash"])


if __name__ == "__main__":
    unittest.main()
