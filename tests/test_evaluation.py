"""Unit tests for Phase 9 language, clinical, and aggregate evaluation utilities."""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from src.evaluation import (
    bootstrap_confidence_interval,
    compute_clinical_metrics,
    compute_text_metrics,
    export_comparison_table,
    paired_comparison,
)


class TestEvaluation(unittest.TestCase):
    def test_text_metrics_exact(self) -> None:
        refs = ["The lungs are clear without pleural effusion or pneumothorax."]
        hyps = ["The lungs are clear without pleural effusion or pneumothorax."]
        res = compute_text_metrics(refs, hyps)
        self.assertAlmostEqual(res["bleu_1"], 1.0, places=4)
        self.assertAlmostEqual(res["bleu_4"], 1.0, places=4)
        self.assertAlmostEqual(res["rouge_l"], 1.0, places=4)

    def test_clinical_metrics_graceful_unavailable(self) -> None:
        res = compute_clinical_metrics(["Normal chest X-ray."], ["Clear lungs."])
        self.assertEqual(len(res["label_set"]), 14)
        self.assertIn("status", res["chexbert"])
        self.assertIn("status", res["radgraph"])

    def test_bootstrap_paired_and_export(self) -> None:
        a = [0.2, 0.3, 0.4, 0.5]
        b = [0.4, 0.5, 0.6, 0.5]
        ci = bootstrap_confidence_interval(b, num_bootstrap=200, seed=42)
        self.assertLessEqual(ci["ci_low"], ci["mean"])
        self.assertGreaterEqual(ci["ci_high"], ci["mean"])

        comp = paired_comparison(a, b)
        self.assertEqual(comp["wins_b"], 3)
        self.assertEqual(comp["ties"], 1)
        self.assertGreater(comp["mean_delta_b_minus_a"], 0.0)

        with TemporaryDirectory() as tmp:
            csv_p, json_p = export_comparison_table(
                {"pretrained": {"rouge_l": 0.25}, "federated_secagg": {"rouge_l": 0.38}},
                output_dir=Path(tmp),
            )
            self.assertTrue(csv_p.exists())
            self.assertTrue(json_p.exists())


if __name__ == "__main__":
    unittest.main()
