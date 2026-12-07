"""Statistical aggregation, bootstrap CIs, paired comparisons, and figure generation."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Sequence

import pandas as pd


def bootstrap_confidence_interval(
    values: Sequence[float],
    num_bootstrap: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Compute mean and percentile bootstrap confidence interval."""
    if not values:
        raise ValueError("Cannot compute bootstrap CI on empty values.")
    n = len(values)
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(num_bootstrap):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    lo_idx = max(0, int((alpha / 2.0) * num_bootstrap))
    hi_idx = min(num_bootstrap - 1, int((1.0 - alpha / 2.0) * num_bootstrap))
    return {
        "mean": round(sum(values) / n, 6),
        "ci_low": round(means[lo_idx], 6),
        "ci_high": round(means[hi_idx], 6),
        "n": n,
    }


def paired_comparison(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
) -> dict[str, float | int]:
    """Compare two models on identical paired evaluation cases (B - A)."""
    if len(scores_a) != len(scores_b):
        raise ValueError("Paired scores must have identical length.")
    if not scores_a:
        raise ValueError("Paired scores cannot be empty.")

    deltas = [float(b) - float(a) for a, b in zip(scores_a, scores_b)]
    wins_b = sum(1 for d in deltas if d > 0)
    wins_a = sum(1 for d in deltas if d < 0)
    ties = sum(1 for d in deltas if d == 0)
    return {
        "n": len(deltas),
        "mean_delta_b_minus_a": round(sum(deltas) / len(deltas), 6),
        "wins_b": wins_b,
        "wins_a": wins_a,
        "ties": ties,
    }


def export_comparison_table(
    condition_metrics: dict[str, dict[str, Any]],
    output_dir: str | Path = "outputs/metrics",
    filename_stem: str = "model_comparison",
) -> tuple[Path, Path]:
    """Export model condition comparison table to CSV and JSON."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [{"condition": cond, **vals} for cond, vals in condition_metrics.items()]
    df = pd.DataFrame(rows)
    csv_path = out_dir / f"{filename_stem}.csv"
    json_path = out_dir / f"{filename_stem}.json"
    df.to_csv(csv_path, index=False)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(condition_metrics, f, indent=2)
    return csv_path, json_path


def plot_federated_figures(
    round_records: Sequence[dict[str, Any]],
    comparison_df: pd.DataFrame | None = None,
    output_dir: str | Path = "outputs/figures",
) -> list[Path]:
    """Generate publication-ready plots for round loss, communication, and comparisons."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    if round_records:
        rounds = [r["round"] for r in round_records]
        comm_mb = [r["communication_bytes_total"] / (1024 ** 2) for r in round_records]
        round_sec = [r["round_elapsed_sec"] for r in round_records]

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(rounds, comm_mb)
        ax.set_xlabel("Federated Round")
        ax.set_ylabel("Communication Volume (MiB)")
        ax.set_title("Adapter-Only Communication Overhead per Round")
        p1 = out_dir / "communication_overhead.png"
        fig.tight_layout()
        fig.savefig(p1, dpi=150)
        plt.close(fig)
        saved.append(p1)

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(rounds, round_sec, marker="o")
        ax.set_xlabel("Federated Round")
        ax.set_ylabel("Round Duration (s)")
        ax.set_title("Federated Round Runtime")
        p2 = out_dir / "round_runtime.png"
        fig.tight_layout()
        fig.savefig(p2, dpi=150)
        plt.close(fig)
        saved.append(p2)

    if comparison_df is not None and not comparison_df.empty and "rouge_l" in comparison_df.columns:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.barh(comparison_df["condition"].astype(str), comparison_df["rouge_l"].astype(float))
        ax.set_xlabel("ROUGE-L F1")
        ax.set_title("Model Condition Comparison (ROUGE-L)")
        p3 = out_dir / "condition_comparison_rougel.png"
        fig.tight_layout()
        fig.savefig(p3, dpi=150)
        plt.close(fig)
        saved.append(p3)

    return saved
