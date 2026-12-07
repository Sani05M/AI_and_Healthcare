"""Patient-disjoint federated client partitioning."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pandas as pd

from src.data.checks import assert_no_patient_overlap
from src.data.metadata import validate_patient_metadata


def partition_by_patient(
    train_df: pd.DataFrame,
    num_clients: int = 3,
    seed: int = 42,
    require_verified: bool = False,
) -> dict[str, pd.DataFrame]:
    """Partition training samples into patient-disjoint federated clients."""
    if num_clients < 2:
        raise ValueError("num_clients must be at least 2.")

    validate_patient_metadata(
        train_df,
        require_patient_id=True,
        require_verified=require_verified,
    )

    df = train_df.copy()
    df["subject_id"] = df["subject_id"].astype(str).str.strip()

    grouped = list(df.groupby("subject_id", sort=True))
    if len(grouped) < num_clients:
        raise ValueError(
            f"Cannot partition {len(grouped)} unique patients across {num_clients} clients."
        )

    rng = random.Random(seed)
    rng.shuffle(grouped)
    # Sort descending by group size for balanced greedy bin-packing while keeping patient groups intact
    grouped.sort(key=lambda item: len(item[1]), reverse=True)

    client_buckets: list[list[pd.DataFrame]] = [[] for _ in range(num_clients)]
    client_counts: list[int] = [0] * num_clients

    for _, group_df in grouped:
        target_idx = min(range(num_clients), key=lambda i: client_counts[i])
        client_buckets[target_idx].append(group_df)
        client_counts[target_idx] += len(group_df)

    client_manifests: dict[str, pd.DataFrame] = {}
    for idx, frames in enumerate(client_buckets, start=1):
        client_id = f"client_{idx}"
        client_df = pd.concat(frames, ignore_index=True)
        client_df["client_id"] = client_id
        client_manifests[client_id] = client_df

    assert_no_patient_overlap(client_manifests)
    return client_manifests


def save_client_manifests(
    client_manifests: dict[str, pd.DataFrame],
    output_dir: str | Path,
) -> Path:
    """Save per-client CSV manifests and partition statistics JSON."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    assert_no_patient_overlap(client_manifests)

    summary: dict[str, dict[str, int]] = {}
    for client_id, df in client_manifests.items():
        df.to_csv(out_dir / f"{client_id}_manifest.csv", index=False)
        summary[client_id] = {
            "num_samples": int(len(df)),
            "num_patients": int(df["subject_id"].nunique()),
            "num_studies": int(df["study_id"].nunique()) if "study_id" in df.columns else 0,
        }

    summary_path = out_dir / "partition_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary_path
