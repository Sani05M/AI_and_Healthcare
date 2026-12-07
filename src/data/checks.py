"""Integrity and leakage checks for manifests, directories, and client partitions."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import pandas as pd


def verify_split_directory(split_dir: str | Path) -> dict[str, object]:
    """Verify image/report stem pairing and non-empty reports in a split directory."""
    root = Path(split_dir)
    image_dir = root / "images"
    report_dir = root / "reports"
    if not image_dir.is_dir() or not report_dir.is_dir():
        raise FileNotFoundError(f"Expected 'images/' and 'reports/' inside {root}")

    image_stems = {p.stem: p for p in sorted(image_dir.glob("*.png"))}
    report_stems = {p.stem: p for p in sorted(report_dir.glob("*.txt"))}

    missing_reports = sorted(set(image_stems) - set(report_stems))
    missing_images = sorted(set(report_stems) - set(image_stems))
    paired_stems = sorted(set(image_stems) & set(report_stems))

    empty_reports = [
        stem for stem in paired_stems if report_stems[stem].read_text(encoding="utf-8").strip() == ""
    ]

    return {
        "split_dir": str(root),
        "num_images": len(image_stems),
        "num_reports": len(report_stems),
        "num_paired": len(paired_stems),
        "missing_reports": missing_reports,
        "missing_images": missing_images,
        "empty_reports": empty_reports,
        "is_clean": not (missing_reports or missing_images or empty_reports),
    }


def assert_manifest_integrity(df: pd.DataFrame, check_files_exist: bool = False) -> None:
    """Validate required manifest columns, uniqueness, and optional file existence."""
    required = {"sample_id", "split", "image_path", "report_path"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Manifest missing required columns: {sorted(missing)}")

    if df["sample_id"].duplicated().any():
        raise ValueError("Manifest contains duplicate 'sample_id' values.")

    if check_files_exist:
        missing_imgs = [p for p in df["image_path"] if not Path(p).is_file()]
        missing_reps = [p for p in df["report_path"] if not Path(p).is_file()]
        if missing_imgs or missing_reps:
            raise FileNotFoundError(
                f"Missing files in manifest: {len(missing_imgs)} images, {len(missing_reps)} reports."
            )


def assert_no_patient_overlap(client_manifests: Sequence[pd.DataFrame] | Mapping[str, pd.DataFrame]) -> None:
    """Ensure no subject_id appears in more than one federated client."""
    items = (
        list(client_manifests.items())
        if isinstance(client_manifests, Mapping)
        else [(f"client_{i + 1}", df) for i, df in enumerate(client_manifests)]
    )
    seen: dict[str, str] = {}
    for client_name, df in items:
        if "subject_id" not in df.columns:
            raise ValueError(f"{client_name} manifest missing 'subject_id' column.")
        patients = set(df["subject_id"].astype(str).str.strip())
        for pid in patients:
            if pid in seen:
                raise AssertionError(
                    f"Patient leakage detected: subject_id={pid!r} appears in both "
                    f"{seen[pid]} and {client_name}."
                )
            seen[pid] = client_name


def assert_no_split_leakage(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> None:
    """Ensure train, validation, and test splits are strictly patient-disjoint."""
    splits = {"train": train_df, "validation": val_df, "test": test_df}
    patient_sets: dict[str, set[str]] = {}
    for name, df in splits.items():
        if "subject_id" not in df.columns:
            raise ValueError(f"{name} split missing 'subject_id' column.")
        patient_sets[name] = set(df["subject_id"].astype(str).str.strip())

    pairs = [("train", "validation"), ("train", "test"), ("validation", "test")]
    for a, b in pairs:
        overlap = patient_sets[a] & patient_sets[b]
        if overlap:
            sample = sorted(overlap)[:5]
            raise AssertionError(
                f"Patient leakage between {a} and {b}: {len(overlap)} shared patients (e.g. {sample})."
            )
