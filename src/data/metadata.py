"""Patient metadata validation, template generation, and merging."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import pandas as pd

METADATA_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "split",
    "row_index",
    "subject_id",
    "study_id",
    "dicom_id",
    "view_position",
    "metadata_source",
    "verified",
)


def validate_patient_metadata(
    df: pd.DataFrame,
    require_patient_id: bool = True,
    require_verified: bool = False,
) -> None:
    """Validate that patient identifiers exist and are not missing or placeholder."""
    if not require_patient_id:
        return

    if "subject_id" not in df.columns:
        raise ValueError(
            "Missing 'subject_id' column. Patient-disjoint partitioning requires "
            "verified MIMIC-CXR patient metadata; sequential indices cannot be used."
        )

    subject_series = df["subject_id"].astype("string").str.strip()
    missing_mask = subject_series.isna() | (subject_series == "") | (
        subject_series.str.lower().isin({"none", "nan", "null", "unknown"})
    )
    if missing_mask.any():
        missing_count = int(missing_mask.sum())
        raise ValueError(
            f"Found {missing_count} rows with missing or invalid 'subject_id'. "
            "Provide a complete verified patient metadata mapping before partitioning."
        )

    if require_verified:
        if "verified" not in df.columns:
            raise ValueError("Missing 'verified' column while require_verified=True.")
        unverified = ~df["verified"].astype(bool)
        if unverified.any():
            raise ValueError(
                f"Found {int(unverified.sum())} unverified metadata rows. "
                "Verify all patient mappings before partitioning."
            )


def generate_mapping_template(
    manifest_df: pd.DataFrame,
    output_path: str | Path,
    max_rows: int | None = None,
) -> Path:
    """Write a template CSV for mapping processed rows to official MIMIC-CXR IDs."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    base = manifest_df if max_rows is None else manifest_df.head(max_rows)
    template = pd.DataFrame(
        {
            "sample_id": base["sample_id"],
            "split": base["split"],
            "row_index": base["row_index"],
            "image_path": base["image_path"],
            "report_path": base["report_path"],
            "subject_id": "",
            "study_id": "",
            "dicom_id": "",
            "view_position": "",
            "metadata_source": "",
            "verified": False,
        }
    )
    template.to_csv(out, index=False)
    return out


def load_and_merge_metadata(
    manifest_df: pd.DataFrame,
    mapping_csv_path: str | Path,
    join_keys: Sequence[str] = ("sample_id",),
    require_verified: bool = True,
) -> pd.DataFrame:
    """Merge a verified patient metadata CSV onto a dataset manifest."""
    mapping_path = Path(mapping_csv_path)
    if not mapping_path.exists():
        raise FileNotFoundError(f"Metadata mapping CSV not found: {mapping_path}")

    meta_df = pd.read_csv(mapping_path, dtype={"subject_id": "string", "study_id": "string", "dicom_id": "string"})
    keys = list(join_keys)
    for key in keys:
        if key not in manifest_df.columns or key not in meta_df.columns:
            raise ValueError(f"Join key '{key}' must exist in both manifest and mapping CSV.")

    if meta_df.duplicated(subset=keys).any():
        raise ValueError(f"Mapping CSV contains duplicate entries for join keys {keys}.")

    meta_cols = [c for c in ("subject_id", "study_id", "dicom_id", "view_position", "metadata_source", "verified") if c in meta_df.columns]
    merged = manifest_df.merge(meta_df[keys + meta_cols], on=keys, how="left", validate="one_to_one")
    validate_patient_metadata(merged, require_patient_id=True, require_verified=require_verified)
    return merged
