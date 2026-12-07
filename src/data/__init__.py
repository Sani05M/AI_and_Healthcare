"""Data engineering, metadata validation, dataset loading, and patient-disjoint partitioning."""

from src.data.checks import (
    assert_manifest_integrity,
    assert_no_patient_overlap,
    assert_no_split_leakage,
    verify_split_directory,
)
from src.data.dataset import ChestXrayDataset, create_client_dataloader
from src.data.metadata import (
    METADATA_COLUMNS,
    generate_mapping_template,
    load_and_merge_metadata,
    validate_patient_metadata,
)
from src.data.partition import partition_by_patient, save_client_manifests
from src.data.preprocess import build_manifest_from_processed_dir

__all__ = [
    "METADATA_COLUMNS",
    "ChestXrayDataset",
    "assert_manifest_integrity",
    "assert_no_patient_overlap",
    "assert_no_split_leakage",
    "build_manifest_from_processed_dir",
    "create_client_dataloader",
    "generate_mapping_template",
    "load_and_merge_metadata",
    "partition_by_patient",
    "save_client_manifests",
    "validate_patient_metadata",
    "verify_split_directory",
]
