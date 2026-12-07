"""Unit tests for dataset engineering, metadata validation, and patient-disjoint partitioning."""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from PIL import Image

from src.data import (
    ChestXrayDataset,
    assert_no_patient_overlap,
    assert_no_split_leakage,
    build_manifest_from_processed_dir,
    create_client_dataloader,
    generate_mapping_template,
    load_and_merge_metadata,
    partition_by_patient,
    save_client_manifests,
    validate_patient_metadata,
)


def _make_synthetic_df(num_patients: int = 12, studies_per_patient: int = 2) -> pd.DataFrame:
    rows = []
    idx = 0
    for p in range(num_patients):
        for s in range(studies_per_patient):
            rows.append(
                {
                    "sample_id": f"train_{idx:06d}",
                    "split": "train",
                    "row_index": idx,
                    "subject_id": f"p_{1000 + p}",
                    "study_id": f"s_{2000 + idx}",
                    "dicom_id": f"d_{3000 + idx}",
                    "image_path": f"processed_dataset/train/images/{idx:06d}.png",
                    "report_path": f"processed_dataset/train/reports/{idx:06d}.txt",
                    "verified": True,
                }
            )
            idx += 1
    return pd.DataFrame(rows)


class TestDataEngineering(unittest.TestCase):
    def test_missing_subject_id_fails_safely(self) -> None:
        df_no_col = pd.DataFrame({"sample_id": ["train_000000"], "split": ["train"]})
        with self.assertRaises(ValueError):
            validate_patient_metadata(df_no_col, require_patient_id=True)

        df_empty = pd.DataFrame({"sample_id": ["train_000000"], "subject_id": [""]})
        with self.assertRaises(ValueError):
            partition_by_patient(df_empty, num_clients=3)

    def test_patient_disjoint_partitioning_3_clients(self) -> None:
        df = _make_synthetic_df(num_patients=12, studies_per_patient=3)
        clients = partition_by_patient(df, num_clients=3, seed=42, require_verified=True)
        self.assertEqual(len(clients), 3)
        assert_no_patient_overlap(clients)
        total = sum(len(cdf) for cdf in clients.values())
        self.assertEqual(total, len(df))

    def test_split_leakage_detection(self) -> None:
        train_df = _make_synthetic_df(num_patients=6, studies_per_patient=1)
        val_df = pd.DataFrame(
            [{"sample_id": "val_0", "subject_id": "p_1000"}]
        )
        test_df = pd.DataFrame(
            [{"sample_id": "test_0", "subject_id": "p_9999"}]
        )
        with self.assertRaises(AssertionError):
            assert_no_split_leakage(train_df, val_df, test_df)

    def test_manifest_build_dataset_pil_and_template(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split in ("train", "validation", "test"):
                (root / split / "images").mkdir(parents=True)
                (root / split / "reports").mkdir(parents=True)
                for i in range(2):
                    img = Image.new("RGB", (32, 32), color=(i * 40, 10, 10))
                    img.save(root / split / "images" / f"{i:06d}.png")
                    (root / split / "reports" / f"{i:06d}.txt").write_text(
                        f"Sample report {split} {i}", encoding="utf-8"
                    )

            manifests, audits = build_manifest_from_processed_dir(
                root, output_dir=root / "manifests"
            )
            self.assertTrue(all(a["is_clean"] for a in audits.values()))
            self.assertEqual(len(manifests["train"]), 2)

            template_path = generate_mapping_template(
                manifests["train"], root / "template.csv"
            )
            self.assertTrue(template_path.exists())

            # Populate template with valid patient IDs and test merge + DataLoader
            tmpl = pd.read_csv(template_path)
            tmpl["subject_id"] = ["p_10", "p_11"]
            tmpl["study_id"] = ["s_10", "s_11"]
            tmpl["dicom_id"] = ["d_10", "d_11"]
            tmpl["verified"] = True
            filled_path = root / "filled.csv"
            tmpl.to_csv(filled_path, index=False)

            merged = load_and_merge_metadata(manifests["train"], filled_path)
            ds = ChestXrayDataset(merged, return_pil=True)
            loader = create_client_dataloader(ds, batch_size=2, shuffle=False)
            batch = next(iter(loader))
            self.assertEqual(len(batch["image"]), 2)
            self.assertIsInstance(batch["image"][0], Image.Image)
            self.assertEqual(batch["subject_id"], ["p_10", "p_11"])

            clients = partition_by_patient(
                pd.concat([merged, merged.assign(sample_id=merged["sample_id"] + "_b", subject_id=["p_12", "p_13"])]),
                num_clients=3,
            )
            summary_path = save_client_manifests(clients, root / "partitions")
            self.assertTrue(summary_path.exists())


if __name__ == "__main__":
    unittest.main()
