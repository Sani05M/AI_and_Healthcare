"""PyTorch Dataset and DataLoader utilities for Chest X-ray VLM training."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import pandas as pd
from PIL import Image
from torch.utils.data import DataLoader, Dataset


class ChestXrayDataset(Dataset):
    """Chest X-ray dataset supporting manifest CSV/DataFrame or stem-matched directories."""

    def __init__(
        self,
        source: str | Path | pd.DataFrame,
        report_dir: str | Path | None = None,
        transform: Callable[[Image.Image], Any] | None = None,
        return_pil: bool = True,
    ) -> None:
        self.transform = transform
        self.return_pil = return_pil

        if isinstance(source, pd.DataFrame):
            self.records = source.reset_index(drop=True).to_dict(orient="records")
        elif isinstance(source, (str, Path)) and Path(source).is_file():
            df = pd.read_csv(source, dtype={"subject_id": "string", "study_id": "string", "dicom_id": "string"})
            self.records = df.to_dict(orient="records")
        elif isinstance(source, (str, Path)) and report_dir is not None:
            image_dir = Path(source)
            rep_dir = Path(report_dir)
            image_map = {p.stem: p for p in sorted(image_dir.glob("*.png"))}
            report_map = {p.stem: p for p in sorted(rep_dir.glob("*.txt"))}
            paired_stems = sorted(set(image_map) & set(report_map))
            if len(paired_stems) != len(image_map) or len(paired_stems) != len(report_map):
                raise ValueError(
                    f"Image/report mismatch in {image_dir} vs {rep_dir}: "
                    f"{len(image_map)} images, {len(report_map)} reports, {len(paired_stems)} paired."
                )
            self.records = [
                {
                    "sample_id": stem,
                    "image_path": str(image_map[stem]),
                    "report_path": str(report_map[stem]),
                }
                for stem in paired_stems
            ]
        else:
            raise ValueError(
                "Provide either a manifest CSV/DataFrame or both image_dir and report_dir."
            )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        rec = self.records[index]
        image_path = Path(rec["image_path"])
        report_path = Path(rec["report_path"])

        image: Any = Image.open(image_path).convert("RGB")
        if self.transform is not None and not self.return_pil:
            image = self.transform(image)
        elif self.transform is not None:
            image = self.transform(image)

        report = report_path.read_text(encoding="utf-8").strip()

        item: dict[str, Any] = {
            "sample_id": rec.get("sample_id", image_path.stem),
            "image": image,
            "report": report,
            "image_path": str(image_path),
            "report_path": str(report_path),
        }
        for key in ("subject_id", "study_id", "dicom_id", "client_id"):
            if key in rec and pd.notna(rec[key]):
                item[key] = str(rec[key])
        return item


def pil_collate_fn(batch: list[dict[str, Any]]) -> dict[str, list[Any]]:
    """Collate variable-metadata PIL samples into batched lists."""
    keys = batch[0].keys()
    return {k: [sample.get(k) for sample in batch] for k in keys}


def create_client_dataloader(
    manifest_or_dataset: str | Path | pd.DataFrame | ChestXrayDataset,
    batch_size: int = 8,
    shuffle: bool = True,
    num_workers: int = 0,
) -> DataLoader:
    """Create a DataLoader preserving PIL images and sample metadata."""
    dataset = (
        manifest_or_dataset
        if isinstance(manifest_or_dataset, ChestXrayDataset)
        else ChestXrayDataset(manifest_or_dataset, return_pil=True)
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=pil_collate_fn,
    )
