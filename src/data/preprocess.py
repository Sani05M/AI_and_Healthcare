"""Non-destructive manifest building and auditing for processed CXR datasets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import pandas as pd

from src.data.checks import verify_split_directory


def build_manifest_from_processed_dir(
    processed_dir: str | Path,
    splits: Sequence[str] = ("train", "validation", "test"),
    output_dir: str | Path | None = None,
) -> tuple[dict[str, pd.DataFrame], dict[str, dict[str, object]]]:
    """Audit processed_dataset splits and build non-destructive CSV manifests."""
    root = Path(processed_dir)
    manifests: dict[str, pd.DataFrame] = {}
    audits: dict[str, dict[str, object]] = {}

    for split in splits:
        split_dir = root / split
        audit = verify_split_directory(split_dir)
        audits[split] = audit

        image_dir = split_dir / "images"
        report_dir = split_dir / "reports"
        image_map = {p.stem: p for p in sorted(image_dir.glob("*.png"))}
        report_map = {p.stem: p for p in sorted(report_dir.glob("*.txt"))}
        paired_stems = sorted(set(image_map) & set(report_map))

        rows = []
        for idx, stem in enumerate(paired_stems):
            img_path = image_map[stem]
            rep_path = report_map[stem]
            report_text = rep_path.read_text(encoding="utf-8").strip()
            row_index = int(stem) if stem.isdigit() else idx
            rows.append(
                {
                    "sample_id": f"{split}_{stem}",
                    "split": split,
                    "row_index": row_index,
                    "stem": stem,
                    "image_path": str(img_path.as_posix()),
                    "report_path": str(rep_path.as_posix()),
                    "report_chars": len(report_text),
                }
            )

        df = pd.DataFrame(rows)
        manifests[split] = df

        if output_dir is not None:
            out_root = Path(output_dir)
            out_root.mkdir(parents=True, exist_ok=True)
            df.to_csv(out_root / f"{split}_manifest.csv", index=False)

    if output_dir is not None:
        out_root = Path(output_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        with open(out_root / "audit_summary.json", "w", encoding="utf-8") as f:
            json.dump(audits, f, indent=2)

    return manifests, audits
