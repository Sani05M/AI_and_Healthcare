"""Round-by-round global adapter checkpointing and metadata persistence."""

from __future__ import annotations

import json
from collections import OrderedDict
from pathlib import Path
from typing import Any

import torch

from src.federated.adapter_state import adapter_size_bytes, adapter_state_hash


class FederatedCheckpointManager:
    """Manages saving and reloading global LoRA adapter states across FL rounds."""

    def __init__(self, root_dir: str | Path) -> None:
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.history_path = self.root_dir / "round_history.jsonl"

    def save_round(
        self,
        round_idx: int,
        global_state: OrderedDict[str, torch.Tensor],
        metrics: dict[str, Any] | None = None,
    ) -> Path:
        round_dir = self.root_dir / f"round_{round_idx:03d}"
        round_dir.mkdir(parents=True, exist_ok=True)

        weights_path = round_dir / "global_lora_state.pt"
        torch.save(global_state, weights_path)

        meta = {
            "round": round_idx,
            "adapter_hash": adapter_state_hash(global_state),
            "adapter_bytes": adapter_size_bytes(global_state),
            "num_tensors": len(global_state),
            "metrics": metrics or {},
        }
        with open(round_dir / "round_metadata.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        with open(self.history_path, "a", encoding="utf-8") as hf:
            hf.write(json.dumps(meta) + "\n")
        return round_dir

    def load_round(self, round_idx: int) -> OrderedDict[str, torch.Tensor]:
        weights_path = self.root_dir / f"round_{round_idx:03d}" / "global_lora_state.pt"
        if not weights_path.exists():
            raise FileNotFoundError(f"Global round checkpoint not found: {weights_path}")
        return torch.load(weights_path, map_location="cpu", weights_only=True)
