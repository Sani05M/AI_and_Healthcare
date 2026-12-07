"""LoRA-only adapter state extraction, validation, serialization, and hashing."""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from typing import Sequence

import numpy as np
import torch


def extract_lora_state_dict(model: torch.nn.Module) -> OrderedDict[str, torch.Tensor]:
    """Extract only trainable LoRA parameters in deterministic sorted key order."""
    state: OrderedDict[str, torch.Tensor] = OrderedDict()
    for name, param in sorted(model.named_parameters(), key=lambda x: x[0]):
        if param.requires_grad:
            state[name] = param.detach().cpu().clone()
    if not state:
        raise ValueError("No trainable LoRA parameters found in model.")
    return state


def load_lora_state_dict(
    model: torch.nn.Module,
    incoming_state: dict[str, torch.Tensor],
    strict_shapes: bool = True,
) -> None:
    """Validate keys/shapes and load trainable LoRA parameters into model."""
    current = {name: param for name, param in model.named_parameters() if param.requires_grad}
    if set(current.keys()) != set(incoming_state.keys()):
        missing = sorted(set(current.keys()) - set(incoming_state.keys()))
        extra = sorted(set(incoming_state.keys()) - set(current.keys()))
        raise ValueError(
            f"Incompatible LoRA adapter keys. Missing={missing[:5]}, Extra={extra[:5]}"
        )

    with torch.no_grad():
        for name, param in current.items():
            src = incoming_state[name]
            if strict_shapes and tuple(param.shape) != tuple(src.shape):
                raise ValueError(
                    f"Shape mismatch for {name}: expected {tuple(param.shape)}, got {tuple(src.shape)}"
                )
            param.copy_(src.to(device=param.device, dtype=param.dtype))


def state_dict_to_numpy(state_dict: dict[str, torch.Tensor]) -> tuple[list[str], list[np.ndarray]]:
    """Serialize ordered adapter state_dict into (keys, numpy_arrays)."""
    keys = sorted(state_dict.keys())
    arrays = [state_dict[k].detach().cpu().float().numpy() for k in keys]
    return keys, arrays


def numpy_to_state_dict(
    keys: Sequence[str],
    arrays: Sequence[np.ndarray],
    template: dict[str, torch.Tensor] | None = None,
) -> OrderedDict[str, torch.Tensor]:
    """Reconstruct ordered tensor state_dict from keys and NumPy arrays."""
    if len(keys) != len(arrays):
        raise ValueError(f"Key count ({len(keys)}) != array count ({len(arrays)}).")
    state: OrderedDict[str, torch.Tensor] = OrderedDict()
    for key, arr in zip(keys, arrays):
        tensor = torch.from_numpy(np.asarray(arr, dtype=np.float32)).clone()
        if template is not None and key in template:
            if tuple(tensor.shape) != tuple(template[key].shape):
                raise ValueError(
                    f"Shape mismatch reconstructing {key}: expected {tuple(template[key].shape)}, got {tuple(tensor.shape)}"
                )
            tensor = tensor.to(dtype=template[key].dtype)
        state[key] = tensor
    return state


def adapter_state_hash(state_dict: dict[str, torch.Tensor]) -> str:
    """Compute deterministic SHA-256 digest of adapter parameter names, shapes, and values."""
    hasher = hashlib.sha256()
    for name in sorted(state_dict.keys()):
        tensor = state_dict[name].detach().cpu().contiguous().float()
        hasher.update(name.encode("utf-8"))
        hasher.update(str(tuple(tensor.shape)).encode("utf-8"))
        hasher.update(tensor.numpy().tobytes())
    return hasher.hexdigest()


def adapter_size_bytes(state_dict: dict[str, torch.Tensor]) -> int:
    """Return total payload size in bytes for the trainable adapter parameters."""
    return sum(int(t.numel() * t.element_size()) for t in state_dict.values())
