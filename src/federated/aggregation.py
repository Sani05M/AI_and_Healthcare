"""Sample-weighted Federated Averaging (FedAvg) over compatible LoRA adapters."""

from __future__ import annotations

from collections import OrderedDict
from typing import Sequence

import numpy as np
import torch


def fedavg_aggregate(
    client_updates: Sequence[tuple[dict[str, torch.Tensor] | dict[str, np.ndarray], int]],
) -> OrderedDict[str, torch.Tensor]:
    """Compute W_global = sum(n_k * W_k) / sum(n_k) with strict key/shape validation."""
    if not client_updates:
        raise ValueError("Cannot aggregate empty client_updates.")

    total_examples = 0
    for _, n_k in client_updates:
        if n_k <= 0:
            raise ValueError(f"Client example count must be > 0, got {n_k}")
        total_examples += int(n_k)

    ref_state, _ = client_updates[0]
    ref_keys = sorted(ref_state.keys())
    if not ref_keys:
        raise ValueError("Client adapter state_dict is empty.")

    aggregated: OrderedDict[str, torch.Tensor] = OrderedDict()
    for key in ref_keys:
        ref_arr = ref_state[key]
        ref_shape = tuple(ref_arr.shape)
        ref_dtype = ref_arr.dtype if isinstance(ref_arr, torch.Tensor) else torch.float32

        acc = torch.zeros(ref_shape, dtype=torch.float64)
        for state, n_k in client_updates:
            if sorted(state.keys()) != ref_keys:
                raise ValueError("Incompatible adapter keys across client contributions.")
            val = state[key]
            t = val.detach().cpu().to(torch.float64) if isinstance(val, torch.Tensor) else torch.from_numpy(np.asarray(val, dtype=np.float64))
            if tuple(t.shape) != ref_shape:
                raise ValueError(
                    f"Shape mismatch for key {key!r}: expected {ref_shape}, got {tuple(t.shape)}"
                )
            acc += float(n_k) * t

        aggregated[key] = (acc / float(total_examples)).to(dtype=ref_dtype)

    return aggregated
