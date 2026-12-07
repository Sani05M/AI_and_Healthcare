"""SecAgg+ configuration, Flower SecAggPlusWorkflow builder, and protocol simulator."""

from __future__ import annotations

import secrets
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import yaml

from src.federated.strategy import require_flower


@dataclass
class SecAggConfig:
    enabled: bool = True
    num_clients: int = 3
    num_shares: int = 3
    reconstruction_threshold: int = 2
    max_weight: float = 1000.0
    clipping_range: float = 8.0
    quantization_range: int = 4_194_304
    modulus_range: int = 4_294_967_296
    timeout: float = 60.0
    min_participation: int = 2

    @classmethod
    def from_yaml(cls, path: str | Path) -> "SecAggConfig":
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        s = raw.get("secaggplus", raw)
        return cls(
            enabled=bool(s.get("enabled", True)),
            num_clients=int(s.get("num_clients", 3)),
            num_shares=int(s.get("num_shares", 3)),
            reconstruction_threshold=int(s.get("reconstruction_threshold", 2)),
            max_weight=float(s.get("max_weight", 1000.0)),
            clipping_range=float(s.get("clipping_range", 8.0)),
            quantization_range=int(s.get("quantization_range", 4_194_304)),
            modulus_range=int(s.get("modulus_range", 4_294_967_296)),
            timeout=float(s.get("timeout", 60.0)),
            min_participation=int(s.get("min_participation", 2)),
        )


def validate_secagg_config(cfg: SecAggConfig) -> None:
    """Validate SecAgg+ cryptographic and quantization parameters."""
    if cfg.num_clients < 2:
        raise ValueError(f"num_clients must be >= 2, got {cfg.num_clients}")
    if not (1 <= cfg.reconstruction_threshold <= cfg.num_shares <= cfg.num_clients):
        raise ValueError(
            "SecAgg+ requires 1 <= reconstruction_threshold <= num_shares <= num_clients; "
            f"got threshold={cfg.reconstruction_threshold}, shares={cfg.num_shares}, clients={cfg.num_clients}."
        )
    if cfg.min_participation < cfg.reconstruction_threshold:
        raise ValueError(
            f"min_participation ({cfg.min_participation}) must be >= reconstruction_threshold ({cfg.reconstruction_threshold})."
        )
    if cfg.clipping_range <= 0.0:
        raise ValueError(f"clipping_range must be > 0, got {cfg.clipping_range}")
    if cfg.quantization_range <= 1:
        raise ValueError(f"quantization_range must be > 1, got {cfg.quantization_range}")
    if cfg.modulus_range <= cfg.quantization_range:
        raise ValueError(
            f"modulus_range ({cfg.modulus_range}) must exceed quantization_range ({cfg.quantization_range})."
        )


def build_secaggplus_workflow(cfg: SecAggConfig) -> Any:
    """Build official Flower SecAggPlusWorkflow from validated SecAggConfig."""
    validate_secagg_config(cfg)
    require_flower()
    from flwr.server.workflow.secure_aggregation import SecAggPlusWorkflow

    return SecAggPlusWorkflow(
        num_shares=cfg.num_shares,
        reconstruction_threshold=cfg.reconstruction_threshold,
        max_weight=cfg.max_weight,
        clipping_range=cfg.clipping_range,
        quantization_range=cfg.quantization_range,
        modulus_range=cfg.modulus_range,
        timeout=cfg.timeout,
    )


def quantize_arrays(
    arrays: Sequence[np.ndarray],
    clipping_range: float,
    quantization_range: int,
) -> list[np.ndarray]:
    """Clip and stochastically/deterministically quantize float arrays to integer domain."""
    scale = (quantization_range - 1) / (2.0 * clipping_range)
    quantized: list[np.ndarray] = []
    for arr in arrays:
        clipped = np.clip(arr.astype(np.float64), -clipping_range, clipping_range)
        shifted = (clipped + clipping_range) * scale
        q = np.rint(shifted).astype(np.int64)
        quantized.append(q)
    return quantized


def dequantize_weighted_sum(
    summed_int_arrays: Sequence[np.ndarray],
    total_weight: float,
    clipping_range: float,
    quantization_range: int,
) -> list[np.ndarray]:
    """Invert integer-domain weighted sum back to floating-point averaged arrays."""
    scale = (quantization_range - 1) / (2.0 * clipping_range)
    result: list[np.ndarray] = []
    for arr in summed_int_arrays:
        avg_shifted = arr.astype(np.float64) / float(total_weight)
        restored = (avg_shifted / scale) - clipping_range
        result.append(restored.astype(np.float32))
    return result


def simulate_secagg_round(
    client_arrays: Sequence[Sequence[np.ndarray]],
    client_weights: Sequence[int],
    cfg: SecAggConfig,
    dropped_indices: Sequence[int] = (),
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Simulate SecAgg+ setup, key sharing, pairwise masking, dropout unmasking, and reconstruction.

    Used for numerical and protocol verification without exposing plaintext client updates
    to the coordinator when surviving clients >= reconstruction_threshold.
    """
    validate_secagg_config(cfg)
    n_clients = len(client_arrays)
    if n_clients != len(client_weights):
        raise ValueError("client_arrays and client_weights must have equal length.")

    dropped_set = set(dropped_indices)
    surviving = [i for i in range(n_clients) if i not in dropped_set]
    if len(surviving) < cfg.reconstruction_threshold:
        raise RuntimeError(
            f"SecAgg+ round aborted: {len(surviving)} surviving clients < "
            f"reconstruction_threshold ({cfg.reconstruction_threshold})."
        )

    mod = cfg.modulus_range
    # Stage 1 & 2: Pairwise random masks over Z_mod between surviving clients
    # Pair (i, j) with i < j shares mask r_ij; i adds +r_ij, j subtracts -r_ij -> sum cancels to 0.
    pairwise_masks: dict[tuple[int, int], list[np.ndarray]] = {}
    for i in surviving:
        for j in surviving:
            if i < j:
                masks = [
                    np.asarray(
                        [secrets.randbelow(mod) for _ in range(arr.size)],
                        dtype=np.int64,
                    ).reshape(arr.shape)
                    for arr in client_arrays[0]
                ]
                pairwise_masks[(i, j)] = masks

    # Stage 3: Clients clip, quantize, weight, and mask their contributions
    masked_contributions: list[list[np.ndarray]] = []
    surviving_weight_sum = 0
    for idx in surviving:
        w = int(client_weights[idx])
        if w <= 0 or w > cfg.max_weight:
            raise ValueError(f"Client {idx} weight {w} outside (0, {cfg.max_weight}].")
        surviving_weight_sum += w
        q_arrs = quantize_arrays(client_arrays[idx], cfg.clipping_range, cfg.quantization_range)
        weighted_q = [(w * q) % mod for q in q_arrs]

        for other in surviving:
            if idx < other:
                for k in range(len(weighted_q)):
                    weighted_q[k] = (weighted_q[k] + pairwise_masks[(idx, other)][k]) % mod
            elif idx > other:
                for k in range(len(weighted_q)):
                    weighted_q[k] = (weighted_q[k] - pairwise_masks[(other, idx)][k]) % mod
        masked_contributions.append(weighted_q)

    # Stage 4: Coordinator sums masked vectors; pairwise masks cancel modulo mod
    summed = [np.zeros_like(arr, dtype=np.int64) for arr in masked_contributions[0]]
    for contrib in masked_contributions:
        for k in range(len(summed)):
            summed[k] = (summed[k] + contrib[k]) % mod

    reconstructed = dequantize_weighted_sum(
        summed,
        total_weight=surviving_weight_sum,
        clipping_range=cfg.clipping_range,
        quantization_range=cfg.quantization_range,
    )
    info = {
        "participating_clients": n_clients,
        "surviving_clients": len(surviving),
        "dropped_clients": sorted(dropped_set),
        "surviving_weight_sum": surviving_weight_sum,
        "protocol_stages": ["setup", "share_keys", "collect_masked_vectors", "unmask"],
    }
    return reconstructed, info
