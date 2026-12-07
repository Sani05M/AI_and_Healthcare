"""Flower FedAvg strategy factory for adapter-only federated aggregation."""

from __future__ import annotations

from typing import Any


def require_flower() -> None:
    """Ensure the pinned Flower package is installed before running ServerApp/ClientApp."""
    try:
        import flwr  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "Flower ('flwr>=1.20,<2.0') is required for ServerApp/ClientApp execution. "
            "Install it in your HPC environment with: pip install 'flwr>=1.20,<2.0'"
        ) from exc


def build_fedavg_strategy(
    fraction_train: float = 1.0,
    fraction_evaluate: float = 0.0,
    min_train_nodes: int = 2,
    min_available_nodes: int = 2,
) -> Any:
    """Create a modern Flower FedAvg strategy configured for LoRA adapter aggregation."""
    require_flower()
    from flwr.serverapp.strategy import FedAvg

    return FedAvg(
        fraction_train=fraction_train,
        fraction_evaluate=fraction_evaluate,
        min_train_nodes=min_train_nodes,
        min_available_nodes=min_available_nodes,
    )
