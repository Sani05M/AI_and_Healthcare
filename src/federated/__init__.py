"""Federated Learning modules: adapter serialization, FedAvg, SecAgg+, and Flower apps."""

from src.federated.adapter_state import (
    adapter_size_bytes,
    adapter_state_hash,
    extract_lora_state_dict,
    load_lora_state_dict,
    numpy_to_state_dict,
    state_dict_to_numpy,
)
from src.federated.aggregation import fedavg_aggregate
from src.federated.checkpoint_manager import FederatedCheckpointManager
from src.federated.secagg import SecAggConfig, validate_secagg_config
from src.federated.simulation import run_federated_simulation

__all__ = [
    "FederatedCheckpointManager",
    "SecAggConfig",
    "adapter_size_bytes",
    "adapter_state_hash",
    "extract_lora_state_dict",
    "fedavg_aggregate",
    "load_lora_state_dict",
    "numpy_to_state_dict",
    "run_federated_simulation",
    "state_dict_to_numpy",
    "validate_secagg_config",
]
