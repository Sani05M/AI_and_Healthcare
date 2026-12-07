"""Controlled sequential multi-client federated simulation for single-GPU/HPC runs."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import torch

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
from src.federated.secagg import SecAggConfig, simulate_secagg_round
from src.training.local_trainer import SingleClientTeacherStudentTrainer
from src.training.sft import TrainingConfig


def run_federated_simulation(
    client_datasets: dict[str, list[dict[str, Any]]],
    student_factory: Callable[[], tuple[Any, Any]],
    teacher_factory: Callable[[], tuple[Any, Any]],
    train_cfg: TrainingConfig,
    num_rounds: int = 1,
    secagg_cfg: SecAggConfig | None = None,
    output_dir: str | Path = "outputs/federated_sim",
    trajectory_generator: Callable[..., dict[str, Any]] | None = None,
    input_preparer: Callable[[Any, str, str], dict[str, Any]] | None = None,
    dropped_clients_by_round: dict[int, Sequence[int]] | None = None,
) -> dict[str, Any]:
    """Run controlled multi-client FL rounds using SingleClientTeacherStudentTrainer.

    Executes clients sequentially so a single GPU (e.g. L40S 44GB) never holds
    multiple 3B+7B model pairs simultaneously.
    """
    out_root = Path(output_dir)
    ckpt_mgr = FederatedCheckpointManager(out_root / "checkpoints")

    init_student, _ = student_factory()
    global_state = extract_lora_state_dict(init_student)
    del init_student
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    keys = sorted(global_state.keys())
    payload_bytes = adapter_size_bytes(global_state)
    round_logs: list[dict[str, Any]] = []
    client_ids = list(client_datasets.keys())

    for round_idx in range(1, num_rounds + 1):
        round_t0 = time.perf_counter()
        client_updates: list[tuple[dict[str, torch.Tensor], int]] = []
        client_metrics: dict[str, dict[str, Any]] = {}

        for cid in client_ids:
            samples = client_datasets[cid]
            if not samples:
                raise ValueError(f"Client {cid} has 0 training samples.")

            student_model, student_proc = student_factory()
            teacher_model, teacher_tok = teacher_factory()
            load_lora_state_dict(student_model, global_state, strict_shapes=True)

            local_cfg = TrainingConfig(**{**train_cfg.__dict__, "output_dir": str(out_root / cid)})
            trainer = SingleClientTeacherStudentTrainer(
                student_model=student_model,
                student_processor=student_proc,
                teacher_model=teacher_model,
                teacher_tokenizer=teacher_tok,
                cfg=local_cfg,
                experiment_id=f"round_{round_idx:03d}_{cid}",
                trajectory_generator=trajectory_generator,
                input_preparer=input_preparer,
            )
            summary = trainer.train(samples, max_samples=len(samples))
            local_state = extract_lora_state_dict(student_model)
            client_updates.append((local_state, len(samples)))

            mean_total = (
                sum(r["total_loss"] for r in summary["records"]) / len(summary["records"])
                if summary["records"]
                else 0.0
            )
            client_metrics[cid] = {
                "num_examples": len(samples),
                "mean_total_loss": mean_total,
                "elapsed_sec": summary["elapsed_sec"],
                "lora_l2_diff": summary["lora_weight_diff"]["l2_norm"],
                "teacher_frozen_verified": summary["teacher_frozen_verified"],
            }

            del student_model, student_proc, teacher_model, teacher_tok
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        secagg_t0 = time.perf_counter()
        secagg_info: dict[str, Any] | None = None
        if secagg_cfg is not None and secagg_cfg.enabled:
            ndarrays_per_client = [state_dict_to_numpy(st)[1] for st, _ in client_updates]
            weights_per_client = [n for _, n in client_updates]
            dropped = (dropped_clients_by_round or {}).get(round_idx, ())
            agg_arrays, secagg_info = simulate_secagg_round(
                ndarrays_per_client,
                weights_per_client,
                cfg=secagg_cfg,
                dropped_indices=dropped,
            )
            global_state = numpy_to_state_dict(keys, agg_arrays, template=global_state)
        else:
            global_state = fedavg_aggregate(client_updates)
        secagg_sec = round(time.perf_counter() - secagg_t0, 4)

        round_sec = round(time.perf_counter() - round_t0, 3)
        comm_bytes_total = payload_bytes * len(client_updates) * 2  # broadcast + upload
        round_record = {
            "round": round_idx,
            "global_adapter_hash": adapter_state_hash(global_state),
            "adapter_bytes": payload_bytes,
            "communication_bytes_total": comm_bytes_total,
            "aggregation_sec": secagg_sec,
            "round_elapsed_sec": round_sec,
            "secagg_info": secagg_info,
            "clients": client_metrics,
        }
        ckpt_mgr.save_round(round_idx, global_state, metrics=round_record)
        round_logs.append(round_record)

    summary_out = {
        "num_rounds": num_rounds,
        "num_clients": len(client_ids),
        "secagg_enabled": bool(secagg_cfg and secagg_cfg.enabled),
        "final_adapter_hash": adapter_state_hash(global_state),
        "rounds": round_logs,
    }
    with open(out_root / "federated_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_out, f, indent=2)
    return summary_out
