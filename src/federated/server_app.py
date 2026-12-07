"""Modern Flower ServerApp orchestrating FedAvg and optional SecAgg+ over LoRA adapters."""

from __future__ import annotations

from typing import Any

from src.federated.adapter_state import extract_lora_state_dict, numpy_to_state_dict, state_dict_to_numpy
from src.federated.checkpoint_manager import FederatedCheckpointManager
from src.federated.secagg import SecAggConfig, build_secaggplus_workflow
from src.federated.strategy import build_fedavg_strategy, require_flower
from src.models import StudentConfig, load_student_model


def create_server_app(
    model_cfg_path: str = "configs/model.yaml",
    secagg_cfg_path: str | None = "configs/secaggplus.yaml",
    checkpoint_dir: str = "outputs/checkpoints/federated",
) -> Any:
    """Create a Flower ServerApp using FedAvg and optional SecAggPlusWorkflow."""
    require_flower()
    from flwr.app import ArrayRecord, ConfigRecord, Context
    from flwr.serverapp import Grid, ServerApp

    app = ServerApp()

    @app.main()
    def main(grid: Grid, context: Context) -> None:
        run_cfg = context.run_config
        num_rounds = int(run_cfg.get("num-server-rounds", 3))
        min_clients = int(run_cfg.get("min-train-nodes", 2))
        local_steps = int(run_cfg.get("local-steps", 2))

        s_cfg = StudentConfig.from_yaml(model_cfg_path)
        student_model, _ = load_student_model(s_cfg, is_trainable=True)
        init_state = extract_lora_state_dict(student_model)
        keys, init_ndarrays = state_dict_to_numpy(init_state)

        initial_arrays = ArrayRecord(init_ndarrays)
        strategy = build_fedavg_strategy(
            fraction_train=1.0,
            fraction_evaluate=0.0,
            min_train_nodes=min_clients,
            min_available_nodes=min_clients,
        )

        secagg_workflow = None
        if secagg_cfg_path is not None:
            sec_cfg = SecAggConfig.from_yaml(secagg_cfg_path)
            if sec_cfg.enabled:
                secagg_workflow = build_secaggplus_workflow(sec_cfg)

        train_config = ConfigRecord({"local-steps": local_steps})
        start_kwargs: dict[str, Any] = {
            "grid": grid,
            "initial_arrays": initial_arrays,
            "train_config": train_config,
            "num_rounds": num_rounds,
        }
        if secagg_workflow is not None:
            start_kwargs["workflow"] = secagg_workflow

        result = strategy.start(**start_kwargs)
        final_ndarrays = result.arrays.to_numpy_ndarrays()
        final_state = numpy_to_state_dict(keys, final_ndarrays, template=init_state)
        ckpt_mgr = FederatedCheckpointManager(checkpoint_dir)
        ckpt_mgr.save_round(
            round_idx=num_rounds,
            global_state=final_state,
            metrics={"secagg_enabled": secagg_workflow is not None},
        )

    return app
