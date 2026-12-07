"""Modern Flower ClientApp integrating local Teacher-feedback Student optimization and SecAgg+."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.data import ChestXrayDataset
from src.federated.adapter_state import (
    extract_lora_state_dict,
    load_lora_state_dict,
    numpy_to_state_dict,
    state_dict_to_numpy,
)
from src.federated.strategy import require_flower
from src.models import StudentConfig, TeacherConfig, load_student_model, load_teacher_model
from src.training.local_trainer import SingleClientTeacherStudentTrainer
from src.training.sft import TrainingConfig


def create_client_app(use_secagg: bool = True) -> Any:
    """Create a Flower ClientApp with optional secaggplus_mod."""
    require_flower()
    from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
    from flwr.clientapp import ClientApp

    mods = []
    if use_secagg:
        from flwr.client.mod import secaggplus_mod
        mods.append(secaggplus_mod)

    app = ClientApp(mods=mods)

    @app.train()
    def train(msg: Message, context: Context) -> Message:
        node_cfg = context.node_config
        partition_id = int(node_cfg.get("partition-id", 1))
        manifest_path = Path(
            node_cfg.get("manifest-path", f"data/partitions/client_{partition_id}_manifest.csv")
        )
        model_cfg_path = node_cfg.get("model-config", "configs/model.yaml")
        train_cfg_path = node_cfg.get("training-config", "configs/training.yaml")

        s_cfg = StudentConfig.from_yaml(model_cfg_path)
        t_cfg = TeacherConfig.from_yaml(model_cfg_path)
        tr_cfg = TrainingConfig.from_yaml(train_cfg_path)

        run_cfg = msg.content.get("config", {})
        max_samples = int(run_cfg.get("local-steps", tr_cfg.max_steps))
        round_idx = int(run_cfg.get("server-round", 1))

        student_model, student_processor = load_student_model(
            s_cfg, use_gradient_checkpointing=tr_cfg.use_gradient_checkpointing
        )
        teacher_model, teacher_tokenizer = load_teacher_model(t_cfg)

        template = extract_lora_state_dict(student_model)
        incoming_arrays = msg.content["arrays"].to_numpy_ndarrays()
        keys = sorted(template.keys())
        incoming_state = numpy_to_state_dict(keys, incoming_arrays, template=template)
        load_lora_state_dict(student_model, incoming_state, strict_shapes=True)

        dataset = ChestXrayDataset(manifest_path, return_pil=True)
        local_samples = [dataset[i] for i in range(min(max_samples, len(dataset)))]

        trainer = SingleClientTeacherStudentTrainer(
            student_model=student_model,
            student_processor=student_processor,
            teacher_model=teacher_model,
            teacher_tokenizer=teacher_tokenizer,
            cfg=tr_cfg,
            experiment_id=f"fl_round{round_idx:03d}_client{partition_id}",
        )
        summary = trainer.train(local_samples, max_samples=len(local_samples))

        updated_state = extract_lora_state_dict(student_model)
        _, updated_ndarrays = state_dict_to_numpy(updated_state)

        mean_total_loss = (
            sum(r["total_loss"] for r in summary["records"]) / len(summary["records"])
            if summary["records"]
            else 0.0
        )
        # Transmit ONLY LoRA adapter weights and aggregate counts/scalar loss (no raw data/IDs)
        out_content = RecordDict(
            {
                "arrays": ArrayRecord(updated_ndarrays),
                "metrics": MetricRecord(
                    {
                        "num-examples": len(local_samples),
                        "train_loss": float(mean_total_loss),
                        "elapsed_sec": float(summary["elapsed_sec"]),
                    }
                ),
            }
        )
        return Message(content=out_content, reply_to=msg)

    return app
