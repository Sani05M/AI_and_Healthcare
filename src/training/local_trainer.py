"""Complete single-client Teacher-Student optimization pipeline (Phase 5)."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

import torch
from torch.optim import AdamW
from transformers import get_cosine_schedule_with_warmup

from src.evaluation.teacher_rubric import evaluate_candidates_with_teacher
from src.generation.trajectories import (
    generate_candidate_trajectories,
    save_trajectories_json,
)
from src.models.student import (
    count_parameters,
    lora_weight_diff,
    snapshot_lora_weights,
)
from src.models.teacher import assert_model_frozen, snapshot_teacher_checksum
from src.training.sft import (
    TrainingConfig,
    prepare_multimodal_sft_inputs,
    save_training_checkpoint,
)
from src.training.teacher_feedback import compute_teacher_feedback_step


class SingleClientTeacherStudentTrainer:
    """Orchestrates end-to-end local Student trajectory generation, Teacher feedback, and SFT+KL updates."""

    def __init__(
        self,
        student_model: Any,
        student_processor: Any,
        teacher_model: Any,
        teacher_tokenizer: Any,
        cfg: TrainingConfig,
        experiment_id: str | None = None,
        trajectory_generator: Callable[..., dict[str, Any]] | None = None,
        input_preparer: Callable[[Any, str, str], dict[str, Any]] | None = None,
    ) -> None:
        assert_model_frozen(teacher_model)
        self.student_model = student_model
        self.student_processor = student_processor
        self.teacher_model = teacher_model
        self.teacher_tokenizer = teacher_tokenizer
        self.cfg = cfg
        self.experiment_id = experiment_id or datetime.now(timezone.utc).strftime("exp_%Y%m%d_%H%M%S")
        self.trajectory_generator = trajectory_generator
        self.input_preparer = input_preparer

        self.out_root = Path(cfg.output_dir)
        self.ckpt_root = self.out_root / "checkpoints" / "single_client" / self.experiment_id
        self.traj_root = self.out_root / "trajectories" / self.experiment_id
        self.fb_root = self.out_root / "teacher_feedback" / self.experiment_id
        self.metrics_root = self.out_root / "metrics"
        self.logs_root = self.out_root / "logs"
        for d in (self.ckpt_root, self.traj_root, self.fb_root, self.metrics_root, self.logs_root):
            d.mkdir(parents=True, exist_ok=True)

    def _default_input_preparer(self, image: Any, prompt: str, target_text: str) -> dict[str, Any]:
        device = next(self.student_model.parameters()).device
        return prepare_multimodal_sft_inputs(
            processor=self.student_processor,
            image=image,
            prompt=prompt,
            target_text=target_text,
            max_length=self.cfg.max_length,
            device=device,
        )

    def _generate_trajectories(self, sample_id: str, image: Any, report: str) -> dict[str, Any]:
        if self.trajectory_generator is not None:
            return self.trajectory_generator(
                self.student_model,
                self.student_processor,
                image,
                self.cfg.prompt,
                sample_id,
                report,
            )
        return generate_candidate_trajectories(
            model=self.student_model,
            processor=self.student_processor,
            image=image,
            prompt=self.cfg.prompt,
            sample_id=sample_id,
            ground_truth=report,
            num_trajectories=self.cfg.num_trajectories,
            temperature=self.cfg.gen_temperature,
            top_p=self.cfg.gen_top_p,
            max_new_tokens=self.cfg.gen_max_new_tokens,
        )

    def train(self, samples: Iterable[dict[str, Any]], max_samples: int | None = None) -> dict[str, Any]:
        """Run single-client Teacher-feedback-driven Student optimization."""
        torch.manual_seed(self.cfg.seed)
        trainable_params = [p for p in self.student_model.parameters() if p.requires_grad]
        if not trainable_params:
            raise ValueError("Student model has no trainable LoRA parameters.")

        optimizer = AdamW(trainable_params, lr=self.cfg.learning_rate, weight_decay=self.cfg.weight_decay)
        total_steps = max(1, max_samples or self.cfg.max_steps)
        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=int(total_steps * self.cfg.warmup_ratio),
            num_training_steps=total_steps,
        )

        lora_before = snapshot_lora_weights(self.student_model)
        teacher_checksum_before = snapshot_teacher_checksum(self.teacher_model)
        preparer = self.input_preparer or self._default_input_preparer

        log_path = self.logs_root / f"{self.experiment_id}.jsonl"
        step_records: list[dict[str, Any]] = []
        t_start = time.perf_counter()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        optimizer.zero_grad()
        step = 0

        for idx, sample in enumerate(samples):
            if max_samples is not None and idx >= max_samples:
                break

            sample_id = str(sample.get("sample_id", f"sample_{idx:06d}"))
            image = sample["image"]
            report = str(sample["report"])

            # 1. Generate K candidate reports
            traj_record = self._generate_trajectories(sample_id, image, report)
            save_trajectories_json(traj_record, self.traj_root / f"{sample_id}.json")

            # 2. Frozen Teacher evaluates all K candidates
            evaluations, teacher_scores = evaluate_candidates_with_teacher(
                self.teacher_model,
                self.teacher_tokenizer,
                ground_truth=report,
                candidates=traj_record["candidates"],
            )
            with open(self.fb_root / f"{sample_id}.json", "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "sample_id": sample_id,
                        "evaluations": evaluations,
                        "normalized_scores": teacher_scores,
                    },
                    f,
                    indent=2,
                )

            # 3. Differentiable Student SFT + KL feedback loss
            self.student_model.train()
            total_loss, step_metrics = compute_teacher_feedback_step(
                student_model=self.student_model,
                image=image,
                prompt=self.cfg.prompt,
                ground_truth=report,
                candidates=traj_record["candidates"],
                teacher_scores=teacher_scores,
                input_preparer=preparer,
                teacher_temperature=self.cfg.teacher_temperature,
                student_temperature=self.cfg.student_temperature,
                lambda_feedback=self.cfg.lambda_feedback,
                length_normalize=self.cfg.length_normalize,
            )
            if not torch.isfinite(total_loss):
                raise FloatingPointError(f"Non-finite total_loss at sample {sample_id}: {total_loss.item()}")

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, self.cfg.max_grad_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            step += 1

            record = {
                "experiment_id": self.experiment_id,
                "step": step,
                "sample_id": sample_id,
                **step_metrics,
                "lr": scheduler.get_last_lr()[0],
            }
            step_records.append(record)
            with open(log_path, "a", encoding="utf-8") as lf:
                lf.write(json.dumps(record) + "\n")

        lora_after = snapshot_lora_weights(self.student_model)
        weight_diff = lora_weight_diff(lora_before, lora_after)
        teacher_checksum_after = snapshot_teacher_checksum(self.teacher_model)
        assert_model_frozen(self.teacher_model)

        final_ckpt = save_training_checkpoint(
            self.student_model,
            optimizer,
            scheduler,
            step=step,
            epoch=0,
            output_dir=self.ckpt_root / "final",
            processor=self.student_processor,
            extra_state={"experiment_id": self.experiment_id, "weight_diff": weight_diff},
        )

        peak_gpu_mb = (
            round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2)
            if torch.cuda.is_available()
            else 0.0
        )

        summary = {
            "experiment_id": self.experiment_id,
            "steps_completed": step,
            "elapsed_sec": round(time.perf_counter() - t_start, 3),
            "peak_gpu_memory_mb": peak_gpu_mb,
            "student_param_counts": count_parameters(self.student_model),
            "lora_weight_diff": weight_diff,
            "teacher_frozen_verified": teacher_checksum_before == teacher_checksum_after,
            "final_checkpoint": str(final_ckpt),
            "records": step_records,
        }
        with open(self.metrics_root / f"{self.experiment_id}_metrics.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        return summary
