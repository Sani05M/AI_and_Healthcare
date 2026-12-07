"""Supervised Fine-Tuning (SFT) for Qwen2.5-VL Student with prompt/image masking and resume."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import torch
import yaml
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import get_cosine_schedule_with_warmup

from src.models.student import count_parameters, save_student_adapter

DEFAULT_MEDICAL_PROMPT = (
    "You are an expert thoracic radiologist.\n"
    "Analyze the provided chest X-ray image carefully and generate an accurate, concise radiology report.\n"
    "Include only findings supported by the image. Do not invent abnormalities or clinical history.\n"
    "Structure the report clearly into Findings and Impression."
)


@dataclass
class TrainingConfig:
    seed: int = 42
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    gradient_accumulation_steps: int = 4
    num_epochs: int = 1
    max_steps: int = 50
    warmup_ratio: float = 0.1
    max_length: int = 1024
    batch_size: int = 1
    use_gradient_checkpointing: bool = True
    save_every_steps: int = 25
    eval_every_steps: int = 25
    output_dir: str = "outputs"
    num_trajectories: int = 5
    gen_temperature: float = 0.8
    gen_top_p: float = 0.9
    gen_max_new_tokens: int = 256
    gen_do_sample: bool = True
    lambda_feedback: float = 0.5
    teacher_temperature: float = 1.0
    student_temperature: float = 1.0
    length_normalize: bool = True
    rubric_version: str = "v1.0"
    prompt: str = DEFAULT_MEDICAL_PROMPT

    @classmethod
    def from_yaml(cls, path: str | Path) -> "TrainingConfig":
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        tr = raw.get("training", {})
        gen = raw.get("generation", {})
        fb = raw.get("feedback", {})
        return cls(
            seed=tr.get("seed", cls.seed),
            learning_rate=float(tr.get("learning_rate", cls.learning_rate)),
            weight_decay=float(tr.get("weight_decay", cls.weight_decay)),
            max_grad_norm=float(tr.get("max_grad_norm", cls.max_grad_norm)),
            gradient_accumulation_steps=int(tr.get("gradient_accumulation_steps", cls.gradient_accumulation_steps)),
            num_epochs=int(tr.get("num_epochs", cls.num_epochs)),
            max_steps=int(tr.get("max_steps", cls.max_steps)),
            warmup_ratio=float(tr.get("warmup_ratio", cls.warmup_ratio)),
            max_length=int(tr.get("max_length", cls.max_length)),
            batch_size=int(tr.get("batch_size", cls.batch_size)),
            use_gradient_checkpointing=bool(tr.get("use_gradient_checkpointing", cls.use_gradient_checkpointing)),
            save_every_steps=int(tr.get("save_every_steps", cls.save_every_steps)),
            eval_every_steps=int(tr.get("eval_every_steps", cls.eval_every_steps)),
            output_dir=str(tr.get("output_dir", cls.output_dir)),
            num_trajectories=int(gen.get("num_trajectories", cls.num_trajectories)),
            gen_temperature=float(gen.get("temperature", cls.gen_temperature)),
            gen_top_p=float(gen.get("top_p", cls.gen_top_p)),
            gen_max_new_tokens=int(gen.get("max_new_tokens", cls.gen_max_new_tokens)),
            gen_do_sample=bool(gen.get("do_sample", cls.gen_do_sample)),
            lambda_feedback=float(fb.get("lambda_feedback", cls.lambda_feedback)),
            teacher_temperature=float(fb.get("teacher_temperature", cls.teacher_temperature)),
            student_temperature=float(fb.get("student_temperature", cls.student_temperature)),
            length_normalize=bool(fb.get("length_normalize", cls.length_normalize)),
            rubric_version=str(fb.get("rubric_version", cls.rubric_version)),
            prompt=str(raw.get("prompt", cls.prompt)).strip(),
        )


def prepare_multimodal_sft_inputs(
    processor: Any,
    image: Any,
    prompt: str,
    target_text: str,
    max_length: int = 1024,
    device: torch.device | str | None = None,
) -> dict[str, torch.Tensor]:
    """Tokenize image+prompt+target and mask prompt/image/pad tokens with -100 in labels."""
    from qwen_vl_utils import process_vision_info

    user_messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    full_messages = user_messages + [
        {
            "role": "assistant",
            "content": [{"type": "text", "text": target_text}],
        }
    ]

    prompt_str = processor.apply_chat_template(
        user_messages, tokenize=False, add_generation_prompt=True
    )
    full_str = processor.apply_chat_template(
        full_messages, tokenize=False, add_generation_prompt=False
    )

    image_inputs, video_inputs = process_vision_info(full_messages)
    prompt_inputs = processor(
        text=[prompt_str],
        images=image_inputs,
        videos=video_inputs,
        padding=False,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    full_inputs = processor(
        text=[full_str],
        images=image_inputs,
        videos=video_inputs,
        padding=False,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )

    input_ids = full_inputs["input_ids"]
    labels = input_ids.clone()
    prompt_len = min(int(prompt_inputs["input_ids"].shape[1]), int(labels.shape[1]))
    labels[:, :prompt_len] = -100

    pad_id = getattr(getattr(processor, "tokenizer", processor), "pad_token_id", None)
    if pad_id is not None:
        labels[input_ids == pad_id] = -100

    result = dict(full_inputs)
    result["labels"] = labels
    if device is not None:
        result = {
            k: v.to(device) if isinstance(v, torch.Tensor) else v
            for k, v in result.items()
        }
    return result


def compute_sft_loss(model: torch.nn.Module, model_inputs: dict[str, Any]) -> torch.Tensor:
    """Compute supervised causal-LM loss over unmasked target tokens."""
    outputs = model(**model_inputs)
    if outputs.loss is None:
        raise ValueError("Model forward did not return 'loss'. Ensure 'labels' is provided.")
    return outputs.loss


def save_training_checkpoint(
    model: Any,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    step: int,
    epoch: int,
    output_dir: str | Path,
    processor: Any | None = None,
    extra_state: dict[str, Any] | None = None,
) -> Path:
    """Save Student LoRA adapter plus optimizer/scheduler state for resumption."""
    ckpt_dir = Path(output_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    save_student_adapter(
        model,
        ckpt_dir,
        processor=processor,
        metadata={"step": step, "epoch": epoch, **(extra_state or {})},
    )
    torch.save(
        {
            "step": step,
            "epoch": epoch,
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "extra_state": extra_state or {},
        },
        ckpt_dir / "trainer_state.pt",
    )
    return ckpt_dir


def load_training_checkpoint(
    ckpt_dir: str | Path,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
) -> dict[str, Any]:
    """Load optimizer and scheduler state from a saved training checkpoint."""
    state_path = Path(ckpt_dir) / "trainer_state.pt"
    if not state_path.exists():
        raise FileNotFoundError(f"Trainer state not found: {state_path}")
    state = torch.load(state_path, map_location="cpu", weights_only=False)
    if optimizer is not None and state.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(state["optimizer_state_dict"])
    if scheduler is not None and state.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(state["scheduler_state_dict"])
    return state


def evaluate_sft_loss(
    model: torch.nn.Module,
    val_loader: DataLoader,
    batch_preparer: Callable[[dict[str, Any]], dict[str, Any]],
    max_batches: int | None = None,
) -> float:
    """Compute mean validation SFT loss."""
    was_training = model.training
    model.eval()
    losses: list[float] = []
    with torch.no_grad():
        for idx, batch in enumerate(val_loader):
            if max_batches is not None and idx >= max_batches:
                break
            inputs = batch_preparer(batch)
            loss = compute_sft_loss(model, inputs)
            losses.append(float(loss.detach().item()))
    if was_training:
        model.train()
    return sum(losses) / len(losses) if losses else float("nan")


def run_sft_training(
    model: Any,
    train_loader: DataLoader,
    batch_preparer: Callable[[dict[str, Any]], dict[str, Any]],
    cfg: TrainingConfig,
    val_loader: DataLoader | None = None,
    processor: Any | None = None,
    checkpoint_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run reproducible Student SFT training loop with grad accumulation and checkpointing."""
    torch.manual_seed(cfg.seed)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        raise ValueError("No trainable parameters found in Student model.")

    optimizer = AdamW(trainable_params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    total_steps = max(1, cfg.max_steps)
    warmup_steps = int(total_steps * cfg.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    out_dir = Path(checkpoint_dir or Path(cfg.output_dir) / "checkpoints" / "sft")
    out_dir.mkdir(parents=True, exist_ok=True)

    model.train()
    optimizer.zero_grad()

    history: list[dict[str, Any]] = []
    global_step = 0
    accum_counter = 0
    running_loss = 0.0
    t0 = time.perf_counter()

    for epoch in range(cfg.num_epochs):
        for batch in train_loader:
            if global_step >= total_steps:
                break
            inputs = batch_preparer(batch)
            loss = compute_sft_loss(model, inputs)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite SFT loss detected at step {global_step}: {loss.item()}")

            scaled_loss = loss / cfg.gradient_accumulation_steps
            scaled_loss.backward()
            running_loss += float(loss.detach().item())
            accum_counter += 1

            if accum_counter % cfg.gradient_accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(trainable_params, cfg.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                avg_loss = running_loss / cfg.gradient_accumulation_steps
                running_loss = 0.0
                record: dict[str, Any] = {
                    "step": global_step,
                    "epoch": epoch,
                    "sft_loss": avg_loss,
                    "lr": scheduler.get_last_lr()[0],
                }
                if val_loader is not None and global_step % cfg.eval_every_steps == 0:
                    record["val_sft_loss"] = evaluate_sft_loss(
                        model, val_loader, batch_preparer, max_batches=5
                    )
                history.append(record)

                if global_step % cfg.save_every_steps == 0:
                    save_training_checkpoint(
                        model, optimizer, scheduler, global_step, epoch,
                        out_dir / f"step_{global_step:04d}", processor=processor,
                    )
        if global_step >= total_steps:
            break

    # Flush remaining accumulated gradients if max_steps wasn't reached via exact multiple
    if accum_counter % cfg.gradient_accumulation_steps != 0 and global_step < total_steps:
        torch.nn.utils.clip_grad_norm_(trainable_params, cfg.max_grad_norm)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        global_step += 1
        avg_loss = running_loss / (accum_counter % cfg.gradient_accumulation_steps)
        history.append({"step": global_step, "epoch": cfg.num_epochs - 1, "sft_loss": avg_loss, "lr": scheduler.get_last_lr()[0]})

    final_ckpt = save_training_checkpoint(
        model, optimizer, scheduler, global_step, cfg.num_epochs - 1,
        out_dir / "final", processor=processor,
        extra_state={"seed": cfg.seed, "param_counts": count_parameters(model)},
    )
    summary = {
        "steps_completed": global_step,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "final_checkpoint": str(final_ckpt),
        "history": history,
    }
    with open(out_dir / "sft_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary
