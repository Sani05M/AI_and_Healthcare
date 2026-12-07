"""Standardized Student VLM loader, LoRA configuration, and adapter utilities."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch
import yaml
from peft import LoraConfig, PeftModel, TaskType, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

DEFAULT_TARGET_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


def _resolve_dtype(dtype_name: str) -> torch.dtype:
    mapping = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    key = dtype_name.lower().strip()
    if key not in mapping:
        raise ValueError(f"Unsupported torch dtype: {dtype_name!r}")
    return mapping[key]


@dataclass
class LoRAConfigSpec:
    r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    bias: str = "none"
    task_type: str = "CAUSAL_LM"
    target_modules: list[str] = field(default_factory=lambda: list(DEFAULT_TARGET_MODULES))


@dataclass
class StudentConfig:
    model_name: str = "Qwen/Qwen2.5-VL-3B-Instruct"
    revision: str | None = None
    load_in_4bit: bool = True
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_compute_dtype: str = "float16"
    bnb_4bit_use_double_quant: bool = True
    torch_dtype: str = "float16"
    lora: LoRAConfigSpec = field(default_factory=LoRAConfigSpec)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "StudentConfig":
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        s = raw.get("student", raw)
        lora_raw = s.get("lora", {})
        return cls(
            model_name=s.get("model_name", cls.model_name),
            revision=s.get("revision"),
            load_in_4bit=s.get("load_in_4bit", True),
            bnb_4bit_quant_type=s.get("bnb_4bit_quant_type", "nf4"),
            bnb_4bit_compute_dtype=s.get("bnb_4bit_compute_dtype", "float16"),
            bnb_4bit_use_double_quant=s.get("bnb_4bit_use_double_quant", True),
            torch_dtype=s.get("torch_dtype", "float16"),
            lora=LoRAConfigSpec(**lora_raw) if lora_raw else LoRAConfigSpec(),
        )


def build_bnb_config(
    load_in_4bit: bool = True,
    quant_type: str = "nf4",
    compute_dtype: str = "float16",
    use_double_quant: bool = True,
) -> BitsAndBytesConfig | None:
    """Create BitsAndBytesConfig if 4-bit quantization is enabled and CUDA is available."""
    if not load_in_4bit or not torch.cuda.is_available():
        return None
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=quant_type,
        bnb_4bit_compute_dtype=_resolve_dtype(compute_dtype),
        bnb_4bit_use_double_quant=use_double_quant,
    )


def build_lora_config(spec: LoRAConfigSpec) -> LoraConfig:
    """Build a standardized PEFT LoraConfig."""
    task = getattr(TaskType, spec.task_type)
    return LoraConfig(
        r=spec.r,
        lora_alpha=spec.lora_alpha,
        lora_dropout=spec.lora_dropout,
        bias=spec.bias,
        task_type=task,
        target_modules=list(spec.target_modules),
    )


def verify_target_modules(model: torch.nn.Module, target_modules: list[str]) -> list[str]:
    """Verify every requested LoRA target module name appears in the base model."""
    leaf_names = {name.split(".")[-1] for name, _ in model.named_modules()}
    missing = [m for m in target_modules if m not in leaf_names]
    if missing:
        raise ValueError(
            f"Target LoRA modules {missing} not found in model. "
            f"Available sample leaf modules: {sorted(leaf_names)[:20]}"
        )
    return target_modules


def apply_lora_to_student(
    base_model: torch.nn.Module,
    spec: LoRAConfigSpec,
    use_gradient_checkpointing: bool = False,
    kbit_prepared: bool = False,
) -> PeftModel:
    """Verify target modules and wrap base Student model with PEFT LoRA."""
    verify_target_modules(base_model, spec.target_modules)
    if kbit_prepared:
        base_model = prepare_model_for_kbit_training(
            base_model, use_gradient_checkpointing=use_gradient_checkpointing
        )
    elif use_gradient_checkpointing and hasattr(base_model, "gradient_checkpointing_enable"):
        base_model.gradient_checkpointing_enable()

    lora_cfg = build_lora_config(spec)
    return get_peft_model(base_model, lora_cfg)


def load_student_model(
    cfg: StudentConfig | None = None,
    adapter_path: str | Path | None = None,
    is_trainable: bool = True,
    device_map: str | dict[str, Any] | None = "auto",
    use_gradient_checkpointing: bool = False,
    local_files_only: bool = False,
) -> tuple[PeftModel, Any]:
    """Load standardized Qwen2.5-VL-3B-Instruct Student model + processor with LoRA."""
    cfg = cfg or StudentConfig()
    bnb_cfg = build_bnb_config(
        load_in_4bit=cfg.load_in_4bit,
        quant_type=cfg.bnb_4bit_quant_type,
        compute_dtype=cfg.bnb_4bit_compute_dtype,
        use_double_quant=cfg.bnb_4bit_use_double_quant,
    )
    dtype = _resolve_dtype(cfg.torch_dtype) if torch.cuda.is_available() else torch.float32

    processor = AutoProcessor.from_pretrained(
        cfg.model_name,
        revision=cfg.revision,
        local_files_only=local_files_only,
    )
    base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        cfg.model_name,
        revision=cfg.revision,
        quantization_config=bnb_cfg,
        dtype=dtype,
        device_map=device_map if torch.cuda.is_available() else None,
        local_files_only=local_files_only,
    )

    if adapter_path is not None:
        model = load_student_adapter(base_model, adapter_path, is_trainable=is_trainable)
    else:
        model = apply_lora_to_student(
            base_model,
            cfg.lora,
            use_gradient_checkpointing=use_gradient_checkpointing,
            kbit_prepared=bnb_cfg is not None,
        )
    return model, processor


def save_student_adapter(
    model: PeftModel,
    output_dir: str | Path,
    processor: Any | None = None,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save Student LoRA adapter weights, optional processor, and reproducibility metadata."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out))
    if processor is not None:
        processor.save_pretrained(str(out))

    meta = dict(metadata or {})
    meta["parameter_counts"] = count_parameters(model)
    with open(out / "adapter_metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return out


def load_student_adapter(
    base_model: torch.nn.Module,
    adapter_dir: str | Path,
    is_trainable: bool = True,
) -> PeftModel:
    """Load a saved LoRA adapter onto an already-loaded base Student model."""
    path = Path(adapter_dir)
    if not path.exists():
        raise FileNotFoundError(f"Adapter directory not found: {path}")
    return PeftModel.from_pretrained(base_model, str(path), is_trainable=is_trainable)


def count_parameters(model: torch.nn.Module) -> dict[str, int | float]:
    """Count trainable vs total parameters cleanly."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return {
        "trainable_params": int(trainable),
        "total_params": int(total),
        "frozen_params": int(total - trainable),
        "trainable_pct": round(100.0 * trainable / total, 4) if total > 0 else 0.0,
    }


def snapshot_lora_weights(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Clone all trainable LoRA parameter tensors on CPU for update verification."""
    return {
        name: param.detach().cpu().clone()
        for name, param in model.named_parameters()
        if param.requires_grad
    }


def lora_weight_diff(
    before: dict[str, torch.Tensor],
    after: dict[str, torch.Tensor],
) -> dict[str, float]:
    """Compute L2 and max-abs change between two LoRA weight snapshots."""
    if set(before.keys()) != set(after.keys()):
        raise ValueError("LoRA parameter key sets differ between snapshots.")
    total_sq = 0.0
    max_abs = 0.0
    changed_tensors = 0
    for key in before:
        delta = (after[key].float() - before[key].float())
        sq = float((delta * delta).sum().item())
        m = float(delta.abs().max().item()) if delta.numel() > 0 else 0.0
        total_sq += sq
        max_abs = max(max_abs, m)
        if m > 0.0:
            changed_tensors += 1
    return {
        "l2_norm": total_sq ** 0.5,
        "max_abs_diff": max_abs,
        "changed_tensors": changed_tensors,
        "total_tensors": len(before),
    }
