"""Standardized frozen Teacher LLM loader and inference helper."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.models.student import _resolve_dtype, build_bnb_config


@dataclass
class TeacherConfig:
    model_name: str = "Qwen/Qwen2.5-7B-Instruct"
    revision: str | None = None
    load_in_4bit: bool = True
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_compute_dtype: str = "float16"
    bnb_4bit_use_double_quant: bool = True
    torch_dtype: str = "float16"
    frozen: bool = True
    max_new_tokens: int = 512
    temperature: float = 0.0
    do_sample: bool = False

    @classmethod
    def from_yaml(cls, path: str | Path) -> "TeacherConfig":
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        t = raw.get("teacher", raw)
        return cls(
            model_name=t.get("model_name", cls.model_name),
            revision=t.get("revision"),
            load_in_4bit=t.get("load_in_4bit", True),
            bnb_4bit_quant_type=t.get("bnb_4bit_quant_type", "nf4"),
            bnb_4bit_compute_dtype=t.get("bnb_4bit_compute_dtype", "float16"),
            bnb_4bit_use_double_quant=t.get("bnb_4bit_use_double_quant", True),
            torch_dtype=t.get("torch_dtype", "float16"),
            frozen=t.get("frozen", True),
            max_new_tokens=t.get("max_new_tokens", 512),
            temperature=t.get("temperature", 0.0),
            do_sample=t.get("do_sample", False),
        )


def freeze_model(model: torch.nn.Module) -> torch.nn.Module:
    """Freeze all parameters and set model to eval mode."""
    for param in model.parameters():
        param.requires_grad = False
    model.eval()
    return model


def assert_model_frozen(model: torch.nn.Module) -> None:
    """Verify Teacher has zero trainable parameters and is in eval mode."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if trainable != 0:
        raise AssertionError(f"Teacher model must be frozen, found {trainable} trainable params.")
    if model.training:
        raise AssertionError("Teacher model must be in eval() mode.")


def snapshot_teacher_checksum(model: torch.nn.Module) -> float:
    """Compute a lightweight scalar checksum over Teacher weights to verify immutability."""
    total = 0.0
    with torch.no_grad():
        for param in model.parameters():
            total += float(param.detach().float().abs().sum().item())
    return total


def load_teacher_model(
    cfg: TeacherConfig | None = None,
    device_map: str | dict[str, Any] | None = "auto",
    local_files_only: bool = False,
) -> tuple[Any, Any]:
    """Load standardized frozen Qwen2.5-7B-Instruct Teacher model and tokenizer."""
    cfg = cfg or TeacherConfig()
    bnb_cfg = build_bnb_config(
        load_in_4bit=cfg.load_in_4bit,
        quant_type=cfg.bnb_4bit_quant_type,
        compute_dtype=cfg.bnb_4bit_compute_dtype,
        use_double_quant=cfg.bnb_4bit_use_double_quant,
    )
    dtype = _resolve_dtype(cfg.torch_dtype) if torch.cuda.is_available() else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(
        cfg.model_name,
        revision=cfg.revision,
        local_files_only=local_files_only,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_name,
        revision=cfg.revision,
        quantization_config=bnb_cfg,
        dtype=dtype,
        device_map=device_map if torch.cuda.is_available() else None,
        local_files_only=local_files_only,
    )
    freeze_model(model)
    assert_model_frozen(model)
    return model, tokenizer


def generate_teacher_text(
    model: torch.nn.Module,
    tokenizer: Any,
    prompt: str,
    max_new_tokens: int = 512,
    temperature: float = 0.0,
    do_sample: bool = False,
    max_input_length: int = 4096,
) -> str:
    """Run deterministic local Teacher inference without gradients."""
    assert_model_frozen(model)
    device = next(model.parameters()).device
    raw_inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=max_input_length,
    )
    inputs = {
        k: v.to(device) if isinstance(v, torch.Tensor) else v
        for k, v in raw_inputs.items()
    }

    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": tokenizer.pad_token_id or tokenizer.eos_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if do_sample and temperature > 0.0:
        gen_kwargs["temperature"] = temperature

    with torch.no_grad():
        outputs = model.generate(**inputs, **gen_kwargs)

    generated_ids = outputs[0][inputs["input_ids"].shape[1] :]
    return tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
