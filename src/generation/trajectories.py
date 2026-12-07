"""Multi-trajectory radiology report generation with refusal filtering and metadata."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

REFUSAL_PHRASES: tuple[str, ...] = (
    "i am unable to provide an interpretation",
    "i am unable to perform this task",
    "cannot see the image",
    "no image attached",
    "please upload the image",
    "please provide an image",
    "as an ai",
    "i cannot view images",
)


def is_refusal_or_empty(text: str, min_chars: int = 20) -> tuple[bool, str | None]:
    """Detect empty outputs or model refusal responses that must not be trained on."""
    cleaned = text.strip()
    if len(cleaned) < min_chars:
        return True, f"too_short ({len(cleaned)} chars)"
    lowered = cleaned.lower()
    for phrase in REFUSAL_PHRASES:
        if phrase in lowered:
            return True, f"refusal_phrase ({phrase})"
    return False, None


def generate_candidate_trajectories(
    model: torch.nn.Module,
    processor: Any,
    image: Any,
    prompt: str,
    sample_id: str,
    ground_truth: str = "",
    num_trajectories: int = 5,
    temperature: float = 0.8,
    top_p: float = 0.9,
    max_new_tokens: int = 256,
    model_name: str = "Qwen/Qwen2.5-VL-3B-Instruct",
    model_revision: str | None = None,
) -> dict[str, Any]:
    """Generate K stochastic candidate reports for a chest X-ray image."""
    from qwen_vl_utils import process_vision_info

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    image_inputs, video_inputs = process_vision_info(messages)
    device = next(model.parameters()).device
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    ).to(device)

    was_training = model.training
    model.eval()
    candidates: list[dict[str, Any]] = []

    with torch.no_grad():
        for idx in range(num_trajectories):
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
            )
            trimmed = generated_ids[:, inputs["input_ids"].shape[1] :]
            decoded = processor.batch_decode(
                trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )[0].strip()
            invalid, reason = is_refusal_or_empty(decoded)
            candidates.append(
                {
                    "index": idx,
                    "text": decoded,
                    "is_valid": not invalid,
                    "rejection_reason": reason,
                }
            )

    if was_training:
        model.train()

    return {
        "sample_id": sample_id,
        "model_name": model_name,
        "model_revision": model_revision,
        "generation_config": {
            "num_trajectories": num_trajectories,
            "temperature": temperature,
            "top_p": top_p,
            "max_new_tokens": max_new_tokens,
            "do_sample": True,
        },
        "ground_truth": ground_truth,
        "candidates": candidates,
    }


def save_trajectories_json(record: dict[str, Any], output_path: str | Path) -> Path:
    """Save structured trajectory record to JSON."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)
    return out
