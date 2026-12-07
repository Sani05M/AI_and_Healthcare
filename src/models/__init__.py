"""Standardized Student (Qwen2.5-VL-3B + LoRA) and Teacher (Qwen2.5-7B frozen) loaders."""

from src.models.student import (
    LoRAConfigSpec,
    StudentConfig,
    apply_lora_to_student,
    build_bnb_config,
    build_lora_config,
    count_parameters,
    load_student_adapter,
    load_student_model,
    lora_weight_diff,
    save_student_adapter,
    snapshot_lora_weights,
    verify_target_modules,
)
from src.models.teacher import (
    TeacherConfig,
    assert_model_frozen,
    freeze_model,
    generate_teacher_text,
    load_teacher_model,
    snapshot_teacher_checksum,
)

__all__ = [
    "LoRAConfigSpec",
    "StudentConfig",
    "TeacherConfig",
    "apply_lora_to_student",
    "assert_model_frozen",
    "build_bnb_config",
    "build_lora_config",
    "count_parameters",
    "freeze_model",
    "generate_teacher_text",
    "load_student_adapter",
    "load_student_model",
    "load_teacher_model",
    "lora_weight_diff",
    "save_student_adapter",
    "snapshot_lora_weights",
    "snapshot_teacher_checksum",
    "verify_target_modules",
]
