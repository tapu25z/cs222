"""Prompt builders for PlanOnly."""

from ..prompts import (
    PLANONLY_SYSTEM_PROMPT,
    build_planonly_messages,
    build_planonly_codegen_messages,
)

build_plan_messages = build_planonly_messages
build_codegen_messages = build_planonly_codegen_messages

__all__ = [
    "PLANONLY_SYSTEM_PROMPT",
    "build_plan_messages",
    "build_codegen_messages",
]
