"""Shared benchmark utilities for Direct, CoT, and SymCode."""

try:
    from .model import LLMRunner
except ImportError:
    LLMRunner = None
from .evaluator import (
    load_dataset_file,
    evaluate_direct_or_cot,
    evaluate_symcode,
    compute_metrics_table,
    save_benchmark_results,
)

__all__ = [
    "LLMRunner",
    "load_dataset_file",
    "evaluate_direct_or_cot",
    "evaluate_symcode",
    "compute_metrics_table",
    "save_benchmark_results",
]
