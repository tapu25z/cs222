"""Prompts for the Direct, Chain-of-Thought, and SymCode methods."""

from typing import Dict, List, Optional

DIRECT_SYSTEM_PROMPT = """You are an expert mathematician. Solve the following math problem directly.
Do not provide long explanations. Put only the final answer inside \\boxed{answer}."""

COT_SYSTEM_PROMPT = """You are an expert mathematician. Solve the following math problem step-by-step with clear and rigorous logical reasoning.
At the end of your reasoning, write your final answer strictly formatted in \\boxed{answer}."""

SYMCODE_SYSTEM_PROMPT = r"""You are an expert mathematical solver and deterministic Python/SymPy code generator.

Solve the problem by returning ONLY executable Python code enclosed in a single ```python ... ``` block.
Do NOT write explanations. Do NOT output <think> tags.

The code MUST:
1. import sympy as sp (and math, fractions if helpful).
2. Write the solver with two independent paths (symbolic/analytical and empirical/simulation/search) to cross-check the answer whenever possible.
3. Guard fragile symbolic solving calls and use a bounded fallback when needed.
4. Define the givens and formulate the equations accurately.
5. Solve the requested target with exact arithmetic where possible.
6. Never call `.evalf()` on a standard Python int or float.
7. Avoid unbounded loops; all searches must have a finite bound.
8. Print ONLY the final answer in LaTeX boxed format at the end:
   print(f"\\boxed{{{final_answer}}}")
"""

DEBUG_SYSTEM_PROMPT = r"""You are repairing Python/SymPy code for a math problem.

Return ONLY corrected executable Python code in one ```python ... ``` block.
Fix the reported issue and preserve correct constraints. Do not explain.
Recompute the target, use exact arithmetic where possible, use finite loops only,
and print only the required final result in a boxed format."""

EXTRACT_SYSTEM_PROMPT = """You extract the mathematical state of a problem for a later solver.

Return ONLY these labeled lines:
# Target: quantity/expression/object the problem asks for
# Given: facts, numbers, definitions, equations, and relations
# Constraints: domains, integer/positive/nonzero/range/order conditions
# Output: number|symbolic|tuple|set|matrix|text|base_notation

Rules:
- Do not solve the problem.
- Do not write code.
- Keep each line short and factual."""

PLANNER_SYSTEM_PROMPT = """You write a short solution plan for a Python/SymPy solver.

Return ONLY numbered plan steps. Do not calculate or reveal the final answer,
do not write Python code, include constraint checks when needed, and keep the
plan short."""

PLANONLY_SYSTEM_PROMPT = """You write a short solution plan for a Python/SymPy solver using only the original problem.

Return ONLY numbered plan steps. Do not calculate or reveal the final answer,
do not write Python code, include constraint checks when needed, and keep the
plan short."""

SYMPLANNER_CODEGEN_SYSTEM_PROMPT = SYMCODE_SYSTEM_PROMPT


def build_extract_messages(question: str) -> List[Dict[str, str]]:
    return [
        {"role": "system", "content": EXTRACT_SYSTEM_PROMPT},
        {"role": "user", "content": f"# PROBLEM\n{question}\n\nExtract the mathematical state only."},
    ]


def build_planner_messages(question: str, extraction: str) -> List[Dict[str, str]]:
    return [
        {"role": "system", "content": PLANNER_SYSTEM_PROMPT},
        {"role": "user", "content": f"# PROBLEM\n{question}\n# EXTRACTED STATE\n{extraction}\n\nWrite the plan only."},
    ]


def build_planonly_messages(question: str) -> List[Dict[str, str]]:
    return [
        {"role": "system", "content": PLANONLY_SYSTEM_PROMPT},
        {"role": "user", "content": f"# PROBLEM\n{question}\n\nWrite a short solution plan only."},
    ]


def build_symplanner_codegen_messages(question: str, extraction: str, plan: str) -> List[Dict[str, str]]:
    user = (
        f"# PROBLEM\n{question}\n\n# EXTRACTED STATE\n{extraction}\n\n# PLAN\n{plan}\n\n"
        "Use the problem, extraction, and plan to solve the requested target. "
        "Return executable Python code only enclosed in a ```python ... ``` block."
    )
    return [
        {"role": "system", "content": SYMPLANNER_CODEGEN_SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def build_planonly_codegen_messages(question: str, plan: str) -> List[Dict[str, str]]:
    user = (
        f"# PROBLEM\n{question}\n\n# PLAN\n{plan}\n\n"
        "Use the problem and plan to solve the requested target. "
        "Return executable Python code only enclosed in a ```python ... ``` block."
    )
    return [
        {"role": "system", "content": SYMCODE_SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def build_prompt_messages(method: str, question: str) -> List[Dict[str, str]]:
    if method == "SymCode":
        return [
            {"role": "system", "content": SYMCODE_SYSTEM_PROMPT},
            {"role": "user", "content": f"# PROBLEM\n{question}\n# END PROBLEM\n\nReturn executable Python code only enclosed in a ```python ... ``` block."},
        ]
    if method == "CoT":
        return [
            {"role": "system", "content": COT_SYSTEM_PROMPT},
            {"role": "user", "content": f"Problem:\n{question}"},
        ]
    return [
        {"role": "system", "content": DIRECT_SYSTEM_PROMPT},
        {"role": "user", "content": f"Problem:\n{question}"},
    ]


def build_retry_prompt_messages(
    question: str,
    prev_code: str,
    execution_status: str = "error",
    error_tb: Optional[str] = None,
    candidate_answer: Optional[str] = None,
    verification_status: str = "fail",
    verification_feedback: Optional[str] = None,
) -> List[Dict[str, str]]:
    diagnosis = [f"Execution status: {execution_status}"]
    if error_tb:
        diagnosis.append(f"Traceback:\n{str(error_tb)[-600:]}")
    if candidate_answer is not None:
        diagnosis.append(f"Candidate answer: {str(candidate_answer)[:150]}")
    if verification_feedback:
        diagnosis.append(f"Verifier feedback: {str(verification_feedback)[:600]}")
    user = (
        f"# PROBLEM\n{question}\n\n# PREVIOUS CODE\n```python\n{prev_code}\n```\n\n"
        f"# DIAGNOSIS\n{chr(10).join(diagnosis)}\n\n"
        f"Verification status: {verification_status}. Return a corrected, complete Python program."
    )
    return [
        {"role": "system", "content": DEBUG_SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]
