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
