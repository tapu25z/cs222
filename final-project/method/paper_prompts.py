"""Prompts that follow the SymCode paper (arXiv:2510.25975) as closely as possible.

SYMCODE_PAPER_PROMPT is Listing 1 of the paper, verbatim. Note that the
paper's ``print(r"\\boxed{}".format(final_answer))`` drops the braces
(it prints ``\\boxed5``); the answer extractor accepts that form too.
"""

from typing import Dict, List, Optional

SYMCODE_PAPER_PROMPT = r"""You are an expert mathematical reasoner. Your output must be ONLY a single Python code block fenced as ```python ... ``` with no prose before or after.

Inside that single Python script:
1. Import SymPy with `import sympy as sp`
2. Add explicit step-by-step reasoning as comments throughout your code
3. Document the problem setup:
   - Clearly identify variables, constraints, and goals in comments
   - Define symbols with appropriate assumptions (e.g., sp.symbols('x', positive=True, integer=True))
4. Include intermediate reasoning steps:
   - Each step should have a comment explaining the mathematical reasoning
   - Use meaningful variable names that reflect their purpose
   - Show the algebraic manipulations clearly
5. For verification:
   - Substitute solutions back into original equations
   - Check domain constraints (e.g., integer solutions, positive values)
   - Filter invalid solutions
6. Print ONLY the final answer in LaTeX boxed form:
   print(r"\boxed{}".format(final_answer))
# PROBLEM
{problem_text}
# END PROBLEM"""

# ---- Ablations (paper Sec. 5.6, Table 4), each removes one more component.
# "No Self-Debug" is plain SymCode (first attempt only).
# "No Verification": Listing 1 without step 5 and with no assertions/checks.
SYMCODE_NOVERIFY_PROMPT = r"""You are an expert mathematical reasoner. Your output must be ONLY a single Python code block fenced as ```python ... ``` with no prose before or after.

Inside that single Python script:
1. Import SymPy with `import sympy as sp`
2. Add explicit step-by-step reasoning as comments throughout your code
3. Document the problem setup:
   - Clearly identify variables, constraints, and goals in comments
   - Define symbols with appropriate assumptions (e.g., sp.symbols('x', positive=True, integer=True))
4. Include intermediate reasoning steps:
   - Each step should have a comment explaining the mathematical reasoning
   - Use meaningful variable names that reflect their purpose
   - Show the algebraic manipulations clearly
5. Do NOT add any verification: no assert statements, no substituting solutions back, no checks or filtering of candidate solutions. Compute the answer directly.
6. Print ONLY the final answer in LaTeX boxed form:
   print(r"\boxed{}".format(final_answer))
# PROBLEM
{problem_text}
# END PROBLEM"""

# "No SymPy (Numeric Python)": also drop SymPy, standard numeric libraries only.
SYMCODE_NOSYMPY_PROMPT = r"""You are an expert mathematical reasoner. Your output must be ONLY a single Python code block fenced as ```python ... ``` with no prose before or after.

Inside that single Python script:
1. Do NOT use SymPy or any other symbolic algebra library. Use only standard numerical Python: the built-in `math`, `fractions`, `itertools`, `functools` modules and `numpy`.
2. Add explicit step-by-step reasoning as comments throughout your code
3. Document the problem setup:
   - Clearly identify variables, constraints, and goals in comments
4. Include intermediate reasoning steps:
   - Each step should have a comment explaining the mathematical reasoning
   - Use meaningful variable names that reflect their purpose
   - Show the computations clearly
5. Do NOT add any verification: no assert statements, no substituting solutions back, no checks or filtering of candidate solutions. Compute the answer directly.
6. Print ONLY the final answer in LaTeX boxed form:
   print(r"\boxed{}".format(final_answer))
# PROBLEM
{problem_text}
# END PROBLEM"""

ABLATION_PROMPTS = {
    "SymCode-NoVerify": SYMCODE_NOVERIFY_PROMPT,
    "SymCode-NoSymPy": SYMCODE_NOSYMPY_PROMPT,
}

# ---- SymCode-Lean (our extension, not in the paper): Python/SymPy computes the
# answer; the verification step (Listing 1, step 5) moves to a Lean 4
# core proof (no Mathlib) about the concrete answer, checked by the Lean kernel.
SYMCODE_LEAN_PROMPT = r"""You are an expert mathematical reasoner. Your output must be ONLY two fenced code blocks, in this order, with no prose before, between or after them: first a Python block fenced as ```python ... ```, then a Lean 4 block fenced as ```lean ... ```.

Inside the Python script:
1. Import SymPy with `import sympy as sp`
2. Add explicit step-by-step reasoning as comments throughout your code
3. Document the problem setup:
   - Clearly identify variables, constraints, and goals in comments
   - Define symbols with appropriate assumptions (e.g., sp.symbols('x', positive=True, integer=True))
4. Include intermediate reasoning steps:
   - Each step should have a comment explaining the mathematical reasoning
   - Use meaningful variable names that reflect their purpose
   - Show the algebraic manipulations clearly
5. Do NOT put verification in Python (no assert statements, no substituting back). Verification is done in Lean.
6. Print ONLY the final answer in LaTeX boxed form:
   print(r"\boxed{}".format(final_answer))

Inside the Lean 4 file (verification). Only Lean 4 core is available: there is NO Mathlib and no other library, so the file must contain no `import` line.
1. Plug in the concrete final answer value computed by the Python script, and state as `theorem`s (use `theorem`, not `lemma`) the key properties that make it the answer, using only `Nat`, `Int` (and `Rat` if needed) with concrete numbers: e.g. it satisfies the constraints of the problem, divisibility or modular conditions (`%`, `∣`), the defining equation evaluated at the concrete numbers found in Python, bounds, or small finite counts and searches checked by `decide` (e.g. `((List.range 1000).filter (fun n => ...)).length = k`).
2. Real numbers, square roots, `Finset`, `norm_num`, `linarith`, `nlinarith`, `ring`, `field_simp` and `positivity` are NOT available. Prove every theorem completely with core tactics only: `decide`, `omega`, `simp`, `rfl`, `constructor`, `intro`, `exact`, `cases`, `induction`.
3. Never use `sorry`, `admit`, `axiom`, `native_decide`, or `set_option maxHeartbeats 0`.
# PROBLEM
{problem_text}
# END PROBLEM"""

SYMCODE_LEAN_DEBUG_PYTHON = """The Python script failed. Debug it based on the provided error message.

# ERROR MESSAGE
{error}

Return ONLY the corrected, complete Python script in a ```python ... ``` block followed by the matching Lean 4 core verification file (no imports) in a ```lean ... ``` block, following all the original instructions."""

SYMCODE_LEAN_DEBUG_LEAN = """The Python script printed the answer {answer}, but the Lean 4 verification failed. Either the Lean proof is wrong, or the answer itself is wrong: reconsider the mathematics and the answer, not only the Lean syntax.

# LEAN ERROR MESSAGE
{error}

Return ONLY the corrected, complete Python script in a ```python ... ``` block followed by the corrected Lean 4 core verification file (no imports, no Mathlib) in a ```lean ... ``` block, following all the original instructions."""


# ---- SymCode-Geo (our extension, not in the paper): geometry -> numbers. The
# model must list every given condition, place the figure in coordinates, and
# verify each given numerically in code before computing the answer.
SYMCODE_GEO_PROMPT = r"""You are an expert mathematical reasoner. Your output must be ONLY a single Python code block fenced as ```python ... ``` with no prose before or after.

Solve the problem by turning the geometry into numbers (analytic geometry). Inside that single Python script:
1. Import SymPy with `import sympy as sp`. Add step-by-step reasoning as comments.
2. List EVERY given condition of the problem, in order, as a list `GIVENS` of `(description, check_fn)` pairs, where `description` is a short string quoting the condition and `check_fn` is a function with no arguments that returns the signed numerical error of that condition (0 when it holds), computed from the solved coordinates.
3. Place the figure in coordinates with simple WLOG choices (e.g. one point at the origin, one side on the x-axis; complex numbers or vectors are allowed). Use SymPy symbols for unknown coordinates or lengths and solve for them from the givens.
4. Define `check_givens()` that evaluates every `check_fn` numerically (`sp.N(..., 30)`) and, for the first one whose absolute value exceeds 1e-9, raises `AssertionError(f"GIVEN {k} failed: {description}")` (k counts from 1). Call `check_givens()` BEFORE computing the answer, then print exactly `print(f"GIVENS_OK {len(GIVENS)}")`.
5. If the figure is not fully determined by the givens but the answer is claimed to be constant, compute the answer on 2 different valid configurations and assert they agree.
6. Compute the requested quantity, simplify it exactly (use `sp.nsimplify` on a high-precision value if needed), and print ONLY the final answer in LaTeX boxed form as the last line:
   print(r"\boxed{}".format(final_answer))
# PROBLEM
{problem_text}
# END PROBLEM"""

SYMCODE_GEO_DEBUG_PROMPT = """The script failed. If a GIVEN check failed, the coordinate setup does not satisfy that condition of the problem: fix how the figure is placed or solved (do not delete or weaken the check). Otherwise fix the error.

# ERROR MESSAGE
{error}

Return ONLY the corrected, complete Python script in a single ```python ... ``` block, following all the original instructions."""


SYMCODE_DEBUG_PROMPT = """Debug the following code based on the provided error message.

# ERROR MESSAGE
{error}

Return ONLY the corrected, complete Python script in a single ```python ... ``` block, following all the original instructions."""

COT_PROMPT = """You are an expert mathematician. Solve the following math problem. Let's think step by step, with clear and rigorous logical reasoning.
At the end of your reasoning, write your final answer strictly formatted in \\boxed{{answer}}.

Problem:
{problem_text}"""

DECOMPOSITION_PROMPT = """You are an expert mathematician. Solve the following math problem by decomposition:
1. Break the problem into a list of smaller, simpler sub-problems.
2. Solve the sub-problems one at a time, in order, using the results of earlier sub-problems.
3. Combine the sub-problem results into the solution of the original problem.
At the end, write your final answer strictly formatted in \\boxed{{answer}}.

Problem:
{problem_text}"""


def answer_format_note(item: Dict) -> str:
    """Answer-format hints, shared by every method (OlympiadBench metadata)."""
    notes = []
    raw = item.get("raw") or item
    if raw.get("is_multiple_answer"):
        notes.append("The problem has multiple answers; put all of them in the box, separated by commas.")
    if raw.get("unit"):
        notes.append(f"The unit of the answer is {raw['unit']}; do not include the unit in the box.")
    if raw.get("subject") == "Physics":
        notes.append("This is a physics problem. Use the relevant physical laws and keep units consistent; put only the numerical value in the final box.")
    if raw.get("answer_type") == "Interval":
        notes.append("The answer is an interval; write it in interval notation.")
    return ("\n\n" + " ".join(notes)) if notes else ""


def problem_text(item: Dict) -> str:
    return item["question"] + answer_format_note(item)


def build_messages(method: str, item: Dict) -> List[Dict[str, str]]:
    text = problem_text(item)
    if method == "SymCode":
        content = SYMCODE_PAPER_PROMPT.replace("{problem_text}", text)
    elif method == "SymCode-Lean":
        content = SYMCODE_LEAN_PROMPT.replace("{problem_text}", text)
    elif method == "SymCode-Geo":
        content = SYMCODE_GEO_PROMPT.replace("{problem_text}", text)
    elif method == "SymPlanner":
        content = SYMCODE_PAPER_PROMPT.replace("{problem_text}", text)
    elif method in ABLATION_PROMPTS:
        content = ABLATION_PROMPTS[method].replace("{problem_text}", text)
    elif method == "CoT":
        content = COT_PROMPT.format(problem_text=text)
    elif method == "Decomposition":
        content = DECOMPOSITION_PROMPT.format(problem_text=text)
    else:
        raise ValueError(method)
    return [{"role": "user", "content": content}]


def build_extract_messages(item: Dict) -> List[Dict[str, str]]:
    from .prompts import build_extract_messages as build
    return build(problem_text(item))


def build_planner_messages(item: Dict, extraction: str) -> List[Dict[str, str]]:
    from .prompts import build_planner_messages as build
    return build(problem_text(item), extraction)


def build_symplanner_codegen_messages(item: Dict, extraction: str, plan: str) -> List[Dict[str, str]]:
    from .prompts import build_symplanner_codegen_messages as build
    return build(problem_text(item), extraction, plan)


def build_planonly_messages(item: Dict) -> List[Dict[str, str]]:
    from .prompts import build_planonly_messages as build
    return build(problem_text(item))


def build_planonly_codegen_messages(item: Dict, plan: str) -> List[Dict[str, str]]:
    from .prompts import build_planonly_codegen_messages as build
    return build(problem_text(item), plan)


def build_debug_messages(history: List[Dict[str, str]], prev_output: str, error: str) -> List[Dict[str, str]]:
    """Append the failed script and its error to the conversation (SymCode+)."""
    return history + [
        {"role": "assistant", "content": prev_output},
        {"role": "user", "content": SYMCODE_DEBUG_PROMPT.format(error=str(error)[-2000:])},
    ]


def build_lean_debug_messages(history: List[Dict[str, str]], prev_output: str, error: str,
                              lean_failed: bool, answer: Optional[str] = None) -> List[Dict[str, str]]:
    """SymCode-Lean repair turn: the Python error, or the Lean error for the printed answer."""
    if lean_failed:
        msg = SYMCODE_LEAN_DEBUG_LEAN.format(answer=answer, error=str(error)[-2000:])
    else:
        msg = SYMCODE_LEAN_DEBUG_PYTHON.format(error=str(error)[-2000:])
    return history + [{"role": "assistant", "content": prev_output}, {"role": "user", "content": msg}]


def build_geo_debug_messages(history: List[Dict[str, str]], prev_output: str, error: str) -> List[Dict[str, str]]:
    """SymCode-Geo repair turn."""
    return history + [
        {"role": "assistant", "content": prev_output},
        {"role": "user", "content": SYMCODE_GEO_DEBUG_PROMPT.format(error=str(error)[-2000:])},
    ]
