"""Target-type inference and lightweight checks shared by SymCode evaluation."""

from __future__ import annotations

import re
from typing import Any

ANSWER_TYPES = {"number", "symbolic", "tuple", "set", "matrix", "text", "base_notation"}
def infer_target_spec(question: str) -> dict[str, Any]:
    """Infer the output shape from wording without attempting to solve the problem."""
    text = str(question or "").lower()
    spec: dict[str, Any] = {
        "answer_type": "number",
        "unit": None,
        "diagram_required": bool(re.search(r"\[(?:asy|asy\s*\n)|tikzpicture|begin\{picture\}", text)),
        "target_count": 1,
    }
    asks_numeric_value = bool(re.search(r"\b(?:find|what is|compute|determine)\b[^?.]*\b(?:value|sum|product|difference|minimum|maximum|smallest|largest)\b", text))
    asks_text_entity = bool(re.search(
        r"\bwho\b|\bname of\b|\bwhich\s+(?:student|person|team|city|country|runner|contestant|player)\b",
        text,
    ))
    if asks_text_entity and not re.search(r"\bfor which\b", text):
        spec["answer_type"] = "text"
    elif re.search(r"\b(even|odd|neither)\b", text) or "true or false" in text:
        spec["answer_type"] = "text"
    elif re.search(r"\bin terms of\b|\bexpress .* using\b|\bpolynomial in\b|\bfunction .* of\b", text):
        spec["answer_type"] = "symbolic"
    elif re.search(r"\b(simplify|expand|factor)\b", text) and re.search(r"\b[a-z]\b", text):
        spec["answer_type"] = "symbolic"
    elif re.search(r"\b(?:find|what is)\s+the\s+quotient\b", text) and re.search(r"\bdivided\s+by\b", text):
        spec["answer_type"] = "symbolic"
    elif re.search(
        r"\bfind\s+(?:all\s+|the\s+)?(?:values|roots|solutions|zeros)\b|\benter\s+all\b|\bwhat\s+are\s+(?:the\s+)?(?:roots|solutions|zeros)\b",
        text,
    ):
        spec["answer_type"] = "set"
    elif re.search(r"\b(matrix|determinant|eigenvalue|vector)\b|\\mathbf\{", text):
        spec["answer_type"] = "matrix"
    elif not asks_numeric_value and re.search(r"\b(polar coordinates?|ordered pair|ordered triple|ordered quadruple|coordinate pair|coordinates of|coordinates of the point|find the point|what point)\b", text):
        spec["answer_type"] = "tuple"
    elif re.search(r"\b(base|binary|octal|hexadecimal|base-\d+)\b", text) and re.search(r"\b(write|express|convert|in base)\b", text):
        spec["answer_type"] = "base_notation"
    if re.search(r"\bpercent(age)?\b|\bprobability\b", text):
        spec["unit"] = "%" if "percent" in text or "percentage" in text else None
    return spec








def target_contract_feedback(question: str, candidate_answer: Any) -> tuple[str, str] | None:
    """Return a verifier result when the candidate visibly violates the target type."""
    spec = infer_target_spec(question)
    answer = str(candidate_answer or "").strip()
    q_lower = str(question or "").lower()
    if not answer:
        return "fail", "Verification Error: empty candidate answer."
    if spec["answer_type"] == "text":
        if re.fullmatch(r"[-+]?\d+(?:\.\d+)?(?:\s*[A-Za-z]+)?", answer):
            return "fail", "Verification Error: target requires a named text entity, but candidate is numeric."
        return "unknown", f"Candidate answer is a valid text entity ('{answer}')."
    elif spec["answer_type"] == "symbolic":
        explicitly_symbolic = re.search(r"\bin terms of\b|\bexpress .* using\b|\bpolynomial in\b|\bfunction .* of\b", q_lower)
        if explicitly_symbolic and re.fullmatch(r"[-+]?\d+(?:\.\d+)?", answer):
            return "fail", "Verification Error: target must remain symbolic in the requested parameters."
    elif spec["answer_type"] == "set":
        if not (answer.startswith(("[", "{")) or "," in answer):
            return "unknown", "Verification Unknown: scalar answer is possible for a single-solution set request."
    elif spec["answer_type"] == "tuple":
        if not ((answer.startswith("(") and answer.endswith(")")) or (answer.startswith("[") and answer.endswith("]"))):
            return "fail", "Verification Error: target requires a coordinate tuple."
    elif spec["answer_type"] == "base_notation":
        if not re.search(r"[_\\]", answer):
            return "fail", "Verification Error: preserve the requested base notation in the answer."
    if spec["diagram_required"] and spec["answer_type"] == "number":
        return "unknown", "Verification Unknown: diagram-dependent target needs relation-level evidence."
    return None
