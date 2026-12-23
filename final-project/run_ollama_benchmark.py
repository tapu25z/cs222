"""Reproduce the SymCode paper's experiments through the Ollama API.

Methods: CoT, Decomposition, SymCode (paper prompt, Listing 1). Each SymCode
run records the first attempt (SymCode) and the result after the
self-debugging loop (SymCode+), as in the paper.

Results are appended to a JSONL file, one line per (problem, method), so a
run can be stopped and resumed.

Example:
    python run_ollama_benchmark.py --dataset aime25 --methods CoT SymCode \
        --api-key-file ../../apikey.txt --workers 8
"""

import argparse
import json
import os
import signal
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional

from method.extractor import check_exact_match, extract_answer_fallback, extract_python_code
from method.ollama_model import OllamaRunner, read_api_key
from method.paper_prompts import (build_debug_messages, build_geo_debug_messages, build_lean_debug_messages,
                                  build_extract_messages, build_planner_messages,
                                  build_symplanner_codegen_messages, build_planonly_messages,
                                  build_planonly_codegen_messages, build_messages)
from method.subprocess_exec import run_python
from method.lean_exec import check_lean

HERE = os.path.dirname(os.path.abspath(__file__))
DATASETS = {
    "scibench_physics": os.path.join(HERE, "data", "scibench_physics.jsonl"),
    "olympiadbench": os.path.join(HERE, "data", "olympiadbench", "OE_TO_maths_en_COMP.jsonl"),
    # 200-problem subset, random.Random(42), stratified by subject (largest remainder), original order.
    "olympiadbench200": os.path.join(HERE, "data", "olympiadbench", "OE_TO_maths_en_COMP_subset200_seed42.jsonl"),
    "aime24": os.path.join(HERE, "data", "aime", "aime24.jsonl"),
    "aime25": os.path.join(HERE, "data", "aime", "aime25.jsonl"),
    "math500": os.path.join(HERE, "data", "math500", "test_full500.jsonl"),
    # MATH-500 Geometry (41) + OlympiadBench-200 Geometry (38); original ids and metadata, "source" tag.
    "geometry79": os.path.join(HERE, "data", "geometry79.jsonl"),
}
METHODS = ["CoT", "Decomposition", "SymCode", "SymPlanner", "PlanOnly"]
# Ablations (paper Table 4): single attempt, no self-debug loop.
ABLATIONS = ["SymCode-NoVerify", "SymCode-NoSymPy"]
# Our extension: Python/SymPy computes, a Lean 4 core proof (no Mathlib) verifies, repair loop.
EXTENSIONS = ["SymCode-Lean", "SymCode-Geo"]


def load_items(name: str, num_samples: Optional[int], dataset_path: Optional[str] = None) -> List[Dict[str, Any]]:
    items = []
    with open(dataset_path or DATASETS[name], encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                items.append({"id": str(r["id"]), "question": r["problem"], "answer": r["answer"],
                              "subject": r.get("subject"), "raw": r})
    return items[:num_samples] if num_samples else items


# ---------------------------------------------------------------- grading

class _GradeTimeout(Exception):
    pass


def _alarm(signum, frame):
    raise _GradeTimeout()


def _strip_unit(pred: str, unit: Optional[str]) -> str:
    if not unit or not pred:
        return pred
    u = unit.replace("$", "").strip()
    for cand in (u, u.replace("^{\\circ}", "^\\circ"), "^\\circ", "°", "\\%", "%",
                 "\\text{" + u + "}", "\\mathrm{" + u + "}"):
        if cand and pred.rstrip().endswith(cand):
            pred = pred.rstrip()[: -len(cand)].rstrip()
    return pred


def _split_top(text: str) -> List[str]:
    """Split on commas that are not inside (), [], {}."""
    parts, depth, cur = [], 0, ""
    for ch in text.strip().rstrip("."):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append(cur.strip())
            cur = ""
        else:
            cur += ch
    parts.append(cur.strip())
    return [p for p in parts if p]


def _pred_variants(pred: str) -> List[str]:
    """The printed answer, plus a LaTeX rendering when it is SymPy/Python syntax."""
    import re
    out = [pred, re.sub(r"√\s*\(?([0-9A-Za-z]+)\)?", r"\\sqrt{\1}", pred)]
    try:
        import sympy as sp
        expr = sp.sympify(pred.replace("^", "**"), evaluate=True)
        out.append(sp.latex(expr))
    except Exception:
        pass
    return out


def _math_verify(pred: str, gts: List[str]) -> bool:
    try:
        import logging
        logging.getLogger("math_verify").setLevel(logging.ERROR)
        from math_verify import parse, verify
    except ImportError:
        return False
    for gt in gts:
        g = parse("$" + gt.replace("\\$", "").replace("$", "") + "$", parsing_timeout=None)
        if not g:
            continue
        for p in _pred_variants(pred):
            pp = parse("$" + p.replace("\\$", "").replace("$", "") + "$", parsing_timeout=None)
            if pp and verify(g, pp, timeout_seconds=None):
                return True
    return False


def grade(pred: Optional[str], item: Dict[str, Any], seconds: int = 10) -> bool:
    """Exact-match check (numeric / symbolic / set equivalence, no partial credit).

    Must run in the main thread (uses SIGALRM to bound slow SymPy simplification).
    """
    if pred is None:
        return False
    raw = item["raw"]
    pred = _strip_unit(str(pred), raw.get("unit"))
    gts = [item["answer"], item["answer"].replace("$", "").strip()]
    if raw.get("answers") and len(raw["answers"]) > 1:
        gts.append(",".join(a.strip().strip("$").strip() for a in raw["answers"]))
    old = signal.signal(signal.SIGALRM, _alarm)
    try:
        for gt in gts:
            signal.alarm(seconds)
            try:
                if check_exact_match(pred, gt):
                    return True
            except _GradeTimeout:
                pass
            finally:
                signal.alarm(0)
        # Lists of tuples like "(1,8,19), (2,7,13)": order-free match of top-level parts.
        p_parts = _split_top(pred.replace("$", ""))
        for gt in gts:
            g_parts = _split_top(gt.replace("$", ""))
            if len(p_parts) > 1 and len(p_parts) == len(g_parts):
                signal.alarm(seconds)
                try:
                    left = list(g_parts)
                    for pp in p_parts:
                        hit = next((g for g in left if check_exact_match(pp, g)), None)
                        if hit is None:
                            break
                        left.remove(hit)
                    else:
                        return True
                except _GradeTimeout:
                    pass
                finally:
                    signal.alarm(0)
        # HuggingFace math-verify (standard MATH-500 grader) on LaTeX and on SymPy-rendered output.
        signal.alarm(seconds)
        try:
            if _math_verify(pred, gts):
                return True
        except _GradeTimeout:
            pass
        finally:
            signal.alarm(0)
        tol = raw.get("error")
        if tol:
            try:
                if abs(float(pred) - float(item["answer"].strip("$"))) <= float(tol):
                    return True
            except ValueError:
                pass
        # SciBench's official textbook score accepts predictions within 5% relative error.
        rel_tol = raw.get("relative_tolerance")
        if rel_tol is not None:
            try:
                gt_value = float(item["answer"].strip("$"))
                pred_value = float(pred)
                if abs(pred_value - gt_value) <= abs(gt_value) * float(rel_tol):
                    return True
            except (ValueError, TypeError):
                pass
        return False
    finally:
        signal.signal(signal.SIGALRM, old)


# ---------------------------------------------------------------- methods

def run_prose(method: str, item: Dict[str, Any], llm: OllamaRunner) -> Dict[str, Any]:
    out = llm.chat(build_messages(method, item))
    return {
        "predicted": extract_answer_fallback(out["content"]),
        "output_tokens": out["eval_count"],
        "content_chars": len(out["content"]),
        "thinking_chars": len(out["thinking"]),
        "done_reason": out["done_reason"],
        "raw_output": out["content"],
        "calls": 1,
    }


def run_symcode(item: Dict[str, Any], llm: OllamaRunner, max_retries: int, timeout: int,
                method: str = "SymCode", initial_messages=None) -> Dict[str, Any]:
    messages = initial_messages or build_messages(method, item)
    attempts = []
    tokens = content_chars = thinking_chars = 0
    for attempt in range(max_retries + 1):
        out = llm.chat(messages)
        tokens += out["eval_count"]
        content_chars += len(out["content"])
        thinking_chars += len(out["thinking"])
        code = extract_python_code(out["content"])
        res = run_python(code, timeout=timeout)
        attempts.append({
            "attempt": attempt + 1,
            "output_tokens": out["eval_count"],
            "done_reason": out["done_reason"],
            "raw_output": out["content"],
            "code": code,
            "exec_status": res["status"],
            "stdout": res["stdout"],
            "stderr": res["stderr"],
            "answer": res["answer"],
            "uses_sympy": bool(code) and "sympy" in code,
            "uses_assert": bool(code) and "assert " in code,
        })
        if res["status"] == "success":
            break
        error = res["stderr"] or res["status"]
        messages = build_debug_messages(messages, out["content"], error)
    first = attempts[0]
    final = attempts[-1]
    # If every attempt failed, fall back to the last printed answer, if any.
    final_pred = final["answer"]
    if final_pred is None:
        for a in reversed(attempts):
            if a["answer"] is not None:
                final_pred = a["answer"]
                break
    return {
        "first_predicted": first["answer"],
        "first_exec_status": first["exec_status"],
        "first_output_tokens": first["output_tokens"],
        "predicted": final_pred,
        "exec_status": final["exec_status"],
        "debug_activated": len(attempts) > 1,
        "calls": len(attempts),
        "output_tokens": tokens,
        "content_chars": content_chars,
        "thinking_chars": thinking_chars,
        "uses_sympy": first["uses_sympy"],
        "uses_assert": first["uses_assert"],
        "attempts": attempts,
    }


def run_symplanner(item: Dict[str, Any], llm: OllamaRunner, max_retries: int, timeout: int) -> Dict[str, Any]:
    """Extract the problem state and plan before using the SymCode execution loop."""
    extraction_out = llm.chat(build_extract_messages(item))
    plan_out = llm.chat(build_planner_messages(item, extraction_out["content"]))
    code_messages = build_symplanner_codegen_messages(item, extraction_out["content"], plan_out["content"])
    result = run_symcode(item, llm, max_retries, timeout, method="SymPlanner", initial_messages=code_messages)
    result["extraction_note"] = extraction_out["content"]
    result["planner_note"] = plan_out["content"]
    result["symplanner_context"] = {"extraction": extraction_out["content"], "plan": plan_out["content"]}
    result["output_tokens"] += extraction_out["eval_count"] + plan_out["eval_count"]
    result["calls"] += 2
    result["stage_output_tokens"] = {
        "extract": extraction_out["eval_count"], "plan": plan_out["eval_count"]
    }
    return result


def run_planonly(item: Dict[str, Any], llm: OllamaRunner, max_retries: int, timeout: int) -> Dict[str, Any]:
    """Plan from the original problem, then use the SymCode execution loop."""
    plan_out = llm.chat(build_planonly_messages(item))
    code_messages = build_planonly_codegen_messages(item, plan_out["content"])
    result = run_symcode(item, llm, max_retries, timeout, method="PlanOnly", initial_messages=code_messages)
    result["planner_note"] = plan_out["content"]
    result["planonly_context"] = {"plan": plan_out["content"]}
    result["output_tokens"] += plan_out["eval_count"]
    result["calls"] += 1
    result["stage_output_tokens"] = {"plan": plan_out["eval_count"]}
    return result


def _fenced_blocks(text: str, langs) -> List[str]:
    import re
    pat = r"```[ \t]*(" + "|".join(langs) + r")[ \t]*\n(.*?)```"
    return [m.group(2).strip() for m in re.finditer(pat, text or "", flags=re.DOTALL | re.IGNORECASE)]


def split_python_lean(text: str):
    """The last ```python block and the last ```lean block (lean4 also accepted)."""
    py = _fenced_blocks(text, ["python", "py"])
    lean = _fenced_blocks(text, ["lean4", "lean"])
    return (py[-1] if py else ""), (lean[-1] if lean else "")


def run_symcode_lean(item: Dict[str, Any], llm: OllamaRunner, max_retries: int, timeout: int,
                     lean_timeout: int = 180) -> Dict[str, Any]:
    """SymCode-Lean: run Python; if it fails, debug; else check the Lean proof; if not
    verified, debug (telling the model the answer may be wrong). Stop when both pass."""
    messages = build_messages("SymCode-Lean", item)
    attempts = []
    tokens = content_chars = thinking_chars = 0
    for attempt in range(max_retries + 1):
        out = llm.chat(messages)
        tokens += out["eval_count"]
        content_chars += len(out["content"])
        thinking_chars += len(out["thinking"])
        code, lean_code = split_python_lean(out["content"])
        res = run_python(code, timeout=timeout) if code else {
            "status": "error", "stdout": "", "stderr": "No ```python code block found in the response.",
            "answer": None}
        lean = {"status": "skipped", "stderr": ""}
        if res["status"] == "success":
            lean = check_lean(lean_code, timeout=lean_timeout)
        attempts.append({
            "attempt": attempt + 1,
            "output_tokens": out["eval_count"],
            "done_reason": out["done_reason"],
            "raw_output": out["content"],
            "code": code,
            "lean_code": lean_code,
            "exec_status": res["status"],
            "stdout": res["stdout"],
            "stderr": res["stderr"],
            "answer": res["answer"],
            "lean_status": lean["status"],
            "lean_stderr": (lean["stderr"] or "")[-2000:],
        })
        if res["status"] == "success" and lean["status"] == "verified":
            break
        if res["status"] != "success":
            messages = build_lean_debug_messages(messages, out["content"], res["stderr"] or res["status"],
                                                 lean_failed=False)
        else:
            messages = build_lean_debug_messages(messages, out["content"], lean["stderr"] or lean["status"],
                                                 lean_failed=True, answer=res["answer"])
    first, final = attempts[0], attempts[-1]
    # Final answer: the last attempt whose Python ran and printed an answer.
    final_pred = None
    for a in reversed(attempts):
        if a["exec_status"] == "success" and a["answer"] is not None:
            final_pred = a["answer"]
            break
    if final_pred is None:
        for a in reversed(attempts):
            if a["answer"] is not None:
                final_pred = a["answer"]
                break
    return {
        "first_predicted": first["answer"],
        "first_exec_status": first["exec_status"],
        "first_lean_status": first["lean_status"],
        "first_output_tokens": first["output_tokens"],
        "predicted": final_pred,
        "exec_status": final["exec_status"],
        "lean_status": final["lean_status"],
        "lean_verified": final["lean_status"] == "verified",
        "lean_rounds": sum(a["lean_status"] not in ("skipped",) for a in attempts),
        "debug_activated": len(attempts) > 1,
        "calls": len(attempts),
        "output_tokens": tokens,
        "content_chars": content_chars,
        "thinking_chars": thinking_chars,
        "attempts": attempts,
    }


def run_symcode_geo(item: Dict[str, Any], llm: OllamaRunner, max_retries: int, timeout: int) -> Dict[str, Any]:
    """SymCode-Geo: geometry -> coordinates, every given checked in code; SymCode+ repair loop."""
    import re
    messages = build_messages("SymCode-Geo", item)
    attempts = []
    tokens = content_chars = thinking_chars = 0
    for attempt in range(max_retries + 1):
        out = llm.chat(messages)
        tokens += out["eval_count"]
        content_chars += len(out["content"])
        thinking_chars += len(out["thinking"])
        code = extract_python_code(out["content"])
        res = run_python(code, timeout=timeout)
        m_ok = re.search(r"GIVENS_OK\s+(\d+)", res["stdout"] or "")
        m_fail = re.search(r"GIVEN\s+(\d+)\s+failed:\s*([^\n]*)", res["stderr"] or "")
        attempts.append({
            "attempt": attempt + 1,
            "output_tokens": out["eval_count"],
            "done_reason": out["done_reason"],
            "raw_output": out["content"],
            "code": code,
            "exec_status": res["status"],
            "stdout": res["stdout"],
            "stderr": res["stderr"],
            "answer": res["answer"],
            "givens_ok": int(m_ok.group(1)) if m_ok else None,
            "given_failed": int(m_fail.group(1)) if m_fail else None,
            "given_failed_desc": m_fail.group(2)[:200] if m_fail else None,
        })
        if res["status"] == "success":
            break
        messages = build_geo_debug_messages(messages, out["content"], res["stderr"] or res["status"])
    first, final = attempts[0], attempts[-1]
    final_pred = final["answer"]
    if final_pred is None:
        for a in reversed(attempts):
            if a["answer"] is not None:
                final_pred = a["answer"]
                break
    return {
        "first_predicted": first["answer"],
        "first_exec_status": first["exec_status"],
        "first_output_tokens": first["output_tokens"],
        "first_given_failed": first["given_failed"],
        "predicted": final_pred,
        "exec_status": final["exec_status"],
        "givens_listed": final["givens_ok"],
        "givens_checked": final["givens_ok"] is not None,
        "any_given_failed": any(a["given_failed"] is not None for a in attempts),
        "debug_activated": len(attempts) > 1,
        "calls": len(attempts),
        "output_tokens": tokens,
        "content_chars": content_chars,
        "thinking_chars": thinking_chars,
        "attempts": attempts,
    }


# ---------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    p.add_argument("--dataset-path", default=None,
                   help="Optional JSONL override with id, problem, and answer fields.")
    p.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS + ABLATIONS + EXTENSIONS)
    p.add_argument("--model", default="gpt-oss:20b")
    p.add_argument("--host", default="https://ollama.com")
    p.add_argument("--api-key-file", default=os.path.join(HERE, "..", "..", "apikey.txt"))
    p.add_argument("--think", default="high", help="Reasoning mode: low|medium|high|true|false|none")
    p.add_argument("--temperature", type=float, default=None, help="Default: the model's Ollama default")
    p.add_argument("--max-new-tokens", type=int, default=32768)
    p.add_argument("--max-retries", type=int, default=2, help="SymCode+ debug iterations")
    p.add_argument("--timeout", type=int, default=30, help="Code execution timeout (s)")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--num-samples", type=int, default=None)
    p.add_argument("--output-file", default=None)
    p.add_argument("--summary-file", default=None,
                   help="Optional live Markdown accuracy summary for CoT, Decomposition, and code methods")
    args = p.parse_args()

    api_key = read_api_key(args.api_key_file)
    if args.host.startswith("https://ollama.com") and not api_key:
        sys.exit("No API key: set OLLAMA_API_KEY or pass --api-key-file.")
    think_arg = args.think.lower()
    if think_arg == "none":
        think_val = None
    elif think_arg == "true":
        think_val = True
    elif think_arg == "false":
        think_val = False
    else:
        think_val = args.think
    llm = OllamaRunner(model_id=args.model, host=args.host, api_key=api_key,
                       think=think_val,
                       temperature=args.temperature, max_new_tokens=args.max_new_tokens)

    out_path = args.output_file or os.path.join(HERE, "results", f"{args.dataset}_{args.model.replace(':', '-')}.jsonl")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    done = set()
    existing_rows = []
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    existing_rows.append(r)
                    done.add((r["id"], r["method"]))

    items = load_items(args.dataset, args.num_samples, args.dataset_path)
    tasks = [(it, m) for it in items for m in args.methods if (it["id"], m) not in done]
    print(f"[INFO] {args.dataset}: {len(items)} problems, {len(tasks)} tasks to run "
          f"({len(done)} already done) -> {out_path}", flush=True)

    config = {"model": args.model, "think": args.think, "temperature": args.temperature,
              "max_new_tokens": args.max_new_tokens, "max_retries": args.max_retries,
              "exec_timeout": args.timeout}

    def work(item, method):
        t0 = time.time()
        if method == "SymCode":
            rec = run_symcode(item, llm, args.max_retries, args.timeout)
        elif method == "SymPlanner":
            rec = run_symplanner(item, llm, args.max_retries, args.timeout)
        elif method == "PlanOnly":
            rec = run_planonly(item, llm, args.max_retries, args.timeout)
        elif method in ABLATIONS:
            rec = run_symcode(item, llm, 0, args.timeout, method=method)
        elif method == "SymCode-Lean":
            rec = run_symcode_lean(item, llm, args.max_retries, args.timeout)
        elif method == "SymCode-Geo":
            rec = run_symcode_geo(item, llm, args.max_retries, args.timeout)
        else:
            rec = run_prose(method, item, llm)
        rec["seconds"] = round(time.time() - t0, 1)
        return item, method, rec

    # Seed live accuracy counters from completed rows so resumed runs display
    # totals for the whole shared output file, not only tasks from this process.
    stats: Dict[str, List[int]] = {}
    for r in existing_rows:
        method = r.get("method")
        if method == "SymCode":
            if "first_is_correct" in r:
                stats.setdefault("SymCode", []).append(int(bool(r["first_is_correct"])))
            if "is_correct" in r:
                stats.setdefault("SymCode+", []).append(int(bool(r["is_correct"])))
        elif method in ("CoT", "Decomposition", "SymPlanner", "PlanOnly") and "is_correct" in r:
            stats.setdefault(method, []).append(int(bool(r["is_correct"])))

    def write_accuracy_summary():
        if not args.summary_file:
            return
        summary_path = args.summary_file
        os.makedirs(os.path.dirname(os.path.abspath(summary_path)), exist_ok=True)
        labels = ("CoT", "Decomposition", "SymCode", "SymCode+", "SymPlanner", "PlanOnly")
        lines = []
        for label in labels:
            values = stats.get(label, [])
            lines.append(f"- {label}: **{sum(values)}/{len(values)} đúng**")
        tmp_path = summary_path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as summary:
            summary.write("\n".join(lines) + "\n")
        os.replace(tmp_path, summary_path)

    write_accuracy_summary()
    start = time.time()
    n_done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool, open(out_path, "a", encoding="utf-8") as fout:
        futures = [pool.submit(work, it, m) for it, m in tasks]
        for fut in as_completed(futures):
            try:
                item, method, rec = fut.result()
            except Exception as exc:  # leave it for the next resume
                print(f"[ERROR] task failed: {exc}", flush=True)
                continue
            rec["is_correct"] = grade(rec["predicted"], item)
            if method in ("SymCode", "SymPlanner", "PlanOnly", "SymCode-Lean", "SymCode-Geo"):
                rec["first_is_correct"] = grade(rec["first_predicted"], item)
            row = {"dataset": args.dataset, "id": item["id"], "method": method,
                   "subject": item.get("subject"), "ground_truth": item["answer"],
                   "config": config, **rec}
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            fout.flush()
            n_done += 1
            key = "SymCode+" if method == "SymCode" else method
            stats.setdefault(key, []).append(int(rec["is_correct"]))
            if method == "SymCode":
                stats.setdefault("SymCode", []).append(int(rec["first_is_correct"]))
            if method == "SymCode-Geo":
                stats.setdefault("SymCode-Geo-1st", []).append(int(rec["first_is_correct"]))
            if method == "SymCode-Lean":
                stats.setdefault("SymCode-Lean-1st", []).append(int(rec["first_is_correct"]))
                stats.setdefault("Lean-verified", []).append(int(rec["lean_verified"]))
            write_accuracy_summary()
            el = time.time() - start
            acc = " | ".join(
                f"{k} {sum(v)}/{len(v)} ({100*sum(v)/len(v):.1f}%)"
                for k, v in sorted(stats.items()) if v
            )
            if n_done:
                eta_seconds = max(0.0, (len(tasks) - n_done) * el / n_done)
                eta_minutes = int(eta_seconds // 60)
                eta = f"{eta_minutes // 60}h{eta_minutes % 60:02d}m"
            else:
                eta = "estimating"
            print(f"[{n_done}/{len(tasks)} {el/60:.1f}m] {method} id={item['id']} "
                  f"answer={str(rec['predicted'])[:40]!r} / GT={item['answer'][:30]!r} "
                  f"{'OK' if rec['is_correct'] else 'X'} || {acc} || ETA {eta}", flush=True)
    print("[DONE]", flush=True)


if __name__ == "__main__":
    main()
