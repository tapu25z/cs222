"""Offline test of the SymCode-Lean pipeline (no API calls): a fake model replays canned replies."""
import json
import time

import run_ollama_benchmark as rb

ITEM = {"id": "t1", "question": "Find the positive integer n with n^2 = 49.", "answer": "7",
        "subject": None, "raw": {}}

PY_OK = '```python\nimport sympy as sp\nn = sp.symbols("n", positive=True, integer=True)\nsol = sp.solve(n**2 - 49, n)\nprint(r"\\boxed{}".format(sol[0]))\n```'
PY_BAD = '```python\nimport sympy as sp\nprint(undefined_name)\n```'
LEAN_OK = '```lean\ntheorem ans_sq : (7 : Nat) ^ 2 = 49 := by decide\n\ntheorem ans_unique : ((List.range 100).filter (fun n => n ^ 2 = 49)) = [7] := by decide\n\ntheorem ans_mod : 7 % 3 = 1 ∧ (7 : Int) - 10 = -3 := by omega\n```'
LEAN_BAD = '```lean\ntheorem ans_sq : (7 : Nat) ^ 2 = 50 := by decide\n```'
LEAN_SORRY = '```lean\ntheorem ans_sq : (7 : Nat) ^ 2 = 49 := by sorry\n```'
LEAN_MATHLIB = '```lean\nimport Mathlib\n\ntheorem ans_sq : (7 : ℕ) ^ 2 = 49 := by norm_num\n```'


class FakeLLM:
    def __init__(self, replies):
        self.replies = list(replies)
        self.seen = []

    def chat(self, messages):
        self.seen.append(messages)
        c = self.replies.pop(0)
        return {"content": c, "thinking": "", "eval_count": len(c) // 4, "done_reason": "stop"}


def case(name, replies, expect):
    llm = FakeLLM(replies)
    t0 = time.time()
    rec = rb.run_symcode_lean(ITEM, llm, max_retries=2, timeout=30)
    rec["is_correct"] = rb.grade(rec["predicted"], ITEM)
    rec["first_is_correct"] = rb.grade(rec["first_predicted"], ITEM)
    got = {k: rec[k] for k in expect}
    status = "PASS" if got == expect else "FAIL"
    print(f"[{status}] {name} ({time.time() - t0:.1f}s): " + json.dumps(got))
    print("   attempts:", [(a["exec_status"], a["lean_status"]) for a in rec["attempts"]])
    if len(llm.seen) > 1:
        print("   last repair prompt:", llm.seen[-1][-1]["content"][:160].replace("\n", " "), "...")
    if status == "FAIL":
        print("   lean_stderr:", rec["attempts"][-1]["lean_stderr"][:500])
    return status == "PASS"


ok = True
ok &= case("python+lean correct", [PY_OK + "\n\n" + LEAN_OK],
           {"predicted": "7", "is_correct": True, "lean_verified": True, "calls": 1, "debug_activated": False})
ok &= case("lean error then fixed", [PY_OK + "\n" + LEAN_BAD, PY_OK + "\n" + LEAN_OK],
           {"predicted": "7", "is_correct": True, "lean_verified": True, "calls": 2, "first_lean_status": "error"})
ok &= case("sorry rejected x3", [PY_OK + "\n" + LEAN_SORRY] * 3,
           {"predicted": "7", "lean_verified": False, "calls": 3, "lean_status": "rejected"})
ok &= case("python crash then ok", [PY_BAD + "\n" + LEAN_OK, PY_OK + "\n" + LEAN_OK],
           {"predicted": "7", "first_predicted": None, "first_is_correct": False, "is_correct": True,
            "first_exec_status": "error", "lean_verified": True, "calls": 2})
ok &= case("import Mathlib rejected x3", [PY_OK + "\n" + LEAN_MATHLIB] * 3,
           {"predicted": "7", "lean_verified": False, "calls": 3, "lean_status": "rejected"})
ok &= case("no lean block", [PY_OK] * 3,
           {"predicted": "7", "lean_verified": False, "calls": 3, "lean_status": "error"})
print("ALL PASS" if ok else "SOME FAILED")
