"""Check a Lean 4 *core* proof file (no Mathlib, no imports) with the toolchain pinned in ``lean_env/``.

Used by the SymCode-Lean method: Python computes the answer, Lean proves the
properties that make it the answer. Mathlib is not used: this machine does not
have enough RAM to load it. Only one Lean process runs at a time.
"""

import os
import re
import shutil
import signal
import subprocess
import tempfile
import threading
from typing import Any, Dict, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
LEAN_ENV = os.path.join(os.path.dirname(HERE), "lean_env")
_LOCK = threading.Lock()

# Proof escapes that would make "verified" meaningless.
_FORBIDDEN = [
    (re.compile(r"\bsorry\b"), "sorry"),
    (re.compile(r"\badmit\b"), "admit"),
    (re.compile(r"(^|\s)axiom\s"), "axiom"),
    (re.compile(r"\bnative_decide\b"), "native_decide"),
    (re.compile(r"maxHeartbeats\s+0\b"), "set_option maxHeartbeats 0"),
    (re.compile(r"\bunsafe\b"), "unsafe"),
    (re.compile(r"@\[\s*implemented_by"), "implemented_by"),
    (re.compile(r"\bdebug\.skipKernelTC\b"), "debug.skipKernelTC"),
    (re.compile(r"^\s*import\s", re.M), "import (only Lean core is available, no Mathlib or other imports)"),
]


def _strip_comments(code: str) -> str:
    code = re.sub(r"/-.*?-/", " ", code, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", " ", code)


def _lean() -> Optional[str]:
    p = os.path.expanduser("~/.elan/bin/lean")
    return p if os.path.exists(p) else shutil.which("lean")


def check_lean(code: str, timeout: int = 120) -> Dict[str, Any]:
    """Return {status: verified|error|timeout|rejected, stderr}."""
    if not code or not code.strip():
        return {"status": "error", "stderr": "No Lean code block found in the response."}
    body = _strip_comments(code)
    bad = [name for pat, name in _FORBIDDEN if pat.search(body)]
    if bad:
        return {"status": "rejected",
                "stderr": f"Rejected: the proof uses {', '.join(bad)}, which is not allowed. "
                          "Give a complete proof without it."}
    if not re.search(r"\b(theorem|lemma|example)\b", body):
        return {"status": "rejected",
                "stderr": "Rejected: the Lean file contains no theorem, lemma or example to check."}
    lean = _lean()
    if lean is None:
        return {"status": "error", "stderr": "lean not found (Lean is not installed)."}
    tmpdir = os.path.join(LEAN_ENV, "tmp")
    os.makedirs(tmpdir, exist_ok=True)
    with _LOCK:
        fd, path = tempfile.mkstemp(prefix="check_", suffix=".lean", dir=tmpdir)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(code)
            proc = subprocess.Popen([lean, path], cwd=LEAN_ENV,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                    start_new_session=True)
            try:
                out, _ = proc.communicate(timeout=timeout)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.communicate()
                return {"status": "timeout", "stderr": f"Lean check exceeded {timeout} seconds."}
        finally:
            try:
                os.remove(path)
            except OSError:
                pass
    out = (out or "").replace(path, "Solution.lean")
    # Lean prints errors as "<file>:<line>:<col>: error: ..."; warnings alone are fine,
    # except the "declaration uses 'sorry'" warning (already rejected above, kept as a guard).
    if proc.returncode != 0 or re.search(r": error", out) or "declaration uses 'sorry'" in out:
        return {"status": "error", "stderr": out[-3000:]}
    return {"status": "verified", "stderr": out[-1000:]}
