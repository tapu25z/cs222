"""Run generated Python in a separate interpreter with a hard timeout.

Thread-safe (no fork from worker threads). Not a security sandbox.
"""

import os
import re
import signal
import subprocess
import sys
import tempfile
from typing import Any, Dict, Optional

from .extractor import extract_boxed_content


def extract_printed_answer(stdout: str) -> Optional[str]:
    """Answer printed by the script: \\boxed{...}, or the paper template's brace-less \\boxed<x>."""
    if not stdout:
        return None
    boxed = extract_boxed_content(stdout)
    if boxed is not None:
        return boxed
    m = list(re.finditer(r"\\boxed\s*([^\n]+)", stdout))
    if m:
        return m[-1].group(1).strip()
    return None


def run_python(code: str, timeout: int = 30, python: Optional[str] = None) -> Dict[str, Any]:
    if not code or not code.strip():
        return {"status": "error", "stdout": "", "stderr": "No Python code block found in the response.",
                "answer": None}
    with tempfile.TemporaryDirectory(prefix="symcode_") as tmp:
        path = os.path.join(tmp, "solution.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write(code)
        proc = subprocess.Popen(
            [python or sys.executable, "-I", path], cwd=tmp,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            start_new_session=True,
        )
        try:
            out, err = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            out, err = proc.communicate()
            return {"status": "timeout", "stdout": (out or "")[-4000:],
                    "stderr": f"TimeoutError: execution exceeded {timeout} seconds.",
                    "answer": None}
    out = out or ""
    err = err or ""
    answer = extract_printed_answer(out)
    if proc.returncode != 0:
        # Keep the traceback lines that belong to the script.
        return {"status": "error", "stdout": out[-4000:], "stderr": err[-3000:], "answer": answer}
    if answer is None:
        return {"status": "no_answer", "stdout": out[-4000:],
                "stderr": "The script ran but did not print the final answer as \\boxed{...}.",
                "answer": None}
    return {"status": "success", "stdout": out[-4000:], "stderr": err[-1000:], "answer": answer}
