"""
Module Sandbox thực thi mã nguồn Python/SymPy cách ly và an toàn.
Thực thi trong tiến trình con với timeout; đây không phải sandbox bảo mật cho mã không tin cậy.
"""

import ast
import io
import json
import math
import os
import queue
import random
import re
import traceback
import contextlib
import concurrent.futures
from typing import Dict, Any, Optional

from .extractor import extract_boxed_content

# Tải trước các thư viện khoa học và toán biểu tượng
try:
    import sympy
    import sympy as sp
    from sympy import (
        symbols, Symbol, Eq, solve, solveset, linsolve, nonlinsolve,
        simplify, expand, factor, Rational, Integer, Float,
        sympify, factorint, primefactors, isprime, nextprime,
        pi, sqrt, root, sin, cos, tan, atan2, Matrix,
        Point, Line, Circle, Polygon, Segment, Ray,
        binomial, factorial, fibonacci, Sum, Product, limit, diff, integrate,
        zoo, oo, nan
    )
except ImportError:
    sympy = None
    sp = None

try:
    import fractions
    from fractions import Fraction
except ImportError:
    fractions = None
    Fraction = None

try:
    import itertools
except ImportError:
    itertools = None

try:
    import collections
except ImportError:
    collections = None

try:
    import numpy as np
except ImportError:
    np = None


def _clean_traceback_str(tb_str: str) -> str:
    """
    Lọc bỏ các frame nội bộ của sandbox, chỉ giữ lại các dòng liên quan trực tiếp đến script của mô hình.
    """
    lines = tb_str.strip().split("\n")
    relevant_lines = []
    capture = False
    for line in lines:
        if 'File "<string>"' in line:
            capture = True
        if capture:
            relevant_lines.append(line)
            
    if relevant_lines:
        return "\n".join(relevant_lines)
    return "\n".join(lines[-5:]) if len(lines) > 5 else tb_str


def _run_code_in_scope(code: str, mode: str = "symcode") -> Dict[str, Any]:
    """
    Thực thi mã nguồn Python/SymPy trong phạm vi biến cô lập và thu thập stdout / traceback.
    """
    stdout_capture = io.StringIO()
    
    exec_globals = {
        "__builtins__": __builtins__,
        "json": json,
        "math": math,
        "random": random,
    }
    
    if fractions is not None:
        exec_globals["fractions"] = fractions
        exec_globals["Fraction"] = Fraction
        
    if itertools is not None:
        exec_globals["itertools"] = itertools

    if collections is not None:
        exec_globals["collections"] = collections

    if np is not None:
        exec_globals["np"] = np
        exec_globals["numpy"] = np

    if mode == "symcode" and sympy is not None:
        exec_globals.update({
            "sympy": sympy,
            "sp": sympy,
            "symbols": symbols,
            "Symbol": Symbol,
            "Eq": Eq,
            "solve": solve,
            "solveset": solveset,
            "linsolve": linsolve,
            "nonlinsolve": nonlinsolve,
            "simplify": simplify,
            "expand": expand,
            "factor": factor,
            "Rational": Rational,
            "Integer": Integer,
            "Float": Float,
            "sympify": sympify,
            "factorint": factorint,
            "primefactors": primefactors,
            "isprime": isprime,
            "nextprime": nextprime,
            "pi": pi,
            "sqrt": sqrt,
            "root": root,
            "sin": sin,
            "cos": cos,
            "tan": tan,
            "atan2": atan2,
            "Matrix": Matrix,
            "binomial": binomial,
            "factorial": factorial,
            "fibonacci": fibonacci,
            "Sum": Sum,
            "Product": Product,
            "limit": limit,
            "diff": diff,
            "integrate": integrate,
            "zoo": zoo,
            "oo": oo,
            "nan": nan
        })

    try:
        output_source = "stdout"
        with contextlib.redirect_stdout(stdout_capture):
            tree = ast.parse(code)
            # Support notebook-style final expressions without guessing a variable
            # or executing the expression twice. Shared by both code methods.
            final_expr = None
            if mode == "symcode" and tree.body and isinstance(tree.body[-1], ast.Expr):
                node = tree.body[-1].value
                if not (isinstance(node, ast.Constant) and isinstance(node.value, str)):
                    final_expr = tree.body.pop().value
            exec(compile(tree, "<string>", "exec"), exec_globals)
            if final_expr is not None:
                value = eval(compile(ast.Expression(final_expr), "<string>", "eval"), exec_globals)
                if value is not None and not stdout_capture.getvalue().strip():
                    rendered = sp.latex(value) if sp is not None and isinstance(value, sp.Basic) else str(value)
                    print("\\boxed{" + rendered + "}")
                    output_source = "final_expression"
        stdout_val = stdout_capture.getvalue()
        return {"status": "success", "stdout": stdout_val, "traceback": None,
                "output_source": output_source}
    except Exception:
        tb_raw = traceback.format_exc()
        tb_clean = _clean_traceback_str(tb_raw)
        return {"status": "error", "stdout": stdout_capture.getvalue(), "traceback": tb_clean}
def _run_code_in_process_wrapper(code: str, mode: str, conn) -> None:
    try:
        res = _run_code_in_scope(code, mode)
        conn.send((True, res))
    except Exception as e:
        tb = traceback.format_exc()
        conn.send((False, (str(e), tb)))
    finally:
        conn.close()


def _run_code_with_process_timeout(code: str, mode: str, timeout: float) -> Dict[str, Any]:
    import multiprocessing
    start_method = "spawn"
    if os.name != "nt" and "fork" in multiprocessing.get_all_start_methods():
        start_method = "fork"
    ctx = multiprocessing.get_context(start_method)
    parent_conn, child_conn = ctx.Pipe()
    p = ctx.Process(target=_run_code_in_process_wrapper, args=(code, mode, child_conn))
    p.start()
    
    # Chờ tiến trình con hoàn thành hoặc quá thời gian timeout
    p.join(timeout)
    
    if p.is_alive():
        p.terminate()
        p.join()
        parent_conn.close()
        return {
            "status": "timeout",
            "stdout": "",
            "traceback": f"Lỗi quá thời gian thực thi (vượt quá {timeout} giây).",
            "extracted_answer": None
        }
    
    if parent_conn.poll():
        try:
            success, val = parent_conn.recv()
        except Exception as e:
            success, val = False, (str(e), traceback.format_exc())
        parent_conn.close()
        if success:
            return val
        else:
            return {
                "status": "error",
                "stdout": "",
                "traceback": val[1],
                "extracted_answer": None
            }
    parent_conn.close()
    return {
        "status": "error",
        "stdout": "",
        "traceback": "Lỗi: Tiến trình con kết thúc đột ngột không phản hồi.",
        "extracted_answer": None
    }


def execute_code_safely(code: str, mode: str = "symcode", timeout: int = 15) -> Dict[str, Any]:
    """
    Thực thi mã nguồn an toàn với cơ chế timeout nghiêm ngặt bằng Process cách ly, cô lập môi trường và trích xuất kết quả.

    Args:
        code: Chuỗi mã nguồn Python cần chạy.
        mode: "symcode" (boxed output).
        timeout: Thời gian thực thi tối đa tính bằng giây.

    Returns:
        Dict gồm các trường:
            - "status": "success" | "error" | "timeout"
            - "stdout": chuỗi đầu ra tiêu chuẩn
            - "traceback": thông báo lỗi chi tiết (nếu có)
            - "extracted_answer": đáp án trích xuất được từ stdout
    """
    if not code or not code.strip():
        return {
            "status": "error",
            "stdout": "",
            "traceback": "Lỗi: Không tìm thấy đoạn mã Python hợp lệ để thực thi.",
            "extracted_answer": None
        }

    res = _run_code_with_process_timeout(code, mode, timeout)

    stdout = res.get("stdout", "")
    boxed_ans = extract_boxed_content(stdout)
    if boxed_ans is not None:
        res["extracted_answer"] = boxed_ans
    else:
        lines = [l.strip() for l in stdout.strip().split("\n") if l.strip()]
        res["extracted_answer"] = lines[-1] if lines else None

    return res
