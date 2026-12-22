"""MATH-500 evaluation, checkpointing, metrics, and bounded SymCode repair."""

import os
import gc
import json
import re
import time
from typing import Dict, Any, List, Optional

try:
    import torch
except ImportError:
    torch = None

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, *args, **kwargs):
        return iterable

from .prompts import (
    build_prompt_messages,
    build_retry_prompt_messages,
    build_extract_messages,
    build_planner_messages,
    build_symplanner_codegen_messages,
    build_planonly_messages,
    build_planonly_codegen_messages,
)
from .extractor import (
    extract_boxed_content,
    extract_answer_fallback,
    extract_python_code,
    extract_ground_truth,
    check_exact_match
)
from .sandbox import execute_code_safely
from .verifier import verify_candidate_answer

try:
    from .model import LLMRunner
except ImportError:
    LLMRunner = Any












def _translate_legacy_verification_feedback(feedback: Any) -> Any:
    """Translate legacy Vietnamese verifier feedback to English for resumed checkpoints."""
    if not isinstance(feedback, str):
        return feedback

    replacements = {
        "Lỗi kiểm chứng: Không tìm thấy đáp án ứng viên hoặc mã nguồn không in ra định dạng \\boxed{...}.": (
            "Verification Error: No candidate answer was found, or the code did not print a \\boxed{...} result."
        ),
        "Lỗi kiểm chứng: Cặp tọa độ rỗng.": "Verification Error: Empty coordinate tuple.",
        "Kiểm chứng thành công: Thỏa mãn ràng buộc tọa độ cực (r > 0 và 0 <= theta < 2*pi).": (
            "Verification Passed: Candidate answer satisfies polar-coordinate constraints (r > 0 and 0 <= theta < 2*pi)."
        ),
        "Cặp tọa độ cú pháp chuẩn.": "Candidate coordinate tuple is well-formed.",
        "Kiểm chứng thành công: Đáp án thỏa mãn khoảng xác suất [0, 1].": (
            "Verification Passed: Candidate answer satisfies probability bounds [0, 1]."
        ),
        "Đáp án hợp thức về mặt cú pháp nhưng đặc thù bài toán yêu cầu so khớp kết quả.": (
            "Candidate answer is syntactically well-formed, but problem nature prevents automated symbolic proof without ground truth."
        ),
        "Mã nguồn không in ra kết quả định dạng \\boxed{}.": "Code did not print a \\boxed{} result.",
        "Mã nguồn không in ra kết quả định dạng \\boxed{} hợp lệ.": "Code did not print a valid \\boxed{} result.",
        "Mã nguồn sửa đổi không in ra kết quả định dạng \\boxed{}.": "Repaired code did not print a \\boxed{} result.",
    }
    if feedback in replacements:
        return replacements[feedback]

    patterns = [
        (
            r"^Kiểm chứng thành công: Đáp án (.+) là số nguyên không âm hợp lệ\.$",
            r"Verification Passed: Candidate answer \1 is a valid non-negative integer count.",
        ),
        (
            r"^Kiểm chứng thành công: Đại lượng hình học có giá trị dương \((.+)\)\.$",
            r"Verification Passed: Geometric dimension is positive (\1).",
        ),
        (
            r"^Đáp án là thực thể văn bản hợp lệ \('(.+)'\)\.$",
            r"Candidate answer is a valid text entity ('\1').",
        ),
        (
            r"^Lỗi kiểm chứng: Đáp án '(.+)' là token không hợp lệ \(None/Invalid/NaN/Error/Function Object\)\. Hãy tính toán ra giá trị cụ thể\.$",
            r"Verification Error: Candidate answer '\1' is an invalid token (None/Invalid/NaN/Error/Function Object). Compute and print a concrete value.",
        ),
        (
            r"^Lỗi kiểm chứng: Đáp án '(.+)' chứa token không hợp lệ \(None/NaN/Error/Function Object\)\.$",
            r"Verification Error: Candidate answer '\1' is an invalid token (None/NaN/Error/Function Object). Compute and print a concrete value.",
        ),
        (
            r"^Lỗi kiểm chứng: Đáp án '(.+)' là tên biến Python chưa được đánh giá thành giá trị cụ thể\. Hãy tính toán giá trị của biến trước khi in\.$",
            r"Verification Error: Candidate answer '\1' is an unevaluated Python variable name. Evaluate the variable before printing it.",
        ),
        (
            r"^Lỗi kiểm chứng: Bán kính cực r phải dương \(r > 0\), nhưng nhận được r = (.+)\.$",
            r"Verification Error: The polar radius r must be positive (r > 0), but got r = \1.",
        ),
        (
            r"^Lỗi kiểm chứng: Góc cực theta phải thỏa mãn 0 <= theta < 2\*pi, nhưng nhận được theta = (.+)\.$",
            r"Verification Error: The polar angle theta must satisfy 0 <= theta < 2*pi, but got theta = \1.",
        ),
        (
            r"^Lỗi kiểm chứng: Đáp án đánh giá thành giá trị không xác định hoặc vô cực \((.+)\)\.$",
            r"Verification Error: Candidate answer evaluates to an undefined or infinite value (\1).",
        ),
        (
            r"^Lỗi kiểm chứng: Đáp án '(.+)' vẫn còn chứa biến tự do \((.+)\) chưa được giải thành số cụ thể\. Hãy giải hệ phương trình hoặc tính toán tuần tự để tìm giá trị số cụ thể\.$",
            r"Verification Error: Candidate answer '\1' still contains unresolved free symbol(s) (\2). Solve the equations or compute the result step by step to obtain a concrete numeric value.",
        ),
        (
            r"^Lỗi kiểm chứng: Bài toán yêu cầu số đếm không âm, nhưng kết quả nhận được là số âm \((.+)\)\.$",
            r"Verification Error: This problem requires a non-negative count, but the result is negative (\1).",
        ),
        (
            r"^Lỗi kiểm chứng: Bài toán yêu cầu số đếm nguyên, nhưng kết quả nhận được không phải số nguyên \((.+)\)\.$",
            r"Verification Error: This problem requires an integer count, but the result is not an integer (\1).",
        ),
        (
            r"^Lỗi kiểm chứng: Xác suất phải nằm trong đoạn \[0, 1\], nhưng kết quả là (.+)\.$",
            r"Verification Error: Probability must lie in [0, 1], but the result is \1.",
        ),
        (
            r"^Lỗi kiểm chứng: Đại lượng hình học \(độ dài/diện tích/chu vi\) phải dương, nhưng nhận được (.+)\.$",
            r"Verification Error: Geometric quantity (length/area/perimeter) must be positive, but got \1.",
        ),
    ]
    for pattern, replacement in patterns:
        if re.match(pattern, feedback):
            return re.sub(pattern, replacement, feedback)
    return feedback


def _normalize_legacy_verification_feedback(value: Any) -> Any:
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "verification_feedback":
                value[key] = _translate_legacy_verification_feedback(item)
            else:
                value[key] = _normalize_legacy_verification_feedback(item)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            value[index] = _normalize_legacy_verification_feedback(item)
    return value


def parse_difficulty_level(val: Any) -> Optional[int]:
    """Chuyển đổi mức độ khó từ số nguyên, chuỗi (ví dụ: 'Level 2'), hoặc None."""
    if val is None:
        return None
    if isinstance(val, int):
        return val
    s = str(val).lower().replace("level", "").strip()
    try:
        return int(s)
    except ValueError:
        return None


def load_dataset_file(
    file_or_hf_id: str,
    split: str = "test",
    num_samples: Optional[int] = None,
    filter_levels: Optional[List[int]] = None,
    tail: bool = False,
    per_level_samples: Optional[int] = None
) -> List[Dict[str, Any]]:
    """
    Nạp dữ liệu bài toán từ file JSONL cục bộ hoặc Hugging Face dataset.
    Trích xuất câu hỏi, đáp án chuẩn, chủ đề (subject) và độ khó (difficulty level).
    Hỗ trợ trích xuất N mẫu cuối cùng (tail=True) hoặc N mẫu cho từng level (per_level_samples).
    """
    samples = []
    
    def process_item(item: Dict[str, Any]) -> Dict[str, Any]:
        q = item.get("question") or item.get("problem", "")
        a = item.get("answer") or item.get("solution", "")
        
        subject = item.get("subject") or item.get("type")
        if not subject:
            if "####" in str(a) or "question" in item:
                subject = "Grade School Math"
            else:
                subject = "unknown"
                
        lvl = parse_difficulty_level(item.get("level") or item.get("difficulty"))
        level_label = f"Level {lvl}" if lvl is not None else "N/A"
        
        return {
            "question": q,
            "answer": a,
            "subject": str(subject),
            "level": lvl,
            "level_label": level_label,
            "raw": item
        }

    if os.path.exists(file_or_hf_id):
        print(f"[INFO] Nap file du lieu cuc bo: {file_or_hf_id}")
        with open(file_or_hf_id, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    item = json.loads(line.strip())
                    sample = process_item(item)
                    if filter_levels is not None and sample["level"] is not None:
                        if sample["level"] not in filter_levels:
                            continue
                    samples.append(sample)
    else:
        print(f"[INFO] Tai tap du lieu tu Hugging Face: {file_or_hf_id} (split: {split})...")
        from datasets import load_dataset
        ds = load_dataset(file_or_hf_id, split=split)
        for item in ds:
            sample = process_item(item)
            if filter_levels is not None and sample["level"] is not None:
                if sample["level"] not in filter_levels:
                    continue
            samples.append(sample)

    # Xử lý cắt mẫu theo per_level_samples hoặc num_samples (hỗ trợ cả mode tail - lấy mẫu từ cuối lên)
    if per_level_samples is not None:
        level_groups: Dict[Any, List[Dict[str, Any]]] = {}
        for sample in samples:
            lvl = sample.get("level")
            if lvl not in level_groups:
                level_groups[lvl] = []
            level_groups[lvl].append(sample)
        
        selected_samples = []
        for lvl in sorted(level_groups.keys(), key=lambda x: (x is None, x)):
            group = level_groups[lvl]
            if tail:
                selected_samples.extend(group[-per_level_samples:])
            else:
                selected_samples.extend(group[:per_level_samples])
        samples = selected_samples
        print(f"[INFO] Da trich xuat N mau moi level (per_level_samples={per_level_samples}, tail={tail}): Tong {len(samples)} mau.")
    elif num_samples is not None:
        if tail:
            samples = samples[-num_samples:]
            print(f"[INFO] Da lay {len(samples)} mau CUOI CUNG (tail=True).")
        else:
            samples = samples[:num_samples]
            print(f"[INFO] Da lay {len(samples)} mau DAU TIEN (tail=False).")

    if filter_levels is not None:
        print(f"[INFO] Da loc cho cac muc do {filter_levels}: {len(samples)} mau hop le.")
    else:
        print(f"[INFO] Tong so mau da nap: {len(samples)}")
    return samples


def _load_existing_checkpoint(checkpoint_file: Optional[str], method_name: str) -> Dict[str, Any]:

    
    try:
        with open(checkpoint_file, "r", encoding="utf-8") as f:
            data = json.load(f)
            _normalize_legacy_verification_feedback(data)
            method_results = data.get("results", {}).get(method_name, [])
            return {"data": data, "method_results": method_results}
    except Exception:
        return {"data": {}, "method_results": []}


def _save_intermediate_checkpoint(
    checkpoint_file: Optional[str],
    method_name: str,
    results: List[Dict[str, Any]],
    extra_meta: Optional[Dict[str, Any]] = None
):
    """Lưu checkpoint trung gian bằng cơ chế ghi ngầm nguyên tử (atomic write)."""
    if not checkpoint_file:
        return
    
    existing_data = {}
    if os.path.exists(checkpoint_file):
        try:
            with open(checkpoint_file, "r", encoding="utf-8") as f:
                existing_data = json.load(f)
                _normalize_legacy_verification_feedback(existing_data)
        except Exception:
            existing_data = {}
            
    if "results" not in existing_data:
        existing_data["results"] = {}
    existing_data["results"][method_name] = _normalize_legacy_verification_feedback(results)
    
    if extra_meta:
        for k, v in extra_meta.items():
            if k not in existing_data:
                existing_data[k] = v
                
    try:
        temp_file = checkpoint_file + ".tmp"
        with open(temp_file, "w", encoding="utf-8") as f:
            json.dump(existing_data, f, indent=2, ensure_ascii=False)
        os.replace(temp_file, checkpoint_file)
    except Exception as e:
        print(f"[WARN] Khong the ghi checkpoint trung gian: {e}")


def evaluate_direct_or_cot(
    method_name: str,
    dataset: List[Dict[str, Any]],
    llm: LLMRunner,
    checkpoint_file: Optional[str] = None,
    save_every: int = 5,
    verbose: bool = True
) -> List[Dict[str, Any]]:
    """
    Thực thi đánh giá zero-shot cho Direct hoặc Chain-of-Thought (CoT) với tính năng Auto-Resume.
    """
    ckpt = _load_existing_checkpoint(checkpoint_file, method_name)
    results = ckpt["method_results"]
    completed_problems = {r["problem"] for r in results}
    dataset_questions = {item["question"] for item in dataset}
    completed_in_dataset = len(completed_problems & dataset_questions)
    
    if verbose and completed_in_dataset:
        print(f"[INFO] Tiep tuc phuong phap {method_name}: da hoan thanh {completed_in_dataset}/{len(dataset)} mau.")

    if verbose:
        print(f"\n==================== Bat dau danh gia Baseline: {method_name} ====================")
    
    new_evaluated = 0
    for item in tqdm(dataset, desc=f"Danh gia {method_name}", disable=not verbose):
        question = item["question"]
        if question in completed_problems:
            continue
            
        gt = extract_ground_truth(item.get("raw") or item["answer"])
        messages = build_prompt_messages(method_name, question)
        
        raw_output, token_count = llm.generate_chat(messages)
        predicted_ans = extract_answer_fallback(raw_output)
        is_correct = check_exact_match(predicted_ans, gt)

        results.append({
            "problem": question,
            "subject": item.get("subject", "unknown"),
            "level": item.get("level"),
            "level_label": item.get("level_label", "N/A"),
            "ground_truth": gt,
            "predicted": predicted_ans,
            "is_correct": is_correct,
            "generated_tokens": token_count,
            "attempts": 1,
            "execution_status": "not_applicable",
            "verification_status": "not_applicable",
            "verification_feedback": None,
            "raw_output": raw_output
        })
        completed_problems.add(question)
        new_evaluated += 1
        
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
            
        if checkpoint_file and (new_evaluated % save_every == 0):
            gc.collect()
            _save_intermediate_checkpoint(checkpoint_file, method_name, results)

    if checkpoint_file:
        _save_intermediate_checkpoint(checkpoint_file, method_name, results)
        
    return results


def evaluate_program_aided(
    method_name: str,
    dataset: List[Dict[str, Any]],
    llm: LLMRunner,
    timeout: int = 15,
    max_retries: int = 0,
    checkpoint_file: Optional[str] = None,
    save_every: int = 5,
    verbose: bool = True,
    mode: str = "symcode",
) -> List[Dict[str, Any]]:
    """
    Evaluate the SymCode program-aided method with bounded repair attempts.
    Hỗ trợ cả 1-pass (max_retries=0) và multi-turn repair (max_retries > 0).
    """
    ckpt = _load_existing_checkpoint(checkpoint_file, method_name)
    results = ckpt["method_results"]
    completed_problems = {r["problem"] for r in results}
    dataset_questions = {item["question"] for item in dataset}
    completed_in_dataset = len(completed_problems & dataset_questions)

    if verbose and completed_in_dataset:
        print(f"[INFO] Tiep tuc phuong phap {method_name}: da hoan thanh {completed_in_dataset}/{len(dataset)} mau.")

    if verbose:
        retries_desc = f", Retries: {max_retries}" if max_retries > 0 else " (1-pass)"
        print(f"\n==================== Bat dau danh gia Phuong phap: {method_name}{retries_desc} ====================")

    new_evaluated = 0
    for item in tqdm(dataset, desc=f"Danh gia {method_name}", disable=not verbose):
        question = item["question"]
        if question in completed_problems:
            continue

        gt = extract_ground_truth(item.get("raw") or item["answer"])

        total_tokens = 0
        attempt = 0
        prev_code = ""
        error_tb = None
        candidate_ans = None
        verif_status = "unknown"
        verif_feedback = None
        exec_res = {}
        raw_outputs = []
        attempt_history = []
        extraction_note = None
        planner_note = None

        while attempt <= max_retries:
            attempt += 1
            if attempt == 1:
                if method_name == "SymPlanner":
                    extraction_note, extract_tokens = llm.generate_chat(build_extract_messages(question))
                    planner_note, plan_tokens = llm.generate_chat(
                        build_planner_messages(question, extraction_note)
                    )
                    messages = build_symplanner_codegen_messages(question, extraction_note, planner_note)
                    raw_output, token_count = llm.generate_chat(messages)
                    token_count += extract_tokens + plan_tokens
                elif method_name == "PlanOnly":
                    planner_note, plan_tokens = llm.generate_chat(build_planonly_messages(question))
                    messages = build_planonly_codegen_messages(question, planner_note)
                    raw_output, token_count = llm.generate_chat(messages)
                    token_count += plan_tokens
                else:
                    messages = build_prompt_messages(method_name, question)
                    raw_output, token_count = llm.generate_chat(messages)
            else:
                messages = build_retry_prompt_messages(
                    question=question,
                    prev_code=prev_code,
                    execution_status=exec_res.get("status", "error"),
                    error_tb=error_tb,
                    candidate_answer=candidate_ans,
                    verification_status=verif_status,
                    verification_feedback=verif_feedback,
                )
                if method_name == "SymPlanner":
                    messages[-1]["content"] += (
                        f"\n\n# EXTRACTED STATE\n{extraction_note}\n\n# PLAN\n{planner_note}"
                    )
                elif method_name == "PlanOnly":
                    messages[-1]["content"] += f"\n\n# PLAN\n{planner_note}"
                raw_output, token_count = llm.generate_chat(messages, enable_thinking=False)

            total_tokens += token_count
            raw_outputs.append(raw_output)

            extracted_code = extract_python_code(raw_output)
            exec_res = execute_code_safely(extracted_code, mode=mode, timeout=timeout)
            candidate_ans = exec_res.get("extracted_answer")

            if candidate_ans is not None and str(candidate_ans).strip().lower() in ["none", "null", "invalid", "undefined", "nan"]:
                candidate_ans = None

            # Kiem chung doc lap khong dung ground truth
            if exec_res["status"] == "success" and candidate_ans is not None:
                verif_status, verif_feedback = verify_candidate_answer(
                    question, candidate_ans, extracted_code, exec_res.get("stdout")
                )
            else:
                verif_status = "fail"
                verif_feedback = exec_res.get("traceback") or "Code did not print a \\boxed{} result."

            attempt_record = {
                "attempt": attempt,
                "code": extracted_code,
                "generated_tokens": token_count,
                "execution_status": exec_res.get("status"),
                "candidate_answer": candidate_ans,
                "verification_status": verif_status,
                "verification_feedback": verif_feedback,
                "stdout": exec_res.get("stdout", ""),
                "output_source": exec_res.get("output_source"),
                "traceback": exec_res.get("traceback"),
            }
            attempt_history.append(attempt_record)

            # Dung neu code chay thanh cong VA vuot qua kiem chung (khong bi fail)
            if exec_res["status"] == "success" and candidate_ans is not None and verif_status != "fail":
                break

            prev_code = extracted_code
            error_tb = exec_res.get("traceback")

        final_predicted = candidate_ans
        if final_predicted is None or str(final_predicted).strip().lower() in ["none", "null", "invalid", "undefined", "nan"]:
            for out in reversed(raw_outputs):
                b = extract_boxed_content(out)
                if b is not None and b.strip().lower() not in ["none", "null", "invalid", "undefined", "nan"]:
                    final_predicted = b
                    break

        is_correct = check_exact_match(final_predicted, gt)

        results.append({
            "problem": question,
            "subject": item.get("subject", "unknown"),
            "level": item.get("level"),
            "level_label": item.get("level_label", "N/A"),
            "ground_truth": gt,
            "predicted": final_predicted,
            "is_correct": is_correct,
            "generated_tokens": total_tokens,
            "attempts": attempt,
            "execution_status": exec_res.get("status", "unknown"),
            "verification_status": verif_status,
            "verification_feedback": verif_feedback,
            "stdout": exec_res.get("stdout", ""),
            "output_source": exec_res.get("output_source"),
            "traceback": exec_res.get("traceback"),
            "extracted_code": extracted_code,
            "raw_output": raw_outputs[-1] if raw_outputs else "",
            "raw_outputs": raw_outputs,
            "attempt_history": attempt_history,
            **({"extraction_note": extraction_note, "planner_note": planner_note,
                "symplanner_context": {"extraction": extraction_note, "plan": planner_note}}
              if method_name == "SymPlanner" else
              ({"planner_note": planner_note, "planonly_context": {"plan": planner_note}}
               if method_name == "PlanOnly" else {})),
        })
        completed_problems.add(question)
        new_evaluated += 1

        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()

        if checkpoint_file and (new_evaluated % save_every == 0):
            gc.collect()
            _save_intermediate_checkpoint(checkpoint_file, method_name, results)

    if checkpoint_file:
        _save_intermediate_checkpoint(checkpoint_file, method_name, results)

    return results








def evaluate_symcode(
    dataset: List[Dict[str, Any]],
    llm: LLMRunner,
    timeout: int = 15,
    max_retries: int = 2,
    checkpoint_file: Optional[str] = None,
    save_every: int = 5,
    verbose: bool = True,
) -> List[Dict[str, Any]]:
    """
    Thực thi đánh giá phương pháp SymCode (Neurosymbolic Equation Solving với SymPy & Vòng lặp Verifier).
    """
    return evaluate_program_aided(
        "SymCode",
        dataset,
        llm,
        timeout=timeout,
        max_retries=max_retries,
        checkpoint_file=checkpoint_file,
        save_every=save_every,
        verbose=verbose,
        mode="symcode",
    )


def evaluate_symplanner(
    dataset: List[Dict[str, Any]],
    llm: LLMRunner,
    timeout: int = 15,
    max_retries: int = 2,
    checkpoint_file: Optional[str] = None,
    save_every: int = 5,
    verbose: bool = True,
) -> List[Dict[str, Any]]:
    """Extract state, plan a solution, then use the SymCode execution pipeline."""
    return evaluate_program_aided(
        "SymPlanner", dataset, llm, timeout=timeout, max_retries=max_retries,
        checkpoint_file=checkpoint_file, save_every=save_every, verbose=verbose,
        mode="symcode",
    )


def evaluate_planonly(
    dataset: List[Dict[str, Any]],
    llm: LLMRunner,
    timeout: int = 15,
    max_retries: int = 2,
    checkpoint_file: Optional[str] = None,
    save_every: int = 5,
    verbose: bool = True,
) -> List[Dict[str, Any]]:
    """Plan directly from the problem, then use the SymCode execution pipeline."""
    return evaluate_program_aided(
        "PlanOnly", dataset, llm, timeout=timeout, max_retries=max_retries,
        checkpoint_file=checkpoint_file, save_every=save_every, verbose=verbose,
        mode="symcode",
    )





def compute_metrics_table(all_results: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    """
    Tính toán bảng tổng hợp chỉ số đánh giá toàn diện:
    1. Overall: Accuracy (Exact Match), Tokens trung bình, Số lần thử (Attempts), Tỷ lệ thực thi & kiểm chứng.
    2. Phân rã theo Chủ đề (by Subject).
    3. Phân rã theo Mức độ khó (by Difficulty Level).
    4. Phân rã đa chiều theo Subject x Difficulty Level.
    """
    summary_data = {}

    print("\n" + "=" * 90)
    print(f"{'TONG HOP KET QUA BENCHMARK':^90}")
    print("=" * 90)
    print(f"{'PHUONG PHAP':<14} | {'ACCURACY':<10} | {'DUNG/TONG':<15} | {'AVG TOKENS':<12} | {'AVG ATTEMPTS':<12} | {'EXEC RATE':<10} | {'VERIF PASS':<10}")
    print("-" * 90)

    for method, res_list in all_results.items():
        total = len(res_list)
        if total == 0:
            continue
        
        num_correct = sum(1 for r in res_list if r.get("is_correct"))
        normalized_correct = sum(
            1 for r in res_list
            if check_exact_match(r.get("predicted"), r.get("ground_truth", ""))
        )
        acc = (num_correct / total) * 100.0
        avg_tokens = sum(r.get("generated_tokens", 0) for r in res_list) / total
        avg_attempts = sum(r.get("attempts", 1) for r in res_list) / total
        
        # Tỷ lệ thực thi thành công
        exec_applicable = [r for r in res_list if r.get("execution_status") not in ["not_applicable", None]]
        if exec_applicable:
            exec_success = sum(1 for r in exec_applicable if r.get("execution_status") == "success")
            exec_rate_str = f"{(exec_success / len(exec_applicable)) * 100.0:.1f}%"
        else:
            exec_rate_str = "N/A"

        # Tỷ lệ vượt qua kiểm chứng độc lập
        verif_applicable = [r for r in res_list if r.get("verification_status") not in ["not_applicable", None]]
        if verif_applicable:
            verif_pass = sum(1 for r in verif_applicable if r.get("verification_status") == "pass")
            verif_rate_str = f"{(verif_pass / len(verif_applicable)) * 100.0:.1f}%"
        else:
            verif_rate_str = "N/A"

        false_passes = sum(1 for r in res_list if r.get("verification_status") == "pass" and not r.get("is_correct"))
        false_fails = sum(1 for r in res_list if r.get("verification_status") == "fail" and r.get("is_correct"))
        recovered = 0
        for record in res_list:
            history = record.get("attempt_history") or []
            if len(history) > 1 and history[0].get("candidate_answer") is not None and record.get("is_correct"):
                first_pred = history[0].get("candidate_answer")
                if not check_exact_match(first_pred, record.get("ground_truth", "")):
                    recovered += 1

        print(f"{method:<14} | {acc:<9.2f}% | {f'{num_correct}/{total}':<15} | {avg_tokens:<12.1f} | {avg_attempts:<12.2f} | {exec_rate_str:<10} | {verif_rate_str:<10}")

        # Phân rã theo Subject
        by_subject = {}
        subjects = sorted(list({r.get("subject", "unknown") for r in res_list}))
        for subj in subjects:
            subj_items = [r for r in res_list if r.get("subject", "unknown") == subj]
            s_corr = sum(1 for r in subj_items if r.get("is_correct"))
            s_tot = len(subj_items)
            by_subject[subj] = {
                "accuracy_percent": round((s_corr / s_tot) * 100.0, 2) if s_tot > 0 else 0.0,
                "correct": s_corr,
                "total": s_tot
            }

        # Phân rã theo Difficulty Level
        by_difficulty = {}
        levels = sorted(list({r.get("level_label", "N/A") for r in res_list}))
        for lvl in levels:
            lvl_items = [r for r in res_list if r.get("level_label", "N/A") == lvl]
            l_corr = sum(1 for r in lvl_items if r.get("is_correct"))
            l_tot = len(lvl_items)
            by_difficulty[lvl] = {
                "accuracy_percent": round((l_corr / l_tot) * 100.0, 2) if l_tot > 0 else 0.0,
                "correct": l_corr,
                "total": l_tot
            }

        # Phân rã theo Subject x Difficulty
        by_subject_x_difficulty = {}
        for subj in subjects:
            for lvl in levels:
                cell_items = [r for r in res_list if r.get("subject", "unknown") == subj and r.get("level_label", "N/A") == lvl]
                if cell_items:
                    c_corr = sum(1 for r in cell_items if r.get("is_correct"))
                    c_tot = len(cell_items)
                    key = f"{subj} | {lvl}"
                    by_subject_x_difficulty[key] = {
                        "subject": subj,
                        "difficulty": lvl,
                        "accuracy_percent": round((c_corr / c_tot) * 100.0, 2),
                        "correct": c_corr,
                        "total": c_tot
                    }

        summary_data[method] = {
            "accuracy_percent": round(acc, 2),
            "normalized_accuracy_percent": round((normalized_correct / total) * 100.0, 2),
            "normalized_match_count": normalized_correct,
            "exact_match_count": num_correct,
            "total_samples": total,
            "avg_generated_tokens": round(avg_tokens, 1),
            "avg_attempts": round(avg_attempts, 2),
            "execution_success_rate": exec_rate_str,
            "verification_success_rate": verif_rate_str,
            "verification_false_passes": false_passes,
            "verification_false_fails": false_fails,
            "repair_recovered_count": recovered,
            "by_subject": by_subject,
            "by_difficulty": by_difficulty,
            "by_subject_x_difficulty": by_subject_x_difficulty
        }

    print("=" * 90 + "\n")

    # In bảng chi tiết Subject x Difficulty Level
    print("=" * 90)
    print(f"{'CHI TIET ACCURACY: SUBJECT x DIFFICULTY LEVEL':^90}")
    print("=" * 90)
    for method, s_dict in summary_data.items():
        print(f"\n--- Phuong phap: {method} ---")
        print(f"{'Chu de (Subject)':<28} | {'Do kho':<12} | {'Dung/Tong':<15} | {'Accuracy (%)':<15}")
        print("-" * 75)
        for key, cell in s_dict.get("by_subject_x_difficulty", {}).items():
            c_str = f"{cell['correct']}/{cell['total']}"
            print(f"{cell['subject']:<28} | {cell['difficulty']:<12} | {c_str:<15} | {cell['accuracy_percent']:<14.2f}%")

    print("=" * 90 + "\n")
    return summary_data


def save_benchmark_results(results_data: Dict[str, Any], filepath: str):
    """Lưu dữ liệu kết quả benchmark vào file JSON bằng phương thức an toàn."""
    output_dir = os.path.dirname(filepath)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    temp_file = filepath + ".tmp"
    with open(temp_file, "w", encoding="utf-8") as f:
        json.dump(results_data, f, indent=2, ensure_ascii=False)
    os.replace(temp_file, filepath)
    print(f"[SUCCESS] Da luu ket qua benchmark thanh cong tai: {filepath}")
