# CS222 — Tài liệu và đồ án môn học

Repo này lưu tài liệu đọc về language agents, tool use, prompting và PEFT, cùng đồ án benchmark SymCode trên MATH-500.

## Cấu trúc repo

| Thư mục | Nội dung |
|---|---|
| [`agent-tooluse/`](agent-tooluse/) | Bài đọc về language agents và cách mô hình sử dụng công cụ: Language Agents, ReAct, Toolformer. |
| [`prompt-peft/paper-basic/`](prompt-peft/paper-basic/) | Tài liệu nền tảng về prompting, Chain-of-Thought, few-shot và PEFT/LoRA. |
| [`prompt-peft/paper-advance/`](prompt-peft/paper-advance/) | Một số hướng nghiên cứu nâng cao về prompt learning và PEFT. |
| [`final-project/`](final-project/) | Code benchmark SymCode trên MATH-500, kèm hai baseline Direct và Chain-of-Thought. |

## Đồ án SymCode

Phần code và hướng dẫn cài đặt chi tiết nằm trong [`final-project/README.md`](final-project/README.md). Runner đánh giá ba phương pháp trên bộ test MATH-500 và lưu checkpoint/kết quả vào `final-project/results/`.

Chạy thử 5 bài:

```bash
cd final-project
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run_benchmark.py --num-samples 5 --methods SymCode CoT Direct \
  --output-file results/math500_smoke.json
```

Chạy toàn bộ MATH-500:

```bash
cd final-project
python run_benchmark.py --methods SymCode CoT Direct \
  --output-file results/math500_results.json
```

Benchmark tải model từ Hugging Face. Hãy kiểm tra yêu cầu phần cứng, model và các tuỳ chọn chạy trong [`final-project/README.md`](final-project/README.md) trước khi chạy toàn bộ dữ liệu.

## Tài liệu tham khảo

Các bài báo được lưu dưới dạng PDF trong các thư mục tương ứng. Tên file thể hiện chủ đề hoặc tên phương pháp; có thể mở trực tiếp từ GitHub để đọc.
