# CS222 — Tài liệu và đồ án môn học

Repo này lưu tài liệu đọc về language agents, tool use, prompting và PEFT, cùng đồ án benchmark SymCode trên MATH-500.

## Cấu trúc repo

| Thư mục | Nội dung |
|---|---|
| [`agent-tooluse/`](agent-tooluse/) | Bài đọc về language agents và cách mô hình sử dụng công cụ: Language Agents, ReAct, Toolformer. |
| [`prompt-peft/`](prompt-peft/) | Một số hướng nghiên cứu nâng cao về prompt learning và PEFT. |
| [`final-project/`](final-project/) | Code benchmark SymCode, SymPlanner và PlanOnly trên MATH-500, kèm hai baseline Direct và Chain-of-Thought. |

## Đồ án SymCode, SymPlanner và PlanOnly

Phần code và hướng dẫn cài đặt chi tiết nằm trong [`final-project/README.md`](final-project/README.md). Runner đánh giá ba phương pháp trên bộ test MATH-500 và lưu checkpoint/kết quả vào `final-project/results/`.

Chạy thử 5 bài:

```bash
cd final-project
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run_benchmark.py --num-samples 5 --methods SymCode SymPlanner PlanOnly CoT Direct \
  --output-file results/math500_smoke.json
```

Chạy toàn bộ MATH-500:

```bash
cd final-project
python run_benchmark.py --methods SymCode SymPlanner PlanOnly CoT Direct \
  --output-file results/math500_results.json
```

Benchmark tải model từ Hugging Face. Hãy kiểm tra yêu cầu phần cứng, model và các tuỳ chọn chạy trong [`final-project/README.md`](final-project/README.md) trước khi chạy toàn bộ dữ liệu.

## SymCode Lab: web demo

Web chạy trên máy bạn, cho nhiều method giải cùng một bài và stream trực tiếp reasoning, code, kết quả chạy code, các lượt tự sửa lỗi và đáp án.

```bash
./deploy
```

Lần đầu script tự cài thư viện và hỏi `OLLAMA_API_KEY` (hoặc tự chép `.env.example` thành `.env` rồi điền key), sau đó mở <http://localhost:8222>. Cần macOS, Linux hoặc WSL, có Python 3.10+ hoặc `uv`. Đổi model, cổng hay dùng Ollama local: xem `.env.example`.

Web gọi thẳng các hàm trong `run_ollama_benchmark.py` nên prompt, vòng tự sửa và cách chấm giống benchmark. Code do model sinh ra chạy trực tiếp trên máy, không có sandbox bảo mật, nên hãy giữ `HOST=127.0.0.1` và không mở web này ra Internet.

## Tài liệu tham khảo

Các bài báo được lưu dưới dạng PDF trong các thư mục tương ứng. Tên file thể hiện chủ đề hoặc tên phương pháp; có thể mở trực tiếp từ GitHub để đọc.
