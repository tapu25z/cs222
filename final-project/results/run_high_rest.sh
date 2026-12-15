#!/bin/bash
# MATH-500 then OlympiadBench at reasoning HIGH, 32k output tokens (reasoning included),
# CoT / Decomposition / SymCode(+2 debug), 1 request at a time. Resumable.
cd /home/barodoan/coding/cs222/repo/final-project
for d in math500 olympiadbench; do
  .venv/bin/python run_ollama_benchmark.py --dataset $d --workers 1 \
    --methods CoT Decomposition SymCode --think high --max-new-tokens 32768 --max-retries 2 \
    --output-file results/${d}_gpt-oss-20b_high.jsonl >> results/log_${d}_high.txt 2>&1
done
echo HIGH_REST_DONE >> results/log_olympiadbench_high.txt
