#!/bin/bash
# AIME 24+25 at reasoning HIGH, 32k output tokens (reasoning included), 1 request at a time.
# Resumes results/aime{25,24}_gpt-oss-20b.jsonl (same config: high, 32768, max_retries 2).
cd /home/barodoan/coding/cs222/repo/final-project
for d in aime25 aime24; do
  .venv/bin/python run_ollama_benchmark.py --dataset $d --workers 1 \
    --methods CoT Decomposition SymCode --think high --max-new-tokens 32768 --max-retries 2 \
    --output-file results/${d}_gpt-oss-20b.jsonl >> results/log_${d}_high.txt 2>&1
done
echo HIGH_AIME_DONE >> results/log_aime24_high.txt
