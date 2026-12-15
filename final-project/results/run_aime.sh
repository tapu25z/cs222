#!/bin/bash
cd /home/barodoan/coding/cs222/repo/final-project
for d in aime25 aime24; do
  .venv/bin/python run_ollama_benchmark.py --dataset $d --workers 1 --methods CoT SymCode --max-retries 0 \
    --think low --output-file results/${d}_gpt-oss-20b_low.jsonl >> results/log_${d}_low.txt 2>&1
done
echo AIME_ALL_DONE >> results/log_aime24_low.txt
