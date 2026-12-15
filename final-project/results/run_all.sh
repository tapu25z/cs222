#!/bin/bash
cd "$(dirname "$0")/.."
for d in aime25 aime24 olympiadbench; do
  .venv/bin/python run_ollama_benchmark.py --dataset $d --workers 10 >> results/log_$d.txt 2>&1
done
echo ALL_DONE >> results/log_olympiadbench.txt
