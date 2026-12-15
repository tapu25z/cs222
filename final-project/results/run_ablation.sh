#!/bin/bash
# Paper Table 4 ablations on AIME 24+25, gpt-oss:20b reasoning low, 1 request at a time.
cd /home/barodoan/coding/cs222/repo/final-project
for d in aime25 aime24; do
  .venv/bin/python run_ollama_benchmark.py --dataset $d --workers 1 \
    --methods SymCode-NoVerify SymCode-NoSymPy --think low \
    --output-file results/${d}_gpt-oss-20b_low_ablation.jsonl >> results/log_${d}_ablation.txt 2>&1
done
echo ABLATION_ALL_DONE >> results/log_aime24_ablation.txt
