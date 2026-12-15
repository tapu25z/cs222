#!/bin/bash
# Paper Table 4 ablations (NoVerify, NoSymPy; single attempt) on AIME 24+25 at reasoning HIGH, 32k tokens,
# 1 request at a time. Waits for the high main run (run_high_aime.sh) to finish first.
cd /home/barodoan/coding/cs222/repo/final-project
until grep -q HIGH_AIME_DONE results/log_aime24_high.txt 2>/dev/null; do sleep 60; done
for d in aime25 aime24; do
  .venv/bin/python run_ollama_benchmark.py --dataset $d --workers 1 \
    --methods SymCode-NoVerify SymCode-NoSymPy --think high --max-new-tokens 32768 \
    --output-file results/${d}_gpt-oss-20b_high_ablation.jsonl >> results/log_${d}_high_ablation.txt 2>&1
done
echo HIGH_ABLATION_DONE >> results/log_aime24_high_ablation.txt
