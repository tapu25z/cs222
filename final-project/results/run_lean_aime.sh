#!/bin/bash
# SymCode-Lean (Python/SymPy computes, Lean 4 + Mathlib verifies, up to 2 repair rounds)
# on AIME 25 then 24, reasoning HIGH, 32k tokens, 1 request at a time.
# Waits for the high ablation run (run_high_ablation.sh) to finish first.
cd /home/barodoan/coding/cs222/repo/final-project
export PATH=$HOME/.elan/bin:$PATH
until grep -q HIGH_ABLATION_DONE results/log_aime24_high_ablation.txt 2>/dev/null; do sleep 60; done
for d in aime25 aime24; do
  .venv/bin/python run_ollama_benchmark.py --dataset $d --workers 1 \
    --methods SymCode-Lean --think high --max-new-tokens 32768 --max-retries 2 \
    --output-file results/${d}_gpt-oss-20b_high_lean.jsonl >> results/log_${d}_high_lean.txt 2>&1
done
echo LEAN_DONE >> results/log_aime24_high_lean.txt
