#!/bin/bash
# Waits for the MATH-500 high python process (PID $1) to exit, resumes it if it died early,
# then runs OlympiadBench 200-problem subset (seed 42, stratified) at reasoning HIGH, 32k tokens,
# CoT / Decomposition / SymCode(+2 debug), 1 request at a time.
cd /home/barodoan/coding/cs222/repo/final-project
MPID="$1"
while [ -n "$MPID" ] && kill -0 "$MPID" 2>/dev/null; do sleep 60; done
ARGS="--workers 1 --methods CoT Decomposition SymCode --think high --max-new-tokens 32768 --max-retries 2"
for try in 1 2 3; do
  n=$(wc -l < results/math500_gpt-oss-20b_high.jsonl)
  [ "$n" -ge 1500 ] && break
  .venv/bin/python run_ollama_benchmark.py --dataset math500 $ARGS \
    --output-file results/math500_gpt-oss-20b_high.jsonl >> results/log_math500_high.txt 2>&1
done
[ "$(wc -l < results/math500_gpt-oss-20b_high.jsonl)" -ge 1500 ] && echo HIGH_MATH500_DONE >> results/log_math500_high.txt
.venv/bin/python run_ollama_benchmark.py --dataset olympiadbench200 $ARGS \
  --output-file results/olympiadbench200_gpt-oss-20b_high.jsonl >> results/log_olympiadbench200_high.txt 2>&1
echo HIGH_OLYMP200_DONE >> results/log_olympiadbench200_high.txt
