# AIME 24+25 — gpt-oss:20b, reasoning HIGH, 32768 output tokens (reasoning included), via Ollama API

Final: all 60 problems × 3 runs (CoT, Decomposition, SymCode). SymCode = first attempt; SymCode+ = up to 2 self-debug turns. Truncated = stopped at the 32k limit (SymCode+: any attempt).

## Accuracy (%)

| Method | aime25 | aime24 | aime24+25 | Low (aime24+25) | Paper GPT-OSS 20B |
|---|---|---|---|---|---|
| CoT | 60.0 (18/30) | 70.0 (21/30) | 65.0 (39/60) | 48.3 | 11.6 |
| Decomposition | 66.7 (20/30) | 73.3 (22/30) | 70.0 (42/60) | 43.3 | 11.6 |
| SymCode | 60.0 (18/30) | 73.3 (22/30) | 66.7 (40/60) | 35.0 | 18.3 |
| SymCode+ | 76.7 (23/30) | 86.7 (26/30) | 81.7 (49/60) | 46.7 | 21.6 |

Low = reasoning low, same pipeline (`results/summary_low.md`; Decomposition after regrade = 43.3, 41.7 before).

## Paired exact McNemar tests (aime24+25, n=60)

| A vs B | A only | B only | p |
|---|---|---|---|
| SymCode+ vs CoT | 12 | 2 | 0.013 |
| SymCode+ vs Decomposition | 7 | 0 | 0.016 |
| SymCode+ vs SymCode | 9 | 0 | 0.004 |
| SymCode vs CoT | 8 | 7 | 1.000 |

## Tokens, truncation, self-debug

| Dataset | Method | Avg output tokens | Truncated at 32k | Debug activated |
|---|---|---|---|---|
| aime25 | CoT | 22504 | 12/30 | - |
| aime25 | Decomposition | 20280 | 10/30 | - |
| aime25 | SymCode | 19457 | 8/30 | - |
| aime25 | SymCode+ | 37312 | 9/30 | 12/30 |
| aime24 | CoT | 19180 | 9/30 | - |
| aime24 | Decomposition | 18554 | 8/30 | - |
| aime24 | SymCode | 18398 | 5/30 | - |
| aime24 | SymCode+ | 28559 | 5/30 | 8/30 |
| aime24+25 | CoT | 20842 | 21/60 | - |
| aime24+25 | Decomposition | 19417 | 18/60 | - |
| aime24+25 | SymCode | 18928 | 13/60 | - |
| aime24+25 | SymCode+ | 32936 | 14/60 | 20/60 |
