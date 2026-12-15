# gpt-oss:20b — reasoning HIGH vs LOW vs paper (Table 3), via Ollama API

High = `think: high`, 32768 output tokens (reasoning included), SymCode+ = up to 2 self-debug turns, 1 request at a time. Low = `think: low`, same pipeline and grader. SymCode = first attempt of the SymCode run; SymCode+ = after debugging. OlympiadBench-200 is a 200-problem subset of the 674 OE_TO_maths_en_COMP problems (`random.Random(42)`, stratified by subject: Algebra 78, Combinatorics 46, Geometry 38, Number Theory 38); its Low column is recomputed on the same 200 ids. Paper numbers are GPT-OSS 20B in Table 3 (full OlympiadBench, AIME 24+25).

## Accuracy (%)

| Dataset | Method | High | Low | Paper | High − Low (pp) |
|---|---|---|---|---|---|
| AIME24+25 | CoT | 65.0 (39/60) | 48.3 (29/60) | 11.6 | +16.7 |
| AIME24+25 | Decomposition | 70.0 (42/60) | 43.3 (26/60) | 11.6 | +26.7 |
| AIME24+25 | SymCode | 66.7 (40/60) | 35.0 (21/60) | 18.3 | +31.7 |
| AIME24+25 | SymCode+ | 81.7 (49/60) | 46.7 (28/60) | 21.6 | +35.0 |
| MATH-500 | CoT | 94.2 (471/500) | 90.8 (454/500) | 88.4 | +3.4 |
| MATH-500 | Decomposition | 96.4 (482/500) | 89.4 (447/500) | 86.2 | +7.0 |
| MATH-500 | SymCode | 84.4 (422/500) | 70.0 (350/500) | 90.4 | +14.4 |
| MATH-500 | SymCode+ | 95.8 (479/500) | 86.6 (433/500) | 93.2 | +9.2 |
| OlympiadBench-200 | CoT | 71.5 (143/200) | 67.5 (135/200) | 22.4 | +4.0 |
| OlympiadBench-200 | Decomposition | 73.5 (147/200) | 60.5 (121/200) | 23.2 | +13.0 |
| OlympiadBench-200 | SymCode | 61.5 (123/200) | 56.0 (112/200) | 35.2 | +5.5 |
| OlympiadBench-200 | SymCode+ | 77.0 (154/200) | 66.0 (132/200) | 38.4 | +11.0 |

## SymCode+ gain over the best prose baseline (pp)

| Dataset | High | Low | Paper |
|---|---|---|---|
| AIME24+25 | +11.7 | -1.7 | +10.0 (vs CoT/Decomp) |
| MATH-500 | -0.6 | -4.2 | +4.8 (vs CoT/Decomp) |
| OlympiadBench-200 | +3.5 | -1.5 | +15.2 (vs CoT/Decomp) |

## Paired exact McNemar tests, HIGH

"A only" = problems A solved and B did not.

| Dataset | A vs B | A only | B only | p |
|---|---|---|---|---|
| AIME24+25 | SymCode+ vs CoT | 12 | 2 | 0.0129 |
| AIME24+25 | SymCode+ vs Decomposition | 7 | 0 | 0.0156 |
| AIME24+25 | SymCode+ vs SymCode | 9 | 0 | 0.00391 |
| MATH-500 | SymCode+ vs CoT | 19 | 11 | 0.2 |
| MATH-500 | SymCode+ vs Decomposition | 7 | 10 | 0.629 |
| MATH-500 | SymCode+ vs SymCode | 57 | 0 | 1.39e-17 |
| OlympiadBench-200 | SymCode+ vs CoT | 17 | 6 | 0.0347 |
| OlympiadBench-200 | SymCode+ vs Decomposition | 15 | 8 | 0.21 |
| OlympiadBench-200 | SymCode+ vs SymCode | 31 | 0 | 9.31e-10 |

## Tokens, truncation, self-debug (HIGH)

| Dataset | Method | Avg output tokens | Truncated at 32k | Debug activated | First-attempt exec OK |
|---|---|---|---|---|---|
| AIME24+25 | CoT | 20842 | 21/60 | - | - |
| AIME24+25 | Decomposition | 19417 | 18/60 | - | - |
| AIME24+25 | SymCode | 18928 | 13/60 | - | 66.7% |
| AIME24+25 | SymCode+ | 32936 | 14/60 | 20/60 | - |
| MATH-500 | CoT | 5311 | 18/500 | - | - |
| MATH-500 | Decomposition | 4477 | 9/500 | - | - |
| MATH-500 | SymCode | 7016 | 13/500 | - | 86.4% |
| MATH-500 | SymCode+ | 8730 | 13/500 | 68/500 | - |
| OlympiadBench-200 | CoT | 15100 | 44/200 | - | - |
| OlympiadBench-200 | Decomposition | 13654 | 44/200 | - | - |
| OlympiadBench-200 | SymCode | 15500 | 39/200 | - | 67.0% |
| OlympiadBench-200 | SymCode+ | 26092 | 39/200 | 66/200 | - |

## OlympiadBench-200 by subject (HIGH, with LOW in brackets)

| Method | Algebra | Combinatorics | Geometry | Number Theory |
|---|---|---|---|---|
| CoT | 70.5 (55/78) [70.5] | 71.7 (33/46) [67.4] | 81.6 (31/38) [68.4] | 63.2 (24/38) [60.5] |
| Decomposition | 74.4 (58/78) [65.4] | 71.7 (33/46) [60.9] | 81.6 (31/38) [55.3] | 65.8 (25/38) [55.3] |
| SymCode | 55.1 (43/78) [60.3] | 63.0 (29/46) [60.9] | 68.4 (26/38) [55.3] | 65.8 (25/38) [42.1] |
| SymCode+ | 71.8 (56/78) [65.4] | 76.1 (35/46) [69.6] | 84.2 (32/38) [76.3] | 81.6 (31/38) [52.6] |
