# Per-problem selection by answer agreement — gpt-oss:20b (offline, no new API calls)

Combines the three existing runs per problem: CoT, Decomposition, SymCode+ (SymCode with up to 2 self-debug turns). Two answers agree if they are identical or `check_exact_match` says they are equivalent (either direction, 5 s limit). The selected answer is always one method's prediction, so its correctness is that method's stored grade (no regrading).

- **Vote:** majority of the 3 answers (an answer with ≥2 agreeing methods). If there is no majority: SymCode+ if its final code ran successfully, else the fallback prose method (Decomposition at high, CoT at low; chosen by AIME accuracy).
- **SymCode+ unless overruled:** take SymCode+, except when CoT and Decomposition agree with each other and disagree with SymCode+ (then take their answer).
- **Cost** of both rules = the sum of the 3 methods' output tokens (all three must run).

## Accuracy (%)

| Dataset | Reasoning | n | CoT | Decomposition | SymCode+ | Vote | SymCode+ unless overruled | Any correct (ceiling) |
|---|---|---|---|---|---|---|---|---|
| AIME24+25 | high | 60 | 65.0 | 70.0 | 81.7 | **81.7** | **81.7** | 85.0 |
| MATH-500 | high | 500 | 94.2 | 96.4 | 95.8 | **97.4** | **97.4** | 98.2 |
| OlympiadBench-200 | high | 200 | 71.5 | 73.5 | 77.0 | **80.0** | **79.0** | 82.0 |
| AIME24+25 | low | 60 | 48.3 | 43.3 | 46.7 | **55.0** | **53.3** | 66.7 |
| MATH-500 | low | 500 | 90.8 | 89.4 | 86.6 | **92.8** | **92.6** | 95.8 |
| OlympiadBench-674 | low | 674 | 68.1 | 65.1 | 66.9 | **73.1** | **73.0** | 80.6 |

## Paired exact McNemar tests vs the best single method

| Dataset | Reasoning | Rule | Best single | Rule only | Best only | p |
|---|---|---|---|---|---|---|
| AIME24+25 | high | Vote | SymCode+ | 0 | 0 | 1 |
| AIME24+25 | high | SymCode+ unless overruled | SymCode+ | 0 | 0 | 1 |
| MATH-500 | high | Vote | Decomposition | 7 | 2 | 0.18 |
| MATH-500 | high | SymCode+ unless overruled | Decomposition | 7 | 2 | 0.18 |
| OlympiadBench-200 | high | Vote | SymCode+ | 6 | 0 | 0.0312 |
| OlympiadBench-200 | high | SymCode+ unless overruled | SymCode+ | 4 | 0 | 0.125 |
| AIME24+25 | low | Vote | CoT | 8 | 4 | 0.388 |
| AIME24+25 | low | SymCode+ unless overruled | CoT | 8 | 5 | 0.581 |
| MATH-500 | low | Vote | CoT | 16 | 6 | 0.0525 |
| MATH-500 | low | SymCode+ unless overruled | CoT | 16 | 7 | 0.0931 |
| OlympiadBench-674 | low | Vote | CoT | 54 | 20 | 9.61e-05 |
| OlympiadBench-674 | low | SymCode+ unless overruled | CoT | 55 | 22 | 0.000217 |

## Agreement as a confidence signal

| Dataset | Reasoning | All 3 agree | Accuracy when all agree | Exactly 2 agree | Vote accuracy when 2 agree | No agreement | Accuracy (fallback) when none agree |
|---|---|---|---|---|---|---|---|
| AIME24+25 | high | 34 (56.7%) | 100.0 | 9 (15.0%) | 100.0 | 17 (28.3%) | 35.3 |
| MATH-500 | high | 446 (89.2%) | 99.3 | 37 (7.4%) | 97.3 | 17 (3.4%) | 47.1 |
| OlympiadBench-200 | high | 127 (63.5%) | 97.6 | 22 (11.0%) | 90.9 | 51 (25.5%) | 31.4 |
| AIME24+25 | low | 15 (25.0%) | 93.3 | 17 (28.3%) | 82.4 | 28 (46.7%) | 17.9 |
| MATH-500 | low | 383 (76.6%) | 99.5 | 82 (16.4%) | 90.2 | 35 (7.0%) | 25.7 |
| OlympiadBench-674 | low | 333 (49.4%) | 95.8 | 187 (27.7%) | 69.5 | 154 (22.8%) | 28.6 |

## Average output tokens per problem

| Dataset | Reasoning | CoT | Decomposition | SymCode+ | Vote / overrule (sum of 3) |
|---|---|---|---|---|---|
| AIME24+25 | high | 20842 | 19417 | 32936 | 73195 |
| MATH-500 | high | 5311 | 4477 | 8730 | 18517 |
| OlympiadBench-200 | high | 15100 | 13654 | 26092 | 54845 |
| AIME24+25 | low | 2041 | 1914 | 1836 | 5791 |
| MATH-500 | low | 682 | 644 | 837 | 2163 |
| OlympiadBench-674 | low | 1313 | 1098 | 1151 | 3562 |

## Takeaways

- Voting over the 3 methods is never worse than the best single method and is the best policy overall: +1.0 (MATH-500 high), +3.0 (OlympiadBench-200 high, p=0.031), 0 (AIME high, where all disagreements are already solved by SymCode+), and at low +6.7 (AIME), +2.0 (MATH-500, p=0.053), +5.0 (OlympiadBench-674, p<0.001).
- Agreement is a strong confidence signal: when all 3 methods agree the answer is right 93–100% of the time; when no two agree, accuracy drops to 18–47%. About 3–47% of problems fall in the "no agreement" group, depending on dataset difficulty, which is where any further compute (more samples, Lean or other verification) would pay off.
- Cost: voting needs all 3 runs (2.1–3.2× the tokens of SymCode+ alone, 3.0–4.1× those of the cheapest prose method). Cost-matched comparison: at low reasoning, voting on MATH-500 (2.2k tokens, 92.8%) is below single-method high CoT (5.3k tokens, 94.2%) and Decomposition (4.5k, 96.4%); on OlympiadBench, low voting (3.6k tokens, 73.1% on 674) is close to high single methods (13.7–26k tokens, 71.5–77.0% on the 200 subset; different problem sets, indicative only).
- The ceiling (any method correct) is only 0.8–3.3 pp above voting at high, so method diversity is nearly exhausted there; at low the gap is 3–12 pp.
