# Offline router analysis — gpt-oss:20b (no new API calls)

Question: would choosing the method by problem type beat any single method? Computed from existing runs (High = `think: high`, 32k tokens; Low = `think: low`). SymCode+ = SymCode with up to 2 self-debug turns.

Routers:

- **(a) Rule router (fixed rule, no per-dataset tuning):** algebra-type subjects (MATH-500 Algebra, Intermediate Algebra, Prealgebra; OlympiadBench Algebra) go to the best prose method, everything else to SymCode+. The prose method is fixed per reasoning level by its accuracy on AIME 24+25, which is not part of this evaluation: Decomposition at high (70.0 vs CoT 65.0), CoT at low (48.3 vs Decomposition 43.3). The rule itself comes from the earlier per-subject finding that SymCode+ never beats prose on algebra; that finding was made on these same datasets, so (a) is not fully held out.
- **(b) Oracle by subject:** the best of the 3 methods per subject, picked on the test results themselves. Optimistic upper bound for any subject-level router.
- **(c) Per-problem oracle:** a problem counts as solved if any of the 3 methods solves it. Ceiling for any router over these 3 methods.

Token cost = average output tokens (reasoning included) of the method the router picks; SymCode+ counts all its attempts.

## Accuracy (%) and token cost

| Dataset | Reasoning | n | CoT | Decomposition | SymCode+ | (a) Rule router | (b) Oracle by subject | (c) Per-problem oracle |
|---|---|---|---|---|---|---|---|---|
| MATH-500 | high | 500 | 94.2 | 96.4 | 95.8 | **96.8** | 97.2 | 98.2 |
| MATH-500 | low | 500 | 90.8 | 89.4 | 86.6 | **90.0** | 91.6 | 95.8 |
| OlympiadBench-200 | high | 200 | 71.5 | 73.5 | 77.0 | **78.0** | 78.0 | 82.0 |
| OlympiadBench-200 | low | 200 | 67.5 | 60.5 | 66.0 | **68.0** | 69.5 | 79.0 |
| OlympiadBench-674 | low | 674 | 68.1 | 65.1 | 66.9 | **68.4** | 68.5 | 80.6 |

## Paired exact McNemar tests for the rule router (a)

| Dataset | Reasoning | Router vs | Router only | Other only | p |
|---|---|---|---|---|---|
| MATH-500 | high | SymCode+ | 6 | 1 | 0.125 |
| MATH-500 | high | Decomposition | 6 | 4 | 0.754 |
| MATH-500 | high | CoT | 20 | 7 | 0.0192 |
| MATH-500 | low | SymCode+ | 23 | 6 | 0.00232 |
| MATH-500 | low | CoT | 13 | 17 | 0.585 |
| MATH-500 | low | Decomposition | 24 | 21 | 0.766 |
| OlympiadBench-200 | high | SymCode+ | 6 | 4 | 0.754 |
| OlympiadBench-200 | high | Decomposition | 11 | 2 | 0.0225 |
| OlympiadBench-200 | high | CoT | 17 | 4 | 0.0072 |
| OlympiadBench-200 | low | SymCode+ | 10 | 6 | 0.454 |
| OlympiadBench-200 | low | CoT | 11 | 10 | 1 |
| OlympiadBench-200 | low | Decomposition | 32 | 17 | 0.0444 |
| OlympiadBench-674 | low | SymCode+ | 30 | 20 | 0.203 |
| OlympiadBench-674 | low | CoT | 42 | 40 | 0.912 |
| OlympiadBench-674 | low | Decomposition | 80 | 58 | 0.0735 |

## Average output tokens per problem

| Dataset | Reasoning | CoT | Decomposition | SymCode+ | (a) Rule router |
|---|---|---|---|---|---|
| MATH-500 | high | 5311 | 4477 | 8730 | 6199 |
| MATH-500 | low | 682 | 644 | 837 | 752 |
| OlympiadBench-200 | high | 15100 | 13654 | 26092 | 21052 |
| OlympiadBench-200 | low | 1372 | 1128 | 1177 | 1203 |
| OlympiadBench-674 | low | 1313 | 1098 | 1151 | 1182 |

## Subject choices of the oracle-by-subject router (b)

| Dataset | Reasoning | Best method per subject |
|---|---|---|
| MATH-500 | high | Algebra: Decomposition; Counting & Probability: SymCode+; Geometry: Decomposition; Intermediate Algebra: Decomposition; Number Theory: CoT; Prealgebra: Decomposition; Precalculus: SymCode+ |
| MATH-500 | low | Algebra: CoT; Counting & Probability: CoT; Geometry: Decomposition; Intermediate Algebra: CoT; Number Theory: Decomposition; Prealgebra: CoT; Precalculus: CoT |
| OlympiadBench-200 | high | Algebra: Decomposition; Combinatorics: SymCode+; Geometry: SymCode+; Number Theory: SymCode+ |
| OlympiadBench-200 | low | Algebra: CoT; Combinatorics: SymCode+; Geometry: SymCode+; Number Theory: CoT |
| OlympiadBench-674 | low | Algebra: CoT; Combinatorics: SymCode+; Geometry: CoT; Number Theory: SymCode+ |
