# Accuracy by subject — gpt-oss:20b, Ollama API

SymCode = first attempt; SymCode+ = after up to 2 self-debug turns. High = `think: high`, 32k tokens; Low = `think: low`. Same grader everywhere.

## MATH-500, reasoning HIGH

| Subject | n | CoT | Decomposition | SymCode | SymCode+ | SymCode+ − best prose (pp) |
|---|---|---|---|---|---|---|
| Algebra | 124 | 99.2 (123/124) | 100.0 (124/124) | 93.5 (116/124) | 98.4 (122/124) | -1.6 |
| Intermediate Algebra | 97 | 89.7 (87/97) | 95.9 (93/97) | 81.4 (79/97) | 94.8 (92/97) | -1.0 |
| Prealgebra | 82 | 95.1 (78/82) | 97.6 (80/82) | 87.8 (72/82) | 95.1 (78/82) | -2.4 |
| Precalculus | 56 | 89.3 (50/56) | 89.3 (50/56) | 71.4 (40/56) | 94.6 (53/56) | +5.4 |
| Geometry | 41 | 85.4 (35/41) | 87.8 (36/41) | 65.9 (27/41) | 82.9 (34/41) | -4.9 |
| Counting & Probability | 38 | 94.7 (36/38) | 97.4 (37/38) | 92.1 (35/38) | 100.0 (38/38) | +2.6 |
| Number Theory | 62 | 100.0 (62/62) | 100.0 (62/62) | 85.5 (53/62) | 100.0 (62/62) | +0.0 |
| All | 500 | 94.2 (471/500) | 96.4 (482/500) | 84.4 (422/500) | 95.8 (479/500) | -0.6 |

## MATH-500, reasoning LOW

| Subject | n | CoT | Decomposition | SymCode | SymCode+ | SymCode+ − best prose (pp) |
|---|---|---|---|---|---|---|
| Algebra | 124 | 99.2 (123/124) | 97.6 (121/124) | 75.8 (94/124) | 91.1 (113/124) | -8.1 |
| Intermediate Algebra | 97 | 86.6 (84/97) | 84.5 (82/97) | 57.7 (56/97) | 82.5 (80/97) | -4.1 |
| Prealgebra | 82 | 95.1 (78/82) | 93.9 (77/82) | 75.6 (62/82) | 91.5 (75/82) | -3.7 |
| Precalculus | 56 | 80.4 (45/56) | 76.8 (43/56) | 71.4 (40/56) | 80.4 (45/56) | +0.0 |
| Geometry | 41 | 70.7 (29/41) | 75.6 (31/41) | 56.1 (23/41) | 70.7 (29/41) | -4.9 |
| Counting & Probability | 38 | 94.7 (36/38) | 84.2 (32/38) | 78.9 (30/38) | 92.1 (35/38) | -2.6 |
| Number Theory | 62 | 95.2 (59/62) | 98.4 (61/62) | 72.6 (45/62) | 90.3 (56/62) | -8.1 |
| All | 500 | 90.8 (454/500) | 89.4 (447/500) | 70.0 (350/500) | 86.6 (433/500) | -4.2 |

## OlympiadBench full (674), reasoning LOW

| Subfield | n | CoT | Decomposition | SymCode | SymCode+ | SymCode+ − best prose (pp) |
|---|---|---|---|---|---|---|
| Algebra | 264 | 76.1 (201/264) | 74.6 (197/264) | 64.4 (170/264) | 72.3 (191/264) | -3.8 |
| Combinatorics | 154 | 56.5 (87/154) | 54.5 (84/154) | 46.8 (72/154) | 57.8 (89/154) | +1.3 |
| Geometry | 129 | 63.6 (82/129) | 60.5 (78/129) | 48.8 (63/129) | 62.8 (81/129) | -0.8 |
| Number Theory | 127 | 70.1 (89/127) | 63.0 (80/127) | 55.9 (71/127) | 70.9 (90/127) | +0.8 |
| All | 674 | 68.1 (459/674) | 65.1 (439/674) | 55.8 (376/674) | 66.9 (451/674) | -1.2 |

## OlympiadBench-200 subset, reasoning HIGH

| Subfield | n | CoT | Decomposition | SymCode | SymCode+ | SymCode+ − best prose (pp) |
|---|---|---|---|---|---|---|
| Algebra | 78 | 70.5 (55/78) | 74.4 (58/78) | 55.1 (43/78) | 71.8 (56/78) | -2.6 |
| Combinatorics | 46 | 71.7 (33/46) | 71.7 (33/46) | 63.0 (29/46) | 76.1 (35/46) | +4.3 |
| Geometry | 38 | 81.6 (31/38) | 81.6 (31/38) | 68.4 (26/38) | 84.2 (32/38) | +2.6 |
| Number Theory | 38 | 63.2 (24/38) | 65.8 (25/38) | 65.8 (25/38) | 81.6 (31/38) | +15.8 |
| All | 200 | 71.5 (143/200) | 73.5 (147/200) | 61.5 (123/200) | 77.0 (154/200) | +3.5 |

AIME has no subject labels, so it is not broken down. Per-subject n is small for some cells (e.g. MATH-500 Geometry 41, Counting & Probability 38); differences of a few points there are within noise.
