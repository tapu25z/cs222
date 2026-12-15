# OlympiadBench 200-problem subset — LOW-reasoning reference

Subset: `data/olympiadbench/OE_TO_maths_en_COMP_subset200_seed42.jsonl` — 200 of the 674 OE_TO_maths_en_COMP problems, `random.Random(42)`, stratified by subject (largest-remainder rounding: Algebra 78, Combinatorics 46, Geometry 38, Number Theory 38), original order. Low numbers below are recomputed on exactly these 200 ids from `results/olympiadbench_gpt-oss-20b_low.jsonl` (reasoning low, SymCode+ = up to 2 debug turns), to compare with the HIGH run on the subset.

| Method | Low, subset 200 | Low, full 674 | Paper (GPT-OSS 20B, full) |
|---|---|---|---|
| CoT | 67.5 (135/200) | 68.1 (459/674) | 22.4 |
| Decomposition | 60.5 (121/200) | 65.1 (439/674) | 23.2 |
| SymCode | 56.0 (112/200) | 55.8 (376/674) | 35.2 |
| SymCode+ | 66.0 (132/200) | 66.9 (451/674) | 38.4 |

Per subject on the subset (low):

| Method | Algebra | Combinatorics | Geometry | Number Theory |
|---|---|---|---|---|
| CoT | 70.5 (55/78) | 67.4 (31/46) | 68.4 (26/38) | 60.5 (23/38) |
| Decomposition | 65.4 (51/78) | 60.9 (28/46) | 55.3 (21/38) | 55.3 (21/38) |
| SymCode | 60.3 (47/78) | 60.9 (28/46) | 55.3 (21/38) | 42.1 (16/38) |
| SymCode+ | 65.4 (51/78) | 69.6 (32/46) | 76.3 (29/38) | 52.6 (20/38) |
