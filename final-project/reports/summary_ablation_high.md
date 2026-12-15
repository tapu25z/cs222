# Ablation (paper Table 4) — gpt-oss:20b, AIME 24+25 (60 problems), reasoning HIGH vs LOW, via Ollama API

Each row removes one more component than the row above it. All variants except SymCode+ use a single attempt. High = reasoning high, 32768 output tokens (reasoning included). SymCode+ and SymCode rows come from the main high run (`results/aime2x_gpt-oss-20b.jsonl`); the two ablation variants from `results/aime2x_gpt-oss-20b_high_ablation.jsonl`. The paper's Table 4 uses GPT-5-nano, which is not on Ollama.

| Variant | Paper (GPT-5-nano) | Ours low, aime24+25 | Ours high, aime25 | Ours high, aime24 | Ours high, aime24+25 |
|---|---|---|---|---|---|
| SymCode+ (up to 2 debug turns) | 65.0 | 46.7 (28/60) | 76.7 (23/30) | 86.7 (26/30) | 81.7 (49/60) |
| No Self-Debug (= SymCode, 1 attempt) | 61.7 | 35.0 (21/60) | 60.0 (18/30) | 73.3 (22/30) | 66.7 (40/60) |
| No Verification (SymCode-NoVerify) | 58.5 | 31.7 (19/60) | 63.3 (19/30) | 80.0 (24/30) | 71.7 (43/60) |
| No SymPy, numeric Python (SymCode-NoSymPy) | 48.3 | 48.3 (29/60) | 63.3 (19/30) | 66.7 (20/30) | 65.0 (39/60) |

## Diagnostics (high, first attempt)

| Variant | Dataset | First-attempt exec OK | Truncated at 32k | Uses SymPy | Uses assert | Avg output tokens |
|---|---|---|---|---|---|---|
| SymCode | aime25 | 60.0% | 8/30 | 66.7% | 30.0% | 19457 |
| SymCode | aime24 | 73.3% | 5/30 | 83.3% | 56.7% | 18398 |
| SymCode | aime24+25 | 66.7% | 13/60 | 75.0% | 43.3% | 18928 |
| SymCode-NoVerify | aime25 | 66.7% | 5/30 | 70.0% | 0.0% | 17079 |
| SymCode-NoVerify | aime24 | 80.0% | 5/30 | 83.3% | 0.0% | 18484 |
| SymCode-NoVerify | aime24+25 | 73.3% | 10/60 | 76.7% | 0.0% | 17782 |
| SymCode-NoSymPy | aime25 | 66.7% | 8/30 | 0.0% | 0.0% | 17167 |
| SymCode-NoSymPy | aime24 | 66.7% | 6/30 | 0.0% | 0.0% | 16052 |
| SymCode-NoSymPy | aime24+25 | 66.7% | 14/60 | 0.0% | 0.0% | 16610 |

SymCode+ final exec OK on aime24+25 (high): 86.7%.

## Paired exact McNemar tests (high, aime24+25, n=60)

"A only" counts problems that A solved and B did not; "B only" counts the reverse.

| A vs B | A only | B only | p |
|---|---|---|---|
| SymCode+ vs SymCode | 9 | 0 | 0.004 |
| SymCode vs SymCode-NoVerify | 5 | 8 | 0.581 |
| SymCode-NoVerify vs SymCode-NoSymPy | 9 | 5 | 0.424 |
| SymCode vs SymCode-NoSymPy | 8 | 7 | 1.000 |
| SymCode+ vs SymCode-NoSymPy | 11 | 1 | 0.006 |
| SymCode+ vs SymCode-NoVerify | 7 | 1 | 0.070 |

## Observations

- Self-debug is the only component with a significant effect at high reasoning: SymCode+ beats single-attempt SymCode by +15.0 pp (9 vs 0, p=0.004), as in the paper (and at low: +11.7 pp, p=0.016).
- Removing verification does not hurt (71.7 vs 66.7, p=0.58); at low it was 31.7 vs 35.0 (n.s.). The paper reports -3.2 pp.
- Removing SymPy does not hurt either (65.0 vs 66.7 for SymCode, p=1.0), unlike the paper's -10.2 pp. At low, numeric Python was even better (48.3 vs 35.0) because SymPy code crashed more often; at high the gap closes: first-attempt exec OK is 66.7% for both.
- So with gpt-oss:20b the ordering SymCode+ > SymCode > NoVerify > NoSymPy from the paper's Table 4 is not reproduced, except for the self-debug step. Single-attempt variants are all within 65–72% at high (no pairwise difference significant).
- Truncation at the 32k limit (reasoning included) still affects 10–14 of 60 first attempts in every variant.
