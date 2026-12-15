## Ablation (paper Table 4) — gpt-oss:20b, reasoning low, AIME 24+25 (60 problems), via Ollama API

Each row removes one more component than the row above it. All variants except SymCode+ use a single attempt (no self-debug loop).
The paper's Table 4 uses GPT-5-nano, which is not available on Ollama, so we used gpt-oss:20b (the same model as our main tables).

| Variant | Paper (GPT-5-nano) | Ours aime25 | Ours aime24 | Ours aime24+25 |
|---|---|---|---|---|
| SymCode+ (up to 2 debug turns) | 65.0 | 40.0 (12/30) | 53.3 (16/30) | 46.7 (28/60) |
| No Self-Debug (= SymCode, 1 attempt) | 61.7 | 23.3 (7/30) | 46.7 (14/30) | 35.0 (21/60) |
| No Verification (SymCode-NoVerify) | 58.5 | 30.0 (9/30) | 33.3 (10/30) | 31.7 (19/60) |
| No SymPy, numeric Python (SymCode-NoSymPy) | 48.3 | 40.0 (12/30) | 56.7 (17/30) | 48.3 (29/60) |

## Diagnostics for the ablation variants

| Variant | Dataset | First-attempt exec OK | Uses SymPy | Uses assert | Avg output tokens |
|---|---|---|---|---|---|
| No Verification | aime25 | 60.0% | 83.3% | 0.0% | 1230 |
| No Verification | aime24 | 66.7% | 96.7% | 0.0% | 1390 |
| No Verification | aime24+25 | 63.3% | 90.0% | 0.0% | 1310 |
| No SymPy | aime25 | 73.3% | 0.0% | 0.0% | 1177 |
| No SymPy | aime24 | 93.3% | 3.3% | 0.0% | 1349 |
| No SymPy | aime24+25 | 83.3% | 1.7% | 0.0% | 1263 |

For comparison: SymCode (1 attempt) first-attempt exec OK on aime24+25 is 63.3%, and SymCode+ final exec OK is 86.7%.

## Paired exact McNemar tests (aime24+25, n=60)

"A only" counts problems that A solved and B did not; "B only" counts the reverse.

| A vs B | A only | B only | p |
|---|---|---|---|
| SymCode+ vs SymCode | 7 | 0 | 0.016 |
| SymCode vs No Verification | 9 | 7 | 0.80 |
| No Verification vs No SymPy | 5 | 15 | 0.041 |
| SymCode vs No SymPy | 3 | 11 | 0.057 |
| SymCode+ vs No SymPy | 5 | 6 | 1.00 |

## Observations

- The self-debug loop helps significantly (+11.7 pp, p=0.016), which agrees with the paper's ordering.
- Removing verification (asserts and checks) has no significant effect (-3.3 pp, p=0.80).
- Unlike the paper, dropping SymPy does not hurt. Numeric Python scores 48.3%: above single-attempt SymCode, and on par with SymCode+, without any debug loop. Most of the gain comes from code that runs: first-attempt exec OK rises from 63% to 83%.
- With low reasoning effort, SymPy calls are the main source of crashes and timeouts for gpt-oss:20b on AIME.
- The run hit 5 transient Ollama HTTP 500 errors. All of them were retried automatically, and every one of the 120 rows completed.
