# SymCode reproduction — gpt-oss:20b, thinking low, Ollama API

SymCode = one attempt; SymCode+ = up to 2 self-debugging turns. Paper uses reasoning "high".

## A. Accuracy on all problems (%)

| Method | MATH500 | OlympiadBench | AIME25 | AIME24 | AIME 24+25 | Paper MATH500 | Paper OlympiadBench | Paper AIME 24+25 |
|---|---|---|---|---|---|---|---|---|
| CoT | 90.8 (454/500) | 68.1 (459/674) | 46.7 (14/30) | 50.0 (15/30) | 48.3 (29/60) | 88.4 | 22.4 | 11.6 |
| Decomposition | 89.4 (447/500) | 65.1 (439/674) | 30.0 (9/30) | 56.7 (17/30) | 43.3 (26/60) | 86.2 | 23.2 | 11.6 |
| SymCode | 70.0 (350/500) | 55.8 (376/674) | 23.3 (7/30) | 46.7 (14/30) | 35.0 (21/60) | 90.4 | 35.2 | 18.3 |
| SymCode+ | 86.6 (433/500) | 66.9 (451/674) | 40.0 (12/30) | 53.3 (16/30) | 46.7 (28/60) | 93.2 | 38.4 | 21.6 |

SymCode+ vs CoT (McNemar exact, discordant pairs SymCode+-only / CoT-only): MATH500 19/40 (p=0.009), OlympiadBench 62/70 (p=0.54), AIME 24+25 8/9 (p=1.0).

## B. Only problems whose script ran successfully

| | MATH500 | OlympiadBench | AIME25 | AIME24 | AIME 24+25 |
|---|---|---|---|---|---|
| SymCode: scripts that ran | 378/500 (75.6%) | 503/674 (74.6%) | 18/30 (60.0%) | 20/30 (66.7%) | 38/60 (63.3%) |
| SymCode accuracy on those | 92.6 (350/378) | 74.8 (376/503) | 38.9 (7/18) | 70.0 (14/20) | 55.3 (21/38) |
| CoT on the same problems | 93.4 (353/378) | 73.0 (367/503) | 50.0 (9/18) | 50.0 (10/20) | 50.0 (19/38) |
| SymCode+: scripts that ran (final) | 479/500 (95.8%) | 643/674 (95.4%) | 26/30 (86.7%) | 26/30 (86.7%) | 52/60 (86.7%) |
| SymCode+ accuracy on those | 90.4 (433/479) | 70.1 (451/643) | 46.2 (12/26) | 61.5 (16/26) | 53.8 (28/52) |
| CoT on the same problems | 91.9 (440/479) | 69.5 (447/643) | 46.2 (12/26) | 50.0 (13/26) | 48.1 (25/52) |

## C. Avg output tokens per problem (incl. reasoning)

| | MATH500 | OlympiadBench | AIME 24+25 |
|---|---|---|---|
| CoT | 682 | 1313 | 2041 |
| Decomposition | 644 | 1098 | 1914 |
| SymCode | 639 | 887 | 1348 |
| SymCode+ | 837 | 1151 | 1836 |

## D. OlympiadBench by subfield

| Method | Algebra | Combinatorics | Geometry | Number Theory |
|---|---|---|---|---|
| CoT | 76.1 | 56.5 | 63.6 | 70.1 |
| Decomposition | 74.6 | 54.5 | 60.5 | 63.0 |
| SymCode | 64.4 | 46.8 | 48.8 | 55.9 |
| SymCode+ | 72.3 | 57.8 | 62.8 | 70.9 |
