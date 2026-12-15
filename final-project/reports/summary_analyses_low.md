# Extra analyses — gpt-oss:20b, reasoning low, Ollama API

Sources: `results/{math500,olympiadbench}_gpt-oss-20b_low.jsonl`; for AIME, CoT/Decomposition from `aime2x_gpt-oss-20b_low.jsonl` and SymCode/SymCode+ from `aime2x_gpt-oss-20b_low_plus.jsonl` (its first attempts are identical to the 1-attempt SymCode rows: 7/30 and 14/30). Grading: `method.extractor.check_exact_match`.

## 1. Average output tokens per problem (paper §5.3)

Output tokens include the hidden reasoning. SymCode = first attempt only; SymCode+ = all attempts summed.

| Method | math500 | olympiadbench | aime25 | aime24 | aime24+25 |
|---|---|---|---|---|---|
| CoT | 682 | 1313 | 2219 | 1862 | 2041 |
| Decomposition | 644 | 1098 | 1952 | 1877 | 1914 |
| SymCode | 639 | 887 | 1193 | 1504 | 1348 |
| SymCode+ | 837 | 1151 | 1721 | 1951 | 1836 |
| SymCode+ calls/problem | 1.33 | 1.35 | 1.60 | 1.57 | 1.58 |

## 2. SymCode+ self-debug loop (paper §5.5)

Debug activates when the first attempt's code does not run cleanly or prints no answer (wrong-but-clean answers are not debugged). 'Fixed in round k' = problem graded correct (stored run-time grade) whose final answer came from attempt k+1. Exec status is per attempt.

| Dataset | n | Debug activated | 1st-attempt correct | Fixed in round 1 | Fixed in round 2 | Still wrong after debug | Final correct | Exec OK after round 1 | Exec OK after round 2 |
|---|---|---|---|---|---|---|---|---|---|
| math500 | 500 | 122 (24.4%) | 350 | 67 | 16 | 39 | 433 (86.6%) | 81/122 | 101/122 |
| olympiadbench | 674 | 171 (25.4%) | 376 | 63 | 12 | 96 | 451 (66.9%) | 106/171 | 140/171 |
| aime25 | 30 | 12 (40.0%) | 7 | 4 | 1 | 7 | 12 (40.0%) | 6/12 | 8/12 |
| aime24 | 30 | 10 (33.3%) | 14 | 1 | 1 | 8 | 16 (53.3%) | 3/10 | 6/10 |
| aime24+25 | 60 | 22 (36.7%) | 21 | 5 | 2 | 15 | 28 (46.7%) | 9/22 | 14/22 |


## 3. OlympiadBench accuracy per subfield

The 674 OE_TO_maths_en_COMP problems carry only a subfield label (no finer field).

| Method | Algebra (n=264) | Combinatorics (n=154) | Geometry (n=129) | Number Theory (n=127) | All |
|---|---|---|---|---|---|
| CoT | 76.1% (201/264) | 56.5% (87/154) | 63.6% (82/129) | 70.1% (89/127) | 68.1% |
| Decomposition | 74.6% (197/264) | 54.5% (84/154) | 60.5% (78/129) | 63.0% (80/127) | 65.1% |
| SymCode | 64.4% (170/264) | 46.8% (72/154) | 48.8% (63/129) | 55.9% (71/127) | 55.8% |
| SymCode+ | 72.3% (191/264) | 57.8% (89/154) | 62.8% (81/129) | 70.9% (90/127) | 66.9% |

Debug activation and avg tokens per subfield (SymCode+):

| Subfield | Debug activated | SymCode→SymCode+ gain (pp) | Avg CoT tokens | Avg SymCode+ tokens |
|---|---|---|---|---|
| Algebra | 20.1% | +8.0 | 1134 | 1055 |
| Combinatorics | 26.6% | +11.0 | 1451 | 1147 |
| Geometry | 31.8% | +14.0 | 1409 | 1429 |
| Number Theory | 28.3% | +15.0 | 1421 | 1072 |

## 4. Error categories (paper §5.4)

### aime24+25

SymCode first attempt: 39 failures of 60

| Category | Count | Share of failures |
|---|---|---|
| crash (exception) | 19 | 48.7% |
| ran cleanly, wrong answer | 17 | 43.6% |
| ran, no answer printed | 2 | 5.1% |
| timeout (>30 s) | 1 | 2.6% |

Exception types: AttributeError 4, no code block in reply 3, ValueError 3, AssertionError 3, IndexError 2, TypeError 1, SympifyError 1, SyntaxError 1, NonSquareMatrixError 1

CoT: 31 failures of 60 — wrong answer 30 (96.8%), no boxed answer 1 (3.2%)

Decomposition: 34 failures of 60 — wrong answer 32 (94.1%), no boxed answer 2 (5.9%)

SymCode+ remaining failures by final exec status: ran cleanly, wrong 24, error 6, timeout 2

### aime25

SymCode first attempt: 23 failures of 30

| Category | Count | Share of failures |
|---|---|---|
| ran cleanly, wrong answer | 11 | 47.8% |
| crash (exception) | 10 | 43.5% |
| ran, no answer printed | 1 | 4.3% |
| timeout (>30 s) | 1 | 4.3% |

Exception types: no code block in reply 3, ValueError 2, AttributeError 1, TypeError 1, SympifyError 1, AssertionError 1, IndexError 1

CoT: 16 failures of 30 — wrong answer 16 (100.0%)

Decomposition: 21 failures of 30 — wrong answer 19 (90.5%), no boxed answer 2 (9.5%)

SymCode+ remaining failures by final exec status: ran cleanly, wrong 14, error 3, timeout 1

### aime24

SymCode first attempt: 16 failures of 30

| Category | Count | Share of failures |
|---|---|---|
| crash (exception) | 9 | 56.2% |
| ran cleanly, wrong answer | 6 | 37.5% |
| ran, no answer printed | 1 | 6.2% |

Exception types: AttributeError 3, AssertionError 2, IndexError 1, ValueError 1, SyntaxError 1, NonSquareMatrixError 1

CoT: 15 failures of 30 — wrong answer 14 (93.3%), no boxed answer 1 (6.7%)

Decomposition: 13 failures of 30 — wrong answer 13 (100.0%)

SymCode+ remaining failures by final exec status: ran cleanly, wrong 10, error 3, timeout 1

### olympiadbench

SymCode first attempt: 298 failures of 674

| Category | Count | Share of failures |
|---|---|---|
| crash (exception) | 146 | 49.0% |
| ran cleanly, wrong answer | 127 | 42.6% |
| ran, no answer printed | 17 | 5.7% |
| timeout (>30 s) | 8 | 2.7% |

Exception types: no code block in reply 36, AssertionError 28, AttributeError 23, TypeError 20, NameError 11, ValueError 10, IndexError 9, NotImplementedError 3, SyntaxError 2, KeyError 2, NonSquareMatrixError 1, ZeroDivisionError 1

CoT: 215 failures of 674 — wrong answer 201 (93.5%), no boxed answer 14 (6.5%)

Decomposition: 235 failures of 674 — wrong answer 221 (94.0%), no boxed answer 14 (6.0%)

SymCode+ remaining failures by final exec status: ran cleanly, wrong 192, error 23, timeout 6, no_answer 2

### math500

SymCode first attempt: 150 failures of 500

| Category | Count | Share of failures |
|---|---|---|
| crash (exception) | 113 | 75.3% |
| ran cleanly, wrong answer | 28 | 18.7% |
| ran, no answer printed | 6 | 4.0% |
| timeout (>30 s) | 3 | 2.0% |

Exception types: AssertionError 29, AttributeError 24, TypeError 14, no code block in reply 12, IndexError 7, ValueError 6, NameError 6, KeyError 5, SyntaxError 5, NotImplementedError 3, RecursionError 1, ShapeError 1

CoT: 46 failures of 500 — wrong answer 42 (91.3%), no boxed answer 4 (8.7%)

Decomposition: 53 failures of 500 — wrong answer 49 (92.5%), no boxed answer 4 (7.5%)

SymCode+ remaining failures by final exec status: ran cleanly, wrong 46, error 19, timeout 1, no_answer 1

