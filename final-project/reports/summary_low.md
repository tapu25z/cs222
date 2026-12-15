## Accuracy (%) — gpt-oss:20b, reasoning low, SymCode one attempt, SymCode+ up to 2 debug turns, via Ollama API

| Method | math500 | olympiadbench | aime25 | aime24 | aime24+25 |
|---|---|---|---|---|---|
| CoT | 90.8 (454/500) | 68.1 (459/674) | 46.7 (14/30) | 50.0 (15/30) | 48.3 (29/60) |
| Decomposition | 89.4 (447/500) | 65.1 (439/674) | 30.0 (9/30) | 56.7 (17/30) | 43.3 (26/60) |
| SymCode | 70.0 (350/500) | 55.8 (376/674) | 23.3 (7/30) | 46.7 (14/30) | 35.0 (21/60) |
| SymCode+ | 86.6 (433/500) | 66.9 (451/674) | 40.0 (12/30) | 53.3 (16/30) | 46.7 (28/60) |

## Comparison with the paper (Table 3, GPT-OSS 20B)

| Dataset | Method | Paper | Ours | Diff (pp) |
|---|---|---|---|---|
| math500 | CoT | 88.4 | 90.8 | +2.4 |
| math500 | Decomposition | 86.2 | 89.4 | +3.2 |
| math500 | SymCode | 90.4 | 70.0 | -20.4 |
| math500 | SymCode+ | 93.2 | 86.6 | -6.6 |
| math500 | ToT | 87.0 | - | - |
| olympiadbench | CoT | 22.4 | 68.1 | +45.7 |
| olympiadbench | Decomposition | 23.2 | 65.1 | +41.9 |
| olympiadbench | SymCode | 35.2 | 55.8 | +20.6 |
| olympiadbench | SymCode+ | 38.4 | 66.9 | +28.5 |
| olympiadbench | ToT | 24.8 | - | - |
| aime24+25 | CoT | 11.6 | 48.3 | +36.7 |
| aime24+25 | Decomposition | 11.6 | 43.3 | +31.7 |
| aime24+25 | SymCode | 18.3 | 35.0 | +16.7 |
| aime24+25 | SymCode+ | 21.6 | 46.7 | +25.1 |
| aime24+25 | ToT | 10.0 | - | - |

Gain of SymCode+ over best prose baseline on math500: ours -4.2 pp (vs CoT); paper +4.8 pp (vs best of CoT/ToT/Decomposition).

Gain of SymCode+ over best prose baseline on olympiadbench: ours -1.2 pp (vs CoT); paper +13.6 pp (vs best of CoT/ToT/Decomposition).

Gain of SymCode+ over best prose baseline on aime24+25: ours -1.7 pp (vs CoT); paper +10.0 pp (vs best of CoT/ToT/Decomposition).

## Efficiency and SymCode diagnostics

| Dataset | Method | Avg output tokens (incl. reasoning) | Truncated at token limit | Debug loop activated | Final code exec OK |
|---|---|---|---|---|---|
| math500 | CoT | 682 | 0.0% | - | - |
| math500 | Decomposition | 644 | 0.0% | - | - |
| math500 | SymCode | 639 | 0.0% | - | 75.6% |
| math500 | SymCode+ | 837 | 0.0% | 24.4% | 95.8% |
| olympiadbench | CoT | 1313 | 0.0% | - | - |
| olympiadbench | Decomposition | 1098 | 0.0% | - | - |
| olympiadbench | SymCode | 887 | 0.0% | - | 74.6% |
| olympiadbench | SymCode+ | 1151 | 0.0% | 25.4% | 95.4% |
| aime25 | CoT | 2219 | 0.0% | - | - |
| aime25 | Decomposition | 1952 | 0.0% | - | - |
| aime25 | SymCode | 1193 | 0.0% | - | 60.0% |
| aime25 | SymCode+ | 1721 | 0.0% | 40.0% | 86.7% |
| aime24 | CoT | 1862 | 0.0% | - | - |
| aime24 | Decomposition | 1877 | 0.0% | - | - |
| aime24 | SymCode | 1504 | 0.0% | - | 66.7% |
| aime24 | SymCode+ | 1951 | 0.0% | 33.3% | 86.7% |
| aime24+25 | CoT | 2041 | 0.0% | - | - |
| aime24+25 | Decomposition | 1914 | 0.0% | - | - |
| aime24+25 | SymCode | 1348 | 0.0% | - | 63.3% |
| aime24+25 | SymCode+ | 1836 | 0.0% | 36.7% | 86.7% |

## OlympiadBench by subfield

| Method | Algebra | Combinatorics | Geometry | Number Theory |
|---|---|---|---|---|
| CoT | 76.1 (201/264) | 56.5 (87/154) | 63.6 (82/129) | 70.1 (89/127) |
| Decomposition | 74.6 (197/264) | 54.5 (84/154) | 60.5 (78/129) | 63.0 (80/127) |
| SymCode | 64.4 (170/264) | 46.8 (72/154) | 48.8 (63/129) | 55.9 (71/127) |
| SymCode+ | 72.3 (191/264) | 57.8 (89/154) | 62.8 (81/129) | 70.9 (90/127) |
