## Accuracy (%) — gpt-oss:20b, reasoning low, SymCode one attempt, SymCode+ up to 2 debug turns, via Ollama API

| Method | aime25 | aime24 | aime24+25 |
|---|---|---|---|
| CoT | 46.7 (14/30) | 50.0 (15/30) | 48.3 (29/60) |
| Decomposition | 30.0 (9/30) | 53.3 (16/30) | 41.7 (25/60) |
| SymCode | 23.3 (7/30) | 46.7 (14/30) | 35.0 (21/60) |
| SymCode+ | 40.0 (12/30) | 53.3 (16/30) | 46.7 (28/60) |

## Comparison with the paper (Table 3, GPT-OSS 20B)

| Dataset | Method | Paper | Ours | Diff (pp) |
|---|---|---|---|---|
| math500 | CoT | 88.4 | - | - |
| math500 | Decomposition | 86.2 | - | - |
| math500 | SymCode | 90.4 | - | - |
| math500 | SymCode+ | 93.2 | - | - |
| math500 | ToT | 87.0 | - | - |
| olympiadbench | CoT | 22.4 | - | - |
| olympiadbench | Decomposition | 23.2 | - | - |
| olympiadbench | SymCode | 35.2 | - | - |
| olympiadbench | SymCode+ | 38.4 | - | - |
| olympiadbench | ToT | 24.8 | - | - |
| aime24+25 | CoT | 11.6 | 48.3 | +36.7 |
| aime24+25 | Decomposition | 11.6 | 41.7 | +30.1 |
| aime24+25 | SymCode | 18.3 | 35.0 | +16.7 |
| aime24+25 | SymCode+ | 21.6 | 46.7 | +25.1 |
| aime24+25 | ToT | 10.0 | - | - |

Gain of SymCode+ over best prose baseline on aime24+25: ours -1.7 pp (vs CoT); paper +10.0 pp (vs best of CoT/ToT/Decomposition).

## Efficiency and SymCode diagnostics

| Dataset | Method | Avg output tokens (incl. reasoning) | Truncated at token limit | Debug loop activated | Final code exec OK |
|---|---|---|---|---|---|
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
