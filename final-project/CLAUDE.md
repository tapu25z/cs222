# final-project: SymCode reproduction

Reproduces "SymCode: A Neurosymbolic Approach to Mathematical Reasoning via
Verifiable Code Generation" (arXiv:2510.25975).

## Two pipelines

- `run_benchmark.py` + `method/{model,evaluator,prompts,verifier}.py`: the
  original local Hugging Face pipeline (MATH-500, Direct/CoT/SymCode with the
  team's tuned prompt and heuristic verifier).
- `run_ollama_benchmark.py`: paper-faithful pipeline through the Ollama API
  (default `gpt-oss:20b`, `think="high"`). Uses `method/ollama_model.py`,
  `method/paper_prompts.py` (paper Listing 1 verbatim), and
  `method/subprocess_exec.py`. Datasets: `olympiadbench` (674 OE_TO_maths_en_COMP),
  `aime24`, `aime25`. Results go to `results/<dataset>_<model>.jsonl`, one line
  per (problem, method); reruns resume. One SymCode run gives both SymCode
  (first attempt) and SymCode+ (after up to `--max-retries` debug turns).
- `summarize_results.py <jsonl...>` prints accuracy tables and the comparison
  with the paper's Table 3.
- `web/`: SymCode Lab demo (`./deploy` at the repo root, key in the root `.env`).
  `web/server.py` calls the `run_*` functions of `run_ollama_benchmark.py` with a
  streaming runner, so prompts and pipelines are changed there, not in the web code.

## Rules

- The Ollama API key lives outside the repo (`../../apikey.txt`, `label: key`
  format) or in `OLLAMA_API_KEY`. Never print it, log it, or commit it.
- `results/` is git-ignored; keep summaries you want to share elsewhere.
- Grading is exact match via `method/extractor.check_exact_match` (numeric,
  SymPy, and order-free set equivalence), no partial credit, as in the paper.
- Use the `.venv` (`uv venv .venv && uv pip install -r requirements-ollama.txt`).
