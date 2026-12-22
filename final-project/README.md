# SymCode on MATH-500

This folder contains a focused reproduction setup for SymCode, SymPlanner and
PlanOnly, with Direct and Chain-of-Thought (CoT) as baselines. The bundled local
benchmark dataset is the MATH-500 test set.

## Contents

- `method/symcode/`: SymCode prompts and evaluator.
- `method/symplanner/`: Extract → Plan → SymCode prompts and evaluator.
- `method/planonly/`: Plan → SymCode prompts and evaluator (no Extract stage).
- `method/direct/`, `method/cot/`: baseline prompts and evaluators.
- `method/evaluator.py`, `method/sandbox.py`, `method/verifier.py`: shared
  evaluation, execution, and answer-checking utilities.
- `data/math500/test.jsonl`: MATH-500 test data.
- `run_benchmark.py`: command-line benchmark runner.

## Setup

Use Python 3.10 or newer. Install the dependencies in an environment with a
compatible PyTorch/CUDA setup for local model inference:

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Run

Run a small MATH-500 sample with the default model and all five methods:

```bash
python run_benchmark.py --num-samples 5 --methods SymCode SymPlanner PlanOnly CoT Direct \
  --output-file results/math500_smoke.json
```

Run the full test set:

```bash
python run_benchmark.py --methods SymCode SymPlanner PlanOnly CoT Direct \
  --output-file results/math500_results.json
```

The runner saves checkpoints to the output file and resumes completed problems
when rerun with the same configuration. SymCode executes generated Python/SymPy
programs in a timeout-limited subprocess and supports bounded repair attempts;
Direct and CoT return boxed answers without code execution.

For an alternative model, pass `--model-id`. Use `--no-4bit` when the hardware
or model does not support bitsandbytes 4-bit loading. Outputs are written under
`results/`, which is ignored by Git except for its placeholder file.

## Paper reproduction via the Ollama API (MATH-500, OlympiadBench, AIME)

`run_ollama_benchmark.py` runs the paper's setup with `gpt-oss:20b` through the
Ollama API, using the paper's SymCode prompt (Listing 1), SymPlanner's
Extract → Plan → SymCode pipeline, PlanOnly's Plan → SymCode pipeline, and the CoT and Decomposition baselines
(`method/paper_prompts.py`). Each SymCode run records both
SymCode (first attempt) and SymCode+ (after the self-debugging loop, up to
`--max-retries` turns). Results are appended to a JSONL file, one line per
(problem, method), so runs resume after an interruption. Use one request at a
time (`--workers 1`) on a shared account.

```bash
uv venv .venv && uv pip install --python .venv/bin/python -r requirements-ollama.txt
export OLLAMA_API_KEY=...   # or --api-key-file path/to/key.txt (never commit it)

# Reasoning HIGH, 32k output tokens (reasoning included) -- our main setting
.venv/bin/python run_ollama_benchmark.py --dataset aime25 --workers 1 \
  --methods CoT Decomposition SymCode --think high --max-new-tokens 32768 --max-retries 2 \
  --output-file results/aime25_gpt-oss-20b.jsonl
# Reasoning LOW: same command with --think low
# Paper Table 4 ablations (single attempt): --methods SymCode-NoVerify SymCode-NoSymPy
.venv/bin/python summarize_results.py results/aime25_gpt-oss-20b.jsonl
```

Run PlanOnly alone on a small MATH-500 sample:

```bash
.venv/bin/python run_ollama_benchmark.py --dataset math500 --methods PlanOnly \
  --num-samples 5 --think high --max-new-tokens 32768 --max-retries 2 --workers 1 \
  --api-key-file api.txt --output-file results/math500_symplanner_smoke.jsonl
```

Datasets (`--dataset`): `math500` (`data/math500/test_full500.jsonl`, 500 problems),
`olympiadbench` (`data/olympiadbench/OE_TO_maths_en_COMP.jsonl`, 674 problems),
`olympiadbench200` (200-problem subset, `random.Random(42)`, stratified by subject),
`aime24`, `aime25` (`data/aime/`), `geometry79` (MATH-500 + OlympiadBench-200
geometry). The `results/run_*.sh` scripts are the exact runs we made.

SciBench physics can be prepared and run separately:

```bash
python prepare_scibench.py
.venv/bin/python run_ollama_benchmark.py --dataset scibench_physics \
  --methods CoT Decomposition SymCode --think high --max-new-tokens 32768 \
  --max-retries 2 --workers 1 --api-key-file api.txt \
  --output-file results/scibench_physics_gpt-oss-20b.jsonl
```

The preparation script selects SciBench's `fund`, `class`, and `thermo`
textbook subsets, which the paper classifies as physics. Numerical answers are
graded with the paper's 5% relative tolerance. A SymCode run records both
first-attempt SymCode and the repaired SymCode+ result.

Run PlanOnly and SymPlanner on the 47 SciBench items that CoT, SymCode first
attempt, and SymCode+ all missed:

```bash
results/run_scibench_physics.sh
```

The script selects the intersection of the three failure sets, runs both new
methods with the matching high reasoning and 32,000-token config, then reports
accuracy on that same hard subset. It uses one request at a time, writes a live
accuracy file, and creates a final Markdown summary. Set `OLLAMA_API_KEY` or
configure the API key file expected by `run_ollama_benchmark.py` before
starting.

Two extensions are implemented and tested offline but **not run** yet:
`SymCode-Lean` (Python computes, a Lean 4 core proof verifies the answer, with a
repair loop; `method/lean_exec.py`, `tests_offline_lean.py`, needs a local Lean
toolchain in `lean_env/`) and `SymCode-Geo` (geometry turned into coordinates,
every given condition checked in code before the answer is computed).

### Reports

Summaries of all runs are in [`reports/`](reports/); the raw per-problem outputs
are in `reports/raw/*.jsonl.gz`.

- [`summary_high_all.md`](reports/summary_high_all.md): high vs low vs paper on AIME 24+25, MATH-500, OlympiadBench-200
- [`summary_ablation_low.md`](reports/summary_ablation_low.md), [`summary_ablation_high.md`](reports/summary_ablation_high.md): paper Table 4 ablations
- [`summary_voting.md`](reports/summary_voting.md): per-problem answer agreement across methods
- [`summary_router.md`](reports/summary_router.md): routing by problem type
- [`summary_by_subject.md`](reports/summary_by_subject.md): accuracy by subject
- [`summary_low.md`](reports/summary_low.md), [`summary_analyses_low.md`](reports/summary_analyses_low.md): reasoning-low results, tokens, debug loop, error categories
