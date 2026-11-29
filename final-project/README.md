# SymCode on MATH-500

This folder contains a focused reproduction setup for the SymCode method, with
Direct and Chain-of-Thought (CoT) as baselines. The only bundled dataset is the
MATH-500 test set.

## Contents

- `method/symcode/`: SymCode prompts and evaluator.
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

Run a small MATH-500 sample with the default model and all three methods:

```bash
python run_benchmark.py --num-samples 5 --methods SymCode CoT Direct \
  --output-file results/math500_smoke.json
```

Run the full test set:

```bash
python run_benchmark.py --methods SymCode CoT Direct \
  --output-file results/math500_results.json
```

The runner saves checkpoints to the output file and resumes completed problems
when rerun with the same configuration. SymCode executes generated Python/SymPy
programs in a timeout-limited subprocess and supports bounded repair attempts;
Direct and CoT return boxed answers without code execution.

For an alternative model, pass `--model-id`. Use `--no-4bit` when the hardware
or model does not support bitsandbytes 4-bit loading. Outputs are written under
`results/`, which is ignored by Git except for its placeholder file.
