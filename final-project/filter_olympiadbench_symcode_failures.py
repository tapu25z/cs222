"""Extract OlympiadBench-200 problems where gpt-oss:20b SymCode+ failed.

Also optionally seeds already-completed SymPlanner rows from an existing plan
JSONL so run_ollama_benchmark.py resumes without recomputing completed items.
"""

import argparse
import gzip
import json
import os
from typing import Dict, List


def load_jsonl(path: str) -> List[Dict]:
    opener = gzip.open if path.endswith(".gz") else open
    rows = []
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default="reports/raw/olympiadbench200_gpt-oss-20b_high.jsonl.gz")
    ap.add_argument("--dataset", default="data/olympiadbench/OE_TO_maths_en_COMP.jsonl")
    ap.add_argument("--output-dataset", default="results/olympiadbench200_symcode_wrong_dataset.jsonl")
    ap.add_argument("--seed-from", default="results/olympiadbench_n60_gpt-oss-20b_high_plan.jsonl")
    ap.add_argument("--output-results", default="results/olympiadbench200_symcode_wrong_symplanner.jsonl")
    args = ap.parse_args()

    base_rows = load_jsonl(args.baseline)
    wrong_ids = {
        str(r["id"])
        for r in base_rows
        if r.get("method") == "SymCode" and not r.get("is_correct")
    }

    items = []
    seen = set()
    for row in load_jsonl(args.dataset):
        pid = str(row["id"])
        if pid in wrong_ids and pid not in seen:
            seen.add(pid)
            items.append(row)

    os.makedirs(os.path.dirname(os.path.abspath(args.output_dataset)), exist_ok=True)
    with open(args.output_dataset, "w", encoding="utf-8") as f:
        for row in items:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    seeded = 0
    if args.seed_from and os.path.exists(args.seed_from):
        existing_ids = set()
        if os.path.exists(args.output_results):
            for r in load_jsonl(args.output_results):
                if r.get("method") == "SymPlanner":
                    existing_ids.add(str(r["id"]))
        to_add = []
        for r in load_jsonl(args.seed_from):
            pid = str(r["id"])
            if r.get("method") == "SymPlanner" and pid in wrong_ids and pid not in existing_ids:
                r = {**r, "dataset": "olympiadbench"}
                to_add.append(r)
                existing_ids.add(pid)
        if to_add:
            os.makedirs(os.path.dirname(os.path.abspath(args.output_results)), exist_ok=True)
            with open(args.output_results, "a", encoding="utf-8") as f:
                for r in to_add:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            seeded = len(to_add)

    print(
        f"OlympiadBench-200 SymCode+ failures: {len(items)} problems -> {args.output_dataset} "
        f"(seeded {seeded} existing SymPlanner rows into {args.output_results})"
    )


if __name__ == "__main__":
    main()
