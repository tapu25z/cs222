"""Select SciBench items missed by CoT, SymCode, and repaired SymCode+."""

import argparse
import json
import os
from collections import defaultdict
from typing import Dict, List, Tuple


def write_jsonl(path: str, rows: List[Dict]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, help="Existing full SciBench CoT/SymCode JSONL")
    parser.add_argument("--dataset", default="data/scibench_physics.jsonl")
    parser.add_argument("--output-dataset", default="results/scibench_all3wrong_dataset.jsonl")
    parser.add_argument("--output-baseline", default="results/scibench_all3wrong_baseline.jsonl")
    args = parser.parse_args()

    baseline_rows = [json.loads(line) for line in open(args.baseline, encoding="utf-8") if line.strip()]
    outcomes: Dict[Tuple[str, str], Dict[str, List[bool]]] = defaultdict(lambda: defaultdict(list))
    for row in baseline_rows:
        method = row.get("method")
        key = (str(row.get("id")), str(row.get("ground_truth", "")))
        if method == "CoT":
            outcomes[key]["CoT"].append(bool(row.get("is_correct")))
        elif method == "SymCode":
            outcomes[key]["SymCode"].append(bool(row.get("first_is_correct")))
            outcomes[key]["SymCode+"].append(bool(row.get("is_correct")))

    selected_keys = {
        key for key, methods in outcomes.items()
        if all(methods.get(method) and not any(methods[method])
               for method in ("CoT", "SymCode", "SymCode+"))
    }
    if not selected_keys:
        raise SystemExit("No items were found where all three baseline results were wrong.")

    dataset_rows = [json.loads(line) for line in open(args.dataset, encoding="utf-8") if line.strip()]
    selected_dataset = [
        row for row in dataset_rows if (str(row.get("id")), str(row.get("answer", ""))) in selected_keys
    ]
    selected_baseline = [
        row for row in baseline_rows
        if row.get("method") in ("CoT", "SymCode")
        and (str(row.get("id")), str(row.get("ground_truth", ""))) in selected_keys
    ]

    write_jsonl(args.output_dataset, selected_dataset)
    write_jsonl(args.output_baseline, selected_baseline)
    print(f"Selected {len(selected_dataset)} hard items where CoT, SymCode, and SymCode+ all failed.")
    print(f"Dataset: {args.output_dataset}")
    print(f"Baseline rows: {args.output_baseline}")


if __name__ == "__main__":
    main()
