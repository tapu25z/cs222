"""Download and convert the SciBench physics subset into the local JSONL format."""

import json
import os
from urllib.parse import urlencode
from urllib.request import urlopen


HERE = os.path.dirname(os.path.abspath(__file__))
OUTPUT = os.path.join(HERE, "data", "scibench_physics.jsonl")
API = "https://datasets-server.huggingface.co/rows"
DATASET = "xw27/scibench"
SPLIT = "train"
# SciBench's paper identifies these textbook subsets as physics.
PHYSICS_SOURCES = {"fund", "class", "thermo"}
TOTAL = 692  # Current Hugging Face viewer row count; pagination is checked below.
PAGE_SIZE = 100


def fetch_page(offset, length):
    query = urlencode({
        "dataset": DATASET,
        "config": "default",
        "split": SPLIT,
        "offset": offset,
        "length": length,
    })
    with urlopen(f"{API}?{query}", timeout=60) as response:
        return json.load(response)


def main():
    rows = []
    total = None
    for offset in range(0, TOTAL, PAGE_SIZE):
        page = fetch_page(offset, min(PAGE_SIZE, TOTAL - offset))
        total = page["num_rows_total"]
        rows.extend(entry["row"] for entry in page["rows"])
    if total != len(rows):
        raise RuntimeError(f"Expected {total} rows from Hugging Face, fetched {len(rows)}")

    selected = []
    for row in rows:
        source = row["source"].strip()
        if source not in PHYSICS_SOURCES:
            continue
        answer = row["answer_number"].strip()
        if not answer:
            continue
        clean = lambda key: (row.get(key) or "").strip()
        selected.append({
            "id": f"{source}:{row['problemid'].strip()}",
            "problem": clean("problem_text"),
            "answer": answer,
            "answers": [answer],
            "subject": "Physics",
            "unit": clean("unit"),
            "answer_type": "Numerical",
            "relative_tolerance": 0.05,
            "source": source,
            "problemid": clean("problemid"),
            "answer_latex": clean("answer_latex"),
            "solution": clean("solution"),
            "comment": clean("comment"),
        })

    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
    with open(OUTPUT, "w", encoding="utf-8") as out:
        for row in selected:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    counts = {}
    for row in selected:
        counts[row["source"]] = counts.get(row["source"], 0) + 1
    print(f"Wrote {len(selected)} SciBench physics problems to {OUTPUT}")
    print("Rows by source:", counts)


if __name__ == "__main__":
    main()
