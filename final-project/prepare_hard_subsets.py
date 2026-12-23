"""Build priority-ordered min(n, 60) subsets for cross-model evaluation.

Priority order (from gpt-oss:20b HIGH baseline results):
  1. CoT wrong AND SymCode+ wrong
  2. CoT wrong AND SymCode+ correct
  3. CoT correct AND SymCode+ wrong
  4. Both correct (sampled with seed=42 only if tiers 1-3 have < 60 items)
"""

import gzip
import json
import os
import random
from typing import Dict, List, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "data", "hard_n60")
SEED = 42
LIMIT = 60

SOURCES: List[Tuple[str, str, str]] = [
    ("aime24", "data/aime/aime24.jsonl", "reports/raw/aime24_gpt-oss-20b.jsonl.gz"),
    ("aime25", "data/aime/aime25.jsonl", "reports/raw/aime25_gpt-oss-20b.jsonl.gz"),
    ("scibench_physics", "data/scibench_physics.jsonl", "results/scibench_physics_gpt-oss-20b_high_32768_cot_symcode.jsonl"),
    ("math500", "data/math500/test_full500.jsonl", "reports/raw/math500_gpt-oss-20b_high.jsonl.gz"),
    ("olympiadbench", "data/olympiadbench/OE_TO_maths_en_COMP.jsonl", "reports/raw/olympiadbench200_gpt-oss-20b_high.jsonl.gz"),
]


def load_jsonl(path: str) -> List[Dict]:
    opener = gzip.open if path.endswith(".gz") else open
    rows = []
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def build_subset(name: str, data_rel: str, baseline_rel: str) -> None:
    items = load_jsonl(os.path.join(HERE, data_rel))
    baseline_rows = load_jsonl(os.path.join(HERE, baseline_rel))

    by_id: Dict[str, Dict[str, Dict]] = {}
    for r in baseline_rows:
        by_id.setdefault(str(r["id"]), {})[r["method"]] = r

    t1, t2, t3, t4 = [], [], [], []
    seen_ids = set()
    for item in items:
        pid = str(item["id"])
        if pid in seen_ids:
            continue
        seen_ids.add(pid)
        ms = by_id.get(pid)
        if not ms or "CoT" not in ms or "SymCode" not in ms:
            continue
        cot_ok = bool(ms["CoT"].get("is_correct"))
        sym_ok = bool(ms["SymCode"].get("is_correct"))
        if not cot_ok and not sym_ok:
            t1.append(item)
        elif not cot_ok and sym_ok:
            t2.append(item)
        elif cot_ok and not sym_ok:
            t3.append(item)
        else:
            t4.append(item)

    rng = random.Random(SEED)
    selected: List[Dict] = []
    counts = []
    for tier in (t1, t2, t3, t4):
        need = LIMIT - len(selected)
        if need <= 0:
            counts.append(0)
            continue
        if len(tier) <= need:
            selected.extend(tier)
            counts.append(len(tier))
        else:
            picked = rng.sample(tier, need)
            selected.extend(picked)
            counts.append(len(picked))

    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, f"{name}_hard_n{len(selected)}.jsonl")
    with open(out_path, "w", encoding="utf-8") as f:
        for row in selected:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(
        f"{name:18s} -> {out_path} (n={len(selected)}): "
        f"both_wrong={counts[0]}/{len(t1)}, "
        f"cot_only_wrong={counts[1]}/{len(t2)}, "
        f"sym_only_wrong={counts[2]}/{len(t3)}, "
        f"both_ok={counts[3]}/{len(t4)}"
    )


def main() -> None:
    for name, drel, brel in SOURCES:
        build_subset(name, drel, brel)


if __name__ == "__main__":
    main()
