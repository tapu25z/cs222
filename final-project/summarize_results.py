"""Summarize run_ollama_benchmark.py results and compare with the SymCode paper (Table 3).

    python summarize_results.py results/aime25_gpt-oss-20b.jsonl results/aime24_gpt-oss-20b.jsonl \
        results/olympiadbench_gpt-oss-20b.jsonl --markdown results/summary.md
"""

import argparse
import collections
import json
from typing import Dict, List

# Table 3 of arXiv:2510.25975, GPT-OSS (20B), reasoning "high".
PAPER = {
    "math500": {"CoT": 88.4, "ToT": 87.0, "Decomposition": 86.2, "SymCode": 90.4, "SymCode+": 93.2},
    "olympiadbench": {"CoT": 22.4, "ToT": 24.8, "Decomposition": 23.2, "SymCode": 35.2, "SymCode+": 38.4},
    "aime24+25": {"CoT": 11.6, "ToT": 10.0, "Decomposition": 11.6, "SymCode": 18.3, "SymCode+": 21.6},
}
ORDER = ["CoT", "Decomposition", "SymCode", "SymCode+", "SymPlanner", "PlanOnly"]
PAPER_ORDER = ["CoT", "ToT", "Decomposition", "SymCode", "SymCode+"]


def load(paths: List[str]) -> List[Dict]:
    rows = {}
    for p in paths:
        with open(p, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    rows[(r["dataset"], r["id"], r["method"])] = r
    return list(rows.values())


def expand(rows: List[Dict]) -> List[Dict]:
    """One entry per (dataset, id, method), SymCode split into SymCode and SymCode+."""
    out = []
    for r in rows:
        if r["method"] == "SymCode":
            out.append({**r, "method": "SymCode", "is_correct": r["first_is_correct"],
                        "tokens": r["first_output_tokens"],
                        "truncated": r["attempts"][0].get("done_reason") == "length"})
            out.append({**r, "method": "SymCode+", "tokens": r["output_tokens"],
                        "truncated": any(a.get("done_reason") == "length" for a in r["attempts"])})
        elif r["method"] in ("SymPlanner", "PlanOnly"):
            out.append({**r, "tokens": r["output_tokens"],
                        "truncated": any(a.get("done_reason") == "length" for a in r.get("attempts", []))})
        else:
            out.append({**r, "tokens": r["output_tokens"], "truncated": r.get("done_reason") == "length"})
    return out


def acc(items: List[Dict]) -> str:
    if not items:
        return "-"
    c = sum(1 for i in items if i["is_correct"])
    return f"{100 * c / len(items):.1f} ({c}/{len(items)})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--markdown", default=None)
    args = ap.parse_args()
    rows = expand(load(args.files))
    by = collections.defaultdict(list)
    for r in rows:
        by[(r["dataset"], r["method"])].append(r)
        if r["dataset"] in ("aime24", "aime25"):
            by[("aime24+25", r["method"])].append(r)

    lines = []
    w = lines.append
    datasets = [d for d in ["scibench_physics", "math500", "olympiadbench", "aime25", "aime24", "aime24+25"] if any(k[0] == d for k in by)]
    cfg = rows[0].get("config", {}) if rows else {}
    w(f"## Accuracy (%) — {cfg.get('model')}, reasoning {cfg.get('think')}, SymCode+ retries={cfg.get('max_retries')}, via Ollama API\n")
    w("| Method | " + " | ".join(datasets) + " |")
    w("|---|" + "---|" * len(datasets))
    for m in ORDER:
        w(f"| {m} | " + " | ".join(acc(by[(d, m)]) for d in datasets) + " |")

    w("\n## Comparison with the paper (Table 3, GPT-OSS 20B)\n")
    w("| Dataset | Method | Paper | Ours | Diff (pp) |")
    w("|---|---|---|---|---|")
    for d, paper in PAPER.items():
        for m in PAPER_ORDER:
            items = by.get((d, m), [])
            ours = 100 * sum(i["is_correct"] for i in items) / len(items) if items else None
            w(f"| {d} | {m} | {paper[m]:.1f} | {'-' if ours is None else f'{ours:.1f}'} | "
              f"{'-' if ours is None else f'{ours - paper[m]:+.1f}'} |")
    for d in ["math500", "olympiadbench", "aime24+25"]:
        items = {m: by.get((d, m), []) for m in ORDER}
        if items["SymCode+"] and items["CoT"]:
            best = max(("CoT", "Decomposition"), key=lambda m: sum(i["is_correct"] for i in items[m]) / max(1, len(items[m])) if items[m] else -1)
            a = lambda m: 100 * sum(i["is_correct"] for i in items[m]) / len(items[m])
            pb = max(PAPER[d]["CoT"], PAPER[d]["ToT"], PAPER[d]["Decomposition"])
            w(f"\nGain of SymCode+ over best prose baseline on {d}: ours {a('SymCode+') - a(best):+.1f} pp "
              f"(vs {best}); paper {PAPER[d]['SymCode+'] - pb:+.1f} pp (vs best of CoT/ToT/Decomposition).")

    w("\n## Efficiency and SymCode diagnostics\n")
    w("| Dataset | Method | Avg output tokens (incl. reasoning) | Truncated at token limit | Debug loop activated | Final code exec OK |")
    w("|---|---|---|---|---|---|")
    for d in datasets:
        for m in ORDER:
            items = by[(d, m)]
            if not items:
                continue
            tok = sum(i["tokens"] for i in items) / len(items)
            trunc = 100 * sum(1 for i in items if i["truncated"]) / len(items)
            if m in ("SymCode", "SymCode+", "SymPlanner", "PlanOnly"):
                act = f"{100 * sum(1 for i in items if i['debug_activated']) / len(items):.1f}%" if m == "SymCode+" else "-"
                key = "first_exec_status" if m == "SymCode" else "exec_status"
                ok = f"{100 * sum(1 for i in items if i[key] == 'success') / len(items):.1f}%"
            else:
                act = ok = "-"
            w(f"| {d} | {m} | {tok:.0f} | {trunc:.1f}% | {act} | {ok} |")

    ob = [r for r in rows if r["dataset"] == "olympiadbench"]
    if ob:
        subj = sorted({r["subject"] for r in ob})
        w("\n## OlympiadBench by subfield\n")
        w("| Method | " + " | ".join(subj) + " |")
        w("|---|" + "---|" * len(subj))
        for m in ORDER:
            w(f"| {m} | " + " | ".join(acc([r for r in ob if r["method"] == m and r["subject"] == s]) for s in subj) + " |")

    text = "\n".join(lines)
    print(text)
    if args.markdown:
        with open(args.markdown, "w", encoding="utf-8") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
