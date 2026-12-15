"""Re-grade result JSONL files in place with the current grader (keeps a .bak copy)."""
import json, shutil, sys
import run_ollama_benchmark as rb

for path in sys.argv[1:]:
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    cache = {}
    changed = 0
    for r in rows:
        d = r["dataset"]
        if d not in cache:
            cache[d] = {it["id"]: it for it in rb.load_items(d, None)}
        item = cache[d][r["id"]]
        new = rb.grade(r["predicted"], item)
        changed += new != r["is_correct"]
        r["is_correct"] = new
        if r["method"] == "SymCode":
            r["first_is_correct"] = rb.grade(r.get("first_predicted"), item)
    shutil.copy(path, path + ".bak")
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{path}: {len(rows)} rows, {changed} final verdicts changed")
