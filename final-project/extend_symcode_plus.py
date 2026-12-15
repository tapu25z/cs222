"""Turn existing single-attempt SymCode results into SymCode+ results.

The first attempt of SymCode+ is exactly a SymCode run, so instead of
regenerating it we continue each failed SymCode record with up to
--max-retries self-debugging turns (same conversation, same settings) and
write the completed records to a new JSONL. Successful first attempts are
copied unchanged (the loop would not have been activated).

    python extend_symcode_plus.py results/aime25_gpt-oss-20b_low.jsonl \
        --dataset aime25 --think low --max-retries 2
"""

import argparse
import json
import os

import run_ollama_benchmark as rb
from method.extractor import extract_python_code
from method.ollama_model import OllamaRunner, read_api_key
from method.paper_prompts import build_debug_messages, build_messages
from method.subprocess_exec import run_python


def main():
    p = argparse.ArgumentParser()
    p.add_argument("input")
    p.add_argument("--dataset", required=True, choices=sorted(rb.DATASETS))
    p.add_argument("--output-file", default=None)
    p.add_argument("--model", default="gpt-oss:20b")
    p.add_argument("--host", default="https://ollama.com")
    p.add_argument("--api-key-file", default=os.path.join(rb.HERE, "..", "..", "apikey.txt"))
    p.add_argument("--think", default="low")
    p.add_argument("--max-new-tokens", type=int, default=32768)
    p.add_argument("--max-retries", type=int, default=2)
    p.add_argument("--timeout", type=int, default=30)
    args = p.parse_args()

    out_path = args.output_file or args.input.replace(".jsonl", "_plus.jsonl")
    llm = OllamaRunner(model_id=args.model, host=args.host, api_key=read_api_key(args.api_key_file),
                       think=None if args.think == "none" else args.think,
                       max_new_tokens=args.max_new_tokens)
    items = {it["id"]: it for it in rb.load_items(args.dataset, None)}
    done = set()
    if os.path.exists(out_path):
        done = {json.loads(l)["id"] for l in open(out_path, encoding="utf-8") if l.strip()}

    src = [json.loads(l) for l in open(args.input, encoding="utf-8") if l.strip()]
    src = [r for r in src if r["method"] == "SymCode" and r["id"] not in done]
    with open(out_path, "a", encoding="utf-8") as fout:
        for n, r in enumerate(src, 1):
            item = items[r["id"]]
            attempts = list(r["attempts"][:1])
            tokens = attempts[0]["output_tokens"]
            messages = build_messages("SymCode", item)
            while attempts[-1]["exec_status"] != "success" and len(attempts) <= args.max_retries:
                last = attempts[-1]
                messages = build_debug_messages(messages, last["raw_output"], last["stderr"] or last["exec_status"])
                out = llm.chat(messages)
                tokens += out["eval_count"]
                code = extract_python_code(out["content"])
                res = run_python(code, timeout=args.timeout)
                attempts.append({"attempt": len(attempts) + 1, "output_tokens": out["eval_count"],
                                 "done_reason": out["done_reason"], "raw_output": out["content"],
                                 "code": code, "exec_status": res["status"], "stdout": res["stdout"],
                                 "stderr": res["stderr"], "answer": res["answer"]})
            final_pred = attempts[-1]["answer"]
            if final_pred is None:
                final_pred = next((a["answer"] for a in reversed(attempts) if a["answer"] is not None), None)
            rec = dict(r)
            rec.update({
                "predicted": final_pred,
                "exec_status": attempts[-1]["exec_status"],
                "debug_activated": len(attempts) > 1,
                "calls": len(attempts),
                "output_tokens": tokens,
                "attempts": attempts,
                "is_correct": rb.grade(final_pred, item),
                "config": {**r["config"], "max_retries": args.max_retries},
            })
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            print(f"[{n}/{len(src)}] {r['id']} attempts={len(attempts)} status={rec['exec_status']} "
                  f"pred={str(final_pred)[:30]!r} gt={item['answer']!r} first={r['first_is_correct']} "
                  f"plus={rec['is_correct']}", flush=True)
    print("[DONE]", flush=True)


if __name__ == "__main__":
    main()
