#!/usr/bin/env python3
"""Archer submission entry point: generate one SQL per question with Claude Opus 5.5.

  python predict.py --input test.json --db-root database/ --train train.json --output out/

Writes out/predictions.json ([{idx, db_id, sql}]) and out/predictions.txt (one SQL per line,
in input order). If the input items contain gold `query` fields (e.g. dev.json), it also prints
execution accuracy. Re-running with the same --output resumes. Needs ANTHROPIC_API_KEY.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import evaluation as ev  # noqa: E402
import providers  # noqa: E402
import run  # noqa: E402

FALLBACK_SQL = "SELECT 1"


class Settings:  # the submitted configuration
    model = "opus-5.5"
    mode = "agent"
    prompt = "v2"       # run.SYSTEMS key; v2 = answer conventions from ERROR_ANALYSIS.md
    hints = True        # uses commonsense_knowledge only if the input item has it
    fewshot = 3
    sample_rows = 3
    max_turns = 8


def main():
    for s in (sys.stdout, sys.stderr):  # Windows consoles default to cp1252
        try:
            s.reconfigure(errors="replace")
        except Exception:  # noqa: BLE001
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--db-root", required=True, type=Path, help="folder containing <db_id>/<db_id>.sqlite")
    ap.add_argument("--train", type=Path, help="Archer train.json (same language) for few-shot examples")
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--model", default=Settings.model, help="name in models.json (default: the submitted model)")
    ap.add_argument("--prompt", default=Settings.prompt, choices=sorted(run.SYSTEMS))
    args = ap.parse_args()

    S = Settings()
    S.model, S.prompt = args.model, args.prompt
    cfgs = json.loads((HERE / "models.json").read_text(encoding="utf-8"))
    cfgs.setdefault("oracle", {"provider": "oracle"})
    cfg = cfgs[S.model]
    client = providers.build(cfg)
    items = json.loads(args.input.read_text(encoding="utf-8"))
    if args.limit:
        items = items[:args.limit]
    pool = json.loads(args.train.read_text(encoding="utf-8")) if args.train else []
    if not pool:
        S.fewshot = 0

    args.output.mkdir(parents=True, exist_ok=True)
    log = args.output / "log.jsonl"
    done = {}
    if log.exists():
        for line in log.open(encoding="utf-8"):
            r = json.loads(line)
            if r.get("sql") and not r.get("error"):
                done[r["idx"]] = r
    lock = threading.Lock()

    def work(i, it):
        db = run.find_db(args.db_root, it["db_id"])
        fs = run.pick_fewshot(pool, it["db_id"], S.fewshot, S.hints)
        err = None
        for attempt in range(2):
            try:
                g = run.generate(client, it, db, S, fs)
                err = None
                break
            except Exception as e:  # noqa: BLE001
                g, err = {"pred": None, "usage": {}, "tool_calls": 0}, str(e)[:500]
        sql = " ".join((g["pred"] or FALLBACK_SQL).split())  # single line
        rec = {"idx": i, "db_id": it["db_id"], "sql": sql, "usage": g["usage"],
               "tool_calls": g["tool_calls"], "error": err}
        if "query" in it:
            rec.update(ev.score(str(db), it["query"], sql))
            if err:  # fallback SQL is not a real prediction
                rec.update(valid=False, ex=False, ex_relaxed=False)
        with lock, log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    todo = [(i, it) for i, it in enumerate(items) if i not in done]
    print(f"{len(items)} questions, {len(todo)} to run ({S.model}, {S.mode}, fewshot={S.fewshot})", flush=True)
    with ThreadPoolExecutor(args.workers) as ex:
        for n, fut in enumerate(as_completed([ex.submit(work, i, it) for i, it in todo]), 1):
            r = fut.result()
            done[r["idx"]] = r
            if r["error"]:
                print(f"  idx {r['idx']}: {r['error']}", flush=True)
            if n % 25 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)}", flush=True)

    preds = [done.get(i, {"idx": i, "db_id": it["db_id"], "sql": FALLBACK_SQL}) for i, it in enumerate(items)]
    (args.output / "predictions.json").write_text(json.dumps(
        [{"idx": p["idx"], "db_id": p["db_id"], "sql": p["sql"]} for p in preds], ensure_ascii=False, indent=1),
        encoding="utf-8")
    (args.output / "predictions.txt").write_text("\n".join(p["sql"] for p in preds) + "\n", encoding="utf-8")

    tot = {k: sum(p.get("usage", {}).get(k, 0) for p in preds) for k in providers.USAGE_KEYS}
    print(f"\ntokens in {tot['in']:,} / out {tot['out']:,} / cache write {tot['cache_write']:,} / "
          f"cache read {tot['cache_read']:,}  ->  ${providers.cost(tot, cfg):.2f}")
    if all("ex" in p for p in preds):
        n = len(preds)
        print(f"VA {100 * sum(p['valid'] for p in preds) / n:.1f}  "
              f"EX {100 * sum(p['ex'] for p in preds) / n:.1f}  "
              f"EX_relaxed {100 * sum(p['ex_relaxed'] for p in preds) / n:.1f}  (n={n})")
    print(f"predictions: {args.output / 'predictions.txt'}")


if __name__ == "__main__":
    main()
