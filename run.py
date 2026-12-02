#!/usr/bin/env python3
"""Run current LLMs on Archer (train/dev, EN/ZH) and score execution accuracy.

Example:
  python run.py --data-root ../data --models opus-5.5,sonnet-5.5 --lang en --split dev --mode agent --hints
"""
from __future__ import annotations

import argparse
import json
import random
import re
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # works under `python -I` too

import evaluation as ev  # noqa: E402
import providers  # noqa: E402

SYSTEM_V1 = """You are an expert data analyst who writes SQLite queries.

You will get a SQLite database schema (with a few sample rows per table) and a question. \
Questions often need arithmetic, commonsense knowledge (unit conversions, how ages or profits are computed, etc.), \
or hypothetical reasoning ("if X were Y, ..."). Never modify data: express hypotheticals inside the SELECT.

Rules:
- Output exactly one SQLite SELECT statement (CTEs allowed).
- Return the columns the question asks for, in the order it mentions them. Include identifying columns \
(e.g. a name) when the question asks "which"/"who" or asks to list entities.
- Compute derived quantities in SQL rather than by hand. Use floating-point division where a fraction is meant \
(e.g. 1.0 * a / b).
- If the current date/year is needed, use SQLite's date('now') / strftime('%Y','now').
- Questions may be in English or Chinese; the database content is in English. Match literal values to the data as stored.
End your reply with the final query in a ```sql code block."""

# v2: answer conventions from the EN dev error analysis (ERROR_ANALYSIS.md). Validate on train before trusting.
SYSTEM_V2 = SYSTEM_V1.replace("""- Return the columns the question asks for, in the order it mentions them. Include identifying columns \
(e.g. a name) when the question asks "which"/"who" or asks to list entities.
""", """\
- Return exactly the columns the question asks for, in the order it mentions them, and nothing else. \
For "which"/"who" questions return the identifying column (e.g. the name) unless other values are \
requested. Do not add the value used to rank, filter or compute the answer (for "which product is the most \
expensive?" return just the product name, not its price). Return a computed value only when the question asks for it.
- When the question asks for several things at once (e.g. the highest and the lowest, each with a count), \
return a single row with one column per requested item.
- Do not add NULL or zero guards (IS NOT NULL, > 0, NULLIF, ...) to aggregates or comparisons; SQLite \
aggregates and comparisons already skip NULLs. Exception: ORDER BY ... ASC sorts NULLs first in SQLite, so when \
picking the lowest value with ORDER BY ... LIMIT, exclude NULLs in that column.
- Age columns hold the age today. Birth year = current year - Age; age in year Y = Age - (current year - Y).
- For hypotheticals ("if X were Y"), change only the affected rows and keep every other row and condition \
of the question as it is.
""")

SYSTEMS = {"v1": SYSTEM_V1, "v2": SYSTEM_V2}

AGENT_ADDENDUM = """

You can call the execute_sql tool to inspect data values and test queries before answering \
(results are truncated). When you are confident, stop calling tools and give the final query."""

TOOLS = [{
    "name": "execute_sql",
    "description": "Run a read-only SQLite query against the database and return up to 20 rows.",
    "parameters": {"type": "object", "properties": {"sql": {"type": "string"}}, "required": ["sql"]},
}]


# ---------- data ----------

def find_data(root: Path, lang: str, split: str) -> Path:
    if not root.is_dir():
        raise SystemExit(f"--data-root {root.resolve()} does not exist")
    found = sorted(root.rglob(f"{split}.json"))
    hits = [p for p in found if lang in p.parent.name.lower()]
    if not hits:
        listing = "\n  ".join(str(p) for p in found) or "(none)"
        raise SystemExit(f"no {split}.json inside a folder whose name contains '{lang}' under {root.resolve()}\n"
                         f"{split}.json files found:\n  {listing}\n"
                         f"Expected e.g. {root}/en_data/{split}.json and {root}/zh_data/{split}.json")
    return hits[0]


def find_db(root: Path, db_id: str) -> Path:
    hits = [p for p in root.rglob(f"{db_id}.sqlite") if p.stat().st_size > 0]
    if not hits:
        raise SystemExit(f"database {db_id}.sqlite not found under {root}")
    return hits[0]


_schema_cache: dict[str, str] = {}


def schema_prompt(db_path: Path, sample_rows: int = 3) -> str:
    key = f"{db_path}:{sample_rows}"
    if key in _schema_cache:
        return _schema_cache[key]
    con = ev.connect(str(db_path))
    parts = []
    for name, sql in con.execute("SELECT name, sql FROM sqlite_master WHERE type='table' AND sql IS NOT NULL "
                                 "AND name NOT LIKE 'sqlite_%' ORDER BY name"):
        parts.append(sql.strip() + ";")
        if sample_rows:
            cur = con.execute(f'SELECT * FROM "{name}" LIMIT {sample_rows}')
            cols = [d[0] for d in cur.description]
            rows = cur.fetchall()
            if rows:
                fmt = lambda v: (str(v)[:40] + "…") if len(str(v)) > 40 else str(v)
                parts.append(f"/* sample rows from {name}:\n" + " | ".join(cols) + "\n" +
                             "\n".join(" | ".join(fmt(v) for v in r) for r in rows) + "\n*/")
    con.close()
    _schema_cache[key] = "\n".join(parts)
    return _schema_cache[key]


def pick_fewshot(pool: list[dict], exclude_db: str, k: int, hints: bool) -> str:
    if not k:
        return ""
    seen_sql, shots = set(), []
    for ex in pool:  # deterministic: first k distinct SQLs from other databases
        if ex["db_id"] == exclude_db or ex["query"] in seen_sql:
            continue
        seen_sql.add(ex["query"])
        shots.append(ex)
        if len(shots) == k:
            break
    out = ["Examples from other databases (to show the expected answer conventions):"]
    for ex in shots:
        h = f"\nKnowledge: {ex['commonsense_knowledge']}" if hints and ex.get("commonsense_knowledge") else ""
        out.append(f"[db: {ex['db_id']}]\nQuestion: {ex['question']}{h}\n```sql\n{ex['query']}\n```")
    return "\n\n".join(out) + "\n\n"


def user_prompt(item, db_path, fewshot, hints, sample_rows):
    h = ""
    if hints and item.get("commonsense_knowledge"):
        h = f"\nKnowledge: {item['commonsense_knowledge']}"
    # two parts: the per-database prefix (cacheable across questions) and the question
    return [f"{fewshot}Database schema:\n{schema_prompt(db_path, sample_rows)}", f"Question: {item['question']}{h}"]


SQL_BLOCK = re.compile(r"```(?:sql|sqlite)?\s*\n(.*?)```", re.S | re.I)


def extract_sql(text: str) -> str | None:
    blocks = SQL_BLOCK.findall(text or "")
    if blocks:
        return blocks[-1].strip()
    m = re.search(r"\b(WITH|SELECT)\b.*", text or "", re.S | re.I)
    return m.group(0).strip() if m else None


def format_tool_result(db_path, sql):
    cols, rows, err = ev.execute(str(db_path), sql, timeout=15, max_rows=10_000)
    if err:
        return f"ERROR: {err}"
    lines = [" | ".join(map(str, cols))] + [" | ".join(map(str, r)) for r in rows[:20]]
    if len(rows) > 20:
        lines.append(f"... ({len(rows)} rows total)")
    return "\n".join(lines) if rows else f"(0 rows) columns: {cols}"


# ---------- generation ----------

def generate(client, item, db_path, args, fewshot) -> dict:
    if isinstance(client, providers.Oracle):
        return {"pred": item["query"], "raw": "", "usage": dict.fromkeys(providers.USAGE_KEYS, 0), "tool_calls": 0}
    system = SYSTEMS[getattr(args, "prompt", "v2")] + (AGENT_ADDENDUM if args.mode == "agent" else "")
    state = client.start(system, user_prompt(item, db_path, fewshot, args.hints, args.sample_rows))
    usage = dict.fromkeys(providers.USAGE_KEYS, 0)
    last_tool_sql, n_calls, text = None, 0, ""
    tools = TOOLS if args.mode == "agent" else None
    for turn_no in range(args.max_turns if tools else 1):
        t = client.step(state, tools)
        usage = {k: usage[k] + t.usage.get(k, 0) for k in usage}
        text = t.text
        if not t.tool_calls:
            break
        n_calls += len(t.tool_calls)
        results = []
        for c in t.tool_calls:
            sql = c["args"].get("sql", "")
            last_tool_sql = sql or last_tool_sql
            results.append(format_tool_result(db_path, sql))
        note = None
        if turn_no == args.max_turns - 2:
            note = "Tool budget exhausted. Reply now with the final query in a ```sql block, no more tool calls."
        client.add_tool_results(state, t.tool_calls, results, note)
    pred = extract_sql(text) or last_tool_sql
    return {"pred": pred, "raw": text[-4000:], "usage": usage, "tool_calls": n_calls}


# ---------- reporting ----------

TAGS = ["+", "-", "*", "/", "C", "H"]


def summarize(records: list[dict]) -> dict:
    n = len(records)
    if not n:
        return {}
    s = {"n": n,
         "VA": sum(r["valid"] for r in records) / n,
         "EX": sum(r["ex"] for r in records) / n,
         "EX_relaxed": sum(r["ex_relaxed"] for r in records) / n,
         "errors": sum(1 for r in records if r.get("gen_error")),
         "tok_in": sum(r.get("usage", {}).get("in", 0) for r in records),
         "tok_out": sum(r.get("usage", {}).get("out", 0) for r in records),
         "tok_cache_read": sum(r.get("usage", {}).get("cache_read", 0) for r in records),
         "tok_cache_write": sum(r.get("usage", {}).get("cache_write", 0) for r in records)}
    for tag in TAGS:
        sub = [r for r in records if tag in r["reasoning_type"].split()]
        s[f"EX[{tag}]"] = sum(r["ex"] for r in sub) / len(sub) if sub else None
    by_db = defaultdict(list)
    for r in records:
        by_db[r["db_id"]].append(r["ex"])
    s["by_db"] = {k: sum(v) / len(v) for k, v in sorted(by_db.items())}
    return s


def write_summary(out_dir: Path, cfgs: dict | None = None):
    rows = []
    for f in sorted(out_dir.glob("*.jsonl")):
        recs = [json.loads(l) for l in f.open(encoding="utf-8")]
        model, lang, split = f.stem.split("__")[:3]
        s = summarize(recs)
        usage = {"in": s.get("tok_in", 0), "out": s.get("tok_out", 0),
                 "cache_write": s.get("tok_cache_write", 0), "cache_read": s.get("tok_cache_read", 0)}
        s["cost_usd"] = round(providers.cost(usage, (cfgs or {}).get(model, {})), 4)
        rows.append({"model": model, "lang": lang, "split": split, **s})
    (out_dir / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    pct =lambda v: "—" if v is None else f"{100 * v:.1f}"
    hdr = ["model", "lang", "split", "n", "VA", "EX", "EX_relaxed"] + [f"EX[{t}]" for t in TAGS] + ["tok_in", "tok_out", "cache_rd", "cache_wr", "cost"]
    lines = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for r in rows:
        cells = [r["model"], r["lang"], r["split"], str(r.get("n", 0))]
        cells += [pct(r.get(k)) for k in hdr[4:-5]] + [f"{r.get(k, 0):,}" for k in
                  ("tok_in", "tok_out", "tok_cache_read", "tok_cache_write")] + [f"${r.get('cost_usd', 0):.2f}"]
        lines.append("| " + " | ".join(cells) + " |")
    md = "\n".join(lines)
    (out_dir / "summary.md").write_text(md + "\n", encoding="utf-8")
    return md


# ---------- main ----------

def main():
    for s in (sys.stdout, sys.stderr):  # Windows consoles default to cp1252
        try:
            s.reconfigure(errors="replace")
        except Exception:  # noqa: BLE001
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True, type=Path, help="folder containing the en/zh data and database folders")
    ap.add_argument("--models", default="oracle", help="comma-separated names from models.json, or 'all'")
    ap.add_argument("--models-file", type=Path, default=HERE / "models.json")
    ap.add_argument("--lang", default="en", help="en, zh, or en,zh")
    ap.add_argument("--split", default="dev", help="dev, train, or dev,train")
    ap.add_argument("--mode", choices=["direct", "agent"], default="direct",
                    help="direct = one shot; agent = model may run SQL against the DB before answering")
    ap.add_argument("--hints", action="store_true", help="include the dataset's commonsense_knowledge note")
    ap.add_argument("--fewshot", type=int, default=0, help="k train examples from other databases")
    ap.add_argument("--sample-rows", type=int, default=3)
    ap.add_argument("--max-turns", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="only the first N questions (smoke test)")
    ap.add_argument("--sample", type=int, default=0, help="random N questions (fixed --seed), e.g. a train validation set")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prompt", choices=sorted(SYSTEMS), default="v2", help="system prompt version")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, default=None, help="results dir (re-use to resume)")
    args = ap.parse_args()

    cfgs = json.loads(args.models_file.read_text(encoding="utf-8")) if args.models_file.exists() else {}
    cfgs.setdefault("oracle", {"provider": "oracle"})
    names = list(cfgs) if args.models == "all" else [m.strip() for m in args.models.split(",")]
    tag = f"{args.prompt}-{args.mode}{'-hints' if args.hints else ''}{f'-fs{args.fewshot}' if args.fewshot else ''}"
    out_dir = args.out or HERE / "results" / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=2),
                                         encoding="utf-8")

    train_pool = {lang: json.load(find_data(args.data_root, lang, "train").open(encoding="utf-8")) for lang in args.lang.split(",")}

    for name in names:
        if name not in cfgs:
            raise SystemExit(f"unknown model {name!r}; add it to {args.models_file}")
        client = providers.build(cfgs[name])
        for lang in args.lang.split(","):
            for split in args.split.split(","):
                items = list(enumerate(json.load(find_data(args.data_root, lang, split).open(encoding="utf-8"))))
                if args.sample:  # same indices for every model/prompt with the same seed
                    items = sorted(random.Random(args.seed).sample(items, min(args.sample, len(items))), key=lambda x: x[0])
                if args.limit:
                    items = items[:args.limit]
                path = out_dir / f"{name}__{lang}__{split}.jsonl"
                done = {json.loads(l)["idx"] for l in path.open(encoding="utf-8")} if path.exists() else set()
                todo = [(i, it) for i, it in items if i not in done]
                print(f"[{name} {lang} {split}] {len(items)} questions, {len(todo)} to run", flush=True)
                lock = threading.Lock()

                def work(i, it):
                    db = find_db(args.data_root, it["db_id"])
                    fs = pick_fewshot(train_pool[lang], it["db_id"], args.fewshot, args.hints)
                    t0 = time.time()
                    try:
                        g = generate(client, it, db, args, fs)
                        err = None
                    except Exception as e:  # noqa: BLE001
                        g, err = {"pred": None, "raw": "", "usage": {}, "tool_calls": 0}, str(e)[:500]
                    sc = ev.score(str(db), it["query"], g["pred"])
                    rec = {"idx": i, "db_id": it["db_id"], "reasoning_type": it["reasoning_type"],
                           "question": it["question"], "gold": it["query"], **g, **sc,
                           "gen_error": err, "latency_s": round(time.time() - t0, 2)}
                    with lock, path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    return rec

                n_ok = n_done = 0
                with ThreadPoolExecutor(args.workers) as pool:
                    for fut in as_completed([pool.submit(work, i, it) for i, it in todo]):
                        r = fut.result()
                        n_done += 1
                        n_ok += r["ex"]
                        if r["gen_error"] and n_done <= 3:
                            print("  generation error:", r["gen_error"], flush=True)
                        if n_done % 25 == 0 or n_done == len(todo):
                            print(f"  {n_done}/{len(todo)}  running EX {100 * n_ok / n_done:.1f}%", flush=True)

    print("\n" + write_summary(out_dir, cfgs))
    print(f"\nresults: {out_dir}")


if __name__ == "__main__":
    main()
