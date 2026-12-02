"""Execution-accuracy evaluation for Archer (SQLite).

EX (strict):  same row count, same column count, columns may be permuted,
              row order enforced only when the gold query has a top-level ORDER BY.
EX (relaxed): like strict, but the prediction may return extra columns
              (every gold column must appear). Useful because many Archer
              misses are "returned name+id instead of name", not reasoning errors.
Floats are rounded to FLOAT_DP decimals before comparison.
"""
from __future__ import annotations

import re
import sqlite3
import time
from collections import Counter

FLOAT_DP = 4
MAX_ROWS = 200_000


def connect(db_path: str) -> sqlite3.Connection:
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, check_same_thread=False)
    con.text_factory = lambda b: b.decode("utf-8", errors="replace")
    return con


def clean_sql(sql: str) -> str:
    sql = sql.strip()
    while sql.endswith(";"):
        sql = sql[:-1].rstrip()
    return sql


def execute(db_path: str, sql: str, timeout: float = 30.0, max_rows: int = MAX_ROWS):
    """Return (columns, rows, error)."""
    con = connect(db_path)
    deadline = time.monotonic() + timeout
    con.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10_000)
    try:
        cur = con.execute(clean_sql(sql))
        cols = [d[0] for d in (cur.description or [])]
        rows = cur.fetchmany(max_rows + 1)
        if len(rows) > max_rows:
            return cols, None, f"too many rows (>{max_rows})"
        return cols, rows, None
    except sqlite3.OperationalError as e:
        msg = "timeout" if "interrupted" in str(e) else str(e)
        return None, None, f"OperationalError: {msg}"
    except Exception as e:  # noqa: BLE001
        return None, None, f"{type(e).__name__}: {e}"
    finally:
        con.close()


def _norm(v):
    if isinstance(v, float):
        v = round(v, FLOAT_DP) + 0.0  # +0.0 folds -0.0
        if v.is_integer():
            return int(v)
    return v


def _norm_rows(rows):
    return [tuple(_norm(v) for v in r) for r in rows]


def _strip_parens(sql: str) -> str:
    sql = re.sub(r"'[^']*'|\"[^\"]*\"", "''", sql)
    out, depth = [], 0
    for ch in sql:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(depth - 1, 0)
        elif depth == 0:
            out.append(ch)
    return "".join(out)


def has_top_level_order_by(sql: str) -> bool:
    return re.search(r"\border\s+by\b", _strip_parens(sql), re.I) is not None


def results_match(gold_rows, pred_rows, ordered: bool, allow_extra_cols: bool) -> bool:
    g, p = _norm_rows(gold_rows), _norm_rows(pred_rows)
    if len(g) != len(p):
        return False
    if not g:
        return True
    gcols, pcols = list(zip(*g)), list(zip(*p))
    if len(pcols) < len(gcols) or (not allow_extra_cols and len(pcols) != len(gcols)):
        return False

    key = (lambda c: c) if ordered else Counter
    pkeys = [key(c) for c in pcols]
    cands = [[j for j, pk in enumerate(pkeys) if pk == key(gc)] for gc in gcols]
    if any(not c for c in cands):
        return False
    target = g if ordered else Counter(g)
    budget = [5000]  # guard against pathological many-identical-columns cases

    def bt(i, used, assign):
        if budget[0] <= 0:
            return False
        if i == len(gcols):
            budget[0] -= 1
            proj = [tuple(r[j] for j in assign) for r in p]
            return proj == target if ordered else Counter(proj) == target
        return any(bt(i + 1, used | {j}, assign + [j]) for j in cands[i] if j not in used)

    return bt(0, frozenset(), [])


def score(db_path: str, gold_sql: str, pred_sql: str | None, timeout: float = 30.0) -> dict:
    out = {"valid": False, "ex": False, "ex_relaxed": False, "pred_error": None, "gold_empty": None}
    _, grows, gerr = execute(db_path, gold_sql, timeout)
    if gerr:
        out["gold_error"] = gerr
        return out
    out["gold_empty"] = len(grows) == 0
    if not pred_sql:
        out["pred_error"] = "no SQL produced"
        return out
    _, prows, perr = execute(db_path, pred_sql, timeout)
    if perr:
        out["pred_error"] = perr
        return out
    out["valid"] = True
    ordered = has_top_level_order_by(gold_sql)
    out["ex"] = results_match(grows, prows, ordered, allow_extra_cols=False)
    out["ex_relaxed"] = out["ex"] or results_match(grows, prows, ordered, allow_extra_cols=True)
    return out
