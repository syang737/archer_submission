# Archer submission: Claude Opus 5.5 + execution-guided agent

**Track:** API-based inference
**Model:** `claude-opus-5-5`, with adaptive thinking at effort `high`
**Requirements:** Python ≥ 3.9 and the standard library only (`requirements.txt` is intentionally empty)

## Method
For each question, the model sees:
- the SQLite schema (CREATE TABLE statements plus 3 sample rows per table)
- 3 fixed few-shot examples from the Archer train set, taken from databases other than the target
- the commonsense-knowledge note, if the item has one

The model may call a read-only `execute_sql` tool against the target database (≤ 8 turns) to inspect values and test candidate queries. It then returns one final SQLite query. Databases are opened read-only. Questions that fail after retries fall back to `SELECT 1` so the output always has one line per question.

## How to run
```bash
export ANTHROPIC_API_KEY=...   # or ARCHER_ANTHROPIC_API_KEY (takes precedence)
# English
python predict.py --input en_test.json --db-root database/ --train en_data/train.json --output out_en/
# Chinese
python predict.py --input zh_test.json --db-root database/ --train zh_data/train.json --output out_zh/
```
- **Input:** the Archer JSON format (`db_id`, `question`, optional `commonsense_knowledge`).
- **`--db-root`:** any folder containing `<db_id>/<db_id>.sqlite`. It is searched recursively.
- **Output:** `predictions.txt` (one SQL per line, in input order) and `predictions.json` (`idx`, `db_id`, `sql`).
- **Resume:** re-running with the same `--output` resumes after interruptions.
- **Self-check:** if the input contains gold `query` fields, the script also prints execution accuracy (EX).

## Development-set results
The answer-convention rules in the system prompt came from an error analysis of an earlier EN dev run (and were
checked on a held-out train sample: +6.2 EX). The dev numbers are therefore optimistic, not a held-out estimate.

| lang | EX | EX_relaxed | cost |
|---|---|---|---|
| en dev (104) | 75.0 | 75.0 | $2.58 |
| zh dev (104) | 76.9 | 76.9 | $2.60 |

## Estimated test cost
About $0.025 per question with prompt caching (measured on dev), so roughly **$26 total** for EN + ZH
(~524 questions per language) with Opus 5.5 at $4 / $20 per million input/output tokens. Use a key with a spend cap.
