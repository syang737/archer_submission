# Archer benchmark submission — project context

Goal: submit a Claude Opus 5.5 wrapper to the Archer text-to-SQL leaderboard
(https://sig4kg.github.io/archer-bench/). The blind test set is run by the organizers. We can only score
locally on train/dev.

## Files
- `predict.py`: the submission entry point. It uses the fixed config in `Settings`: opus-5.5, agent mode,
  3 few-shot examples, commonsense hints when present, max 8 tool turns. Writes predictions.txt/json and a
  resumable log.jsonl. Prints EX if the input has gold `query` fields.
- `run.py`: experiment harness for comparing models and configs (`--mode direct|agent`, `--hints`,
  `--fewshot k`). Writes results/<config>/*.jsonl plus summary.md.
- `evaluation.py`: execution accuracy. EX is strict (columns may be permuted; row order enforced only when
  gold has a top-level ORDER BY; floats rounded to 4 dp). EX_relaxed also allows extra predicted columns.
- `providers.py`: stdlib HTTP clients (Anthropic, OpenAI-compatible, oracle). `models.json` holds configs.
  Opus 5.5 uses `thinking: {type: adaptive}` with `output_config.effort: high`; budget_tokens is rejected.
  Price: $4/$20 per MTok; cache write $5, cache read $0.20.
- Prompt caching (Anthropic only): explicit breakpoint after few-shot+schema (shared per DB), plus top-level
  auto-caching for the tool-loop tail. Usage logs `cache_write`/`cache_read`; `providers.cost()` prices them.
  Measured with caching: $0.0235/question (train v1 A/B arm), so ~$2.45 per dev set and ~$25 for the EN+ZH test.
  Output tokens are now 62% of the cost.
- `SUBMISSION.md`: the README for the organizers. The dev-results and cost blanks are still to fill in.
- Data: `data/en`, `data/zh` (train.json, dev.json) and `data/database/<db>/<db>.sqlite`.

## Status (2026-12-02)
- Oracle sanity check passes: 100% EX on all splits.
- EN dev run with predict.py was partial: credits ran out on ~11 questions (idx 90, 94–103), which fell back
  to `SELECT 1`. On the ~93 that ran: EX ≈ 50.5%, EX_relaxed ≈ 64.5%. Cost was $4.71, about $5.30 per
  full dev set. Prior dev references: o1 ~38%, GPT-OSS-120B 28–35%. Best blind-test score: 54.96% (OraPlan-SQL).
- Fixed: Windows UTF-8 file I/O, and errored items now count as invalid.

- Prompt v2 (default in run.py and predict.py) adds 5 answer-convention rules from ERROR_ANALYSIS.md. Not yet
  validated. A/B it on a train sample before trusting it (train has 0 gold queries with NULL guards, which supports
  that rule; train has no stored Age columns, so the Age rule is untested there).
- Train A/B baseline (v1, `--sample 80 --seed 0`): EX 61.3, EX_relaxed 66.2, $1.88. Only 4 of 31 misses are
  extra columns and none come from NULL guards, so v2 has little room on train: the A/B mainly checks v2 doesn't hurt.
- Train A/B v2: EX 67.5 (+6.2), $1.95. 6 gains / 1 loss, same 80 questions. 4 gains trace to the column and
  hypothetical rules. The loss was the NULL rule: ORDER BY stamina ASC LIMIT 1 picked a NULL row, and gold excludes
  NULLs there. v2 now carries that exception (edited after the A/B). 6-vs-1 is p≈0.13, so not conclusive alone.

- EN dev v2 (full 104, out_en_dev_v2): EX 75.0, EX_relaxed 75.0, $2.58. On the 93 also run by v1: 47 → 73,
  26 gains, 0 losses. Fixed: columns 11/13, shape 4/4, age 6/6, NULL 2/7 (the model still adds `WHERE GNPOld IS NOT
  NULL`). Dev informed v2, so treat 75 as optimistic; stop tuning on dev.

## Next steps
1. Run ZH dev: `python predict.py --input data/zh/dev.json --db-root data/database --train data/zh/train.json --output out_zh_dev_v2`
2. Fill the ZH row and the test-cost line in SUBMISSION.md. ~$0.025/question, so ~$26 for EN+ZH test.
3. Zip the submission and and email archer.benchmark@gmail.com (API-based track). They may ask for an
   API key: give them a dedicated key with a spend cap. The test set is ~524 questions/language. Limit: 3–4 submissions per 2 months.

## API key
Put the benchmark key in `ARCHER_ANTHROPIC_API_KEY` (checked first), not `ANTHROPIC_API_KEY`. Claude Code
will use an `ANTHROPIC_API_KEY` environment variable for its own requests if one is set.

## Conventions
- Python 3.9+, standard library only (requirements.txt is intentionally empty).
- The user is on Windows: always pass encoding="utf-8" for file I/O.
