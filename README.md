# archer_eval

Scores current LLMs on Archer (EN/ZH) by execution accuracy against the bundled SQLite DBs.
Pure stdlib Python 3.9+, so there is nothing to install.

## Setup
Unzip `database.zip`, `en_data.zip`, and `zh_data.zip` into one folder (e.g. `data/`). Folder names only need to contain `en` / `zh`.

```bash
export ANTHROPIC_API_KEY=...   # and/or OPENAI_API_KEY, GEMINI_API_KEY, ...
python run.py --data-root data --models oracle --split dev,train   # evaluator sanity check -> must be 100%
python run.py --data-root data --models sonnet-5.5 --limit 10       # smoke test
python run.py --data-root data --models opus-5.5,sonnet-5.5,gpt,gemini --lang en,zh --split dev,train --mode agent --hints
```
Edit `models.json` to add models. The `extra` field is passed through to the request body, so use it for reasoning or thinking settings, temperature, and similar options.
Re-running with the same `--out` resumes and skips questions that already have results.

## Knobs
| flag | meaning |
|---|---|
| `--mode direct` / `agent` | single shot vs. model can run SQL against the DB (≤ `--max-turns`) before answering |
| `--hints` | include the dataset's `commonsense_knowledge` note (prior work reports both settings) |
| `--fewshot k` | k gold examples from *other* databases, which teaches Archer's answer conventions |
| `--sample-rows` | sample rows per table in the schema prompt (default 3) |
| `--prompt v1` / `v2` | system prompt version; v2 adds the answer conventions in ERROR_ANALYSIS.md (default) |
| `--sample N --seed S` | fixed random subset, e.g. a train validation set for prompt A/B tests |

## Metrics
- **VA**: the predicted SQL executes.
- **EX**: result multiset equals gold (columns may be permuted; row order enforced only if gold has a top-level ORDER BY; floats rounded to 4 dp).
- **EX_relaxed**: EX, but extra predicted columns are allowed. The gap between EX and EX_relaxed is mostly column-selection convention rather than reasoning failure.
- Breakdowns by reasoning tag: `+ - * /` arithmetic, `C` commonsense, `H` hypothetical.

Output goes to `results/<config>/`: per-question JSONL (prediction, gold, error, tokens, latency), plus `summary.md` and `summary.json`.

## Caveats
- Only train+dev are local. The leaderboard test set is blind, so official test numbers require a submission to the Archer leaderboard.
- Train/dev have been public since 2023 and may be in pretraining data. Treat absolute numbers with that in mind; dev (unseen databases relative to train) is the cleaner split.
- Each SQL has ~2 paraphrased questions, so 104 dev questions = 52 unique queries. ±5 pt differences on dev are within noise.
- Some gold queries use `strftime('%Y','now')`. Gold and prediction run at the same moment, so this is fine, but absolute values drift by date.
