# EN dev error analysis (predict.py run, 2026-12-02)

104 questions: 11 hit the credit error (idx 90, 94–103). Of the 93 that ran, 47 are EX (50.5%), and 13 more
are EX_relaxed only (64.5%). Each of the 46 misses has one primary cause:

| cause | n | idx | fix |
|---|---|---|---|
| A. Extra columns (e.g. the ranking metric added next to the name) | 13 | 56 57 58 59 64 66 68 69 70 71 77 80 81 | prompt: return only the columns asked for |
| B. Added NULL/zero guards (`GNPOld IS NOT NULL`, `> 0`, `NULLIF`) change the aggregates | 7 | 72 73 74 75 88 89 91 | prompt: no guards the question doesn't ask for |
| C. Output shape: multi-part answer as 2 rows; gold returns 1 row with 4 columns | 4 | 24 25 26 27 | prompt: give a multi-part answer as one row |
| D. Age convention: `Age` is age *now*, so birth year = current year − Age. Model used concert year − Age, or Age + 20 | 6 | 13 14 20 21 22 23 | prompt or few-shot |
| E. Ambiguous question or debatable gold | 10 | 1 2 3 60 61 62 63 65 92 93 | probably leave alone |
| F. Real reasoning errors | 6 | 6 7 51 67 82 83 | — |

Verified for B: removing the NULL filters from preds 73 and 89 reproduces gold exactly. In world_1, 61 of 239
countries have NULL `GNPOld`. Gold is written in a plain style: SQLite's `SUM` skips NULLs, and gold relies on that.

Notes on E:
- 1–3: gold lists *all* singers' ages at the song's release; the model filtered to the song's singer.
- 60–63: gold's "times larger" divides by the minimum density over all countries, not just English-majority ones.
- 92–93: "growth rate unchanged" in gold means linear (`GNP + (GNP − GNPOld)`); the model used compound growth.
- 65: "non-Arabic official languages" read as "has an official language other than Arabic".

Notes on F: 6–7 missed the union with the concert's existing singers. 67 restricted the search to South America
when the hypothetical only changed South America. 82–83 inverted the "Dutch is not the main language" set.
51 used the song's actual release year instead of the current year.

## Upside and caveats
- A + B alone are 20 items: 47 → 67 of 93 (≈72%), if the fixes don't break anything else. C and D add 10 more.
- Only 2 dev DBs and ~2 paraphrases per SQL, so dev has 52 unique queries. Clusters move together (24–27 is one
  query family).
- These rules describe the annotators' conventions, which should transfer to test. Still, validate any prompt change
  on a **train** sample (gold available, other DBs) before rerunning dev, so dev stays an honest held-out number.
