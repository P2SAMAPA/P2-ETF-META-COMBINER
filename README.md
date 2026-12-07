# P2-ETF-META-COMBINER

Combines the four live engines (#23 DEEPM, #108 ANP, #197 AMORTISED-VARIATIONAL-RL, #321 DYNAMIC-GRANGER-LASSO) and tests overlays that are adjacent to them.

**What it does.** Reads each engine's daily files from Hugging Face, extracts its equity top-1 ETF, and rebuilds the engine's daily return stream from the shared prices (the pick in the file dated before day T is held on day T,
close to close; 10 bps per full switch). Then, using only information through T-1, it runs: `EQUAL` (equal weight across active engines' picks, netting overlaps), `INVVOL` (inverse trailing volatility of each engine),
`CONSENSUS` (100% in the ETF most engines pick), `PERFTILT` (weights by trailing Sharpe), and `EQUAL+OVERLAY` / `INVVOL+OVERLAY` (a 20% volatility target and a drawdown brake on the combined portfolio).
It also reports SPY and the equal-weight equity universe, the engines' agreement and correlation, a reconstruction check of each engine against your monthly table, and tomorrow's weights under every strategy.

## Which pick is read (strict, no fallback) - `config.SELECT`
| engine | window read | rule |
|---|---|---|
| #321 DYNAMIC-GRANGER-LASSO | `universes.COMBINED.windows.252.top_buys` | the top buy (highest z-score) of the Combined, 252-day window; the daily "breakdown" files are excluded by name |
| #108 ANP-META-LEARNING | the Combined window (file name or path contains "combined") | rank-1 ETF of that window's ranked list (else highest score) |
| #197 AMORTISED-VARIATIONAL-RL | the Combined window | top ETF of that window |
| #23 DEEPM-ENGINE | `option_B` (equity option) | its `pick` |
A file that does not contain the configured window is skipped and counted (never replaced by another window's pick). The run reports, per engine, the rule, the path actually read, the files that did not match (with the paths found in them),
the layout of the first file, and the **last six picks with dates** so they can be compared with each engine's own dashboard. A `data_quality` block flags the result as NOT faithful when an engine has no picks or when its rebuilt monthly returns
differ from your table by more than 3 points (median); the dashboard then shows a red banner on every results tab.

## Storage, schedule, dashboard
* **Results** are uploaded to the Hugging Face dataset `P2SAMAPA/p2-etf-meta-combiner-results` as `meta_results_YYYY-MM-DD.json` (needs the `HF_TOKEN` secret; the repo is created if missing). A failed upload only logs a warning; the file is also kept as a workflow artifact.
* **Schedule**: `.github/workflows/meta_combiner.yml` runs Tue-Sat at 01:00 UTC (after the engines' 23:30 UTC runs). Move it later if any of the four engines publishes after that, otherwise that engine's previous-day pick is used.
* **Dashboard**: `streamlit_app.py` reads the latest local or Hugging Face results. Tabs: Tomorrow (each engine's latest pick, agreement, target weights per strategy), Performance (any period, with SPY and the equal-weight universe, cumulative chart, monthly table),
  Engines (correlation, reconstruction check against your table, what was read from each repo), Validation (synthetic markets).

## Tested here
Mock repos in the Granger, DEEPM and generic layouts: extraction and the one-day lag reproduce the engines' picks on 100% of days. Cost accounting (a switch costs exactly 10 bps), netting (four identical engines = one engine),
no look-ahead (rewriting the future leaves every earlier weight unchanged, for every strategy), and valid weights. The full run, results file and dashboard were exercised end to end on mock data, a missing token does not crash the run,
and a stale file is reported by name. Synthetic comparisons are in `validation_results.json`.

## Lesson from the first live run
The first run read only two engines, took Granger picks from the wrong files (a same-date breakdown file overwrote the daily pick) and ANP picks from an unlabeled fallback; DEEPM and AMORT were not found at all (file names without dashed dates). The selection is now strict and diagnosed as above.

## NOT tested here
The Hugging Face download and upload themselves, and the real file layouts of ANP and AMORTISED-VARIATIONAL-RL (never seen; read generically). `config.PATH_PREF` selects which pick in each file is the equity top-1; the run logs which paths were used.
All parameters are pre-set, not tuned on live results. The live engines were chosen after their results were seen, so any combination of them inherits that selection.
Every module carries a literal `CODE_VERSION`; `trainer.py` refuses a mixed set - **replace all files together**.
