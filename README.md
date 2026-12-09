# P2-ETF-META-COMBINER

Combines the four live engines (#23 DEEPM, #108 ANP, #197 AMORTISED-VARIATIONAL-RL, #321 DYNAMIC-GRANGER-LASSO) and tests overlays that are adjacent to them.

**What it does.** Reads each engine's daily files from Hugging Face, extracts its equity top-1 ETF, and rebuilds the engine's daily return stream from the shared prices (the pick in the file dated before day T is held on day T,
close to close; 10 bps per full switch). Then, using only information through T-1, it runs: `EQUAL` (equal weight across active engines' picks, netting overlaps), `INVVOL` (inverse trailing volatility of each engine),
`CONSENSUS` (100% in the ETF most engines pick), `PERFTILT` (weights by trailing Sharpe), and `EQUAL+OVERLAY` / `INVVOL+OVERLAY` (a 20% volatility target and a drawdown brake on the combined portfolio).
It also reports SPY and the equal-weight equity universe, the engines' agreement and correlation, a reconstruction check of each engine against your monthly table, and tomorrow's weights under every strategy.

## Source of the engine returns: your own daily results (recommended) or a rebuild from the repo picks
**Your own results** are the source of truth when a file `engine_returns.csv` sits in the repo root (next to `trainer.py`): a `date` column, then one column per engine (the column name must contain DEEPM, ANP, AMORT or GRANGER), values in **% per day** (your close-to-close
return, already net of your costs), blank where the engine was not live. See `engine_returns_TEMPLATE.csv`. The combinations (equal weight, inverse volatility, trailing-Sharpe tilt, the risk overlays) are then formed on those returns, and the run checks the file against your monthly table.
CONSENSUS and tomorrow's ETF weights still use the picks read from the repos.
**Without that file** the engine streams are rebuilt from the repo picks. That rebuild reproduced only Granger in the live runs (DEEPM +15.5% vs your +76.6%, ANP -2.8% vs +31.6%, AMORT -10.4% vs +24.3%), so when it does not reproduce your table the data check fails,
the dashboard shows a red banner and **withholds the performance numbers**.
**Readings you confirmed win** over any table fit (`config.CONFIRMED_RULE`: DEEPM = plain `option_B` pick, Granger = Combined 252-day top buy); the table then only decides the file-date lag. For other engines the best table fit is used only if it fits within `FIT_OK_GAP` (3 points a month);
otherwise the first candidate is used and the engine is flagged "Fits your table: NO".

## Which pick is read - candidate readings tested against YOUR table (`config.SELECT`)
Where a layout allows more than one meaning of "the engine's pick", every plausible reading is a candidate, and each is tested with both file-date lags (a file dated D applies from D+1, or on day D itself) against your own monthly table.
The reading and lag whose rebuilt monthly returns are closest to the table (mean absolute gap, excluding the partial last month) are used; **all gaps are reported, and the choice is never made on performance.** No reading falls back to another window.
| engine | layout (seen in the live files) | candidate readings |
|---|---|---|
| #321 DYNAMIC-GRANGER-LASSO | per-window data only in the daily `breakdown` files: `universes.COMBINED.windows.252.top_buys` (list, highest z-score first) | top buy; top equity buy |
| #108 ANP-META-LEARNING | `anp_<date>_combined.json`: `latest_scores` = {ticker: {composite_score, mu_pred, sigma_pred, **rank**}}, plus a `latest_ranked` list | rank-1 overall; best-ranked **equity** ETF; first of `latest_ranked` |
| #197 AMORTISED-VARIATIONAL-RL | `universes.COMBINED.all_windows[i]` where the entry's own `window` is **4536** days (each entry has `top_etfs` and `all_scores_norm`); several runs per day (the latest of the day is used) | top of `top_etfs`; top **equity** of `top_etfs`; highest-scoring equity in `all_scores_norm` |
| #23 DEEPM-ENGINE (confirmed: plain `option_B` pick) | `models/latest_signals.json` is overwritten daily and holds **four** blocks: `option_A`, `option_B`, `option_A_window`, `option_B_window` (the window variants carry a `winning_window`). The daily history is **rebuilt from the repo's commit history, using the last commit of each UTC day**; if the configured file is not found, the file holding an `option_*` block with a `pick` is discovered | `option_B` pick; `option_B_window` pick; largest weight of `option_B`; largest weight of `option_B_window` |
The run reports per engine: every candidate's dates found and last picks, the chosen reading and lag, the path read, files that did not match (with the paths found in them), the layout of the first file, the history rebuild (commits listed / with the file / first error),
and the **last six picks with dates** (compare with each engine's own dashboard). A `data_quality` block flags the result as NOT faithful when an engine has no picks or when its rebuilt monthly returns differ from your table by more than 3 points (median); the dashboard then shows a red banner on every results tab.
Note: a pick published after yesterday's close cannot capture yesterday-close to today-close; if lag 0 is chosen, the overnight part of those returns is not tradeable at the pick.

## Storage, schedule, dashboard
* **Results** are uploaded to the Hugging Face dataset `P2SAMAPA/p2-etf-meta-combiner-results` as `meta_results_YYYY-MM-DD.json` (needs the `HF_TOKEN` secret; the repo is created if missing). A failed upload only logs a warning; the file is also kept as a workflow artifact.
* **Schedule**: `.github/workflows/meta_combiner.yml` runs Tue-Sat at 01:00 UTC (after the engines' 23:30 UTC runs). Move it later if any of the four engines publishes after that, otherwise that engine's previous-day pick is used.
* **Dashboard**: `streamlit_app.py` reads the latest local or Hugging Face results. Tabs: Tomorrow (each engine's latest pick, agreement, target weights per strategy), Performance (any period, with SPY and the equal-weight universe, cumulative chart, monthly table),
  Engines (correlation, reconstruction check against your table, what was read from each repo), Validation (synthetic markets).

## Tested here
Mock repos in the Granger, DEEPM and generic layouts: extraction and the one-day lag reproduce the engines' picks on 100% of days. Cost accounting (a switch costs exactly 10 bps), netting (four identical engines = one engine),
no look-ahead (rewriting the future leaves every earlier weight unchanged, for every strategy), and valid weights. The full run, results file and dashboard were exercised end to end on mock data, a missing token does not crash the run,
and a stale file is reported by name. Synthetic comparisons are in `validation_results.json`.

## Lessons from the first live runs
Run 3: Granger reproduced the user's table to about 0.5 points a month (252-day Combined window, file date applies from D+1). ANP and AMORT did not (gaps 4.8 and 6.3 points): their top-of-list picks include bond ETFs (VCIT on 38 of 189 AMORT days) while the user's tracker takes an equity ETF, hence the candidate readings above. DEEPM returned nothing (history rebuild found no file), hence the discovery step and its diagnostics.

Run 1 read only two engines, took Granger picks from the wrong files (a same-date breakdown file overwrote the daily pick) and ANP picks from an unlabeled fallback; DEEPM and AMORT were not found at all (file names without dashed dates). Run 2 (strict windows) found Granger's picks missing because the breakdown files had been excluded, and showed that DEEPM keeps only a latest file; both are handled above.

## NOT tested here
The Hugging Face download and upload themselves, the DEEPM commit-history rebuild against the real HF API (tested only with a fake API), and the real file layouts of ANP and AMORTISED-VARIATIONAL-RL (never seen; read generically). `config.PATH_PREF` selects which pick in each file is the equity top-1; the run logs which paths were used.
All parameters are pre-set, not tuned on live results. The live engines were chosen after their results were seen, so any combination of them inherits that selection.
Every module carries a literal `CODE_VERSION`; `trainer.py` refuses a mixed set - **replace all files together**.
