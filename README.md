# P2-ETF-META-COMBINER

Combines the four live engines (#23 DEEPM, #108 ANP, #197 AMORTISED-VARIATIONAL-RL, #321 DYNAMIC-GRANGER-LASSO) and tests overlays that are adjacent to them.

**What it does.** Reads each engine's daily files from Hugging Face, extracts its equity top-1 ETF, and rebuilds the engine's daily return stream from the shared prices (the pick in the file dated before day T is held on day T,
close to close; 10 bps per full switch). Then, using only information through T-1, it runs: `EQUAL` (equal weight across active engines' picks, netting overlaps), `INVVOL` (inverse trailing volatility of each engine),
`CONSENSUS` (100% in the ETF most engines pick), `PERFTILT` (weights by trailing Sharpe), and `EQUAL+OVERLAY` / `INVVOL+OVERLAY` (a 20% volatility target and a drawdown brake on the combined portfolio).
It also reports SPY and the equal-weight equity universe, the engines' agreement and correlation, a reconstruction check of each engine against your monthly table, and tomorrow's weights under every strategy.

**Run.** Put the files in a GitHub repo, Actions -> META-COMBINER Run -> Run workflow, and upload the `meta_results` artifact (one JSON) to the chat.

## Tested here
Mock repos in the Granger, DEEPM and generic layouts: extraction and the one-day lag reproduce the engines' picks on 100% of days. Cost accounting (a switch costs exactly 10 bps), netting (four identical engines = one engine),
no look-ahead (rewriting the future leaves every earlier weight unchanged, for every strategy), and valid weights. Synthetic comparisons are in `validation_results.json`.

## NOT tested here
The Hugging Face download and the real file layouts of ANP and AMORTISED-VARIATIONAL-RL (never seen; read generically). `config.PATH_PREF` selects which pick in each file is the equity top-1; the run logs which paths were used, so a wrong choice is visible.
All parameters are pre-set, not tuned on live results. The live engines were chosen after their results were seen, so any combination of them inherits that selection.
