"""
config.py  —  P2 META-COMBINER: combine the four live engines (#23 DEEPM, #108 ANP, #197 AMORTISED-VARIATIONAL-RL, #321 DYNAMIC-GRANGER-LASSO).

Each engine publishes a daily top-1 ETF. The engine's daily return stream is rebuilt from its picks and the shared prices (the pick in the file dated before day T is held on day T,
close to close, with COST_BPS per full switch). Combinations use only information through day T-1. All parameters are pre-set, not tuned on the live results.
"""
import os

HF_TOKEN = os.environ.get("HF_TOKEN")
DATA_REPO = "P2SAMAPA/fi-etf-macro-signal-master-data"
RESULTS_REPO = "P2SAMAPA/p2-etf-meta-combiner-results"
REPOS = {
    "DEEPM_23": "P2SAMAPA/p2-etf-deepm-data",
    "ANP_108": "P2SAMAPA/p2-etf-anp-results",
    "AMORTVAR_197": "P2SAMAPA/p2-etf-amortised-variational-rl-results",
    "GRANGER_321": "P2SAMAPA/p2-dynamic-granger-lasso-results",
}
# EXACT window of each engine's daily file whose top ETF is the engine's pick (no fallback to any other window; a file without that window is skipped and counted).
#   "path"   regex over the JSON path of a pick row (a row = a dict with a ticker-like field)        -> must match
#   "window" regex that must match the FILE NAME or the JSON PATH (case-insensitive)                  -> must match
# The pick is the rank-1 row of the matching rows if they carry a rank, else the row with the highest score (z-score, probability, ...).
SELECT = {
    # the per-window top buys live ONLY in the daily "breakdown" files (the plain daily file has just the aggregate top_buys), so those are the files read
    "GRANGER_321": {"name": r"breakdown", "path": r"^universes\.COMBINED\.windows\.252\.top_buys\[\d+\]$"},   # Combined universe, 252-day window
    "ANP_108": {"window": r"(?i)combined"},                                                   # Combined window (not the equity window)
    "AMORTVAR_197": {"path": r"^universes\.COMBINED\.best_window_data\.top_etfs\[\d+\]$"},   # Combined universe, the engine's best window (the path read in the live files)
    "DEEPM_23": {"path": r"(^|\.)option_B$"},                                                 # equity option
}
# engines whose repo keeps only the LATEST file (overwritten daily): rebuild the daily history from the repo's commit history
HISTORY_FILE = {"DEEPM_23": "latest_signals.json"}
LAGS_TO_TRY = (0, 1)         # file-date lag: 1 = a file dated D applies from the next trading day; 0 = it applies on day D itself (files written after midnight UTC). Chosen per engine against the user's table.
EQUITY = ["SPY", "QQQ", "XLK", "XLF", "XLE", "XLV", "XLI", "VUG", "VTV", "SPYG", "QUAL", "IWR", "VO", "VB", "VIG", "VEA", "VGT", "VDE", "XLC", "IBB", "XLY", "XLP", "XLU", "GDX", "XME", "IWF", "XSD", "SOXX", "SMH", "URA", "XBI", "IWM", "IWD", "IWO", "XLB", "XLRE", "CPER", "COPX"]
UNIVERSES = {"EQUITY_SECTORS": EQUITY[:36], "COMBINED": ["TLT", "VCIT", "LQD", "HYG", "VNQ", "GLD", "SLV"] + EQUITY[:36], "FI_COMMODITIES": ["TLT", "VCIT", "LQD", "HYG", "VNQ", "GLD", "SLV"]}
MIN_UNIVERSE = 6

COST_BPS = 10.0              # per FULL switch of a one-ETF position (5 bps each side); costs scale with turnover for blended portfolios
LAG_DAYS = 1                 # the pick used on day T is the latest file dated strictly before T
MAX_PICK_AGE_DAYS = 6        # an engine whose latest file is older than this is treated as inactive
VOL_WINDOW = 60              # inverse-volatility weights
PERF_WINDOW = 40             # trailing-Sharpe tilt and consensus tie-break
TARGET_VOL = 0.20            # annualised volatility target of the overlay
VOL_EST_WINDOW = 20
DD_BRAKE, DD_RESET, DD_SCALE = 0.12, 0.06, 0.5   # halve exposure when the combined equity curve is >12% below its peak; restore once it is back within 6%
# files that are NOT an engine's daily pick file (e.g. the Granger "breakdown" files, which share a date with the daily file and previously overwrote its pick)
EXCLUDE_NAME_RE = r"breakdown|backtest|history|summary|manifest|schema"
PRICE_FROM = "2026-01-01"

# the user's own monthly table (%, 2026), used only as a reconstruction check (the rebuilt streams should land near these)
TABLE = {
    "DEEPM_23": {"2026-03": 10.85, "2026-04": 4.13, "2026-05": 7.23, "2026-06": 31.44, "2026-07": 0.90, "2026-08": 14.68, "2026-09": 6.20, "2026-10": -18.76, "2026-11": 9.13, "2026-12": -0.33},
    "ANP_108": {"2026-05": 12.22, "2026-06": 20.82, "2026-07": -12.39, "2026-08": 15.35, "2026-09": 3.26, "2026-10": -10.16, "2026-11": 3.04, "2026-12": 0.45},
    "AMORTVAR_197": {"2026-06": 10.33, "2026-07": 21.24, "2026-08": 1.83, "2026-09": 9.47, "2026-10": -12.88, "2026-11": -4.58, "2026-12": 0.31},
    "GRANGER_321": {"2026-08": 12.36, "2026-09": 3.57, "2026-10": 4.73, "2026-11": -3.02, "2026-12": 2.64},
}
CODE_VERSION = "2026-12-07.4"      # a LITERAL in every module: a file from another release is named by trainer.py
