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
# CANDIDATE readings of each engine's daily file. Several are listed where the layout allows more than one plausible meaning of "the engine's pick"; the run tests every candidate (and both
# file-date lags) against the user's own monthly table and uses the one that reproduces it best (all gaps are reported). No candidate ever falls back to another window.
#   file         regex: only files whose NAME matches are read            window  regex that must match the file NAME or the JSON path (case-insensitive)
#   path         regex over the JSON path of the rows                     equity_only  keep only ETFs of the equity universe
# a "row" is a dict with a ticker-like field, or an entry of a dict keyed by ticker (e.g. all_scores_norm, latest_scores). Best row = lowest rank if ranks exist, else highest score, else first.
SELECT = {
    "GRANGER_321": [
        {"name": "combined_252_top", "file": r"breakdown", "path": r"^universes\.COMBINED\.windows\.252\.top_buys\[\d+\]$"},
        {"name": "combined_252_top_equity", "file": r"breakdown", "path": r"^universes\.COMBINED\.windows\.252\.top_buys\[\d+\]$", "equity_only": True},
    ],
    "ANP_108": [
        {"name": "combined_rank1", "window": r"(?i)combined", "path": r"^latest_scores$"},
        {"name": "combined_rank1_equity", "window": r"(?i)combined", "path": r"^latest_scores$", "equity_only": True},
        {"name": "combined_latest_ranked_first", "window": r"(?i)combined", "path": r"^latest_ranked\[\d+\]$"},
    ],
    "AMORTVAR_197": [          # the 4536-day window of the Combined universe (all_windows[i] with window == 4536)
        {"name": "w4536_top_etfs", "path": r"^universes\.COMBINED\.all_windows\[\d+\]\.top_etfs\[\d+\]$", "window_value": 4536},
        {"name": "w4536_top_equity", "path": r"^universes\.COMBINED\.all_windows\[\d+\]\.top_etfs\[\d+\]$", "window_value": 4536, "equity_only": True},
        {"name": "w4536_scores_equity", "path": r"^universes\.COMBINED\.all_windows\[\d+\]\.all_scores_norm$", "window_value": 4536, "equity_only": True},
    ],
    "DEEPM_23": [              # latest_signals.json holds FOUR blocks: option_A, option_B, option_A_window, option_B_window (the window variants carry a winning_window); equity = option B
        {"name": "option_B", "path": r"(^|\.)option_B$"},
        {"name": "option_B_window", "path": r"(^|\.)option_B_window$"},
        {"name": "option_B_weights_argmax", "path": r"(^|\.)option_B\.weights$"},
        {"name": "option_B_window_weights_argmax", "path": r"(^|\.)option_B_window\.weights$"},
    ],
}
# engines whose repo keeps only the LATEST file (overwritten daily): rebuild the daily history from the repo's commit history
HISTORY_FILE = {"DEEPM_23": "models/latest_signals.json"}
LAGS_TO_TRY = (0, 1)         # file-date lag: 1 = a file dated D applies from the next trading day; 0 = it applies on day D itself (files written after midnight UTC). Chosen per engine against the user's table.
# readings CONFIRMED by the user (these win over any table fit; the table then only decides the file-date lag). Where nothing is confirmed, the best table fit is used only if it is good (<= FIT_OK_GAP points a month);
# otherwise the first candidate is used and the engine is flagged.
CONFIRMED_RULE = {"DEEPM_23": "option_B", "GRANGER_321": "combined_252_top"}
FIT_OK_GAP = 3.0
# the user's OWN daily close-to-close returns per engine (CSV: date, then one column per engine, values in % per day, blank = engine not live). If present they are the source of truth for the engine streams.
USER_RETURNS_FILE = "engine_returns.csv"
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
CODE_VERSION = "2026-12-09.1"      # a LITERAL in every module: a file from another release is named by trainer.py
