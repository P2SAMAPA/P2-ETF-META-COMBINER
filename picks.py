"""
picks.py  —  read each engine's daily files (Hugging Face) and extract its equity top-1 pick per file date.

The Granger layout (universes.<U>.top_buys[0].ticker) and the DEEPM layout (option_X.pick) were seen directly; ANP and AMORTISED-VARIATIONAL-RL are read generically (any pick-like field that is an
equity ETF, preferring paths that mention COMBINED/EQUITY). config.PATH_PREF says which path to prefer per engine; the run prints which paths were actually used so a wrong choice is visible.
"""
import os, re, glob, json, logging
import numpy as np
import pandas as pd
import config

log = logging.getLogger("picks")
PICK_KEYS = {"pick", "top_pick", "top_etf", "ticker", "selected", "selection", "best_etf", "recommended", "recommendation", "etf", "symbol", "top1", "top_1", "asset", "winner"}
SCORE_KEYS = ("conviction", "score", "z_score", "probability", "confidence", "prob", "expected_return", "mu", "q_value", "advantage", "weight")
WEIGHT_KEYS = {"weights", "allocation", "allocations", "positions", "portfolio"}
TICKER_RE = re.compile(r"^[A-Z]{2,5}$")
DATE_RE = re.compile(r"(\d{4}-\d{2}-\d{2})")


def _walk(node, path, rows):
    if isinstance(node, dict):
        sc = {k: v for k, v in node.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
        for k, v in node.items():
            if str(k).lower() in PICK_KEYS and isinstance(v, str) and TICKER_RE.match(v):
                score = next((sc[s] for s in SCORE_KEYS if s in sc), None)
                rows.append((path, str(k), v, score))
        if str(path.split(".")[-1]).lower() in WEIGHT_KEYS and node and all(isinstance(v, (int, float)) for v in node.values()):
            top = max(node, key=lambda t: node[t]); rows.append((path, "weights_argmax", top, node[top]))
        for k, v in node.items():
            _walk(v, path + "." + str(k) if path else str(k), rows)
    elif isinstance(node, list):
        for i, v in enumerate(node[:60]):
            _walk(v, "%s[%d]" % (path, i), rows)


def choose_pick(rows, engine, allowed):
    """rows: [(path, key, pick, score)] from one file -> (pick, path, used_preference) or None."""
    cand = [r for r in rows if r[2] in allowed and r[1] != "weights_argmax"] or [r for r in rows if r[2] in allowed]
    if not cand:
        return None
    for rx in config.PATH_PREF.get(engine, []):
        hit = [r for r in cand if re.search(rx, r[0])]
        if hit:
            best = max(hit, key=lambda r: (r[3] if isinstance(r[3], (int, float)) else -1e9))
            return best[2], best[0], True
    best = max(cand, key=lambda r: (r[3] if isinstance(r[3], (int, float)) else -1e9))
    return best[2], best[0], False


def picks_from_dir(engine, root, allowed=None):
    """-> (Series indexed by file date of the engine's equity pick, diagnostics dict)."""
    allowed = set(config.EQUITY) if allowed is None else allowed
    out, paths_used, fallback, none, bad = {}, {}, 0, 0, []
    for p in sorted(glob.glob(os.path.join(root, "**", "*.json"), recursive=True)):
        m = DATE_RE.search(os.path.basename(p))
        if not m:
            continue
        try:
            data = json.load(open(p))
        except Exception:
            bad.append(os.path.basename(p)); continue
        rows = []
        _walk(data, "", rows)
        ch = choose_pick(rows, engine, allowed)
        if ch is None:
            none += 1; continue
        pick, path, pref = ch
        out[pd.Timestamp(m.group(1))] = pick
        paths_used[re.sub(r"\[\d+\]", "[i]", path)] = paths_used.get(re.sub(r"\[\d+\]", "[i]", path), 0) + 1
        fallback += 0 if pref else 1
    s = pd.Series(out).sort_index()
    return s, {"files_with_pick": len(s), "files_without_equity_pick": none, "unreadable": bad[:5], "paths_used": paths_used, "used_fallback_path": fallback,
               "first": str(s.index.min().date()) if len(s) else None, "last": str(s.index.max().date()) if len(s) else None,
               "top_picks": s.value_counts().head(6).to_dict() if len(s) else {}}


def to_trading_days(by_file: pd.Series, dates: pd.DatetimeIndex, lag_days: int = None, max_age: int = None) -> pd.Series:
    """The pick held on trading day T = the latest file dated strictly before T (LAG_DAYS=1), if it is at most MAX_PICK_AGE_DAYS old; else NaN (engine inactive)."""
    lag_days = config.LAG_DAYS if lag_days is None else lag_days
    max_age = config.MAX_PICK_AGE_DAYS if max_age is None else max_age
    out = pd.Series(np.nan, index=dates, dtype=object)
    if by_file.empty:
        return out
    fidx = by_file.index
    pos = fidx.searchsorted(dates - pd.Timedelta(days=lag_days - 1), side="left") - 1
    for i, (t, k) in enumerate(zip(dates, pos)):
        if k >= 0 and (t - fidx[k]).days <= max_age + lag_days:
            out.iloc[i] = by_file.iloc[k]
    return out


def download(engine, repo, token=None):
    from huggingface_hub import snapshot_download
    return snapshot_download(repo_id=repo, repo_type="dataset", allow_patterns=["*.json"], token=token or None, local_dir=os.path.join("snap", engine))


CODE_VERSION = "2026-12-07.1"      # a LITERAL in every module: a file from another release is named by trainer.py
