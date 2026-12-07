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
SCORE_KEYS = ("conviction", "score", "z_score", "avi_score_norm", "avi_score", "raw_score", "probability", "confidence", "prob", "expected_return", "mu", "q_value", "advantage", "weight")
WEIGHT_KEYS = {"weights", "allocation", "allocations", "positions", "portfolio"}
TICKER_RE = re.compile(r"^[A-Z]{2,5}$")
DATE_RE = re.compile(r"(\d{4}-\d{2}-\d{2})")


def _walk(node, path, rows):
    """rows: (path, key, pick, score, rank) for every pick-like field; rank is the 'rank'/'position' of the same dict if it has one."""
    if isinstance(node, dict):
        sc = {k: v for k, v in node.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
        rank = next((sc[k] for k in ("rank", "position", "rank_pos") if k in sc), None)
        for k, v in node.items():
            if str(k).lower() in PICK_KEYS and isinstance(v, str) and TICKER_RE.match(v):
                score = next((sc[s] for s in SCORE_KEYS if s in sc), None)
                rows.append((path, str(k), v, score, rank))
        if str(path.split(".")[-1]).lower() in WEIGHT_KEYS and node and all(isinstance(v, (int, float)) for v in node.values()):
            top = max(node, key=lambda t: node[t]); rows.append((path, "weights_argmax", top, node[top], None))
        for k, v in node.items():
            _walk(v, path + "." + str(k) if path else str(k), rows)
    elif isinstance(node, list):
        for i, v in enumerate(node[:80]):
            _walk(v, "%s[%d]" % (path, i), rows)


def _best(rows):
    """Among candidate rows: the one with rank 1 (lowest rank) if ranks exist, else the highest score."""
    ranked = [r for r in rows if isinstance(r[4], (int, float))]
    if ranked:
        return min(ranked, key=lambda r: r[4])
    return max(rows, key=lambda r: (r[3] if isinstance(r[3], (int, float)) else -1e9))


def choose_pick(rows, engine, fname=""):
    """STRICT: rows -> (pick, path) from exactly the window configured in config.SELECT[engine], or None. There is no fallback to any other window."""
    sel = config.SELECT.get(engine, {})
    cand = [r for r in rows if r[1] != "weights_argmax"] or list(rows)
    if "path" in sel:
        cand = [r for r in cand if re.search(sel["path"], r[0])]
    if "window" in sel:
        cand = [r for r in cand if re.search(sel["window"], fname) or re.search(sel["window"], r[0])]
    if not cand:
        return None
    b = _best(cand)
    return b[2], b[0]


DATE_KEYS = ("run_date", "date", "signal_date", "generated_at", "as_of", "last_data_date", "timestamp", "last_updated")


def file_date(name, data):
    """Date of a daily file: YYYY-MM-DD / YYYYMMDD / YYYY_MM_DD in the file name, else a date-like field inside the JSON."""
    for m in re.finditer(r"(20\d{2})[-_]?(\d{2})[-_]?(\d{2})", name):
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= mo <= 12 and 1 <= d <= 31:
            return pd.Timestamp(year=y, month=mo, day=d)
    if isinstance(data, dict):
        for k in DATE_KEYS:
            v = data.get(k)
            if isinstance(v, str) and re.match(r"20\d{2}-\d{2}-\d{2}", v):
                return pd.Timestamp(v[:10])
    return None


def schema_lines(node, path="", depth=0, out=None, limit=200):
    out = [] if out is None else out
    if len(out) >= limit or depth > 5:
        return out
    if isinstance(node, dict):
        for k, v in list(node.items())[:40]:
            pth = path + "." + str(k) if path else str(k)
            out.append("%s : %s" % (pth, type(v).__name__ if not isinstance(v, (dict, list)) else "%s(%d)" % (type(v).__name__, len(v))))
            schema_lines(v, pth, depth + 1, out, limit)
    elif isinstance(node, list) and node:
        schema_lines(node[0], path + "[0]", depth + 1, out, limit)
    return out


def picks_from_dir(engine, root):
    """-> (Series indexed by file date of the engine's equity pick, diagnostics dict)."""
    exclude = re.compile(config.EXCLUDE_NAME_RE, re.I)
    name_inc = config.SELECT.get(engine, {}).get("name")                       # some engines keep the data we need ONLY in a specific file type
    not_included = 0
    by_date, paths_used, none, bad, undated, excluded, unmatched = {}, {}, 0, [], 0, 0, {}
    all_paths = sorted(glob.glob(os.path.join(root, "**", "*.json"), recursive=True))
    patterns = {}
    first_schema = last_schema = None
    for p in all_paths:
        nm = os.path.basename(p)
        patterns[re.sub(r"\d", "#", nm)] = patterns.get(re.sub(r"\d", "#", nm), 0) + 1
        if name_inc:
            if not re.search(name_inc, nm, re.I):
                not_included += 1; continue
        elif exclude.search(nm):
            excluded += 1; continue
        try:
            data = json.load(open(p))
        except Exception:
            bad.append(nm); continue
        d = file_date(nm, data)
        if d is None:
            undated += 1; continue
        if first_schema is None:
            first_schema = (nm, schema_lines(data))
        last_schema = (nm, schema_lines(data))
        rows = []
        _walk(data, "", rows)
        ch = choose_pick(rows, engine, nm)
        if ch is None:
            none += 1
            for r in rows:
                q = re.sub(r"\[\d+\]", "[i]", r[0])
                if q not in unmatched and len(unmatched) < 14:
                    unmatched[q] = nm
            continue
        pick, path = ch
        key = (-len(nm), nm)                             # one pick per date: the plain daily file (shortest name), and the LATEST run of the day (largest timestamp in the name)
        if d not in by_date or key > by_date[d][0]:
            by_date[d] = (key, pick, re.sub(r"\[\d+\]", "[i]", path), True)
    s = pd.Series({d: v[1] for d, v in by_date.items()}).sort_index() if by_date else pd.Series(dtype=object)
    for v in by_date.values():
        paths_used[v[2]] = paths_used.get(v[2], 0) + 1
    return s, {"json_files_seen": len(all_paths), "excluded_by_name": excluded, "skipped_not_the_configured_file_type": not_included, "undated_files": undated, "files_without_the_configured_window": none, "paths_seen_in_unmatched_files": unmatched, "select_rule": config.SELECT.get(engine), "unreadable": bad[:5],
               "file_name_patterns": dict(sorted(patterns.items(), key=lambda kv: -kv[1])[:8]), "dates_with_pick": len(s), "paths_used": paths_used,
               "recent_picks": {str(k.date()): v for k, v in list(s.tail(6).items())}, "first": str(s.index.min().date()) if len(s) else None, "last": str(s.index.max().date()) if len(s) else None,
               "top_picks": {str(k): int(v) for k, v in s.value_counts().head(6).items()} if len(s) else {},
               "schema_first": first_schema, "schema_last": last_schema}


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


def download_file_history(engine, repo, token=None, filename="latest_signals.json", max_commits=800):
    """For repos that overwrite one 'latest' file daily: fetch that file as it was at every commit, written as <stem>_<commit date UTC>_<sha>.json so each is a dated daily file."""
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi()
    commits = api.list_repo_commits(repo, repo_type="dataset", token=token or None)
    out = os.path.join("snap", engine + "_history"); os.makedirs(out, exist_ok=True)
    stem = os.path.splitext(filename)[0]; n = 0
    for c in list(commits)[:max_commits]:
        try:
            src = hf_hub_download(repo_id=repo, filename=filename, repo_type="dataset", revision=c.commit_id, token=token or None)
        except Exception:
            continue                                                         # the file did not exist at that commit
        stamp = c.created_at.strftime("%Y%m%d_%H%M%S")
        with open(src, "rb") as fi, open(os.path.join(out, "%s_%s_%s.json" % (stem, stamp, c.commit_id[:7])), "wb") as fo:
            fo.write(fi.read())
        n += 1
    log.info("%s: rebuilt history from %d commits that contained %s", engine, n, filename)
    return out


def download(engine, repo, token=None):
    from huggingface_hub import snapshot_download
    return snapshot_download(repo_id=repo, repo_type="dataset", allow_patterns=["*.json"], token=token or None, local_dir=os.path.join("snap", engine))


CODE_VERSION = "2026-12-07.4"      # a LITERAL in every module: a file from another release is named by trainer.py
