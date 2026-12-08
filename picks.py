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
SCORE_KEYS = ("conviction", "score", "composite_score", "mu_pred", "z_score", "avi_score_norm", "avi_score", "raw_score", "probability", "confidence", "prob", "expected_return", "mu", "q_value", "advantage", "weight")
WEIGHT_KEYS = {"weights", "allocation", "allocations", "positions", "portfolio"}
TICKER_RE = re.compile(r"^[A-Z]{2,5}$")
DATE_RE = re.compile(r"(\d{4}-\d{2}-\d{2})")


def _walk(node, path, rows, win=None):
    """rows: (path, key, pick, score, rank, win) for every pick-like field; rank is the 'rank'/'position' of the same dict if it has one; win is the numeric 'window' of the nearest enclosing dict (e.g. an entry of all_windows)."""
    if isinstance(node, dict):
        if isinstance(node.get("window"), (int, float)) and not isinstance(node.get("window"), bool):
            win = node["window"]
        sc = {k: v for k, v in node.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
        rank = next((sc[k] for k in ("rank", "position", "rank_pos") if k in sc), None)
        for k, v in node.items():
            if str(k).lower() in PICK_KEYS and isinstance(v, str) and TICKER_RE.match(v):
                score = next((sc[s] for s in SCORE_KEYS if s in sc), None)
                rows.append((path, str(k), v, score, rank, win))
        keys = list(node.keys())
        if len(keys) >= 4 and all(isinstance(k, str) and TICKER_RE.match(k) for k in keys) and all(isinstance(v, (int, float, dict)) and not isinstance(v, bool) for v in node.values()):
            for k, v in node.items():                                    # a dict keyed by ticker: one row per ticker with its score (and rank if it has one)
                if isinstance(v, dict):
                    vs = {kk: vv for kk, vv in v.items() if isinstance(vv, (int, float)) and not isinstance(vv, bool)}
                    rows.append((path, "keyed_by_ticker", k, next((vs[s] for s in SCORE_KEYS if s in vs), None), next((vs[r] for r in ("rank", "position") if r in vs), None), win))
                else:
                    rows.append((path, "keyed_by_ticker", k, float(v), None, win))
        if str(path.split(".")[-1]).lower() in WEIGHT_KEYS and node and all(isinstance(v, (int, float)) for v in node.values()):
            top = max(node, key=lambda t: node[t]); rows.append((path, "weights_argmax", top, node[top], None, win))
        for k, v in node.items():
            _walk(v, path + "." + str(k) if path else str(k), rows, win)
    elif isinstance(node, list):
        for i, v in enumerate(node[:80]):
            _walk(v, "%s[%d]" % (path, i), rows, win)


def _best(rows):
    """Among candidate rows: the one with rank 1 (lowest rank) if ranks exist, else the highest score."""
    ranked = [r for r in rows if isinstance(r[4], (int, float))]
    if ranked:
        return min(ranked, key=lambda r: r[4])
    return max(rows, key=lambda r: (r[3] if isinstance(r[3], (int, float)) else -1e9))


def choose_pick(rows, rule, fname=""):
    """STRICT: rows -> (pick, path) for one candidate rule, or None. Never falls back to another window."""
    cand = [r for r in rows if r[1] != "weights_argmax"] or list(rows)
    if "path" in rule:
        cand = [r for r in cand if re.search(rule["path"], r[0])]
    if "window" in rule:
        cand = [r for r in cand if re.search(rule["window"], fname) or re.search(rule["window"], r[0])]
    if "window_value" in rule:                                          # an entry of a list of windows, identified by its own 'window' value (e.g. 4536 days)
        cand = [r for r in cand if len(r) > 5 and r[5] is not None and float(r[5]) == float(rule["window_value"])]
    if rule.get("equity_only"):
        eq = set(config.UNIVERSES["EQUITY_SECTORS"])
        cand = [r for r in cand if r[2] in eq]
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


def picks_from_dir(engine, root, rule=None):
    """-> (Series indexed by file date of the engine's equity pick, diagnostics dict)."""
    rule = rule if rule is not None else config.SELECT[engine][0]
    exclude = re.compile(config.EXCLUDE_NAME_RE, re.I)
    name_inc = rule.get("file")                       # some engines keep the data we need ONLY in a specific file type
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
        ch = choose_pick(rows, rule, nm)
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
    return s, {"json_files_seen": len(all_paths), "excluded_by_name": excluded, "skipped_not_the_configured_file_type": not_included, "undated_files": undated, "files_without_the_configured_window": none, "paths_seen_in_unmatched_files": unmatched, "select_rule": rule, "unreadable": bad[:5],
               "file_name_patterns": dict(sorted(patterns.items(), key=lambda kv: -kv[1])[:8]), "dates_with_pick": len(s), "paths_used": paths_used,
               "recent_picks": {str(k.date()): v for k, v in list(s.tail(6).items())}, "first": str(s.index.min().date()) if len(s) else None, "last": str(s.index.max().date()) if len(s) else None,
               "top_picks": {str(k): int(v) for k, v in s.value_counts().head(6).items()} if len(s) else {},
               "schema_first": first_schema, "schema_last": last_schema}


def picks_all_rules(engine, root):
    """Every candidate rule of an engine -> {rule name: (Series, diagnostics)}."""
    return {r["name"]: picks_from_dir(engine, root, r) for r in config.SELECT[engine]}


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


def find_signal_file(repo, token=None):
    """The JSON file of a repo that holds the daily pick (a dict with an option_* block that has a 'pick'): returns (repo path, candidates, all json names)."""
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi()
    names = [f for f in api.list_repo_files(repo, repo_type="dataset", token=token or None) if f.lower().endswith(".json")]
    cands = []
    for f in names[:120]:
        try:
            d = json.load(open(hf_hub_download(repo_id=repo, filename=f, repo_type="dataset", token=token or None)))
        except Exception:
            continue
        if isinstance(d, dict) and any(str(k).lower().startswith("option") and isinstance(v, dict) and "pick" in v for k, v in d.items()):
            cands.append(f)
    cands.sort(key=lambda f: (0 if re.search(r"latest|signal", f, re.I) else 1, len(f)))
    return (cands[0] if cands else None), cands, names


def download_file_history(engine, repo, token=None, filename=None, max_days=1200):
    """For repos that overwrite one 'latest' file daily: fetch that file as it was at every commit, written as <stem>_<commit date UTC>_<sha>.json so each is a dated daily file.
    If `filename` is not found at any commit, the file that holds the daily pick is discovered first. Returns (directory, diagnostics)."""
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi()
    diag = {"configured_file": filename, "commits_listed": 0, "days_sampled": 0, "commits_with_file": 0, "first_error": None, "candidates": []}
    commits = list(api.list_repo_commits(repo, repo_type="dataset", token=token or None))          # newest first
    diag["commits_listed"] = len(commits)
    # a repo can make many commits a day (one run pushes many files): only the LAST commit of each UTC day is needed, which covers the whole history with ~1 download per day
    seen, daily = set(), []
    for c in commits:
        dk = c.created_at.date()
        if dk not in seen:
            seen.add(dk); daily.append(c)
    commits = daily[:max_days]
    diag["days_sampled"] = len(commits)
    out = os.path.join("snap", engine + "_history"); os.makedirs(out, exist_ok=True)

    def fetch(fname):
        n = 0
        stem = os.path.splitext(os.path.basename(fname))[0]
        for c in commits:
            try:
                src = hf_hub_download(repo_id=repo, filename=fname, repo_type="dataset", revision=c.commit_id, token=token or None)
            except Exception as ex:
                if diag["first_error"] is None:
                    diag["first_error"] = "%s: %s" % (type(ex).__name__, str(ex)[:160])
                continue
            stamp = c.created_at.strftime("%Y%m%d_%H%M%S")
            with open(src, "rb") as fi, open(os.path.join(out, "%s_%s_%s.json" % (stem, stamp, c.commit_id[:7])), "wb") as fo:
                fo.write(fi.read())
            n += 1
        return n
    n = fetch(filename) if filename else 0
    if n == 0:
        found, cands, names = find_signal_file(repo, token)
        diag["candidates"], diag["json_files_in_repo"] = cands[:10], names[:30]
        if found:
            diag["discovered_file"] = found
            n = fetch(found)
    diag["commits_with_file"] = n
    log.info("%s: rebuilt history from %d commits (%s)", engine, n, diag)
    return out, diag


def download(engine, repo, token=None):
    from huggingface_hub import snapshot_download
    return snapshot_download(repo_id=repo, repo_type="dataset", allow_patterns=["*.json"], token=token or None, local_dir=os.path.join("snap", engine))


CODE_VERSION = "2026-12-08.3"      # a LITERAL in every module: a file from another release is named by trainer.py
