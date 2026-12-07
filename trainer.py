"""
trainer.py  —  P2 META-COMBINER: rebuild each live engine's daily stream from its picks, run the combinations (using only past data), write one results file.
"""
import os, sys, json, logging, warnings
from datetime import datetime
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
import combine as C
import picks as PK

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("meta")
CODE_VERSION = "2026-12-07.4"
REQUIRED = {"config": ("RESULTS_REPO", "TABLE", "REPOS", "SELECT", "HISTORY_FILE", "LAGS_TO_TRY"), "combine": ("strat_equal", "strat_invvol", "strat_consensus", "strat_perftilt", "overlay", "metrics"), "picks": ("picks_from_dir", "to_trading_days", "download", "download_file_history", "schema_lines", "file_date")}


def check_versions():
    mods = {"config": config, "combine": C, "picks": PK}
    problems = []
    for name, m in mods.items():
        if getattr(m, "CODE_VERSION", None) != CODE_VERSION:
            problems.append("%s.py is version %s, expected %s" % (name, getattr(m, "CODE_VERSION", "unknown (very old)"), CODE_VERSION))
        for sym in REQUIRED.get(name, ()):
            if not hasattr(m, sym):
                problems.append("%s.py is missing %s (an older copy)" % (name, sym))
    if problems:
        raise RuntimeError("Files from different releases - replace ALL files with the latest zip. " + "; ".join(problems))


def _f(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if np.isfinite(x) else None


def _clean(d):
    if isinstance(d, dict):
        return {str(k): _clean(v) for k, v in d.items()}
    if isinstance(d, (list, tuple)):
        return [_clean(v) for v in d]
    if isinstance(d, (float, np.floating)):
        return _f(d)
    if isinstance(d, (np.integer,)):
        return int(d)
    return d


def analyse(by_file: dict, prices: pd.DataFrame) -> dict:
    """by_file: engine -> Series (file date -> ticker). prices: daily closes. Returns the results dict."""
    rets = prices.pct_change().iloc[1:]
    cols = [c for c in prices.columns]
    dates = rets.index
    # extend one future business day (zero returns) so the LAST row gives tomorrow's weights; it is excluded from every metric
    nxt = dates[-1] + pd.offsets.BDay(1)
    ext = pd.DatetimeIndex(list(dates) + [nxt])
    rets_x = pd.concat([rets, pd.DataFrame(0.0, index=[nxt], columns=cols)])
    # timing: is a file dated D used from the next trading day (lag 1) or on day D itself (lag 0, files written after midnight UTC)? Chosen per engine by the closest match to the user's own monthly table.
    lag_check, lag = {}, {}
    last_month = str(dates[-1].to_period("M"))
    for e, s in by_file.items():
        gaps = {}
        for lg in config.LAGS_TO_TRY:
            Pe = PK.to_trading_days(s, ext, lag_days=lg)
            Pe = Pe.where(Pe.isin(cols), np.nan)
            if Pe.notna().any():
                ne = C.run(C.onehot(Pe, cols), rets_x)[0].loc[Pe.first_valid_index():dates[-1]]
                mon = C.metrics(ne).get("monthly", {})
                d_ = [abs(mon[m] * 100 - v) for m, v in config.TABLE.get(e, {}).items() if m in mon and m != last_month]
                gaps[lg] = float(np.mean(d_)) if d_ else None
        valid = {k: v for k, v in gaps.items() if v is not None}
        lag[e] = min(valid, key=valid.get) if valid else config.LAG_DAYS
        lag_check[e] = {"mean_abs_gap_pts_by_lag": {str(k): v for k, v in gaps.items()}, "chosen_lag": lag[e]}
    P = pd.DataFrame({e: PK.to_trading_days(s, ext, lag_days=lag[e]) for e, s in by_file.items()})
    P = P.where(P.isin(cols), np.nan)
    EW = C.engine_weights(P, cols)
    eng_net = pd.DataFrame({e: C.run(EW[e], rets_x)[0] for e in P.columns})
    eng_net = eng_net.where(P.notna())                                                    # an inactive engine has no stream
    en0 = eng_net.fillna(0.0)
    S = {"EQUAL": C.strat_equal(P, EW), "INVVOL": C.strat_invvol(P, EW, en0), "CONSENSUS": C.strat_consensus(P, rets_x, en0, cols), "PERFTILT": C.strat_perftilt(P, EW, en0)}
    S["EQUAL+OVERLAY"], sc1 = C.overlay(S["EQUAL"], rets_x)
    S["INVVOL+OVERLAY"], sc2 = C.overlay(S["INVVOL"], rets_x)
    net = {k: C.run(W, rets_x)[0] for k, W in S.items()}
    for e in P.columns:
        net[e] = eng_net[e]
    spy = rets_x["SPY"] if "SPY" in rets_x.columns else None
    eqw = rets_x[[c for c in config.UNIVERSES["EQUITY_SECTORS"] if c in rets_x.columns]].mean(axis=1)
    bench = {"SPY": spy, "EQUAL-WEIGHT EQUITY UNIVERSE (no costs)": eqw}
    first_any = P.notna().any(axis=1).idxmax() if P.notna().any().any() else dates[0]
    first_all = P.notna().all(axis=1).idxmax() if P.notna().all(axis=1).any() else None
    periods = {"full": (first_any, dates[-1]), "last_60_days": (dates[max(0, len(dates) - 60)], dates[-1])}
    if first_all is not None:
        periods["all_four_active"] = (first_all, dates[-1])
    res = {"periods": {k: [str(v[0].date()), str(v[1].date())] for k, v in periods.items()}, "strategies": {}, "benchmarks": {}}
    for pname, (a, b) in periods.items():
        res["strategies"][pname] = {k: C.metrics(s.loc[a:b][s.loc[a:b].index.isin(dates)]) for k, s in net.items() if k in list(S) + list(P.columns)}
        res["benchmarks"][pname] = {k: C.metrics(s.loc[a:b]) for k, s in bench.items() if s is not None}
    # reconstruction check against the user's own monthly table
    rec = {}
    for e in P.columns:
        m = C.metrics(net[e].loc[P[e].first_valid_index():dates[-1]]).get("monthly", {}) if P[e].notna().any() else {}
        tab = config.TABLE.get(e, {})
        rec[e] = {mo: {"rebuilt_pct": _f(m.get(mo, np.nan) * 100) if mo in m else None, "table_pct": v} for mo, v in tab.items()}
    res["reconstruction_vs_table"] = rec
    res["lag_check"] = lag_check
    # agreement between engines
    act = P.loc[dates]
    n_act = act.notna().sum(axis=1)
    both = n_act >= 2
    distinct = act.apply(lambda r: r.dropna().nunique(), axis=1)
    res["agreement"] = {"days_with_2plus_engines": int(both.sum()), "share_all_active_agree": _f(((distinct == 1) & both).sum() / max(both.sum(), 1)), "share_no_two_agree": _f(((distinct == n_act) & both).sum() / max(both.sum(), 1)),
                        "mean_distinct_etfs": _f(distinct[both].mean())}
    cm = eng_net.loc[first_all:dates[-1]] if first_all is not None else eng_net.loc[first_any:dates[-1]]
    res["engine_daily_correlation"] = {a: {b: _f(cm[a].corr(cm[b])) for b in cm.columns} for a in cm.columns}
    # today: tomorrow's weights under each strategy
    res["tomorrow"] = {"date": str(nxt.date()), "engine_picks": {e: (P.iloc[-1][e] if isinstance(P.iloc[-1][e], str) else None) for e in P.columns},
                       "weights": {k: {c: _f(W.iloc[-1][c]) for c in cols if abs(W.iloc[-1][c]) > 1e-9} for k, W in S.items()}}
    res["cumulative_net"] = {"dates": [str(d.date()) for d in dates[::3]], **{k: [_f(x) for x in (1 + net[k].loc[dates].fillna(0)).cumprod().values[::3]] for k in list(S) + list(P.columns)},
                             "SPY": [_f(x) for x in (1 + spy.loc[dates].fillna(0)).cumprod().values[::3]] if spy is not None else None}
    return res


def run(push: bool = True):
    check_versions()
    from data_manager import load_master_data
    prices, _ = load_master_data()
    prices = prices.loc[prices.index >= config.PRICE_FROM]
    by_file, diag = {}, {}
    for e, repo in config.REPOS.items():
        try:
            root = PK.download_file_history(e, repo, config.HF_TOKEN, config.HISTORY_FILE[e]) if e in config.HISTORY_FILE else PK.download(e, repo, config.HF_TOKEN)
            by_file[e], diag[e] = PK.picks_from_dir(e, root)
        except Exception as ex:
            log.error("%s failed: %s", e, ex); diag[e] = {"error": str(ex)}
        log.info("%s: %s", e, {k: v for k, v in diag[e].items() if k in ("json_files_seen", "dates_with_pick", "excluded_by_name", "skipped_not_the_configured_file_type", "undated_files", "files_without_the_configured_window", "first", "last", "recent_picks", "top_picks", "paths_used", "file_name_patterns", "paths_seen_in_unmatched_files")})
    by_file = {e: s for e, s in by_file.items() if len(s)}
    if not by_file:
        raise RuntimeError("No engine produced any pick; see the log above.")
    out = analyse(by_file, prices)
    ok = [e for e in config.REPOS if e in by_file]
    dq = {"engines_expected": len(config.REPOS), "engines_with_picks": len(ok), "engines_missing": [e for e in config.REPOS if e not in by_file]}
    mism = []
    for e, months in out.get("reconstruction_vs_table", {}).items():
        d = [abs(v["rebuilt_pct"] - v["table_pct"]) for v in months.values() if v.get("rebuilt_pct") is not None and v.get("table_pct") is not None and not str(list(months)[-1]) in ()]
        if d:
            mism.append((e, float(np.median(d))))
    dq["median_abs_gap_vs_table_pts"] = {e: v for e, v in mism}
    dq["usable"] = bool(len(ok) == len(config.REPOS) and all(v <= 3.0 for _, v in mism))
    out["data_quality"] = dq
    if not dq["usable"]:
        log.error("DATA QUALITY: results are NOT a faithful combination of the four engines: %s", dq)
    out.update({"run_date": datetime.now().strftime("%Y-%m-%d"), "algorithm": "META-COMBINER", "extraction": diag, "settings": {k: getattr(config, k) for k in ("COST_BPS", "LAG_DAYS", "VOL_WINDOW", "PERF_WINDOW", "TARGET_VOL", "DD_BRAKE", "DD_RESET", "DD_SCALE")}})
    vp = os.path.join(os.path.dirname(os.path.abspath(__file__)), "validation_results.json")
    if os.path.exists(vp):
        try:
            out["validation"] = json.load(open(vp))
        except Exception:
            pass
    fn = "meta_results_%s.json" % out["run_date"]
    json.dump(_clean(out), open(fn, "w"), separators=(",", ":"))
    for pn in ("all_four_active", "full"):
        if pn in out["strategies"]:
            log.info("== %s (%s) ==", pn, out["periods"][pn])
            for k, m in {**out["strategies"][pn], **out["benchmarks"][pn]}.items():
                if m:
                    log.info("  %-40s total %+7.1f%% | vol %5.1f%% | Sharpe %s | maxDD %6.1f%% | worst month %6.1f%%", k, m["total_return"] * 100, m["ann_vol"] * 100, "%.2f" % m["sharpe"] if m["sharpe"] is not None else "n/a", m["max_drawdown"] * 100, m["worst_month"] * 100)
    log.info("saved %s", fn)
    if push:
        try:
            from push_results import upload_results
            upload_results(fn, hf_token=config.HF_TOKEN)
        except Exception as ex:
            log.warning("Could not upload results to Hugging Face: %s", ex)
    return out


if __name__ == "__main__":
    run()
