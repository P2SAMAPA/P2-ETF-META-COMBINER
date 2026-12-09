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
CODE_VERSION = "2026-12-09.1"
REQUIRED = {"config": ("RESULTS_REPO", "TABLE", "REPOS", "SELECT", "HISTORY_FILE", "LAGS_TO_TRY", "CONFIRMED_RULE", "FIT_OK_GAP", "USER_RETURNS_FILE"), "combine": ("strat_equal", "strat_invvol", "strat_consensus", "strat_perftilt", "overlay", "metrics", "ew_equal", "ew_invvol", "ew_perftilt", "stream_overlay"), "picks": ("picks_from_dir", "picks_all_rules", "to_trading_days", "download", "download_file_history", "find_signal_file", "schema_lines", "file_date")}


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


def load_user_returns(path):
    """The user's own daily close-to-close returns per engine: CSV with a date column and one column per engine (name contains DEEPM / ANP / AMORT / GRANGER); values in % per day (or decimals);
    blank = the engine was not live that day. Returns a DataFrame of decimal returns indexed by date, columns = engine keys."""
    df = pd.read_csv(path)
    df.index = pd.to_datetime(df.iloc[:, 0]).dt.normalize(); df = df.iloc[:, 1:]
    tags = {"DEEPM_23": "DEEPM", "ANP_108": "ANP", "AMORTVAR_197": "AMORT", "GRANGER_321": "GRANG"}
    cmap = {}
    for col in df.columns:
        c = str(col).upper().replace("-", "").replace("_", "").replace(" ", "")
        for key, tag in tags.items():
            if tag in c and key not in cmap.values():
                cmap[col] = key
    out = df.rename(columns=cmap)[[k for k in tags if k in cmap.values()]].apply(pd.to_numeric, errors="coerce")
    if len(out) and np.nanmax(np.abs(out.values)) > 0.5:
        out = out / 100.0
    return out[~out.index.duplicated(keep="last")].sort_index()


def analyse(by_file: dict, prices: pd.DataFrame, user_streams=None) -> dict:
    """by_file: engine -> Series (file date -> ticker). prices: daily closes. Returns the results dict."""
    rets = prices.pct_change().iloc[1:]
    cols = [c for c in prices.columns]
    dates = rets.index
    # extend one future business day (zero returns) so the LAST row gives tomorrow's weights; it is excluded from every metric
    nxt = dates[-1] + pd.offsets.BDay(1)
    ext = pd.DatetimeIndex(list(dates) + [nxt])
    rets_x = pd.concat([rets, pd.DataFrame(0.0, index=[nxt], columns=cols)])
    # Two things are ambiguous and are settled against the user's own monthly table, never against performance:
    #   (1) which candidate reading of the engine's daily file is "the pick" (config.SELECT lists several where the layout allows more than one), and
    #   (2) whether a file dated D applies from the next trading day (lag 1) or on day D itself (lag 0, files written after midnight UTC).
    # Every (rule, lag) is scored by its mean absolute monthly gap to the table (excluding the partial last month); the closest is used and ALL gaps are reported.
    by_file = {e: (v if isinstance(v, dict) else {"default": v}) for e, v in by_file.items()}
    lag_check, lag, chosen_series = {}, {}, {}
    last_month = str(dates[-1].to_period("M"))
    for e, rules in by_file.items():
        cand = {}
        for rname, s in rules.items():
            for lg in config.LAGS_TO_TRY:
                Pe = PK.to_trading_days(s, ext, lag_days=lg)
                Pe = Pe.where(Pe.isin(cols), np.nan)
                gap = None
                if Pe.notna().any():
                    ne = C.run(C.onehot(Pe, cols), rets_x)[0].loc[Pe.first_valid_index():dates[-1]]
                    mon = C.metrics(ne).get("monthly", {})
                    d_ = [abs(mon[m] * 100 - v) for m, v in config.TABLE.get(e, {}).items() if m in mon and m != last_month]
                    gap = float(np.mean(d_)) if d_ else None
                cand[(rname, lg)] = gap
        valid = {k: v for k, v in cand.items() if v is not None}
        conf = config.CONFIRMED_RULE.get(e)
        if conf in rules:                                    # a reading the USER confirmed wins; the table only decides the file-date lag
            lags_ok = {k: v for k, v in valid.items() if k[0] == conf}
            best = min(lags_ok, key=lags_ok.get) if lags_ok else (conf, config.LAG_DAYS)
        elif valid and min(valid.values()) <= config.FIT_OK_GAP:
            best = min(valid, key=valid.get)                 # no confirmed reading: use the best table fit, but only if it actually fits
        else:                                                # nothing fits: do NOT pretend; use the first candidate and flag the engine
            first = next(iter(rules))
            lg_ok = {k: v for k, v in valid.items() if k[0] == first}
            best = min(lg_ok, key=lg_ok.get) if lg_ok else (first, config.LAG_DAYS)
        fit_gap = cand.get(best)
        lag[e] = best[1]; chosen_series[e] = rules[best[0]]
        lag_check[e] = {"chosen_rule": best[0], "chosen_lag": best[1], "confirmed_by_user": bool(conf in rules and best[0] == conf), "fit_ok": bool(fit_gap is not None and fit_gap <= config.FIT_OK_GAP), "chosen_gap": fit_gap, "mean_abs_gap_pts_by_lag": {str(lg): cand.get((best[0], lg)) for lg in config.LAGS_TO_TRY},
                        "candidate_gaps": {"%s | lag %d" % (k[0], k[1]): v for k, v in cand.items()}}
    by_file = chosen_series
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
    source = "reconstructed_from_picks"
    if user_streams is not None:
        # the engines' OWN daily close-to-close returns (net of their costs) are the source of truth: combinations are formed on those streams;
        # the pick-based reconstruction above is kept only for the reconstruction check, agreement, CONSENSUS and tomorrow's ETF weights
        us = user_streams.reindex(ext)
        for e in P.columns:
            if e not in us.columns:
                us[e] = np.nan
        us = us[list(P.columns)]
        active_u = us.notna().astype(float)
        active_u.iloc[-1] = P.iloc[-1].notna().astype(float)
        us0 = us.fillna(0.0)
        ew_s = {"EQUAL": C.ew_equal(active_u), "INVVOL": C.ew_invvol(active_u, us0), "PERFTILT": C.ew_perftilt(active_u, us0)}
        for k, w_ in ew_s.items():
            S[k] = C.blend(EW, w_)
            net[k] = (w_ * us0).sum(axis=1).where(active_u.sum(axis=1) > 0)
        net["EQUAL+OVERLAY"], sc_e = C.stream_overlay(net["EQUAL"])
        net["INVVOL+OVERLAY"], sc_i = C.stream_overlay(net["INVVOL"])
        S["EQUAL+OVERLAY"] = S["EQUAL"].mul(sc_e, axis=0); S["INVVOL+OVERLAY"] = S["INVVOL"].mul(sc_i, axis=0)
        for e in P.columns:
            net[e] = us[e]
        eng_net = us
        source = "user_returns"
    spy = rets_x["SPY"] if "SPY" in rets_x.columns else None
    eqw = rets_x[[c for c in config.UNIVERSES["EQUITY_SECTORS"] if c in rets_x.columns]].mean(axis=1)
    bench = {"SPY": spy, "EQUAL-WEIGHT EQUITY UNIVERSE (no costs)": eqw}
    A_ = eng_net.notna() if user_streams is not None else P.notna()
    first_any = A_.loc[dates].any(axis=1).idxmax() if A_.loc[dates].any().any() else dates[0]
    first_all = A_.loc[dates].all(axis=1).idxmax() if A_.loc[dates].all(axis=1).any() else None
    periods = {"full": (first_any, dates[-1]), "last_60_days": (dates[max(0, len(dates) - 60)], dates[-1])}
    if first_all is not None:
        periods["all_four_active"] = (first_all, dates[-1])
    res = {"data_source": source, "periods": {k: [str(v[0].date()), str(v[1].date())] for k, v in periods.items()}, "strategies": {}, "benchmarks": {}}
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
            hdiag = None
            if e in config.HISTORY_FILE:
                root, hdiag = PK.download_file_history(e, repo, config.HF_TOKEN, config.HISTORY_FILE[e])
            else:
                root = PK.download(e, repo, config.HF_TOKEN)
            allr = PK.picks_all_rules(e, root)
            by_file[e] = {rn: s for rn, (s, d) in allr.items() if len(s)}
            diag[e] = {"all_rules": {rn: {"dates_with_pick": d["dates_with_pick"], "first": d["first"], "last": d["last"], "recent_picks": d["recent_picks"], "top_picks": d["top_picks"],
                                          "files_without_the_configured_window": d["files_without_the_configured_window"]} for rn, (s, d) in allr.items()},
                       "base": next(iter(allr.values()))[1]}
            if hdiag:
                diag[e]["history"] = hdiag
        except Exception as ex:
            log.error("%s failed: %s", e, ex); diag[e] = {"error": str(ex)}
        log.info("%s: %s", e, {rn: v["dates_with_pick"] for rn, v in diag[e].get("all_rules", {}).items()} or diag[e])
    by_file = {e: v for e, v in by_file.items() if v}
    if not by_file:
        raise RuntimeError("No engine produced any pick; see the log above.")
    user_streams = None
    for cand_path in (os.path.join(os.path.dirname(os.path.abspath(__file__)), config.USER_RETURNS_FILE), config.USER_RETURNS_FILE):
        if os.path.exists(cand_path):
            try:
                user_streams = load_user_returns(cand_path)
                log.info("Using the user's own daily returns from %s: engines %s, %s .. %s", cand_path, list(user_streams.columns), user_streams.index.min().date(), user_streams.index.max().date())
            except Exception as ex:
                log.error("Could not read %s: %s", cand_path, ex)
            break
    out = analyse(by_file, prices, user_streams)
    ext_diag = {}
    for e in config.REPOS:
        d0 = diag.get(e, {})
        if "error" in d0 or "base" not in d0:
            ext_diag[e] = d0
            continue
        ch = out["lag_check"].get(e, {}).get("chosen_rule")
        base = dict(d0["base"])
        if ch in d0["all_rules"]:
            base.update({k: v for k, v in d0["all_rules"][ch].items() if k in ("dates_with_pick", "first", "last", "recent_picks", "top_picks")})
        base["chosen_rule"] = ch; base["all_rules"] = d0["all_rules"]
        if "history" in d0:
            base["history"] = d0["history"]
        ext_diag[e] = base
    diag = ext_diag
    ok = [e for e in config.REPOS if e in by_file]
    dq = {"engines_expected": len(config.REPOS), "engines_with_picks": len(ok), "engines_missing": [e for e in config.REPOS if e not in by_file]}
    mism = []
    for e, months in out.get("reconstruction_vs_table", {}).items():
        d = [abs(v["rebuilt_pct"] - v["table_pct"]) for v in months.values() if v.get("rebuilt_pct") is not None and v.get("table_pct") is not None and not str(list(months)[-1]) in ()]
        if d:
            mism.append((e, float(np.median(d))))
    dq["median_abs_gap_vs_table_pts"] = {e: v for e, v in mism}
    dq["source"] = out.get("data_source")
    dq["engines_not_reproduced_by_picks"] = [e for e, v in out.get("lag_check", {}).items() if not v.get("fit_ok")]
    if user_streams is not None:
        # the user's own streams ARE the engines' results: usable if all four are present and their monthly returns agree with the user's table
        mg = {}
        for e in config.TABLE:
            if e in user_streams.columns:
                mon = C.metrics(user_streams[e].dropna()).get("monthly", {})
                gl = [abs(mon[m] * 100 - v) for m, v in config.TABLE[e].items() if m in mon and m != str(user_streams.index.max().to_period("M"))]
                mg[e] = float(np.median(gl)) if gl else None
        dq["user_returns_vs_table_median_gap_pts"] = mg
        dq["usable"] = bool(all(e in user_streams.columns for e in config.REPOS) and all(v is None or v <= 1.5 for v in mg.values()))
    else:
        dq["usable"] = bool(len(ok) == len(config.REPOS) and all(v <= 3.0 for _, v in mism))
    out["data_quality"] = dq
    if not dq["usable"]:
        log.error("DATA QUALITY: results are NOT a faithful combination of the four engines: %s. Provide your own daily returns in %s (date + one column per engine, %% per day) to use them as the source of truth.", dq, config.USER_RETURNS_FILE)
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
