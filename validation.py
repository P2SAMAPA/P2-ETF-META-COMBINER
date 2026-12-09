"""
validation.py  —  does the combiner behave, and what do the combinations do in markets with KNOWN properties?

Synthetic daily markets; four engines that each hold a daily top-1 ETF chosen from a noisy signal of a latent ETF alpha (shared noise makes their picks partly agree);
picks are written to mock repo files in the real layouts (Granger-like, DEEPM-like, generic) and read back through the real extraction path, so the lag alignment is tested too.
Worlds:  null (no skill) | skill (modest skill, shared noise) | crash (the same skilled engines, plus a market crash in which all high-beta picks fall together).
"""
import os, sys, json, shutil, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
import config, combine as C, picks as PK, trainer as T

TICK = ["SPY", "QQQ", "XLK", "SOXX", "SMH", "XLE", "XLV", "XLU", "XLP", "XLF", "IWM", "VEA"]
BETA = dict(zip(TICK, [1.0, 1.2, 1.3, 1.8, 1.8, 0.9, 0.6, 0.4, 0.4, 1.0, 1.2, 0.9]))


def make_market(n, skill, shared, crash, seed, phi=0.9, a_sd=0.0022):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2026-03-02", periods=n)
    mkt = rng.normal(0.0004, 0.009, n)
    if crash:
        c0 = n // 2; mkt[c0:c0 + 10] = rng.normal(-0.018, 0.006, 10)
    alpha = np.zeros((n, len(TICK)))
    for t in range(1, n):
        alpha[t] = phi * alpha[t - 1] + rng.normal(0, a_sd, len(TICK))      # persistent latent ETF alpha (a trend), so good picks are held for days
    rets = pd.DataFrame(mkt[:, None] * np.array([BETA[t] for t in TICK]) + alpha + rng.normal(0, 0.006, (n, len(TICK))), index=idx, columns=TICK)
    common = rng.normal(size=(n, len(TICK)))
    picks = {}
    for e in range(4):
        sig = skill * alpha / (a_sd / np.sqrt(1 - phi ** 2)) + shared * common + 1.2 * rng.normal(size=(n, len(TICK)))
        picks[e] = pd.Series([TICK[int(np.argmax(sig[t]))] for t in range(n)], index=idx)      # engine e's choice FOR day t (made from information before t)
    return rets, picks


TRUE_LAG = {"GRANGER_321": 1, "DEEPM_23": 0, "ANP_108": 1, "AMORTVAR_197": 0}     # the file-date lag each mock engine really has
TRUE_RULE = {"GRANGER_321": "combined_252_top", "DEEPM_23": "option_B_window", "ANP_108": "combined_rank1_equity", "AMORTVAR_197": "w4536_top_equity"}


def write_mock(picks, root, idx):
    """Mock repos in the layouts seen on the live repos. A file for trading day T is dated idx[T-1] (lag 1) or idx[T] (lag 0), per TRUE_LAG. On every third day the Combined ranking of ANP and AMORT
    has a BOND ETF (TLT) on top and the engine's equity pick second (so 'top overall' and 'top equity' differ; the user's tracker takes the equity pick).
    GRANGER   windows only in the 'breakdown' file; the plain daily file holds an aggregate top_buys that differs (trap)
    DEEPM     history files latest_signals_<date>_<time>_<sha>.json (as rebuilt from commits)
    ANP       anp_<date>_combined.json with latest_scores keyed by ticker (explicit rank) + a latest_ranked trap; equity-sectors and fi-commodities files must be ignored
    AMORT     amortised_rl_<YYYYMMDD>_<HHMMSS>.json, TWO runs per day (the earlier holds a wrong pick), all_windows (several windows; only the 4536-day entry is real) + best_window_data trap"""
    shutil.rmtree(root, ignore_errors=True)
    names = ["GRANGER_321", "DEEPM_23", "ANP_108", "AMORTVAR_197"]
    for e, name in enumerate(names):
        os.makedirs(os.path.join(root, name))
        for k in range(1, len(idx)):
            pick = picks[e].iloc[k]
            d = idx[k - 1] if TRUE_LAG[name] == 1 else idx[k]
            ds = str(d.date()); dn = ds.replace("-", "")
            fi_first = (k % 3 == 0)
            def put(fn, obj):
                json.dump(obj, open(os.path.join(root, name, fn), "w"))
            if name == "GRANGER_321":
                put("dynamic_granger_%s.json" % ds, {"run_date": ds, "universes": {"COMBINED": {"top_buys": [{"ticker": "XLV", "z_score": 5.0}]}, "EQUITY_SECTORS": {"top_buys": [{"ticker": "XLU", "z_score": 7.0}]}}})
                put("dynamic_granger_breakdown_%s.json" % ds, {"run_date": ds, "universes": {
                    "EQUITY_SECTORS": {"windows": {"252": {"top_buys": [{"ticker": "XLE", "z_score": 6.0}]}}},
                    "COMBINED": {"windows": {"126": {"top_buys": [{"ticker": "XLP", "z_score": 9.0}]}, "252": {"top_buys": [{"ticker": pick, "z_score": 2.0}, {"ticker": "XLF", "z_score": 1.5}]}, "504": {"top_buys": [{"ticker": "IWM", "z_score": 8.0}]}}}}})
            elif name == "DEEPM_23":
                wrong = "XLP" if pick != "XLP" else "XLU"
                put("latest_signals_%s_031500_abc%04d.json" % (dn, k), {"generated_at": ds + "T03:15:00", "option_A": {"pick": "TLT", "weights": {"TLT": 1.0}},
                    "option_B": {"pick": wrong, "conviction": 0.5, "weights": {wrong: 0.6, "XLE": 0.1, "XLV": 0.1, "XLF": 0.1, "XLI": 0.1}},
                    "option_B_window": {"pick": pick, "winning_window": 252, "conviction": 0.5, "weights": {pick: 0.6, "XLE": 0.1, "XLV": 0.1, "XLF": 0.1, "XLI": 0.1}}})
            elif name == "ANP_108":
                others = [t for t in ("XLU", "XLP", "XLF", "XLV") if t != pick][:3]
                ls = {pick: {"composite_score": 0.5, "mu_pred": 0.01, "sigma_pred": 0.1, "rank": 2 if fi_first else 1}, "TLT": {"composite_score": 0.6, "mu_pred": 0.012, "sigma_pred": 0.05, "rank": 1 if fi_first else 9}}
                for r_, t in enumerate(others):
                    ls[t] = {"composite_score": 0.1, "mu_pred": 0.0, "sigma_pred": 0.1, "rank": 3 + r_}
                put("anp_%s_combined.json" % ds, {"run_date": ds, "universe": "COMBINED", "latest_scores": ls, "latest_ranked": [{"ticker": "XLU", "rank": 1, "composite_score": 0.9}]})
                put("anp_%s_equity-sectors.json" % ds, {"run_date": ds, "latest_scores": {"XLE": {"rank": 1, "composite_score": 0.5}, "XLU": {"rank": 2}, "XLP": {"rank": 3}, "XLF": {"rank": 4}}})
                put("anp_%s_fi-commodities.json" % ds, {"run_date": ds, "latest_scores": {"TLT": {"rank": 1}, "LQD": {"rank": 2}, "HYG": {"rank": 3}, "VNQ": {"rank": 4}}})
            else:
                def amort(p_):      # several windows; ONLY the 4536-day entry holds the real pick (best_window_data and the other windows are traps)
                    real_top = [{"ticker": "TLT", "avi_score_norm": 0.99, "raw_score": 4.0}, {"ticker": p_, "avi_score_norm": 0.9, "raw_score": 3.0}, {"ticker": "XLU", "avi_score_norm": 0.5, "raw_score": 1.0}] if fi_first else \
                               [{"ticker": p_, "avi_score_norm": 0.9, "raw_score": 3.0}, {"ticker": "XLU", "avi_score_norm": 0.5, "raw_score": 1.0}, {"ticker": "XLF", "avi_score_norm": 0.1, "raw_score": 0.1}]
                    real_sc = {"TLT": 0.99 if fi_first else 0.05, p_: 0.9, "XLU": 0.5, "XLF": 0.3, "XLP": 0.2}
                    bad_top = [{"ticker": "IWM", "avi_score_norm": 1.0, "raw_score": 9.0}, {"ticker": "XLE", "avi_score_norm": 0.9, "raw_score": 8.0}, {"ticker": "XLV", "avi_score_norm": 0.8, "raw_score": 7.0}]
                    bad_sc = {"IWM": 1.0, "XLE": 0.9, "XLV": 0.8, "XLY": 0.7, "XLI": 0.6}
                    wn = lambda w, top, sc: {"window": w, "top_etfs": top, "all_scores_norm": sc}
                    return {"run_date": ds, "windows": [63, 252, 4536], "universes": {
                        "COMBINED": {"best_window_data": {"window": 252, "top_etfs": bad_top, "all_scores_norm": bad_sc}, "all_windows": [wn(63, bad_top, bad_sc), wn(252, bad_top, bad_sc), wn(4536, real_top, real_sc)]},
                        "EQUITY_SECTORS": {"best_window_data": {"window": 4536, "top_etfs": bad_top, "all_scores_norm": bad_sc}, "all_windows": [wn(4536, bad_top, bad_sc)]}}}
                put("amortised_rl_%s_020000.json" % dn, amort("XLP" if pick != "XLP" else "XLU"))      # earlier run of the day: wrong
                put("amortised_rl_%s_033900.json" % dn, amort(pick))                                   # latest run of the day: the real pick
    return names


def mock_commit_history(picks_e, idx, root, actual="latest_signals.json"):
    """A fake Hugging Face API: one commit per day, `actual` overwritten each time. Used to test download_file_history, including discovery of the file when the configured name is wrong."""
    import types
    from unittest import mock
    shutil.rmtree(root, ignore_errors=True); os.makedirs(root, exist_ok=True)
    commits, contents = [], {}
    for k in range(1, len(idx)):
        for j, (hh, mm, pk) in enumerate(((1, 0, "XLP" if picks_e.iloc[k] != "XLP" else "XLU"), (2, 30, "XLE" if picks_e.iloc[k] != "XLE" else "XLU"), (3, 39, picks_e.iloc[k]))):   # 3 commits a day; only the LAST holds the real pick
            cid = "c%03d%036d" % (j, k)
            commits.append(types.SimpleNamespace(commit_id=cid, created_at=pd.Timestamp(idx[k]) + pd.Timedelta(hours=hh, minutes=mm)))
            p = os.path.join(root, "rev_%d_%d.json" % (k, j))
            json.dump({"option_A": {"pick": "TLT"}, "option_B": {"pick": "XLE", "signal_date": str(idx[k].date())}, "option_B_window": {"pick": pk, "signal_date": str(idx[k].date()), "winning_window": 252}}, open(p, "w")); contents[cid] = p
    head = contents[commits[-1].commit_id]
    commits = commits[::-1]                                                               # the API returns newest first
    fake_api = mock.MagicMock(); fake_api.return_value.list_repo_commits.return_value = commits
    fake_api.return_value.list_repo_files.return_value = ["README.md", actual, "metadata.json"]
    def fake_dl(repo_id, filename, repo_type, revision=None, token=None):
        if filename == "metadata.json":
            mp = os.path.join(root, "metadata.json"); json.dump({"version": 1}, open(mp, "w")); return mp
        if filename != actual:
            raise FileNotFoundError(filename)
        return head if revision is None else contents[revision]
    cwd = os.getcwd(); os.chdir(root)
    try:
        with mock.patch("huggingface_hub.HfApi", fake_api), mock.patch("huggingface_hub.hf_hub_download", fake_dl):
            out, diag = PK.download_file_history("DEEPM_X", "mock/deepm", None, "models/latest_signals.json" if actual == "latest_signals.json" else "wrong_name.json")
        out = os.path.join(root, out)
    finally:
        os.chdir(cwd)
    return out, diag


def prices_from(rets):
    return (1 + rets).cumprod().pipe(lambda p: pd.concat([pd.DataFrame(1.0, index=[p.index[0] - pd.offsets.BDay(1)], columns=p.columns), p]) * 100)


def main(seeds=8, n=260):
    # 1) integrity: extraction path + lag alignment reproduce the engines' picks exactly
    rets, picks = make_market(n, 0.1, 0.5, False, 1); root = "/tmp/mockrepos"
    names = write_mock(picks, root, rets.index)
    ok = True
    for e, name in enumerate(names):
        allr = PK.picks_all_rules(name, os.path.join(root, name))
        line = []
        for rn, (s, d) in allr.items():
            held = PK.to_trading_days(s, rets.index, lag_days=TRUE_LAG[name])
            match = float((held.iloc[1:] == picks[e].iloc[1:]).mean())
            line.append("%s %.0f%%" % (rn, 100 * match))
            if rn == TRUE_RULE[name]:
                ok &= match > 0.999
        print("extraction, %-13s true rule '%s': picks match on  %s" % (name, TRUE_RULE[name], " | ".join(line)))
    for actual in ("latest_signals.json", "results/deepm_signals.json"):
        hist, hd = mock_commit_history(picks[1], rets.index, "/tmp/mock_hist", actual)
        sH, dH = PK.picks_from_dir("DEEPM_23", hist, config.SELECT["DEEPM_23"][1])
        mH = float((PK.to_trading_days(sH, rets.index, lag_days=0).iloc[1:] == picks[1].iloc[1:]).mean())
        print("DEEPM history (%s %s): %d commits listed (3 a day), %d days fetched, %d dated picks, %.1f%% match%s" % ("configured name correct," if actual == "latest_signals.json" else "configured name WRONG, discovered:", hd.get("discovered_file", actual), hd["commits_listed"], hd["commits_with_file"], dH["dates_with_pick"], 100 * mH, ""))
        ok &= mH > 0.999
    print("   => extraction, strict windows, run-of-day and DEEPM history %s" % ("OK" if ok else "BROKEN"))
    # automatic reading + lag detection: build the user's "table" from each engine's TRUE monthly returns, then see which (rule, lag) the combiner picks
    prices0 = prices_from(rets); r0 = prices0.pct_change().iloc[1:]
    saved = dict(config.TABLE); config.TABLE = {}; saved_conf = dict(config.CONFIRMED_RULE); config.CONFIRMED_RULE = {}
    for e, name in enumerate(names):
        Pt = PK.to_trading_days(picks[e], r0.index, lag_days=0)
        net_t = C.run(C.onehot(Pt, list(r0.columns)), r0)[0]
        mon = C.metrics(net_t.loc[Pt.first_valid_index():]).get("monthly", {})
        config.TABLE[name] = {m: v * 100 for m, v in mon.items()}
    byf = {nn: {rn: s for rn, (s, d) in PK.picks_all_rules(nn, os.path.join(root, nn)).items() if len(s)} for nn in names}
    res = T.analyse(byf, prices0); config.TABLE = saved
    table_true = {n_: dict(m_) for n_, m_ in res and {nn: dict(config.TABLE.get(nn, {})) for nn in names}.items()}
    config.CONFIRMED_RULE = saved_conf
    accept = {"GRANGER_321": {"combined_252_top", "combined_252_top_equity"}, "DEEPM_23": {"option_B_window", "option_B_window_weights_argmax"}, "ANP_108": {"combined_rank1_equity"}, "AMORTVAR_197": {"w4536_top_equity", "w4536_scores_equity"}}
    good = True
    for nm in names:
        lc = res["lag_check"][nm]
        good &= lc["chosen_lag"] == TRUE_LAG[nm] and lc["chosen_rule"] in accept[nm]
        print("table-matching %-13s true lag %d -> chosen lag %d | chosen reading: %s | gaps (pts/month): %s" % (nm, TRUE_LAG[nm], lc["chosen_lag"], lc["chosen_rule"], {k: (None if g is None else round(g, 2)) for k, g in lc["candidate_gaps"].items() if g is not None and g < 50}))
    ok &= good
    print("   => reading + lag detection %s\n" % ("OK" if good else "BROKEN"))
    # ---- confirmed readings win; a bad fit is flagged; the user's own daily returns can replace the reconstruction
    config.TABLE = {}
    for e, name in enumerate(names):
        Pt = PK.to_trading_days(picks[e], r0.index, lag_days=0)
        net_t = C.run(C.onehot(Pt, list(r0.columns)), r0)[0]
        config.TABLE[name] = {m: v_ * 100 for m, v_ in C.metrics(net_t.loc[Pt.first_valid_index():]).get("monthly", {}).items()}
    saved_conf = dict(config.CONFIRMED_RULE)
    config.CONFIRMED_RULE = {"DEEPM_23": "option_B"}                                        # option_B is the WRONG (trap) block in this mock; the confirmed reading must still win
    r_conf = T.analyse(byf, prices0)
    won = r_conf["lag_check"]["DEEPM_23"]["chosen_rule"] == "option_B" and r_conf["lag_check"]["DEEPM_23"]["confirmed_by_user"]
    print("confirmed reading wins over a better table fit: DEEPM chose '%s' although '%s' fits better -> %s" % (r_conf["lag_check"]["DEEPM_23"]["chosen_rule"], "option_B_window", "OK" if won else "BROKEN"))
    config.CONFIRMED_RULE = {}
    junk = dict(config.TABLE); config.TABLE = {n_: {m: 55.0 for m in mm} for n_, mm in junk.items()}      # a table nothing can fit
    r_bad = T.analyse(byf, prices0)
    flagged = all(not v_["fit_ok"] for v_ in r_bad["lag_check"].values()) and r_bad["lag_check"]["ANP_108"]["chosen_rule"] == config.SELECT["ANP_108"][0]["name"]
    print("a table nothing fits: every engine flagged fit_ok=False and the FIRST candidate used (not a lucky 'best') -> %s" % ("OK" if flagged else "BROKEN"))
    config.TABLE = junk
    saved_cost = config.COST_BPS; config.COST_BPS = 0.0                                      # compare the two sources without cost differences
    us = pd.DataFrame({name: C.run(C.onehot(PK.to_trading_days(picks[e], r0.index, lag_days=0), list(r0.columns)), r0)[0].where(PK.to_trading_days(picks[e], r0.index, lag_days=0).notna()) for e, name in enumerate(names)})
    us.iloc[0] = np.nan                                                                    # the mock files hold no pick for day 0: align the two sources
    csvp = "/tmp/engine_returns.csv"
    (us * 100).rename(columns={"GRANGER_321": "Dynamic-Granger-Lasso", "DEEPM_23": "DEEPM ENGINE", "ANP_108": "ANP-META", "AMORTVAR_197": "AMORT-VAR"}).rename_axis("date").to_csv(csvp)
    us_loaded = T.load_user_returns(csvp)
    colmap_ok = set(us_loaded.columns) == set(names) and float((us_loaded.fillna(0) - us.reindex(us_loaded.index).fillna(0)).abs().max().max()) < 1e-9
    r_pick = T.analyse(byf, prices0)
    r_user = T.analyse(byf, prices0, us_loaded)
    diffs = {k: abs(r_pick["strategies"]["full"][k]["total_return"] - r_user["strategies"]["full"][k]["total_return"]) for k in ("EQUAL", "INVVOL", "PERFTILT", "EQUAL+OVERLAY", "INVVOL+OVERLAY", "DEEPM_23", "ANP_108")}
    src_ok = r_user["data_source"] == "user_returns" and max(diffs.values()) < 1e-6
    print("CSV with friendly names and percent values loads correctly: %s | user-returns mode equals the pick-based result when both agree (cost 0), max |difference| in total return %.2e -> %s" % ("OK" if colmap_ok else "BROKEN", max(diffs.values()), "OK" if src_ok else "BROKEN"))
    config.COST_BPS = saved_cost; config.TABLE = saved; config.CONFIRMED_RULE = saved_conf
    ok &= won and flagged and colmap_ok and src_ok
    print("   => confirmed priority, fit flag and user-returns mode %s\n" % ("OK" if (won and flagged and colmap_ok and src_ok) else "BROKEN"))
    # 2) combinations
    config.TABLE = {}
    rows = []
    for world, skill, shared, crash in (("null (no skill)", 0.0, 0.8, False), ("live-like skill (engine Sharpe ~1.5)", 0.5, 0.8, False), ("live-like skill + common crash", 0.5, 0.8, True), ("strong skill (engine Sharpe ~3.5)", 1.0, 0.8, False)):
        acc = {}
        for sd in range(seeds):
            rets, picks = make_market(n, skill, shared, crash, 100 + sd)
            P = pd.DataFrame({names[e]: picks[e] for e in range(4)}); by = {k: v for k, v in P.items()}
            prices = prices_from(rets)
            out = T.analyse({k: v.shift(1).dropna() for k, v in by.items()}, prices)            # file for day d holds the pick for d+1 -> shift picks forward by one trading day
            st = out["strategies"]["full"]
            eng = [st[k] for k in names]
            acc.setdefault("avg single engine", []).append({m: np.mean([x[m] for x in eng]) for m in ("sharpe", "max_drawdown", "ann_vol", "total_return")})
            for k in ("EQUAL", "INVVOL", "CONSENSUS", "PERFTILT", "EQUAL+OVERLAY", "INVVOL+OVERLAY"):
                acc.setdefault(k, []).append({m: st[k][m] for m in ("sharpe", "max_drawdown", "ann_vol", "total_return")})
            acc.setdefault("SPY", []).append({m: out["benchmarks"]["full"]["SPY"][m] for m in ("sharpe", "max_drawdown", "ann_vol", "total_return")})
        for k, v in acc.items():
            rows.append((world, k, np.mean([x["total_return"] for x in v]), np.mean([x["ann_vol"] for x in v]), np.mean([x["sharpe"] for x in v]), np.mean([x["max_drawdown"] for x in v])))
    df = pd.DataFrame(rows, columns=["world", "strategy", "total_return", "ann_vol", "sharpe", "max_drawdown"])
    for w, g in df.groupby("world", sort=False):
        print("== %s (mean over %d seeds, %d days, 10 bps per switch) ==" % (w, seeds, n))
        print(g.drop(columns="world").to_string(index=False, formatters={"total_return": "{:+.1%}".format, "ann_vol": "{:.1%}".format, "sharpe": "{:+.2f}".format, "max_drawdown": "{:.1%}".format}), "\n")
    json.dump(df.to_dict("records"), open("validation_results.json", "w"), indent=1)


if __name__ == "__main__":
    main(seeds=int(sys.argv[1]) if len(sys.argv) > 1 else 8)
