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


def write_mock(picks, root, idx):
    """Mock repos in the layouts seen on the live repos. A file for trading day T is dated idx[T-1] (lag 1) or idx[T] (lag 0, written after midnight UTC), per TRUE_LAG.
    GRANGER   the windows exist ONLY in the 'breakdown' file; the plain daily file holds an aggregate top_buys that differs (trap); other windows/universes hold higher-scoring wrong picks
    DEEPM     history files latest_signals_<date>_<time>_<sha>.json (as rebuilt from commits); option_A fixed income, option_B equity
    ANP       anp_<date>_combined.json (top-level latest_ranked, rank 1 has the LOWER score), plus equity-sectors and fi-commodities files that must be ignored
    AMORT     amortised_rl_<YYYYMMDD>_<HHMMSS>.json, TWO runs per day (the earlier run holds a wrong pick), pick = universes.COMBINED.best_window_data.top_etfs[0]"""
    shutil.rmtree(root, ignore_errors=True)
    names = ["GRANGER_321", "DEEPM_23", "ANP_108", "AMORTVAR_197"]
    for e, name in enumerate(names):
        os.makedirs(os.path.join(root, name))
        for k in range(1, len(idx)):
            pick = picks[e].iloc[k]
            d = idx[k - 1] if TRUE_LAG[name] == 1 else idx[k]
            ds = str(d.date()); dn = ds.replace("-", "")
            def put(fn, obj):
                json.dump(obj, open(os.path.join(root, name, fn), "w"))
            if name == "GRANGER_321":
                put("dynamic_granger_%s.json" % ds, {"run_date": ds, "universes": {"COMBINED": {"top_buys": [{"ticker": "XLV", "z_score": 5.0}]}, "EQUITY_SECTORS": {"top_buys": [{"ticker": "XLU", "z_score": 7.0}]}}})
                put("dynamic_granger_breakdown_%s.json" % ds, {"run_date": ds, "universes": {
                    "EQUITY_SECTORS": {"windows": {"252": {"top_buys": [{"ticker": "XLE", "z_score": 6.0}]}}},
                    "COMBINED": {"windows": {"126": {"top_buys": [{"ticker": "XLP", "z_score": 9.0}]}, "252": {"top_buys": [{"ticker": pick, "z_score": 2.0}, {"ticker": "XLF", "z_score": 1.5}]}, "504": {"top_buys": [{"ticker": "IWM", "z_score": 8.0}]}}}}})
            elif name == "DEEPM_23":
                put("latest_signals_%s_031500_abc%04d.json" % (dn, k), {"generated_at": ds + "T03:15:00", "option_A": {"pick": "TLT", "weights": {"TLT": 1.0}}, "option_B": {"pick": pick, "conviction": 0.5, "weights": {pick: 1.0}}})
            elif name == "ANP_108":
                put("anp_%s_combined.json" % ds, {"latest_ranked": [{"ticker": pick, "rank": 1, "score": 0.1}, {"ticker": "XLU", "rank": 2, "score": 0.9}]})
                put("anp_%s_equity-sectors.json" % ds, {"latest_ranked": [{"ticker": "XLE", "rank": 1, "score": 0.5}]})
                put("anp_%s_fi-commodities.json" % ds, {"latest_ranked": [{"ticker": "TLT", "rank": 1, "score": 0.5}]})
            else:
                def amort(top):
                    return {"run_date": ds, "universes": {"COMBINED": {"best_window_data": {"window": 252, "top_etfs": [{"ticker": top[0], "avi_score_norm": 0.9, "raw_score": 3.0}, {"ticker": top[1], "avi_score_norm": 0.5, "raw_score": 1.0}, {"ticker": "XLF", "avi_score_norm": 0.1, "raw_score": 0.1}]},
                            "all_windows": [{"window": 63, "top_etfs": [{"ticker": "IWM", "avi_score_norm": 1.0, "raw_score": 9.0}]}]}, "EQUITY_SECTORS": {"best_window_data": {"top_etfs": [{"ticker": "XLE", "avi_score_norm": 1.0, "raw_score": 9.0}]}}}}
                put("amortised_rl_%s_020000.json" % dn, amort(["XLP", "XLU"]))          # earlier run of the day: wrong
                put("amortised_rl_%s_033900.json" % dn, amort([pick, "XLU"]))           # latest run of the day: the real pick
    return names


def mock_commit_history(picks_e, idx, root):
    """Test download_file_history with a fake Hugging Face API: one commit per day, latest_signals.json overwritten each time."""
    import types
    from unittest import mock
    commits, contents = [], {}
    shutil.rmtree(root, ignore_errors=True); os.makedirs(root, exist_ok=True)
    for k in range(1, len(idx)):
        cid = "c%039d" % k
        commits.append(types.SimpleNamespace(commit_id=cid, created_at=pd.Timestamp(idx[k]) + pd.Timedelta(hours=3, minutes=39)))
        p = os.path.join(root, "rev_%d.json" % k)
        json.dump({"option_A": {"pick": "TLT"}, "option_B": {"pick": picks_e.iloc[k], "signal_date": str(idx[k].date())}}, open(p, "w")); contents[cid] = p
    commits = commits[::-1]                                                               # the API returns newest first
    fake_api = mock.MagicMock(); fake_api.return_value.list_repo_commits.return_value = commits
    def fake_dl(repo_id, filename, repo_type, revision, token=None):
        return contents[revision]
    cwd = os.getcwd(); os.makedirs(root, exist_ok=True); os.chdir(root)
    try:
        with mock.patch("huggingface_hub.HfApi", fake_api), mock.patch("huggingface_hub.hf_hub_download", fake_dl):
            out = PK.download_file_history("DEEPM_X", "mock/deepm", None, "latest_signals.json")
        out = os.path.join(root, out)
    finally:
        os.chdir(cwd)
    return out


def prices_from(rets):
    return (1 + rets).cumprod().pipe(lambda p: pd.concat([pd.DataFrame(1.0, index=[p.index[0] - pd.offsets.BDay(1)], columns=p.columns), p]) * 100)


def main(seeds=8, n=260):
    # 1) integrity: extraction path + lag alignment reproduce the engines' picks exactly
    rets, picks = make_market(n, 0.1, 0.5, False, 1); root = "/tmp/mockrepos"
    names = write_mock(picks, root, rets.index)
    ok = True
    for e, name in enumerate(names):
        s, d = PK.picks_from_dir(name, os.path.join(root, name))
        held = PK.to_trading_days(s, rets.index, lag_days=TRUE_LAG[name])
        cmp = held.iloc[1:]; want = picks[e].iloc[1:]
        match = float((cmp == want).mean())
        ok &= match > 0.999
        print("extraction + lag, %-13s: %d files, picks held on day T match the engine's choice for T on %.1f%% of days | path used: %s" % (name, d["dates_with_pick"], 100 * match, list(d["paths_used"])))
    hist = mock_commit_history(picks[1], rets.index, "/tmp/mock_hist")
    sH, dH = PK.picks_from_dir("DEEPM_23", hist)
    mH = float((PK.to_trading_days(sH, rets.index, lag_days=0).iloc[1:] == picks[1].iloc[1:]).mean())
    print("DEEPM history rebuilt from %d mock commits: %d dated picks, %.1f%% match the engine's picks" % (dH["json_files_seen"], dH["dates_with_pick"], 100 * mH))
    ok &= mH > 0.999
    print("   => extraction, strict windows, run-of-day and lag alignment %s" % ("OK" if ok else "BROKEN"))
    # automatic lag detection: build the user's "table" from each engine's TRUE monthly returns, then see which lag the combiner picks
    prices0 = prices_from(rets); r0 = prices0.pct_change().iloc[1:]
    saved = dict(config.TABLE); config.TABLE = {}
    for e, name in enumerate(names):
        Pt = PK.to_trading_days(picks[e], r0.index, lag_days=0).where(lambda x: x.notna())      # the pick for day T is held on day T
        net_t = C.run(C.onehot(Pt, list(r0.columns)), r0)[0]
        mon = C.metrics(net_t.loc[Pt.first_valid_index():]).get("monthly", {})
        config.TABLE[name] = {m: v * 100 for m, v in mon.items()}
    byf = {n: PK.picks_from_dir(n, os.path.join(root, n))[0] for n in names}
    res = T.analyse(byf, prices0); config.TABLE = saved
    print("automatic lag detection: " + " | ".join("%s true %d -> chosen %d" % (n, TRUE_LAG[n], res["lag_check"][n]["chosen_lag"]) for n in names))
    ok &= all(res["lag_check"][n]["chosen_lag"] == TRUE_LAG[n] for n in names)
    print("   => lag detection %s\n" % ("OK" if all(res["lag_check"][n]["chosen_lag"] == TRUE_LAG[n] for n in names) else "BROKEN"))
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
