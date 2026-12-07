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


def write_mock(picks, root, idx):
    """Write one file per calendar date d containing the pick for the NEXT trading day, in three different layouts."""
    shutil.rmtree(root, ignore_errors=True)
    names = ["GRANGER_321", "DEEPM_23", "ANP_108", "AMORTVAR_197"]
    for e, name in enumerate(names):
        os.makedirs(os.path.join(root, name))
        for k in range(len(idx) - 1):
            d, nxt_pick = idx[k], picks[e].iloc[k + 1]
            if name == "GRANGER_321":
                obj = {"run_date": str(d.date()), "universes": {"EQUITY_SECTORS": {"top_buys": [{"ticker": nxt_pick, "z_score": 2.0}, {"ticker": "XLU", "z_score": 1.0}], "full_scores": {}}}}
            elif name == "DEEPM_23":
                obj = {"generated_at": str(d), "option_A": {"pick": "TLT", "conviction": 0.9, "weights": {"TLT": 1.0}}, "option_B": {"pick": nxt_pick, "conviction": 0.5, "weights": {nxt_pick: 1.0}}}
            else:
                obj = {"date": str(d.date()), "results": {"COMBINED": {"top_etf": nxt_pick, "probability": 0.5}, "FI": {"top_etf": "TLT"}}}
            json.dump(obj, open(os.path.join(root, name, "%s_%s.json" % (name.lower(), d.date())), "w"))
    return names


def prices_from(rets):
    return (1 + rets).cumprod().pipe(lambda p: pd.concat([pd.DataFrame(1.0, index=[p.index[0] - pd.offsets.BDay(1)], columns=p.columns), p]) * 100)


def main(seeds=8, n=260):
    # 1) integrity: extraction path + lag alignment reproduce the engines' picks exactly
    rets, picks = make_market(n, 0.1, 0.5, False, 1); root = "/tmp/mockrepos"
    names = write_mock(picks, root, rets.index)
    ok = True
    for e, name in enumerate(names):
        s, d = PK.picks_from_dir(name, os.path.join(root, name), allowed=set(TICK))
        held = PK.to_trading_days(s, rets.index)
        cmp = held.iloc[1:]; want = picks[e].iloc[1:]
        match = float((cmp == want).mean())
        ok &= match > 0.999
        print("extraction + lag, %-13s: %d files, picks held on day T match the engine's choice for T on %.1f%% of days | path used: %s" % (name, d["files_with_pick"], 100 * match, list(d["paths_used"])))
    print("   => lag alignment %s\n" % ("OK" if ok else "BROKEN"))
    # 2) combinations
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
