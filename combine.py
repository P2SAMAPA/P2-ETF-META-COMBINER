"""
combine.py  —  portfolio logic. Pure functions (no network); every weight on day T uses only information through day T-1.

picks   : DataFrame (trading dates x engines) of the ETF each engine holds on day T (NaN = engine inactive)
rets    : DataFrame (trading dates x ETFs) of close-to-close returns on day T
A strategy is a DataFrame of target ETF weights (rows = trading dates, columns = ETFs) holding on day T; return(T) = sum_j w_j(T) r_j(T) minus cost.
Cost = COST_BPS * sum_j |w_j(T) - w_j(T-1)| / 2 : a full switch of a single ETF costs COST_BPS (sell one, buy one).
"""
import numpy as np
import pandas as pd
import config

ANN = 252


def onehot(picks: pd.Series, cols) -> pd.DataFrame:
    W = pd.DataFrame(0.0, index=picks.index, columns=cols)
    for t, p in picks.items():
        if isinstance(p, str) and p in W.columns:
            W.at[t, p] = 1.0
    return W


def run(W: pd.DataFrame, rets: pd.DataFrame, cost_bps: float = None):
    """Net and gross daily returns of a weights frame."""
    cost_bps = config.COST_BPS if cost_bps is None else cost_bps
    R = rets.reindex(index=W.index, columns=W.columns).fillna(0.0)
    gross = (W * R).sum(axis=1)
    turn = W.diff().abs().sum(axis=1)
    turn.iloc[0] = W.iloc[0].abs().sum()
    net = gross - turn / 2.0 * cost_bps / 1e4
    return net, gross, turn


def engine_weights(picks: pd.DataFrame, cols) -> dict:
    return {e: onehot(picks[e], cols) for e in picks.columns}


def _norm_rows(M: pd.DataFrame) -> pd.DataFrame:
    s = M.sum(axis=1)
    return M.div(s.where(s > 0), axis=0).fillna(0.0)


def blend(EW: dict, engine_w: pd.DataFrame) -> pd.DataFrame:
    """ETF weights = sum_e engine_w[e] * onehot_e ; engine_w rows should sum to 1 (or 0 = all cash)."""
    cols = next(iter(EW.values())).columns
    W = pd.DataFrame(0.0, index=engine_w.index, columns=cols)
    for e, Wm in EW.items():
        W = W + Wm.mul(engine_w[e], axis=0)
    return W


def active_mask(picks: pd.DataFrame) -> pd.DataFrame:
    return picks.notna().astype(float)


def strat_equal(picks, EW):
    return blend(EW, _norm_rows(active_mask(picks)))


def strat_consensus(picks, rets, engine_net: pd.DataFrame, cols):
    """100% in the ETF picked by most active engines; ties go to the engine with the best trailing PERF_WINDOW-day net return (through T-1)."""
    W = pd.DataFrame(0.0, index=picks.index, columns=cols)
    trail = engine_net.rolling(config.PERF_WINDOW, min_periods=5).sum().shift(1)
    for t in picks.index:
        row = picks.loc[t].dropna()
        if row.empty:
            continue
        counts = row.value_counts()
        top = counts[counts == counts.max()].index.tolist()
        if len(top) == 1:
            W.at[t, top[0]] = 1.0
        else:
            best, bs = None, -np.inf
            for e, p in row.items():
                if p in top:
                    s = trail.at[t, e] if e in trail.columns and pd.notna(trail.at[t, e]) else 0.0
                    if s > bs:
                        best, bs = p, s
            W.at[t, best] = 1.0
    return W


def strat_invvol(picks, EW, engine_net):
    vol = engine_net.rolling(config.VOL_WINDOW, min_periods=20).std().shift(1)
    inv = (1.0 / vol.replace(0, np.nan)).where(active_mask(picks) > 0)
    ew = _norm_rows(inv.fillna(0.0))
    eq = _norm_rows(active_mask(picks))                              # until 20 days of history exist: equal weight
    ew = ew.where(ew.sum(axis=1) > 0, eq)
    return blend(EW, ew)


def strat_perftilt(picks, EW, engine_net):
    """Weights proportional to max(trailing PERF_WINDOW-day Sharpe, 0) of each engine's net stream (through T-1); if none is positive, equal weight."""
    mu = engine_net.rolling(config.PERF_WINDOW, min_periods=10).mean().shift(1)
    sd = engine_net.rolling(config.PERF_WINDOW, min_periods=10).std().shift(1)
    sh = (mu / sd.replace(0, np.nan)).clip(lower=0).where(active_mask(picks) > 0)
    ew = _norm_rows(sh.fillna(0.0))
    eq = _norm_rows(active_mask(picks))
    ew = ew.where(ew.sum(axis=1) > 0, eq)
    return blend(EW, ew)


def overlay(W: pd.DataFrame, rets: pd.DataFrame, target_vol=None, dd_brake=None, dd_reset=None, dd_scale=None):
    """Scale ETF weights by (a) a volatility target on the strategy's own gross returns and (b) a drawdown brake on its own net equity curve; both use only data through T-1."""
    target_vol = config.TARGET_VOL if target_vol is None else target_vol
    dd_brake = config.DD_BRAKE if dd_brake is None else dd_brake
    dd_reset = config.DD_RESET if dd_reset is None else dd_reset
    dd_scale = config.DD_SCALE if dd_scale is None else dd_scale
    R = rets.reindex(index=W.index, columns=W.columns).fillna(0.0)
    base_gross = (W * R).sum(axis=1)
    out = W.copy()
    scale = pd.Series(1.0, index=W.index)
    equity, peak, braked = 1.0, 1.0, False
    cost = config.COST_BPS / 1e4
    prev = pd.Series(0.0, index=W.columns)
    hist = []
    for i, t in enumerate(W.index):
        past = base_gross.iloc[max(0, i - config.VOL_EST_WINDOW):i]
        s = 1.0
        if len(past) >= 10 and past.std() > 0:
            s = min(1.0, target_vol / (past.std() * np.sqrt(ANN)))
        dd = equity / peak - 1.0
        if dd < -dd_brake:
            braked = True
        elif dd > -dd_reset:
            braked = False
        if braked:
            s *= dd_scale
        scale.iloc[i] = s
        w = W.loc[t] * s
        out.loc[t] = w
        r = float((w * R.loc[t]).sum()) - float((w - prev).abs().sum()) / 2.0 * cost
        equity *= 1.0 + r
        peak = max(peak, equity)
        prev = w
    return out, scale


def metrics(net: pd.Series) -> dict:
    net = net.dropna()
    if len(net) < 5:
        return {}
    eq = (1 + net).cumprod()
    n = len(net)
    ann_ret = float(eq.iloc[-1] ** (ANN / n) - 1) if eq.iloc[-1] > 0 else -1.0
    vol = float(net.std() * np.sqrt(ANN))
    dd = float((eq / eq.cummax() - 1).min())
    mon = (1 + net).groupby(net.index.to_period("M")).prod() - 1
    return {"n_days": int(n), "total_return": float(eq.iloc[-1] - 1), "ann_return": ann_ret, "ann_vol": vol, "sharpe": float(net.mean() / net.std() * np.sqrt(ANN)) if net.std() > 0 else None,
            "max_drawdown": dd, "calmar": float(ann_ret / abs(dd)) if dd < 0 else None, "worst_month": float(mon.min()), "best_month": float(mon.max()), "pct_months_positive": float((mon > 0).mean()),
            "monthly": {str(k): float(v) for k, v in mon.items()}}


def ew_equal(active: pd.DataFrame) -> pd.DataFrame:
    return _norm_rows(active.astype(float))


def ew_invvol(active: pd.DataFrame, eng_net: pd.DataFrame) -> pd.DataFrame:
    vol = eng_net.rolling(config.VOL_WINDOW, min_periods=20).std().shift(1)
    inv = (1.0 / vol.replace(0, np.nan)).where(active > 0)
    ew = _norm_rows(inv.fillna(0.0))
    return ew.where(ew.sum(axis=1) > 0, _norm_rows(active.astype(float)))


def ew_perftilt(active: pd.DataFrame, eng_net: pd.DataFrame) -> pd.DataFrame:
    mu = eng_net.rolling(config.PERF_WINDOW, min_periods=10).mean().shift(1)
    sd = eng_net.rolling(config.PERF_WINDOW, min_periods=10).std().shift(1)
    sh = (mu / sd.replace(0, np.nan)).clip(lower=0).where(active > 0)
    ew = _norm_rows(sh.fillna(0.0))
    return ew.where(ew.sum(axis=1) > 0, _norm_rows(active.astype(float)))


def stream_overlay(base: pd.Series):
    """The overlay on a RETURN stream: volatility target on the stream's own past returns and a drawdown brake on its own overlaid equity (both use data through T-1).
    Changing the exposure costs COST_BPS/2 per unit of exposure changed. Returns (overlaid returns, scale)."""
    out = pd.Series(0.0, index=base.index); scale = pd.Series(1.0, index=base.index)
    equity, peak, braked, prev_s = 1.0, 1.0, False, 1.0
    for i, t in enumerate(base.index):
        past = base.iloc[max(0, i - config.VOL_EST_WINDOW):i].dropna()
        s = 1.0
        if len(past) >= 10 and past.std() > 0:
            s = min(1.0, config.TARGET_VOL / (past.std() * np.sqrt(ANN)))
        dd = equity / peak - 1.0
        if dd < -config.DD_BRAKE:
            braked = True
        elif dd > -config.DD_RESET:
            braked = False
        if braked:
            s *= config.DD_SCALE
        r = s * (0.0 if pd.isna(base.iloc[i]) else float(base.iloc[i])) - abs(s - prev_s) * config.COST_BPS / 2e4
        out.iloc[i], scale.iloc[i] = r, s
        equity *= 1.0 + r; peak = max(peak, equity); prev_s = s
    return out, scale


CODE_VERSION = "2026-12-09.1"      # a LITERAL in every module: a file from another release is named by trainer.py
