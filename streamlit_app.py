import streamlit as st
import pandas as pd
import numpy as np
import requests
import json
import glob
import os
import plotly.graph_objects as go

st.set_page_config(page_title="P2 META-COMBINER", page_icon="🧩", layout="wide", initial_sidebar_state="collapsed")

PRIMARY = "#0369a1"
INK = "#0f172a"
SUBTLE = "#64748b"
CARD_BORDER = "#e2e8f0"
PAGE_BG = "#f8fafc"

CSS = """
<style>
    .stApp { background-color: __BG__; }
    #MainMenu, footer {visibility: hidden;}
    .app-title { font-size: 1.9rem; font-weight: 800; color: __INK__; margin: 0; }
    .app-subtitle { color: __SUB__; font-size: 0.95rem; margin-bottom: 1.1rem; }
    .banner { background: #ffffff; border: 1px solid __BD__; border-left: 6px solid #d97706; border-radius: 10px;
        padding: 0.8rem 1.1rem; font-size: 0.9rem; color: __INK__; margin: 0.4rem 0 0.8rem 0; }
    .pick-card { background: #ffffff; border: 1px solid __BD__; border-radius: 14px; padding: 0.9rem 1.1rem; text-align: center; }
    .pick-rank { font-size: 0.72rem; color: __SUB__; text-transform: uppercase; letter-spacing: 0.05em; }
    .pick-ticker { font-size: 1.6rem; font-weight: 800; color: __INK__; }
    .pick-sub { font-size: 0.78rem; color: __SUB__; }
    .note { font-size: 0.82rem; color: __SUB__; margin: 0.4rem 0 0.9rem 0; }
    div[data-testid="stDataFrame"] { border: 1px solid __BD__; border-radius: 10px; overflow: hidden; }
</style>
"""
st.markdown(CSS.replace("__BG__", PAGE_BG).replace("__INK__", INK).replace("__SUB__", SUBTLE).replace("__BD__", CARD_BORDER), unsafe_allow_html=True)

RESULTS_REPO = "P2SAMAPA/p2-etf-meta-combiner-results"
ENGINE_LABEL = {"DEEPM_23": "#23 DEEPM", "ANP_108": "#108 ANP", "AMORTVAR_197": "#197 AMORT-VAR-RL", "GRANGER_321": "#321 DYN-GRANGER"}
STRATEGIES = ["EQUAL", "INVVOL", "CONSENSUS", "PERFTILT", "EQUAL+OVERLAY", "INVVOL+OVERLAY"]
PERIOD_LABEL = {"full": "Full history (from the first engine's start)", "all_four_active": "Since all four engines were live", "last_60_days": "Last 60 trading days"}


def _latest(repo_id):
    try:
        from huggingface_hub import HfApi
        files = HfApi().list_repo_files(repo_id, repo_type="dataset")
        names = sorted(f for f in files if f.startswith("meta_results_") and f.endswith(".json"))
        return (names[-1], None) if names else (None, "No meta_results_*.json files found in " + repo_id + ".")
    except Exception as e:
        return None, "Could not list files in " + repo_id + ": " + str(e)


@st.cache_data(show_spinner="Loading results...")
def load_data(_k=""):
    notes = []
    local = glob.glob("meta_results_*.json")
    if local:
        f = sorted(local)[-1]
        try:
            return json.load(open(f)), ["Loaded local file: " + f]
        except Exception as e:
            notes.append("Could not parse " + f + ": " + str(e))
    name, err = _latest(RESULTS_REPO)
    if err:
        notes.append(err)
    else:
        try:
            h = {"Authorization": "Bearer " + os.environ["HF_TOKEN"]} if os.environ.get("HF_TOKEN") else {}
            r = requests.get("https://huggingface.co/datasets/" + RESULTS_REPO + "/resolve/main/" + name, headers=h, timeout=30)
            if r.status_code == 200:
                return r.json(), ["Loaded from HF dataset: " + name]
            notes.append("Fetching " + name + " returned HTTP " + str(r.status_code) + ".")
        except Exception as e:
            notes.append("Fetching " + name + " failed: " + str(e))
    return None, notes


def pct(x, d=1):
    return None if x is None else x * 100.0


def quality_banner(data):
    dq = data.get("data_quality")
    if not dq:
        return
    if dq.get("usable"):
        if dq.get("source") == "user_returns":
            st.success("Data source: YOUR OWN daily close-to-close returns for all four engines (engine_returns.csv); they agree with your monthly table. Combinations are formed on those returns.")
        else:
            st.success("Data quality: all " + str(dq.get("engines_expected")) + " engines were read, and their rebuilt monthly returns are within 3 points (median) of your table.")
        return
    msgs = []
    if dq.get("engines_missing"):
        msgs.append("no picks could be read for: " + ", ".join(ENGINE_LABEL.get(e, e) for e in dq["engines_missing"]))
    bad = dq.get("engines_not_reproduced_by_picks") or []
    if bad:
        msgs.append("the picks in the repos do not reproduce your table for: " + ", ".join(ENGINE_LABEL.get(e, e) for e in bad))
    gaps = dq.get("median_abs_gap_vs_table_pts", {})
    worse = {e: g for e, g in gaps.items() if g is not None and g > 3.0}
    if worse:
        msgs.append("rebuilt monthly returns differ from your table by a median of " + ", ".join(ENGINE_LABEL.get(e, e) + " " + "%.1f" % g + " pts" for e, g in worse.items()))
    st.error("These results are NOT a faithful combination of the four engines: " + "; ".join(msgs) + ". Put your own daily close-to-close returns for each engine in engine_returns.csv (date, then one column per engine, % per day) and re-run; they are then used as the source of truth.")


def render_tomorrow(data):
    quality_banner(data)
    tm = data.get("tomorrow", {})
    st.markdown('<div class="banner">Each engine\'s daily stream is <b>rebuilt from its published picks</b> (pick in the file dated before day T, held close to close, ' + str(data["settings"]["COST_BPS"])
                + ' bps per full switch) and combined using only past data. The engines were chosen after their results were seen, so combinations of them inherit that selection. These are research outputs, not advice.</div>', unsafe_allow_html=True)
    st.markdown("###### Latest pick of each engine (for " + str(tm.get("date")) + ")")
    picks = tm.get("engine_picks", {})
    cols = st.columns(max(len(picks), 1))
    for c, (e, p) in zip(cols, picks.items()):
        with c:
            st.markdown('<div class="pick-card"><div class="pick-rank">' + ENGINE_LABEL.get(e, e) + '</div><div class="pick-ticker">' + (p if p else "inactive") + '</div></div>', unsafe_allow_html=True)
    ag = data.get("agreement", {})
    if ag:
        st.markdown('<div class="note">Over the live period the engines picked the same ETF on <b>' + ("n/a" if ag.get("share_all_active_agree") is None else "%.0f%%" % (100 * ag["share_all_active_agree"]))
                    + '</b> of days, and no two agreed on <b>' + ("n/a" if ag.get("share_no_two_agree") is None else "%.0f%%" % (100 * ag["share_no_two_agree"])) + '</b>; on average ' + ("n/a" if ag.get("mean_distinct_etfs") is None else "%.1f" % ag["mean_distinct_etfs"]) + ' different ETFs were held.</div>', unsafe_allow_html=True)
    w = tm.get("weights", {})
    etfs = sorted({e for s in w.values() for e in s})
    rows = []
    for e in etfs:
        r = {"ETF": e}
        for s in STRATEGIES:
            r[s] = w.get(s, {}).get(e)
        rows.append(r)
    st.markdown("###### Target weights for " + str(tm.get("date")) + " under each strategy")
    if rows:
        df = pd.DataFrame(rows)
        st.dataframe(df.style.format({s: "{:.0%}" for s in STRATEGIES}, na_rep="—"), use_container_width=True, hide_index=True)
    cash = {s: 1.0 - sum(w.get(s, {}).values()) for s in STRATEGIES}
    st.caption("Cash (not invested): " + ", ".join(s + " " + "%.0f%%" % (100 * v) for s, v in cash.items()) + ". The overlay strategies reduce exposure when recent volatility is high or the combined portfolio is in a drawdown.")


def render_performance(data):
    quality_banner(data)
    dq = data.get("data_quality") or {}
    if dq and not dq.get("usable"):
        st.warning("The performance numbers below are withheld: they are NOT the performance of your engines, because the rebuilt streams do not reproduce your own results. Open the box only to inspect them.")
        with st.expander("Show the numbers anyway (unreliable)"):
            _perf_body(data)
    else:
        _perf_body(data)


def _perf_body(data):
    periods = [p for p in ("all_four_active", "full", "last_60_days") if p in data["strategies"]]
    p = st.selectbox("Period", periods, format_func=lambda k: PERIOD_LABEL.get(k, k) + "  (" + " to ".join(data["periods"][k]) + ")")
    rows = []
    for name, m in data["strategies"][p].items():
        if m:
            rows.append({"Name": ENGINE_LABEL.get(name, name), "Type": "Engine (rebuilt)" if name in ENGINE_LABEL else "Combination", "Total return": pct(m["total_return"]), "Ann. vol": pct(m["ann_vol"]), "Sharpe": m["sharpe"],
                         "Max drawdown": pct(m["max_drawdown"]), "Worst month": pct(m["worst_month"]), "Months positive": pct(m["pct_months_positive"]), "Days": m["n_days"]})
    for name, m in data["benchmarks"][p].items():
        if m:
            rows.append({"Name": name, "Type": "Benchmark", "Total return": pct(m["total_return"]), "Ann. vol": pct(m["ann_vol"]), "Sharpe": m["sharpe"], "Max drawdown": pct(m["max_drawdown"]),
                         "Worst month": pct(m["worst_month"]), "Months positive": pct(m["pct_months_positive"]), "Days": m["n_days"]})
    df = pd.DataFrame(rows)
    st.dataframe(df.style.format({"Total return": "{:+.1f}%", "Ann. vol": "{:.1f}%", "Sharpe": "{:+.2f}", "Max drawdown": "{:.1f}%", "Worst month": "{:+.1f}%", "Months positive": "{:.0f}%"}, na_rep="n/a"), use_container_width=True, hide_index=True)
    st.caption("All figures are net of costs. Sharpe uses a zero risk-free rate. A short live history (a few months) cannot separate skill from luck: read differences between strategies as hints, not conclusions.")
    cn = data.get("cumulative_net", {})
    if cn.get("dates"):
        fig = go.Figure()
        for k in STRATEGIES + ["SPY"] + list(ENGINE_LABEL):
            if cn.get(k):
                fig.add_trace(go.Scatter(x=cn["dates"], y=[None if v is None else (v - 1) * 100 for v in cn[k]], mode="lines", name=ENGINE_LABEL.get(k, k),
                                         line=dict(width=2.4 if k == "EQUAL" else 1.2, dash="dot" if k in ENGINE_LABEL else "solid", color="#111827" if k == "SPY" else None), visible=True if k in ("EQUAL", "EQUAL+OVERLAY", "SPY") or k in ENGINE_LABEL else "legendonly"))
        fig.update_layout(height=380, margin=dict(l=10, r=10, t=30, b=10), plot_bgcolor="white", paper_bgcolor="white", hovermode="x unified", yaxis=dict(title="Cumulative net return (%)", gridcolor="#eef2f7"), xaxis=dict(gridcolor="#eef2f7"),
                          legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0))
        st.plotly_chart(fig, use_container_width=True, key="cum")
    mon = {}
    for name, m in data["strategies"][p].items():
        if m and m.get("monthly"):
            mon[ENGINE_LABEL.get(name, name)] = {k: v * 100 for k, v in m["monthly"].items()}
    if mon:
        mdf = pd.DataFrame(mon).sort_index()
        st.markdown("###### Monthly returns (%)")
        st.dataframe(mdf.style.format("{:+.1f}", na_rep="—"), use_container_width=True)


def render_engines(data):
    cor = data.get("engine_daily_correlation", {})
    if cor:
        names = list(cor)
        z = [[cor[a].get(b) for b in names] for a in names]
        fig = go.Figure(go.Heatmap(z=z, x=[ENGINE_LABEL.get(n, n) for n in names], y=[ENGINE_LABEL.get(n, n) for n in names], zmin=-1, zmax=1, colorscale="RdBu", reversescale=True, text=[[("" if v is None else "%.2f" % v) for v in r] for r in z], texttemplate="%{text}"))
        fig.update_layout(height=330, margin=dict(l=10, r=10, t=30, b=10), title="Correlation of the engines' daily net returns")
        st.plotly_chart(fig, use_container_width=True, key="cor")
    lc = data.get("lag_check", {})
    if lc:
        lrows = []
        for e, d in lc.items():
            g = d.get("mean_abs_gap_pts_by_lag", {})
            lrows.append({"Engine": ENGINE_LABEL.get(e, e), "Reading used": d.get("chosen_rule"), "Confirmed by you": "yes" if d.get("confirmed_by_user") else "no", "Fits your table": "yes" if d.get("fit_ok") else "NO", "File date applies": "on day D itself" if d.get("chosen_lag") == 0 else "from D+1", "Gap to your table (pts/month)": d.get("chosen_gap") if d.get("chosen_gap") is not None else g.get(str(d.get("chosen_lag")))})
        st.markdown("###### How each engine's pick was read: the reading and timing that best reproduce your own monthly table")
        st.dataframe(pd.DataFrame(lrows).style.format({"Gap to your table (pts/month)": "{:.2f}"}, na_rep="n/a"), use_container_width=True, hide_index=True)
        with st.expander("All candidate readings and their gap to your table (pts/month)"):
            cr = [{"Engine": ENGINE_LABEL.get(e, e), "Reading | lag": k, "Gap (pts/month)": v} for e, d in lc.items() for k, v in (d.get("candidate_gaps") or {}).items()]
            if cr:
                st.dataframe(pd.DataFrame(cr).style.format({"Gap (pts/month)": "{:.2f}"}, na_rep="no overlap"), use_container_width=True, hide_index=True)
        st.caption("Chosen only by how closely the rebuilt monthly returns match your table, never by performance. A file written after midnight UTC belongs to that calendar day's close-to-close return; a pick published after yesterday's close cannot capture yesterday-close to today-close, so the overnight part of such returns is not tradeable at that pick.")
    rec = data.get("reconstruction_vs_table", {})
    rows = []
    for e, months in rec.items():
        for mo, v in months.items():
            if v.get("rebuilt_pct") is not None:
                rows.append({"Engine": ENGINE_LABEL.get(e, e), "Month": mo, "Rebuilt from picks (%)": v["rebuilt_pct"], "Your table (%)": v["table_pct"], "Difference (pts)": v["rebuilt_pct"] - v["table_pct"]})
    if rows:
        st.markdown("###### Reconstruction check: monthly returns rebuilt from the published picks vs your own table")
        df = pd.DataFrame(rows)
        st.dataframe(df.style.format({"Rebuilt from picks (%)": "{:+.2f}", "Your table (%)": "{:+.2f}", "Difference (pts)": "{:+.2f}"}), use_container_width=True, hide_index=True)
        st.caption("Large, one-directional gaps mean the table is computed differently from this rebuild (for example a different timing of pick versus return, a different cost convention, or a different universe).")
    ex = data.get("extraction", {})
    erows = []
    for e, d in ex.items():
        erows.append({"Engine": ENGINE_LABEL.get(e, e), "JSON files seen": d.get("json_files_seen"), "Dates with a pick": d.get("dates_with_pick"), "Files without the configured window": d.get("files_without_the_configured_window"),
                      "Excluded by name": d.get("excluded_by_name"), "First": d.get("first"), "Last": d.get("last"), "Reading": d.get("chosen_rule"), "Rule": json.dumps(d.get("select_rule")), "Path read": ", ".join((d.get("paths_used") or {}).keys()),
                      "Most frequent picks": ", ".join(k + " " + str(v) for k, v in (d.get("top_picks") or {}).items()), "Error": d.get("error")})
    if erows:
        st.markdown("###### What was read from each engine's repo (strict window rule, no fallback)")
        st.dataframe(pd.DataFrame(erows), use_container_width=True, hide_index=True)
        st.markdown("###### Latest picks read, with the date of the file they came from: compare these with your own engine dashboards")
        rp = {ENGINE_LABEL.get(e, e): d.get("recent_picks") or {} for e, d in ex.items()}
        dates = sorted({k for v in rp.values() for k in v})
        if dates:
            st.dataframe(pd.DataFrame({n: [v.get(dt) for dt in dates] for n, v in rp.items()}, index=dates), use_container_width=True)
        for e, d in ex.items():
            if d.get("history"):
                with st.expander(ENGINE_LABEL.get(e, e) + ": history rebuilt from the repo's commits"):
                    st.write(d["history"])
            if d.get("all_rules"):
                with st.expander(ENGINE_LABEL.get(e, e) + ": every candidate reading (dates found, last picks)"):
                    st.write(d["all_rules"])
            if d.get("paths_seen_in_unmatched_files"):
                with st.expander(ENGINE_LABEL.get(e, e) + ": paths found in files that did NOT contain the configured window"):
                    st.write(d["paths_seen_in_unmatched_files"])
            if d.get("schema_first"):
                with st.expander(ENGINE_LABEL.get(e, e) + ": layout of the first file read (" + str(d["schema_first"][0]) + ")"):
                    st.code("\n".join(d["schema_first"][1][:120]))


def render_validation(data):
    v = data.get("validation")
    if not v:
        st.info("No validation_results.json shipped with this run.")
        return
    st.markdown('<div class="note">Synthetic daily markets with four engines that pick a daily top-1 ETF from a noisy signal of a persistent latent alpha, partly sharing their noise; 8 seeds, 260 days, 10 bps per switch, '
                'picks read back through mock repo files in the real layouts. These show how the combinations behave when the engines\' properties are KNOWN, not how your live engines will do.</div>', unsafe_allow_html=True)
    df = pd.DataFrame(v)
    for w, g in df.groupby("world", sort=False):
        st.markdown("**" + w + "**")
        g = g.drop(columns="world").rename(columns={"strategy": "Strategy", "total_return": "Total return", "ann_vol": "Ann. vol", "sharpe": "Sharpe", "max_drawdown": "Max drawdown"})
        st.dataframe(g.style.format({"Total return": "{:+.1%}", "Ann. vol": "{:.1%}", "Sharpe": "{:+.2f}", "Max drawdown": "{:.1%}"}), use_container_width=True, hide_index=True)


def main():
    if "kb" not in st.session_state:
        st.session_state.kb = 0
    a, b = st.columns([5, 1])
    with a:
        st.markdown('<div class="app-title">🧩 P2 META-COMBINER</div>', unsafe_allow_html=True)
        st.markdown('<div class="app-subtitle">Combining the four live engines (#23 DEEPM, #108 ANP, #197 AMORT-VAR-RL, #321 DYN-GRANGER): equal weight, risk weight, consensus, and a risk overlay.</div>', unsafe_allow_html=True)
    with b:
        if st.button("🔄 Refresh data", use_container_width=True):
            st.cache_data.clear(); st.session_state.kb += 1; st.rerun()
    data, notes = load_data(str(st.session_state.kb))
    if not data:
        st.error("No results found.")
        with st.expander("Why? (click for details)", expanded=True):
            for n in notes or ["No diagnostic information was returned."]:
                st.write("• " + n)
        return
    st.caption("🕒 Results generated: **" + str(data.get("run_date", "Unknown")) + "**")
    t1, t2, t3, t4 = st.tabs(["🎯 Tomorrow", "📈 Performance", "🧭 Engines", "🧪 Validation"])
    with t1:
        render_tomorrow(data)
    with t2:
        render_performance(data)
    with t3:
        render_engines(data)
    with t4:
        render_validation(data)


if __name__ == "__main__":
    main()
