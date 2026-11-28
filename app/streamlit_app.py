import glob
import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from pyvis.network import Network

P = "data/processed"
FIG_DIR = "reports/figures"
RED, BLUE, GREY, GREEN = "#C0392B", "#2E86C1", "#7F8C8D", "#27AE60"
HIGH = 95  # risk score threshold treated as "high risk"

st.set_page_config(page_title="AML Transaction Network Detector", page_icon="🔍",
                   layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
.block-container {padding-top: 1.5rem; padding-bottom: 2rem;}
.hero {padding: 1.1rem 1.4rem; border-radius: 12px; margin-bottom: 1rem;
       background: linear-gradient(120deg, #1B2631 0%, #34495E 60%, #7B241C 100%); color: #fff;}
.hero h1 {margin: 0; font-size: 1.7rem; color: #fff;}
.hero p {margin: .25rem 0 0 0; opacity: .85; font-size: .95rem;}
.kpi {padding: .9rem 1rem; border-radius: 10px; background: rgba(128,128,128,.09);
      border-left: 5px solid #C0392B;}
.kpi .v {font-size: 1.7rem; font-weight: 700; line-height: 1.2;}
.kpi .l {font-size: .8rem; opacity: .7; text-transform: uppercase; letter-spacing: .04em;}
.note {padding: .6rem .9rem; border-radius: 8px; background: rgba(192,57,43,.10);
       font-size: .85rem;}
</style>
""", unsafe_allow_html=True)


# ----------------------------------------------------------------- helpers
def show(fig):
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:
        st.plotly_chart(fig, use_container_width=True)


def table(df, **kw):
    try:
        st.dataframe(df, width="stretch", **kw)
    except TypeError:
        st.dataframe(df, use_container_width=True, **kw)


def kpi(col, label, value):
    col.markdown(f'<div class="kpi"><div class="v">{value}</div>'
                 f'<div class="l">{label}</div></div>', unsafe_allow_html=True)


def style(fig, h=380):
    fig.update_layout(template="plotly_white", height=h, margin=dict(l=10, r=10, t=50, b=10),
                      legend=dict(orientation="h", y=1.12, x=0))
    return fig


@st.cache_data(show_spinner="Loading scores...")
def load():
    tx = pd.read_parquet(f"{P}/scores_tx.parquet")
    tx = tx.sort_values("risk_score", ascending=False).reset_index(drop=True)
    acct = pd.read_parquet(f"{P}/scores_acct.parquet")
    files = sorted(glob.glob("reports/results_*.csv"))
    res = pd.concat([pd.read_csv(f) for f in files], ignore_index=True) if files else pd.DataFrame()
    return tx, acct, res


@st.cache_data
def topk_curve(y, n_points=70):
    """tx are sorted by risk desc -> cumulative precision / recall at k."""
    y = np.asarray(y); n = len(y)
    cum = np.cumsum(y)
    ks = np.unique(np.geomspace(10, n, n_points).astype(int))
    return pd.DataFrame({"k": ks, "precision": cum[ks - 1] / ks,
                         "recall": cum[ks - 1] / max(cum[-1], 1)})


if not os.path.exists(f"{P}/scores_tx.parquet"):
    st.error("Scores not found. Run the pipeline first (see README), ending with "
             "`python -m src.scoring.risk_score`.")
    st.stop()

tx, acct, res = load()
has_gnn = "p_GraphSAGE" in tx.columns
n_pos = int(tx["is_laundering"].sum())

# ----------------------------------------------------------------- sidebar
st.sidebar.markdown("## 🔍 AML Detector")
page = st.sidebar.radio("Navigate", ["📊 Overview", "🧾 Transaction Explorer",
                                     "👤 Entity Investigation", "🕸️ Network View",
                                     "🧠 Model Insights", "ℹ️ About"], label_visibility="collapsed")
st.sidebar.markdown("---")
st.sidebar.markdown("**Test period**")
st.sidebar.caption(f"{tx['timestamp'].min():%Y-%m-%d} → {tx['timestamp'].max():%Y-%m-%d}")
st.sidebar.caption(f"{len(tx):,} transactions · {len(acct):,} accounts")
st.sidebar.markdown('<div class="note">Risk scores prioritise cases for human review. They are '
                    '<b>not</b> a legal determination of money laundering. Data is synthetic.</div>',
                    unsafe_allow_html=True)

st.markdown('<div class="hero"><h1>Anti-Money-Laundering Transaction Network Detector</h1>'
            '<p>Investigation support · transaction-level ML + graph deep learning (GraphSAGE)</p>'
            '</div>', unsafe_allow_html=True)

# =============================================================== OVERVIEW
if page == "📊 Overview":
    n_high = int((tx["risk_score"] >= HIGH).sum())
    caught = int(tx.loc[tx["risk_score"] >= HIGH, "is_laundering"].sum())
    c = st.columns(5)
    kpi(c[0], "Test transactions", f"{len(tx):,}")
    kpi(c[1], "Labelled laundering", f"{n_pos:,}")
    kpi(c[2], f"High risk (≥{HIGH})", f"{n_high:,}")
    kpi(c[3], "Laundering in high-risk", f"{caught / max(n_pos, 1):.1%}")
    kpi(c[4], "Precision in high-risk", f"{caught / max(n_high, 1):.1%}")
    st.write("")

    a, b = st.columns(2)
    with a:
        if len(res) and "PR_AUC" in res:
            r = res.sort_values("PR_AUC")
            fig = px.bar(r, x="PR_AUC", y="model", orientation="h", text=r["PR_AUC"].round(3),
                         color="PR_AUC", color_continuous_scale="Reds",
                         title="Model comparison · PR-AUC (test)")
            fig.update_coloraxes(showscale=False)
            show(style(fig))
    with b:
        samp = tx.sample(min(len(tx), 200_000), random_state=42)
        samp["label"] = np.where(samp["is_laundering"] == 1, "Laundering", "Legitimate")
        fig = px.histogram(samp, x="risk_score", color="label", nbins=50, histnorm="percent",
                           barmode="overlay", opacity=.65, log_y=True,
                           color_discrete_map={"Laundering": RED, "Legitimate": BLUE},
                           title="Risk score distribution (log scale)")
        show(style(fig))

    a, b = st.columns(2)
    with a:
        d = tx.assign(day=tx["timestamp"].dt.date).groupby("day").agg(
            volume=("tx_id", "size"), high=("risk_score", lambda s: int((s >= HIGH).sum()))
        ).reset_index()
        fig = go.Figure()
        fig.add_bar(x=d["day"], y=d["volume"], name="All transactions", marker_color="#AEB6BF")
        fig.add_scatter(x=d["day"], y=d["high"], name="High-risk", yaxis="y2",
                        line=dict(color=RED, width=3))
        fig.update_layout(title="Daily volume vs. high-risk alerts",
                          yaxis2=dict(overlaying="y", side="right", showgrid=False))
        show(style(fig))
    with b:
        g = tx.groupby("payment_format").agg(avg_risk=("risk_score", "mean"),
                                             laundering_rate=("is_laundering", "mean")).reset_index()
        fig = px.bar(g.sort_values("laundering_rate"), x="laundering_rate", y="payment_format",
                     orientation="h", color="avg_risk", color_continuous_scale="OrRd",
                     title="Laundering rate by payment format (colour = avg risk)")
        fig.update_xaxes(tickformat=".2%")
        show(style(fig))

# ====================================================== TRANSACTION EXPLORER
elif page == "🧾 Transaction Explorer":
    st.subheader("Ranked transactions")
    f1, f2, f3, f4 = st.columns([2, 2, 2, 2])
    lo = f1.slider("Minimum risk score", 0.0, 100.0, 95.0)
    fmts = f2.multiselect("Payment format", sorted(tx["payment_format"].unique()))
    curs = f3.multiselect("Currency", sorted(tx["payment_currency"].unique()))
    only_lab = f4.checkbox("Only labelled laundering", value=False)
    amin, amax = float(tx["amount_paid"].min()), float(tx["amount_paid"].max())
    d1, d2 = st.columns(2)
    amt = d1.slider("Amount range", amin, amax, (amin, amax))
    dr = d2.date_input("Date range", (tx["timestamp"].min().date(), tx["timestamp"].max().date()))

    v = tx[(tx["risk_score"] >= lo) & tx["amount_paid"].between(*amt)]
    if fmts: v = v[v["payment_format"].isin(fmts)]
    if curs: v = v[v["payment_currency"].isin(curs)]
    if only_lab: v = v[v["is_laundering"] == 1]
    if isinstance(dr, tuple) and len(dr) == 2:
        v = v[(v["timestamp"].dt.date >= dr[0]) & (v["timestamp"].dt.date <= dr[1])]

    m = st.columns(3)
    kpi(m[0], "Matching transactions", f"{len(v):,}")
    kpi(m[1], "Of which labelled laundering", f"{int(v['is_laundering'].sum()):,}")
    kpi(m[2], "Total amount", f"{v['amount_paid'].sum():,.0f}")
    st.write("")

    show_cols = ["tx_id", "timestamp", "from_id", "to_id", "amount_paid", "payment_currency",
                 "payment_format", "risk_score", "is_laundering"]
    table(v.head(1000)[show_cols], hide_index=True, column_config={
        "risk_score": st.column_config.ProgressColumn("Risk score", min_value=0, max_value=100,
                                                      format="%.1f"),
        "amount_paid": st.column_config.NumberColumn("Amount", format="%.2f")})
    st.download_button("⬇ Download filtered (CSV, top 50k)",
                       v.head(50_000)[show_cols].to_csv(index=False), "filtered_transactions.csv")

    if len(v):
        s = v.sample(min(len(v), 20_000), random_state=1).copy()
        s["label"] = np.where(s["is_laundering"] == 1, "Laundering", "Legitimate")
        fig = px.scatter(s, x="amount_paid", y="risk_score", color="label", log_x=True,
                         opacity=.6, color_discrete_map={"Laundering": RED, "Legitimate": BLUE},
                         hover_data=["tx_id", "from_id", "to_id"], title="Amount vs. risk score")
        show(style(fig, 420))

# ===================================================== ENTITY INVESTIGATION
elif page == "👤 Entity Investigation":
    st.subheader("Highest-risk accounts")
    topn = acct.head(20).sort_values("max_risk")
    fig = px.bar(topn, x="max_risk", y="account", orientation="h", color="n_high",
                 color_continuous_scale="Reds", title="Top 20 accounts by maximum risk score",
                 labels={"n_high": "High-risk txns"})
    show(style(fig, 520))

    a = st.selectbox("Investigate account", acct["account"].head(500))
    row = acct[acct["account"] == a].iloc[0]
    c = st.columns(4)
    kpi(c[0], "Max risk", f"{row.max_risk:.1f}")
    kpi(c[1], "Mean risk", f"{row.mean_risk:.1f}")
    kpi(c[2], "Transactions", f"{int(row.n_tx):,}")
    kpi(c[3], "High-risk txns", f"{int(row.n_high):,}")
    st.write("")

    t = tx[(tx["from_id"] == a) | (tx["to_id"] == a)].copy()
    t["direction"] = np.where(t["from_id"] == a, "Outgoing", "Incoming")
    t["counterparty"] = np.where(t["from_id"] == a, t["to_id"], t["from_id"])
    l, r = st.columns(2)
    with l:
        fig = px.scatter(t, x="timestamp", y="amount_paid", color="risk_score", size="risk_score",
                         symbol="direction", color_continuous_scale="OrRd", log_y=True,
                         title="Transaction timeline (size/colour = risk)")
        show(style(fig, 400))
    with r:
        cp = t.groupby("counterparty").agg(n=("tx_id", "size"), total=("amount_paid", "sum"),
                                           max_risk=("risk_score", "max")).reset_index() \
            .sort_values("max_risk", ascending=False).head(15)
        fig = px.bar(cp.sort_values("max_risk"), x="max_risk", y="counterparty", orientation="h",
                     color="total", color_continuous_scale="Blues",
                     title="Top counterparties (colour = total amount)")
        show(style(fig, 400))
    table(t.head(300)[["tx_id", "timestamp", "direction", "counterparty", "amount_paid",
                       "risk_score", "is_laundering"]], hide_index=True)

# =========================================================== NETWORK VIEW
elif page == "🕸️ Network View":
    st.subheader("Transaction network")
    c1, c2, c3 = st.columns([3, 2, 2])
    a = c1.selectbox("Centre account", acct["account"].head(500))
    k = c2.slider("Max transactions", 20, 300, 100)
    hops = c3.radio("Hops", [1, 2], horizontal=True)

    sub = tx[(tx["from_id"] == a) | (tx["to_id"] == a)].nlargest(k, "risk_score")
    if hops == 2 and len(sub):
        nb = set(pd.unique(pd.concat([sub["from_id"], sub["to_id"]]))) - {a}
        nb = list(nb)[:25]
        extra = tx[tx["from_id"].isin(nb) | tx["to_id"].isin(nb)].nlargest(k, "risk_score")
        sub = pd.concat([sub, extra]).drop_duplicates("tx_id")

    risk_of = acct.set_index("account")["max_risk"]
    deg = pd.concat([sub["from_id"], sub["to_id"]]).value_counts()
    net = Network(height="640px", width="100%", directed=True, notebook=False, bgcolor="#FFFFFF")
    net.barnes_hut(gravity=-4000, spring_length=140)
    for n in deg.index:
        rk = float(risk_of.get(n, 0))
        col = "#1B2631" if n == a else (RED if rk >= HIGH else ("#E67E22" if rk >= 80 else BLUE))
        net.add_node(n, label=str(n), color=col, size=14 + min(deg[n], 25) * 1.2,
                     title=f"{n}<br>max risk {rk:.1f}<br>{deg[n]} txns shown")
    for r in sub.itertuples():
        net.add_edge(r.from_id, r.to_id, value=max(r.risk_score / 25, .5),
                     color=RED if r.risk_score >= HIGH else "#BDC3C7",
                     title=f"tx {r.tx_id} · amount {r.amount_paid:,.0f} · risk {r.risk_score:.1f}")
    lg = st.columns(4)
    lg[0].markdown("⚫ centre account"); lg[1].markdown("🔴 account risk ≥ 95")
    lg[2].markdown("🟠 account risk 80–95"); lg[3].markdown("🔵 lower risk · red edges = high-risk txns")
    html = net.generate_html()
    if hasattr(st, "iframe"):          # newer Streamlit
        st.iframe(html, height=660)
    else:                              # older Streamlit
        components.html(html, height=660, scrolling=False)
    st.caption(f"{len(deg)} accounts · {len(sub)} transactions shown")

# ========================================================= MODEL INSIGHTS
elif page == "🧠 Model Insights":
    st.subheader("Model performance")
    if len(res):
        metric_cols = [c for c in ["PR_AUC", "F1", "Precision", "Recall", "P@100", "P@1000"] if c in res]
        long = res.melt(id_vars="model", value_vars=metric_cols, var_name="metric", value_name="value")
        fig = px.bar(long, x="metric", y="value", color="model", barmode="group",
                     title="All models · test-period metrics")
        show(style(fig, 420))
        table(res.round(4), hide_index=True)

    st.subheader("Ranking quality (hybrid risk score)")
    cv = topk_curve(tx["is_laundering"].values)
    fig = go.Figure()
    fig.add_scatter(x=cv["k"], y=cv["precision"], name="Precision@k", line=dict(color=RED, width=3))
    fig.add_scatter(x=cv["k"], y=cv["recall"], name="Recall@k", line=dict(color=BLUE, width=3))
    fig.update_xaxes(type="log", title="Top-k transactions reviewed")
    fig.update_yaxes(tickformat=".0%", title="")
    fig.update_layout(title="What an analyst gets by reviewing the top-k ranked transactions")
    show(style(fig, 400))

    if has_gnn:
        s = tx.sample(min(len(tx), 50_000), random_state=3).copy()
        s["label"] = np.where(s["is_laundering"] == 1, "Laundering", "Legitimate")
        fig = px.scatter(s, x="p_XGBoost", y="p_GraphSAGE", color="label", opacity=.5,
                         color_discrete_map={"Laundering": RED, "Legitimate": BLUE},
                         title="XGBoost vs. GraphSAGE probabilities")
        show(style(fig, 420))

    shap_p = f"{FIG_DIR}/09_shap_summary.png"
    if os.path.exists(shap_p):
        st.subheader("Feature importance (SHAP, XGBoost)")
        st.image(shap_p)
    figs = sorted(glob.glob(f"{FIG_DIR}/0[1-8]_*.png"))
    if figs:
        with st.expander("EDA figures"):
            cols = st.columns(2)
            for i, f in enumerate(figs):
                cols[i % 2].image(f, caption=os.path.basename(f))

# ================================================================= ABOUT
else:
    st.subheader("About this system")
    st.markdown("""
**Goal:** support AML analysts by ranking potentially suspicious transactions and accounts and
showing the network around them. Scores are indicators for prioritisation, not legal findings.

**Pipeline:** IBM AML transactions → preprocessing and temporal 60/20/20 split → transaction +
account features (train-only statistics) → baselines (rule, logistic regression, random forest,
XGBoost) and GraphSAGE edge classifier → hybrid rank-average risk score → this dashboard.

**Limitations:** synthetic data and labels; results are experimental, not evidence of
real-world performance. Class imbalance makes PR-AUC and precision@k the relevant metrics.
""")