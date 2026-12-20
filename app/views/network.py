"""Local transaction network around one account."""

from __future__ import annotations

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from pyvis.network import Network

from app.data_store import load_investigation_data, neighbourhood
from app.settings import (
    ACCOUNT_PREVIEW,
    COLOUR_CRITICAL,
    COLOUR_HIGH,
    COLOUR_NAVY,
    CRITICAL_RISK_MIN,
    HIGH_RISK_MIN,
    NETWORK_NEIGHBOUR_CAP,
)
from app.ui import page_intro


def render() -> None:
    transactions, accounts, _results = load_investigation_data()
    page_intro(
        "Network",
        "Inspect the accounts and payments connected to a selected centre account.",
    )

    with st.container(border=True):
        centre_col, limit_col, hop_col = st.columns([3, 2, 2])
        account_id = centre_col.selectbox(
            "Centre account",
            accounts["account"].head(ACCOUNT_PREVIEW),
            help=f"Search within the {ACCOUNT_PREVIEW} highest-risk accounts.",
        )
        max_transactions = limit_col.slider("Transactions per hop", min_value=20, max_value=300, value=80, step=10)
        hops = hop_col.radio("Depth", options=[1, 2], horizontal=True, format_func=lambda hop: f"{hop} hop")

    edges = neighbourhood(
        transactions,
        account_id,
        max_transactions=max_transactions,
        hops=int(hops),
        neighbour_cap=NETWORK_NEIGHBOUR_CAP,
    )
    if edges.empty:
        st.info("No scored transactions touch this account.")
        return

    risk_by_account = accounts.set_index("account")["max_risk"]
    degree = pd.concat([edges["from_id"], edges["to_id"]], ignore_index=True).value_counts()
    html = _network_html(edges, account_id, risk_by_account, degree)
    components.html(html, height=680, scrolling=False)
    st.caption(f"{len(degree):,} accounts · {len(edges):,} transactions in view.")


def _network_html(
    edges: pd.DataFrame,
    centre: str,
    risk_by_account: pd.Series,
    degree: pd.Series,
) -> str:
    graph = Network(
        height="640px",
        width="100%",
        directed=True,
        notebook=False,
        bgcolor="#FFFFFF",
        font_color="#1B2631",
        cdn_resources="in_line",
    )
    graph.barnes_hut(gravity=-4000, spring_length=140)
    for node in degree.index:
        risk = float(risk_by_account.get(node, 0.0))
        graph.add_node(
            node,
            label=str(node),
            color=_node_colour(node, centre, risk),
            size=16 + min(int(degree[node]), 25) * 1.1,
            title=f"{node}<br>Maximum risk {risk:.1f}<br>{int(degree[node])} transactions shown",
        )
    for row in edges.itertuples(index=False):
        graph.add_edge(
            row.from_id,
            row.to_id,
            value=max(float(row.risk_score) / 25, 0.4),
            color=COLOUR_CRITICAL if row.risk_score >= CRITICAL_RISK_MIN else "#D5D8DC",
            title=(
                f"Transaction {row.tx_id}<br>"
                f"Amount {row.amount_paid:,.0f}<br>"
                f"Risk {row.risk_score:.1f} · {row.risk_band}"
            ),
        )
    return graph.generate_html()


def _node_colour(node: str, centre: str, risk: float) -> str:
    if node == centre:
        return COLOUR_NAVY
    if risk >= CRITICAL_RISK_MIN:
        return COLOUR_CRITICAL
    if risk >= HIGH_RISK_MIN:
        return COLOUR_HIGH
    return "#5D6D7E"
