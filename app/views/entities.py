"""Account-level case view."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from app.charts import show_chart
from app.data_store import account_activity, load_investigation_data
from app.settings import ACCOUNT_PREVIEW, ENTITY_CHART_CAP, TABLE_PREVIEW_ROWS
from app.ui import metric_row, page_intro, show_table, transaction_column_config


def render() -> None:
    transactions, accounts, _results = load_investigation_data()
    page_intro(
        "Entities",
        "Accounts are ranked by the highest transaction risk observed in the test period.",
    )

    leading = accounts.head(20).sort_values("max_risk")
    figure = px.bar(
        leading,
        x="max_risk",
        y="account",
        orientation="h",
        color="n_high",
        color_continuous_scale="Reds",
        title="Top 20 accounts by maximum risk",
        labels={"max_risk": "Maximum risk", "account": "Account", "n_high": "Critical transactions"},
    )
    show_chart(figure, height=520)

    candidates = accounts.head(ACCOUNT_PREVIEW)
    account_id = st.selectbox(
        "Account",
        candidates["account"],
        help=f"Search within the {ACCOUNT_PREVIEW} highest-risk accounts.",
    )
    profile = candidates[candidates["account"] == account_id].iloc[0]
    metric_row(
        [
            ("Maximum risk", f"{profile.max_risk:.1f}"),
            ("Mean risk", f"{profile.mean_risk:.1f}"),
            ("Transactions", f"{int(profile.n_tx):,}"),
            ("Critical transactions", f"{int(profile.n_high):,}"),
        ]
    )
    if "n_laundering_labelled" in profile.index:
        st.caption(
            f"Labelled laundering transactions touching this account: "
            f"{int(profile.n_laundering_labelled):,}."
        )

    activity = account_activity(transactions, account_id)
    if activity.empty:
        st.info("This account has no transactions in the scored test extract.")
        return

    timeline, counterparties = st.columns(2)
    chart_rows = activity.head(ENTITY_CHART_CAP)
    with timeline:
        scatter = px.scatter(
            chart_rows,
            x="timestamp",
            y="amount_paid",
            color="risk_score",
            size="risk_score",
            symbol="direction",
            color_continuous_scale="Reds",
            log_y=True,
            title="Transaction timeline",
        )
        scatter.update_yaxes(title="Amount paid")
        show_chart(scatter, height=420)
    with counterparties:
        summary = (
            activity.groupby("counterparty", as_index=False)
            .agg(transactions=("tx_id", "size"), amount=("amount_paid", "sum"), max_risk=("risk_score", "max"))
            .sort_values("max_risk", ascending=False)
            .head(15)
            .sort_values("max_risk")
        )
        bars = px.bar(
            summary,
            x="max_risk",
            y="counterparty",
            orientation="h",
            color="amount",
            color_continuous_scale="Blues",
            title="Counterparties by maximum risk",
            labels={"max_risk": "Maximum risk", "counterparty": "Counterparty", "amount": "Amount"},
        )
        show_chart(bars, height=420)

    if len(activity) > ENTITY_CHART_CAP:
        st.caption(f"Charts show the {ENTITY_CHART_CAP:,} highest-risk transactions for this account.")

    display_columns = [
        "tx_id",
        "timestamp",
        "direction",
        "counterparty",
        "amount_paid",
        "risk_score",
        "risk_band",
        "is_laundering",
    ]
    show_table(
        activity.loc[:, display_columns].head(min(TABLE_PREVIEW_ROWS, 300)),
        column_config=transaction_column_config(),
    )
