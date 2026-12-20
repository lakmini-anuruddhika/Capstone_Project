"""Ranked transaction queue."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from app.charts import label_series, show_chart
from app.data_store import filter_transactions, load_investigation_data
from app.settings import (
    CHART_SAMPLE_CAP,
    COLOUR_CRITICAL,
    COLOUR_LEGITIMATE,
    CRITICAL_RISK_MIN,
    DOWNLOAD_ROW_CAP,
    TABLE_PREVIEW_ROWS,
)
from app.ui import metric_row, page_intro, present_transactions, show_table, transaction_column_config


def render() -> None:
    transactions, _accounts, _results = load_investigation_data()
    page_intro(
        "Transactions",
        "Review the ranked queue. Filters apply to the test period only.",
    )

    with st.container(border=True):
        minimum_risk, formats, currencies, labelled_only = _primary_filters(transactions)
        amount_range, date_range = _secondary_filters(transactions)

    view = filter_transactions(
        transactions,
        minimum_risk=minimum_risk,
        payment_formats=formats,
        currencies=currencies,
        labelled_only=labelled_only,
        amount_range=amount_range,
        date_range=date_range,
    )

    metric_row(
        [
            ("Matching transactions", f"{len(view):,}"),
            ("Labelled laundering", f"{int(view['is_laundering'].sum()):,}"),
            ("Amount paid", f"{view['amount_paid'].sum():,.0f}"),
        ]
    )

    if view.empty:
        st.info("No transactions match these filters. Lower the risk threshold or clear a filter.")
        return

    preview = present_transactions(view, TABLE_PREVIEW_ROWS)
    show_table(preview, column_config=transaction_column_config())
    if len(view) > TABLE_PREVIEW_ROWS:
        st.caption(f"Showing the first {TABLE_PREVIEW_ROWS:,} of {len(view):,} matching transactions.")

    export = present_transactions(view, DOWNLOAD_ROW_CAP)
    st.download_button(
        "Download filtered queue (CSV)",
        export.to_csv(index=False),
        file_name="aml_filtered_transactions.csv",
        mime="text/csv",
    )

    sample = view.sample(min(len(view), CHART_SAMPLE_CAP), random_state=1).copy()
    sample["label"] = label_series(sample["is_laundering"])
    figure = px.scatter(
        sample,
        x="amount_paid",
        y="risk_score",
        color="label",
        log_x=True,
        opacity=0.65,
        color_discrete_map={"Laundering": COLOUR_CRITICAL, "Legitimate": COLOUR_LEGITIMATE},
        hover_data=["tx_id", "from_id", "to_id", "risk_band"],
        title="Amount paid against risk score",
    )
    figure.update_xaxes(title="Amount paid (log scale)")
    figure.update_yaxes(title="Risk score")
    show_chart(figure, height=420)


def _primary_filters(transactions):
    risk, formats, currencies, labelled = st.columns([2, 2, 2, 2])
    minimum_risk = risk.slider("Minimum risk score", 0.0, 100.0, CRITICAL_RISK_MIN, step=1.0)
    selected_formats = formats.multiselect(
        "Payment format",
        sorted(transactions["payment_format"].dropna().unique()),
        placeholder="All formats",
    )
    selected_currencies = currencies.multiselect(
        "Currency",
        sorted(transactions["payment_currency"].dropna().unique()),
        placeholder="All currencies",
    )
    labelled_only = labelled.checkbox("Labelled laundering only")
    return minimum_risk, selected_formats, selected_currencies, labelled_only


def _secondary_filters(transactions):
    amount_col, date_col = st.columns(2)
    amount_min = float(transactions["amount_paid"].min())
    amount_max = float(transactions["amount_paid"].max())
    amount_range = amount_col.slider(
        "Amount paid",
        min_value=amount_min,
        max_value=amount_max,
        value=(amount_min, amount_max),
    )
    start = transactions["timestamp"].min().date()
    end = transactions["timestamp"].max().date()
    date_range = date_col.date_input("Posted between", value=(start, end), min_value=start, max_value=end)
    return amount_range, date_range
