"""Portfolio view of the held-out test period."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.charts import label_series, show_chart
from app.data_store import load_investigation_data
from app.settings import COLOUR_CRITICAL, COLOUR_LEGITIMATE, COLOUR_VOLUME, CRITICAL_RISK_MIN
from app.ui import metric_row, page_intro


def render() -> None:
    transactions, _accounts, results = load_investigation_data()
    page_intro(
        "Overview",
        "Held-out test period. Use this page to see alert volume before opening a case.",
    )

    critical = transactions["risk_score"] >= CRITICAL_RISK_MIN
    labelled = int(transactions["is_laundering"].sum())
    critical_count = int(critical.sum())
    labelled_in_critical = int(transactions.loc[critical, "is_laundering"].sum())
    metric_row(
        [
            ("Transactions", f"{len(transactions):,}"),
            ("Laundering labels", f"{labelled:,}"),
            ("Critical alerts", f"{critical_count:,}"),
            ("Alert recall", f"{labelled_in_critical / max(labelled, 1):.1%}"),
            ("Alert precision", f"{labelled_in_critical / max(critical_count, 1):.1%}"),
        ]
    )
    st.caption(
        f"Critical alerts are transactions with a risk score of {CRITICAL_RISK_MIN:.0f} or higher. "
        "Recall and precision below use that same threshold."
    )

    comparison, distribution = st.columns(2)
    with comparison:
        _model_comparison(results)
    with distribution:
        _score_distribution(transactions)

    volume, formats = st.columns(2)
    with volume:
        _daily_volume(transactions)
    with formats:
        _format_rates(transactions)


def _model_comparison(results: pd.DataFrame) -> None:
    if results.empty or "PR_AUC" not in results.columns:
        st.info("Model result files are not available in reports/.")
        return
    ordered = results.sort_values("PR_AUC", ascending=True)
    figure = px.bar(
        ordered,
        x="PR_AUC",
        y="model",
        orientation="h",
        text=ordered["PR_AUC"].round(3),
        title="PR-AUC by model",
    )
    figure.update_traces(marker_color="#1B4F72", textposition="outside")
    show_chart(figure)
    st.caption("PR-AUC is the primary comparison because laundering labels are rare.")


def _score_distribution(transactions: pd.DataFrame) -> None:
    sample = transactions.sample(min(len(transactions), 200_000), random_state=42)
    sample = sample.assign(label=label_series(sample["is_laundering"]))
    figure = px.histogram(
        sample,
        x="risk_score",
        color="label",
        nbins=50,
        histnorm="percent",
        barmode="overlay",
        opacity=0.7,
        log_y=True,
        color_discrete_map={"Laundering": COLOUR_CRITICAL, "Legitimate": COLOUR_LEGITIMATE},
        title="Risk score distribution",
    )
    show_chart(figure)


def _daily_volume(transactions: pd.DataFrame) -> None:
    daily = (
        transactions.assign(day=transactions["timestamp"].dt.date)
        .groupby("day", as_index=False)
        .agg(
            volume=("tx_id", "size"),
            critical=("risk_score", lambda scores: int((scores >= CRITICAL_RISK_MIN).sum())),
        )
    )
    figure = go.Figure()
    figure.add_bar(x=daily["day"], y=daily["volume"], name="All transactions", marker_color=COLOUR_VOLUME)
    figure.add_scatter(
        x=daily["day"],
        y=daily["critical"],
        name="Critical risk",
        yaxis="y2",
        line=dict(color=COLOUR_CRITICAL, width=2.5),
    )
    figure.update_layout(
        title="Daily volume and critical alerts",
        yaxis2=dict(overlaying="y", side="right", showgrid=False, title="Critical alerts"),
    )
    show_chart(figure)


def _format_rates(transactions: pd.DataFrame) -> None:
    summary = (
        transactions.groupby("payment_format", as_index=False)
        .agg(average_risk=("risk_score", "mean"), laundering_rate=("is_laundering", "mean"))
        .sort_values("laundering_rate")
    )
    figure = px.bar(
        summary,
        x="laundering_rate",
        y="payment_format",
        orientation="h",
        color="average_risk",
        color_continuous_scale="Reds",
        title="Laundering rate by format",
    )
    figure.update_xaxes(tickformat=".2%", title="Labelled laundering rate")
    figure.update_yaxes(title="")
    figure.update_coloraxes(colorbar_title="Avg risk")
    show_chart(figure)
