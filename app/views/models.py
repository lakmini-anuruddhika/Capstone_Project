"""Model comparison and ranking quality for the test period."""

from __future__ import annotations

from pathlib import Path

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.charts import label_series, show_chart
from app.data_store import load_investigation_data, precision_recall_at_k
from app.settings import COLOUR_CRITICAL, COLOUR_LEGITIMATE, COLOUR_NAVY, FIGURES_DIR
from app.ui import page_intro, show_table

METRIC_COLUMNS = ["PR_AUC", "ROC_AUC", "F1", "Precision", "Recall", "P@100", "P@1000"]
PERCENT_COLUMNS = {"F1", "Precision", "Recall", "P@100", "P@1000"}


def render() -> None:
    transactions, _accounts, results = load_investigation_data()
    page_intro(
        "Model performance",
        "Compare the batch models on the same held-out period. The console ranks cases with the hybrid risk score.",
    )

    if results.empty:
        st.info("No files matching reports/results_*.csv were found.")
    else:
        _metric_chart(results)
        show_table(_format_results(results))

    st.subheader("Ranking quality")
    st.caption("Precision and recall if an analyst reviews the top k transactions by hybrid risk score.")
    curve = precision_recall_at_k(transactions["is_laundering"].to_numpy())
    figure = go.Figure()
    figure.add_scatter(x=curve["k"], y=curve["precision"], name="Precision at k", line=dict(color=COLOUR_CRITICAL, width=2.5))
    figure.add_scatter(x=curve["k"], y=curve["recall"], name="Recall at k", line=dict(color=COLOUR_NAVY, width=2.5))
    figure.update_xaxes(type="log", title="Transactions reviewed (top k)")
    figure.update_yaxes(tickformat=".0%", title="")
    figure.update_layout(title="Review yield of the ranked queue")
    show_chart(figure, height=420)

    if "p_XGBoost" in transactions.columns and "p_GraphSAGE" in transactions.columns:
        sample = transactions.sample(min(len(transactions), 50_000), random_state=3).copy()
        sample["label"] = label_series(sample["is_laundering"])
        scatter = px.scatter(
            sample,
            x="p_XGBoost",
            y="p_GraphSAGE",
            color="label",
            opacity=0.45,
            color_discrete_map={"Laundering": COLOUR_CRITICAL, "Legitimate": COLOUR_LEGITIMATE},
            title="XGBoost probability against GraphSAGE probability",
        )
        scatter.update_xaxes(title="XGBoost")
        scatter.update_yaxes(title="GraphSAGE")
        show_chart(scatter, height=440)

    _figure_gallery()


def _metric_chart(results) -> None:
    available = [column for column in METRIC_COLUMNS if column in results.columns]
    long = results.melt(id_vars="model", value_vars=available, var_name="metric", value_name="value")
    figure = px.bar(
        long,
        x="metric",
        y="value",
        color="model",
        barmode="group",
        title="Test-period metrics",
    )
    show_chart(figure, height=440)


def _format_results(results):
    display = results.copy()
    for column in display.columns:
        if column in PERCENT_COLUMNS or column in {"PR_AUC", "ROC_AUC"}:
            display[column] = display[column].map(lambda value: round(float(value), 4))
    return display


def _figure_gallery() -> None:
    shap_path = FIGURES_DIR / "09_shap_summary.png"
    if shap_path.is_file():
        st.subheader("What drives the XGBoost score")
        st.caption("SHAP values on a sample of test transactions. Red pushes the score up.")
        st.image(str(shap_path))

    figures = sorted(Path(FIGURES_DIR).glob("0[1-8]_*.png"))
    if not figures:
        return
    with st.expander("Exploratory figures from the batch pipeline"):
        columns = st.columns(2)
        for index, path in enumerate(figures):
            columns[index % 2].image(str(path), caption=path.stem.replace("_", " "))
