"""Reusable page elements."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.settings import TRANSACTION_COLUMNS


def page_intro(title: str, description: str) -> None:
    st.title(title)
    st.caption(description)


def metric_row(items: list[tuple[str, str]]) -> None:
    columns = st.columns(len(items))
    for column, (label, value) in zip(columns, items):
        column.metric(label, value, border=True)


def show_table(frame: pd.DataFrame, **kwargs) -> None:
    st.dataframe(frame, width="stretch", hide_index=True, **kwargs)


def transaction_column_config() -> dict:
    return {
        "tx_id": st.column_config.NumberColumn("Transaction ID", format="%d"),
        "timestamp": st.column_config.DatetimeColumn("Timestamp", format="YYYY-MM-DD HH:mm"),
        "from_id": st.column_config.TextColumn("Originator"),
        "to_id": st.column_config.TextColumn("Beneficiary"),
        "amount_paid": st.column_config.NumberColumn("Amount paid", format="%,.2f"),
        "payment_currency": st.column_config.TextColumn("Currency"),
        "payment_format": st.column_config.TextColumn("Payment format"),
        "risk_score": st.column_config.ProgressColumn(
            "Risk score", min_value=0, max_value=100, format="%.1f"
        ),
        "risk_band": st.column_config.TextColumn("Risk band"),
        "is_laundering": st.column_config.CheckboxColumn("Labelled laundering"),
        "direction": st.column_config.TextColumn("Direction"),
        "counterparty": st.column_config.TextColumn("Counterparty"),
    }


def present_transactions(frame: pd.DataFrame, limit: int) -> pd.DataFrame:
    columns = [name for name in TRANSACTION_COLUMNS if name in frame.columns]
    return frame.loc[:, columns].head(limit)
