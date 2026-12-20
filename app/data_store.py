"""Load scored outputs and apply analyst filters."""

from __future__ import annotations

import glob
from datetime import date

import numpy as np
import pandas as pd
import streamlit as st

from app.settings import (
    ACCOUNTS_PATH,
    CRITICAL_RISK_MIN,
    HIGH_RISK_MIN,
    MEDIUM_RISK_MIN,
    RESULTS_GLOB,
    SCORES_PATH,
)


def scores_available() -> bool:
    return SCORES_PATH.is_file() and ACCOUNTS_PATH.is_file()


def assign_risk_band(scores: pd.Series) -> pd.Series:
    """Map a 0–100 risk score to a review band."""
    bands = pd.cut(
        scores,
        bins=[-np.inf, MEDIUM_RISK_MIN, HIGH_RISK_MIN, CRITICAL_RISK_MIN, np.inf],
        labels=["Low", "Medium", "High", "Critical"],
        right=False,
    )
    return bands.astype(str).replace("nan", "Low")


@st.cache_data(show_spinner="Loading investigation data...")
def load_investigation_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    transactions = pd.read_parquet(SCORES_PATH)
    transactions = transactions.sort_values(
        ["risk_score", "tx_id"], ascending=[False, True]
    ).reset_index(drop=True)
    transactions["risk_band"] = assign_risk_band(transactions["risk_score"])
    accounts = pd.read_parquet(ACCOUNTS_PATH)
    return transactions, accounts, load_model_results()


def load_model_results() -> pd.DataFrame:
    files = sorted(glob.glob(RESULTS_GLOB))
    if not files:
        return pd.DataFrame()
    return pd.concat([pd.read_csv(path) for path in files], ignore_index=True)


def precision_recall_at_k(labels: np.ndarray, n_points: int = 70) -> pd.DataFrame:
    """Cumulative precision and recall. `labels` must be sorted by descending risk."""
    labels = np.asarray(labels)
    cumulative = np.cumsum(labels)
    if len(labels) == 0:
        return pd.DataFrame(columns=["k", "precision", "recall"])
    ks = np.unique(np.geomspace(10, len(labels), n_points).astype(int))
    ks = ks[(ks >= 1) & (ks <= len(labels))]
    positives = max(float(cumulative[-1]), 1.0)
    return pd.DataFrame(
        {
            "k": ks,
            "precision": cumulative[ks - 1] / ks,
            "recall": cumulative[ks - 1] / positives,
        }
    )


def filter_transactions(
    transactions: pd.DataFrame,
    *,
    minimum_risk: float,
    payment_formats: list[str],
    currencies: list[str],
    labelled_only: bool,
    amount_range: tuple[float, float],
    date_range: tuple[date, date] | date | None,
) -> pd.DataFrame:
    """Apply the transaction-explorer filters. Empty lists mean 'all values'."""
    view = transactions[
        (transactions["risk_score"] >= minimum_risk)
        & transactions["amount_paid"].between(amount_range[0], amount_range[1])
    ]
    if payment_formats:
        view = view[view["payment_format"].isin(payment_formats)]
    if currencies:
        view = view[view["payment_currency"].isin(currencies)]
    if labelled_only:
        view = view[view["is_laundering"] == 1]
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start, end = date_range
        posted_on = view["timestamp"].dt.date
        view = view[(posted_on >= start) & (posted_on <= end)]
    return view


def account_activity(transactions: pd.DataFrame, account_id: str) -> pd.DataFrame:
    activity = transactions[
        (transactions["from_id"] == account_id) | (transactions["to_id"] == account_id)
    ].copy()
    activity["direction"] = np.where(activity["from_id"] == account_id, "Outgoing", "Incoming")
    activity["counterparty"] = np.where(
        activity["from_id"] == account_id, activity["to_id"], activity["from_id"]
    )
    return activity


def neighbourhood(
    transactions: pd.DataFrame,
    account_id: str,
    *,
    max_transactions: int,
    hops: int,
    neighbour_cap: int,
) -> pd.DataFrame:
    """Highest-risk edges around an account, optionally expanded by one hop."""
    first_hop = transactions[
        (transactions["from_id"] == account_id) | (transactions["to_id"] == account_id)
    ].nlargest(max_transactions, "risk_score")
    if hops < 2 or first_hop.empty:
        return first_hop
    neighbours = pd.unique(pd.concat([first_hop["from_id"], first_hop["to_id"]]))
    neighbours = [node for node in neighbours if node != account_id][:neighbour_cap]
    second_hop = transactions[
        transactions["from_id"].isin(neighbours) | transactions["to_id"].isin(neighbours)
    ].nlargest(max_transactions, "risk_score")
    return pd.concat([first_hop, second_hop], ignore_index=True).drop_duplicates("tx_id")
