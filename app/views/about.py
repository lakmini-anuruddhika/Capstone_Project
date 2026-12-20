"""System scope, method, and limits."""

from __future__ import annotations

import streamlit as st

from app.data_store import load_investigation_data
from app.ui import page_intro


def render() -> None:
    transactions, accounts, _results = load_investigation_data()
    page_intro(
        "About",
        "Scope of this console and the batch pipeline that feeds it.",
    )

    start = transactions["timestamp"].min()
    end = transactions["timestamp"].max()
    st.markdown(
        f"""
**Purpose.** The console helps an analyst prioritise transactions and accounts and inspect
the relationships around them. A high score is a reason to review a case. It is not a finding
that money laundering occurred.

**What is on screen.** {len(transactions):,} scored test transactions and {len(accounts):,} accounts,
from {start:%d %b %Y} to {end:%d %b %Y}.

**How the score is produced.**
1. IBM synthetic AML transactions are cleaned and split in time (60% train, 20% validation, 20% test).
2. Transaction features and account statistics are built from the training window only.
3. A rule, logistic regression, random forest, and XGBoost score each test transaction.
4. A GraphSAGE edge classifier scores the same transactions from the account graph.
5. The displayed risk score is the average percentile rank of the XGBoost and GraphSAGE scores, scaled to 0–100.

**Risk bands.** Critical is 95 and above, High is 80–95, Medium is 50–80, and Low is below 50.
Critical is the default queue threshold.

**Limits.** The source data and labels are synthetic. Metrics describe this dataset, not a live bank.
Class imbalance is severe, so precision-recall and precision at a review budget matter more than accuracy.
        """
    )
    st.info(
        "Regenerate the files in data/processed by running the batch modules listed in the project README, "
        "then restart this console."
    )
