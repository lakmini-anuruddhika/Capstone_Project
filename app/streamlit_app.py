"""AML investigation console.

Run from the repository root:

    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from app.data_store import scores_available
from app.theme import classification_banner, inject_styles
from app.views.about import render as render_about
from app.views.entities import render as render_entities
from app.views.models import render as render_models
from app.views.network import render as render_network
from app.views.overview import render as render_overview
from app.views.transactions import render as render_transactions

st.set_page_config(
    page_title="AML Investigation Console",
    page_icon=":material/policy:",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_styles()
st.sidebar.caption(
    "Scores prioritise review. They are not a legal determination. "
    "The underlying transactions are synthetic."
)

if not scores_available():
    classification_banner()
    st.title("AML Investigation Console")
    st.error(
        "Scored transactions were not found. From the repository root, run the batch pipeline "
        "through `python -m src.scoring.risk_score`, then reload this page."
    )
    st.stop()

classification_banner()
navigation = st.navigation(
    [
        st.Page(
            render_overview,
            title="Overview",
            icon=":material/space_dashboard:",
            url_path="overview",
            default=True,
        ),
        st.Page(render_transactions, title="Transactions", icon=":material/receipt_long:", url_path="transactions"),
        st.Page(render_entities, title="Entities", icon=":material/account_balance:", url_path="entities"),
        st.Page(render_network, title="Network", icon=":material/hub:", url_path="network"),
        st.Page(render_models, title="Model performance", icon=":material/monitoring:", url_path="model-performance"),
        st.Page(render_about, title="About", icon=":material/info:", url_path="about"),
    ],
    position="sidebar",
)
navigation.run()
