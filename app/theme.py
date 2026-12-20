"""Visual system for the investigation console."""

from __future__ import annotations

import streamlit as st

STYLES = """
<style>
.block-container {
    padding-top: 1.1rem;
    padding-bottom: 2.4rem;
    max-width: 1240px;
}
[data-testid="stSidebar"] {
    border-right: 1px solid #E5E8EB;
}
.aml-banner {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 1.25rem;
    padding: 0.75rem 1rem;
    margin-bottom: 0.85rem;
    background: #FFFFFF;
    border: 1px solid #E5E8EB;
    border-left: 4px solid #1B4F72;
    border-radius: 8px;
}
.aml-banner strong {
    color: #1B2631;
    font-size: 0.92rem;
    font-weight: 650;
}
.aml-banner p {
    margin: 0.15rem 0 0 0;
    color: #5D6D7E;
    font-size: 0.84rem;
    line-height: 1.4;
}
.aml-pills { display: flex; gap: 0.35rem; flex-shrink: 0; }
.aml-pill {
    font-size: 0.68rem;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    font-weight: 650;
    padding: 0.22rem 0.5rem;
    border-radius: 999px;
    background: #EAF2F8;
    color: #1B4F72;
}
footer { visibility: hidden; }
</style>
"""


def inject_styles() -> None:
    st.markdown(STYLES, unsafe_allow_html=True)


def classification_banner() -> None:
    st.markdown(
        """
        <div class="aml-banner">
          <div>
            <strong>AML Investigation Console</strong>
            <p>Scores rank cases for human review. They are not a determination of money laundering.</p>
          </div>
          <div class="aml-pills">
            <div class="aml-pill">Synthetic data</div>
            <div class="aml-pill">Test period</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
