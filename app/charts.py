"""Shared Plotly layout so every page uses the same chart language."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.settings import COLOUR_LEGITIMATE, COLOUR_NAVY


def apply_layout(figure: go.Figure, height: int = 380) -> go.Figure:
    figure.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=8, r=8, t=48, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="sans-serif", color="#1B2631", size=12),
        title=dict(font=dict(size=15, color=COLOUR_NAVY)),
        legend=dict(orientation="h", y=1.14, x=0, title_text=""),
        colorway=[COLOUR_NAVY, "#922B21", "#B9770E", COLOUR_LEGITIMATE],
    )
    figure.update_xaxes(showgrid=False)
    figure.update_yaxes(gridcolor="#EEF1F4")
    return figure


def show_chart(figure: go.Figure, height: int = 380) -> None:
    apply_layout(figure, height)
    st.plotly_chart(figure, width="stretch")


def label_series(flags: pd.Series) -> pd.Series:
    labels = np.where(flags.astype(int).to_numpy() == 1, "Laundering", "Legitimate")
    return pd.Series(labels, index=flags.index)
