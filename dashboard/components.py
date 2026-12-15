"""Reusable Plotly chart and KPI card components for the SOC dashboard."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

DARK_TEMPLATE = "plotly_dark"


def render_kpi_cards(kpis: dict[str, int]) -> None:
    """Render the 7 SOC KPI cards in a responsive row."""
    items = [
        ("Total Alerts", kpis["total"]),
        ("New", kpis["new"]),
        ("Investigating", kpis["investigating"]),
        ("Resolved", kpis["resolved"]),
        ("False Positive", kpis["false_positive"]),
        ("High Severity", kpis["high"]),
        ("Critical Severity", kpis["critical"]),
    ]
    cols = st.columns(len(items))
    for col, (label, val) in zip(cols, items):
        col.markdown(
            f'<div class="kpi-card"><div class="kpi-label">{label}</div>'
            f'<div class="kpi-value">{val}</div></div>',
            unsafe_allow_html=True,
        )


def render_overview_charts(df: pd.DataFrame) -> None:
    """Render overview charts for severity, status, class, risk, and timeline."""
    c1, c2 = st.columns(2)
    with c1:
        sev_counts = df["severity"].value_counts().reset_index()
        sev_counts.columns = ["severity", "count"]
        fig = px.bar(
            sev_counts,
            x="severity",
            y="count",
            color="severity",
            title="Alerts by Severity",
            template=DARK_TEMPLATE,
            color_discrete_map={"Critical": "#ff4b4b", "High": "#ffa421"},
        )
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        st_counts = df["status"].value_counts().reset_index()
        st_counts.columns = ["status", "count"]
        fig = px.bar(
            st_counts,
            x="status",
            y="count",
            color="status",
            title="Alerts by Status",
            template=DARK_TEMPLATE,
        )
        st.plotly_chart(fig, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        cls_counts = df["predicted_class"].value_counts().reset_index()
        cls_counts.columns = ["predicted_class", "count"]
        fig = px.bar(
            cls_counts,
            x="predicted_class",
            y="count",
            title="Predicted Attack-Class Distribution",
            template=DARK_TEMPLATE,
        )
        st.plotly_chart(fig, use_container_width=True)

    with c4:
        fig = px.histogram(
            df,
            x="risk_score",
            nbins=20,
            title="Risk Score Distribution",
            template=DARK_TEMPLATE,
        )
        st.plotly_chart(fig, use_container_width=True)

    timeline_df = df.copy()
    timeline_df["created_dt"] = pd.to_datetime(timeline_df["created_at"], errors="coerce")
    timeline_df = timeline_df.dropna(subset=["created_dt"]).sort_values("created_dt")
    if not timeline_df.empty:
        tl = (
            timeline_df.set_index("created_dt")
            .resample("1min")
            .size()
            .reset_index(name="alerts")
        )
        fig = px.line(
            tl,
            x="created_dt",
            y="alerts",
            markers=True,
            title="Alert Creation Timeline",
            template=DARK_TEMPLATE,
        )
        st.plotly_chart(fig, use_container_width=True)


def render_analytics_charts(df: pd.DataFrame) -> None:
    """Render detailed threat analytics charts."""
    render_overview_charts(df)

    avg_risk = (
        df.groupby("predicted_class", as_index=False)["risk_score"]
        .mean()
        .rename(columns={"risk_score": "avg_risk_score"})
    )
    fig = px.bar(
        avg_risk,
        x="predicted_class",
        y="avg_risk_score",
        title="Average Risk Score by Predicted Class",
        template=DARK_TEMPLATE,
    )
    st.plotly_chart(fig, use_container_width=True)
