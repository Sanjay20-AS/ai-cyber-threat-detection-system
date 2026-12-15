"""Streamlit SOC Dashboard application for local simulated alert monitoring."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from dashboard.components import (
    render_analytics_charts,
    render_kpi_cards,
    render_overview_charts,
)
from dashboard.data_service import (
    VALID_SEVERITIES,
    VALID_STATUSES,
    compute_kpis,
    database_exists,
    fetch_alerts,
    get_alert_by_id,
    update_alert_record,
)
from dashboard.styles import SOC_CSS
from src.database import DEFAULT_DB_PATH

st.set_page_config(
    page_title="AI Cybersecurity SOC Dashboard",
    page_icon="🛡️",
    layout="wide",
)
st.markdown(SOC_CSS, unsafe_allow_html=True)

PAGES = [
    "SOC Overview",
    "Alert Monitoring",
    "Threat Analytics",
    "Incident Investigation",
]

if "nav_page" not in st.session_state:
    st.session_state["nav_page"] = "SOC Overview"
if "selected_alert_id" not in st.session_state:
    st.session_state["selected_alert_id"] = None

with st.sidebar:
    st.title("🛡️ SOC Console")
    page = st.radio("Navigation", PAGES, key="nav_page")
    if st.button("🔄 Refresh Data", use_container_width=True):
        st.rerun()
    st.caption(f"Database: `{DEFAULT_DB_PATH}`")

st.markdown(
    '<div class="soc-banner"><strong>LOCAL SOC MONITORING</strong> — '
    "Displaying stored alerts from local simulation and offline inference. "
    "Not live production network traffic.</div>",
    unsafe_allow_html=True,
)

if not database_exists(DEFAULT_DB_PATH):
    st.warning(
        f"Alert database not found at `{DEFAULT_DB_PATH}`. "
        "Run `python -m src.run_alert_ingestion --input <simulation.jsonl>` to initialize and ingest alerts."
    )
    st.stop()

df_all = fetch_alerts(DEFAULT_DB_PATH)

if page == "SOC Overview":
    st.header("SOC Overview")
    if df_all.empty:
        st.info("No alerts stored in the database yet.")
    else:
        render_kpi_cards(compute_kpis(df_all))
        st.divider()
        render_overview_charts(df_all)

elif page == "Alert Monitoring":
    st.header("Alert Monitoring")
    if df_all.empty:
        st.info("No alerts stored in the database yet.")
    else:
        f1, f2, f3, f4 = st.columns(4)
        with f1:
            sev_filter = st.selectbox("Severity", ["All", *VALID_SEVERITIES])
        with f2:
            status_filter = st.selectbox("Status", ["All", *VALID_STATUSES])
        with f3:
            classes = sorted(df_all["predicted_class"].dropna().unique().tolist())
            cls_filter = st.selectbox("Predicted Class", ["All", *classes])
        with f4:
            search_id = st.text_input("Search Alert ID", "")

        df_filtered = fetch_alerts(
            DEFAULT_DB_PATH,
            severity=sev_filter,
            status=status_filter,
            predicted_class=cls_filter,
            search_id=search_id,
        )
        display_cols = [
            "alert_id",
            "created_at",
            "scenario_label",
            "predicted_class",
            "confidence",
            "risk_score",
            "severity",
            "status",
            "is_synthetic",
        ]
        st.dataframe(df_filtered[display_cols], use_container_width=True, hide_index=True)

        if not df_filtered.empty:
            chosen = st.selectbox(
                "Select Alert for Investigation",
                df_filtered["alert_id"].tolist(),
            )
            def _open_investigation(alert_id: str) -> None:
                st.session_state["selected_alert_id"] = alert_id
                st.session_state["nav_page"] = "Incident Investigation"

            st.button(
                "Open in Incident Investigation",
                on_click=_open_investigation,
                args=(chosen,),
            )

elif page == "Threat Analytics":
    st.header("Threat Analytics")
    if df_all.empty:
        st.info("No alerts available for analytics.")
    else:
        render_analytics_charts(df_all)

elif page == "Incident Investigation":
    st.header("Incident Investigation")
    if df_all.empty:
        st.info("No alerts available to investigate.")
    else:
        alert_ids = df_all["alert_id"].tolist()
        default_idx = 0
        if st.session_state.get("selected_alert_id") in alert_ids:
            default_idx = alert_ids.index(st.session_state["selected_alert_id"])

        selected_id = st.selectbox("Select Alert ID", alert_ids, index=default_idx)
        alert = get_alert_by_id(DEFAULT_DB_PATH, selected_id)
        if alert is None:
            st.error(f"Alert `{selected_id}` not found.")
        else:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Predicted Class", str(alert["predicted_class"]))
            c2.metric("Scenario Label (Sim)", str(alert["scenario_label"]))
            c3.metric("Risk Score", f"{alert['risk_score']:.2f}")
            c4.metric("Severity", str(alert["severity"]))

            st.write(
                f"**Confidence:** `{alert['confidence']:.4f}` | "
                f"**BENIGN Prob:** `{alert['benign_probability']:.4f}` | "
                f"**Synthetic:** `{bool(alert['is_synthetic'])}`"
            )
            if alert.get("novelty_score") is not None:
                st.write(
                    f"**Novelty Score (Isolation Forest):** `{alert['novelty_score']:.6f}` | "
                    f"**Anomaly Flag:** `{bool(alert['is_anomaly'])}`"
                )
            st.caption(
                f"Created: {alert['created_at']} | Last Updated: {alert['updated_at']}"
            )

            with st.form("investigation_form"):
                new_status = st.selectbox(
                    "Status",
                    list(VALID_STATUSES),
                    index=list(VALID_STATUSES).index(alert["status"]),
                )
                new_notes = st.text_area(
                    "Analyst Notes",
                    value=alert["analyst_notes"] or "",
                    height=120,
                )
                submitted = st.form_submit_button("Save Investigation Update")
                if submitted:
                    try:
                        update_alert_record(
                            DEFAULT_DB_PATH,
                            selected_id,
                            status=new_status,
                            analyst_notes=new_notes,
                        )
                        st.success(f"Updated alert `{selected_id}`.")
                    except Exception as exc:  # noqa: BLE001
                        st.error(f"Failed to update alert: {exc}")
