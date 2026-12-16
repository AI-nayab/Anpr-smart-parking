"""
ui/analytics_page.py
--------------------
Phase 4: dashboard (KPIs, charts) and CSV / PDF exports.
"""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from modules import analytics as an
from modules.pipeline import pretty_plate
from modules.reports import build_summary_pdf, df_to_csv_bytes
from ui.common import get_database, header, metric_card, require_database

_TEMPLATE = "plotly_dark"


def _style(fig, height: int = 320):
    fig.update_layout(template=_TEMPLATE, height=height,
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      margin=dict(l=10, r=10, t=40, b=10))
    return fig


def page_analytics(settings: dict) -> None:
    header("📊 Analytics Dashboard", "Revenue, occupancy trends and detection quality")
    db, ok = get_database()
    if not require_database(db, ok):
        return

    days = st.radio("Period", [7, 30, 90], index=1, horizontal=True,
                    format_func=lambda d: f"Last {d} days")
    sessions = an.sessions_df(db.get_sessions(days))
    detections = an.detections_df(db.get_detection_logs(days))

    if sessions.empty and detections.empty:
        st.info("No data yet for this period. Register some parking entries/exits "
                "or run plate detections first.")
        return

    k = an.kpis(sessions)
    c = st.columns(5)
    for col, (label, val) in zip(c, [
        ("Total sessions", f"{k['total_sessions']}"),
        ("Currently parked", f"{k['currently_parked']}"),
        ("Total revenue", f"₹{k['total_revenue']:,.0f}"),
        ("Today's revenue", f"₹{k['today_revenue']:,.0f}"),
        ("Avg. stay", f"{k['avg_duration_min']:.0f} min"),
    ]):
        with col:
            metric_card(label, val)

    daily = an.daily_summary(sessions, days)
    by_type = an.by_vehicle_type(sessions)
    top = an.top_vehicles(sessions)

    left, right = st.columns(2)
    with left:
        fig = px.bar(daily, x="date", y="revenue", title="Revenue per day (₹)")
        fig.update_traces(marker_color="#0d6efd")
        st.plotly_chart(_style(fig), use_container_width=True)
    with right:
        long = daily.melt(id_vars="date", value_vars=["entries", "exits"],
                          var_name="type", value_name="vehicles")
        fig = px.line(long, x="date", y="vehicles", color="type",
                      title="Entries and exits per day", markers=True)
        st.plotly_chart(_style(fig), use_container_width=True)

    left, right = st.columns(2)
    with left:
        fig = px.bar(an.hourly_entries(sessions), x="hour", y="entries",
                     title="Busiest hours (entries by hour of day)")
        fig.update_traces(marker_color="#ffc107")
        st.plotly_chart(_style(fig), use_container_width=True)
    with right:
        if not by_type.empty:
            fig = px.pie(by_type, names="vehicle_type", values="sessions",
                         title="Vehicle mix", hole=0.45)
            st.plotly_chart(_style(fig), use_container_width=True)

    st.subheader("Most frequent vehicles")
    if top.empty:
        st.caption("No sessions in this period.")
    else:
        t = top.copy()
        t["plate_number"] = t["plate_number"].map(pretty_plate)
        st.dataframe(t.rename(columns={"plate_number": "Plate", "visits": "Visits",
                                       "total_fee": "Total paid (₹)"}),
                     use_container_width=True, hide_index=True)

    st.subheader("Detection quality")
    q = an.detection_quality(detections)
    d1, d2, d3 = st.columns(3)
    d1.metric("Detections logged", q["total"])
    d2.metric("Valid plate format", f"{q['valid_pct']:.0f}%")
    d3.metric("Average OCR confidence", f"{q['avg_conf']:.0%}")
    if not detections.empty:
        usage = an.strategy_usage(detections)
        fig = px.bar(usage, x="strategy", y="count", title="Winning preprocessing strategy")
        st.plotly_chart(_style(fig, 260), use_container_width=True)

    st.subheader("Export")
    e1, e2, e3 = st.columns(3)
    e1.download_button("⬇️ Sessions (CSV)", df_to_csv_bytes(sessions),
                       f"sessions_{days}d.csv", "text/csv")
    e2.download_button("⬇️ Detections (CSV)", df_to_csv_bytes(detections),
                       f"detections_{days}d.csv", "text/csv")
    try:
        pdf = build_summary_pdf(f"Last {days} days", k, daily, by_type, top)
        e3.download_button("📄 Summary report (PDF)", pdf,
                           f"parking_report_{days}d.pdf", "application/pdf")
    except Exception as exc:
        e3.error(f"PDF failed: {exc}")
