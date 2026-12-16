"""
ui/parking_page.py
------------------
Phase 3: parking management - entry, exit + billing, live occupancy, history.

Button actions are written as ``on_click`` callbacks so they can reset the
input widgets (Streamlit forbids changing a widget's value after it has been
drawn in the same run, but allows it inside a callback).
"""

from __future__ import annotations

from datetime import datetime

import pandas as pd
import streamlit as st

from modules import parking_manager as pm
from modules.pipeline import compact_plate, pretty_plate
from modules.reports import build_receipt_pdf, df_to_csv_bytes
from modules.validator import validate_plate
from ui.common import (
    file_digest, get_database, header, metric_card, require_database, scan_plates,
)


# ---------------------------------------------------------------------------
# Scan helper (shared by Entry and Exit tabs)
# ---------------------------------------------------------------------------

def _scan_box(key: str, on_pick, settings: dict) -> None:
    """Expander with upload/camera; one 'Use' button per plate found."""
    with st.expander("📷 Scan the plate from a photo"):
        up = st.file_uploader("Photo", type=["jpg", "jpeg", "png", "webp", "bmp"],
                              key=f"{key}_up")
        cam = st.camera_input("or take a snapshot", key=f"{key}_cam")
        src = up or cam
        if not src:
            return
        try:
            with st.spinner("Reading plate..."):
                found = scan_plates(src, settings.get("auto_correct", True))
        except Exception as exc:
            st.error(f"Scan failed: {exc}")
            return
        if not found:
            st.warning("No plate found in that photo.")
            return
        for i, f in enumerate(found):
            c1, c2 = st.columns([3, 1])
            badge = "✅" if f["valid"] else "⚠️"
            c1.write(f"{badge} **{f['pretty']}**  ·  OCR {f['ocr_conf']:.0%}")
            c2.button("Use", key=f"{key}_use_{file_digest(src)}_{i}",
                      on_click=on_pick, args=(f["plate"],))


# ---------------------------------------------------------------------------
# Entry
# ---------------------------------------------------------------------------

def _use_entry_plate(plate: str) -> None:
    st.session_state["entry_plate"] = pretty_plate(plate)


def _do_entry(full: bool) -> None:
    """on_click: validate and register a vehicle entry."""
    db, ok = get_database()
    if not ok:
        st.session_state["entry_msg"] = ("error", "Database not connected.")
        return
    plate = compact_plate(st.session_state.get("entry_plate", ""))
    vtype = st.session_state.get("entry_type", "Four-Wheeler")
    owner = st.session_state.get("entry_owner", "").strip()
    contact = st.session_state.get("entry_contact", "").strip()

    if len(plate) < 5:
        st.session_state["entry_msg"] = ("error", "Enter a plate number (at least 5 characters).")
        return
    if len(plate) > 20:
        st.session_state["entry_msg"] = ("error", "Plate number is too long.")
        return
    if full:
        st.session_state["entry_msg"] = ("error", "Parking is full - no free slots.")
        return
    v = validate_plate(plate)
    if not v["is_valid"] and not st.session_state.get("entry_override"):
        st.session_state["entry_msg"] = (
            "warning",
            f"'{pretty_plate(plate)}' is not a valid Indian plate ({v['reason']}). "
            "Fix it, or tick 'Register anyway'.")
        return
    if db.get_active_session(plate):
        st.session_state["entry_msg"] = (
            "error", f"{pretty_plate(plate)} is already parked - process its exit first.")
        return

    db.upsert_vehicle(plate, vehicle_type=vtype, owner_name=owner, contact=contact,
                      count_visit=True)
    rid = db.record_entry(plate, vtype)
    if rid > 0:
        st.session_state["entry_msg"] = (
            "success", f"✅ {pretty_plate(plate)} entered at {datetime.now():%H:%M} "
                       f"(ticket #{rid}).")
        for k in ("entry_plate", "entry_owner", "entry_contact"):
            st.session_state[k] = ""
        st.session_state["entry_override"] = False
    else:
        st.session_state["entry_msg"] = ("error", "Could not save the entry to the database.")


def _tab_entry(occ: dict, settings: dict) -> None:
    msg = st.session_state.pop("entry_msg", None)
    if msg:
        getattr(st, msg[0])(msg[1])
    _scan_box("entry", _use_entry_plate, settings)

    c1, c2 = st.columns(2)
    c1.text_input("Plate number", key="entry_plate", placeholder="e.g. AP 39 AB 1234")
    c2.selectbox("Vehicle type", pm.VEHICLE_TYPES, index=1, key="entry_type")
    c3, c4 = st.columns(2)
    c3.text_input("Owner name (optional)", key="entry_owner")
    c4.text_input("Contact (optional)", key="entry_contact")
    st.checkbox("Register anyway even if the plate format looks invalid", key="entry_override")

    rate = pm._RATE_MAP.get(st.session_state.get("entry_type", "Four-Wheeler"), 0)
    st.caption(f"Rate: ₹{rate:g}/hour · billed in {pm._MIN_BILLING_MINUTES}-minute blocks "
               f"(minimum {pm._MIN_BILLING_MINUTES} min)")
    st.button("🚗 Register entry", type="primary", on_click=_do_entry,
              args=(occ["is_full"],), disabled=occ["is_full"])
    if occ["is_full"]:
        st.error("Parking is full.")


# ---------------------------------------------------------------------------
# Exit
# ---------------------------------------------------------------------------

def _pick_exit_plate(plate: str) -> None:
    """Scan callback: preselect the matching parked vehicle."""
    for s in st.session_state.get("_parked_rows", []):
        if s["plate_number"] == plate:
            st.session_state["exit_select"] = s["id"]
            st.session_state["exit_msg"] = ("info", f"Selected {pretty_plate(plate)}.")
            return
    st.session_state["exit_msg"] = (
        "warning", f"{pretty_plate(plate)} is not currently parked.")


def _do_exit(session: dict) -> None:
    db, ok = get_database()
    if not ok:
        st.session_state["exit_msg"] = ("error", "Database not connected.")
        return
    exit_time = datetime.now()
    bill = pm.calculate_fee(session.get("vehicle_type") or "Four-Wheeler",
                            session["entry_time"], exit_time)
    if db.record_exit(session["id"], bill["total_fee"], exit_time):
        st.session_state["last_receipt"] = {
            "record_id": session["id"],
            "plate_number": pretty_plate(session["plate_number"]),
            "vehicle_type": session.get("vehicle_type") or "Four-Wheeler",
            "entry_time": session["entry_time"],
            "exit_time": exit_time,
            "duration_str": bill["duration_str"],
            "hours_billed": bill["hours_billed"],
            "rate_per_hour": bill["rate_per_hour"],
            "total_fee": bill["total_fee"],
        }
        st.session_state["exit_msg"] = ("success", "Exit recorded.")
    else:
        st.session_state["exit_msg"] = ("error", "Could not record the exit.")


def _tab_exit(parked: list[dict], settings: dict) -> None:
    msg = st.session_state.pop("exit_msg", None)
    if msg:
        getattr(st, msg[0])(msg[1])

    receipt = st.session_state.get("last_receipt")
    if receipt:
        st.success(f"Exit recorded for **{receipt['plate_number']}** "
                   f"({receipt['duration_str']}).")
        st.markdown(f"<div class='receipt-fee'>₹{receipt['total_fee']:,.2f}</div>",
                    unsafe_allow_html=True)
        st.download_button("🧾 Download receipt (PDF)", build_receipt_pdf(receipt),
                           f"receipt_{receipt['record_id']}.pdf", "application/pdf")
        if st.button("Done"):
            st.session_state.pop("last_receipt")
            st.rerun()
        st.divider()

    if not parked:
        st.info("No vehicles are currently parked.")
        return

    st.session_state["_parked_rows"] = parked
    _scan_box("exit", _pick_exit_plate, settings)

    by_id = {s["id"]: s for s in parked}

    def label(sid: int) -> str:
        s = by_id[sid]
        stay = pm.format_duration(datetime.now() - s["entry_time"])
        return f"{pretty_plate(s['plate_number'])}  ·  {s['vehicle_type']}  ·  parked {stay}"

    if st.session_state.get("exit_select") not in by_id:
        st.session_state.pop("exit_select", None)
    sid = st.selectbox("Vehicle leaving", list(by_id), format_func=label, key="exit_select")
    session = by_id[sid]
    bill = pm.running_bill(session)

    c1, c2, c3, c4 = st.columns(4)
    with c1: metric_card("Entered", f"{session['entry_time']:%H:%M}")
    with c2: metric_card("Duration", bill["duration_str"])
    with c3: metric_card("Rate / hour", f"₹{bill['rate_per_hour']:g}")
    with c4: metric_card("Amount due", f"₹{bill['total_fee']:,.0f}")
    st.caption("The final amount is calculated at the moment you press the button.")
    st.button("💰 Process exit & bill", type="primary", on_click=_do_exit, args=(session,))


# ---------------------------------------------------------------------------
# Parked list & history
# ---------------------------------------------------------------------------

def _tab_parked(parked: list[dict]) -> None:
    if not parked:
        st.info("The lot is empty.")
        return
    now = datetime.now()
    rows = []
    for s in parked:
        bill = pm.running_bill(s, now)
        rows.append({
            "Plate": pretty_plate(s["plate_number"]),
            "Type": s["vehicle_type"],
            "Entered": s["entry_time"].strftime("%d %b %H:%M"),
            "Parked for": bill["duration_str"],
            "Fee so far (₹)": bill["total_fee"],
        })
    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, hide_index=True)
    st.download_button("⬇️ Download (CSV)", df_to_csv_bytes(df), "currently_parked.csv", "text/csv")


def _tab_history(db) -> None:
    q = st.text_input("Search by plate number", placeholder="e.g. AP39AB1234", key="hist_q")
    plate = compact_plate(q)
    if plate:
        veh = db.get_vehicle(plate)
        if veh:
            c1, c2, c3 = st.columns(3)
            c1.metric("Total visits", veh.get("total_visits") or 0)
            c2.metric("First seen", f"{veh['first_seen']:%d %b %Y}" if veh.get("first_seen") else "-")
            c3.metric("Owner", veh.get("owner_name") or "-")
        rows = db.get_history(plate, limit=50)
        if not rows:
            st.warning("No parking history for that plate.")
            return
    else:
        rows = list(reversed(db.get_sessions(days=30)))[:100]
        st.caption("Latest sessions (last 30 days). Search a plate to see its full history.")
    if not rows:
        st.info("No sessions yet.")
        return
    df = pd.DataFrame(rows)
    df["plate_number"] = df["plate_number"].map(pretty_plate)
    cols = ["plate_number", "vehicle_type", "entry_time", "exit_time",
            "duration_minutes", "fee", "status"]
    st.dataframe(df[cols], use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

def page_parking(settings: dict) -> None:
    header("🅿️ Parking Manager", "Vehicle entry, exit, billing and live occupancy")
    db, ok = get_database()
    if not require_database(db, ok):
        return

    parked = db.get_currently_parked()
    occ = pm.occupancy(len(parked))
    c1, c2, c3 = st.columns(3)
    with c1: metric_card("Occupied slots", f"{occ['used']} / {occ['capacity']}")
    with c2: metric_card("Free slots", str(occ["free"]))
    with c3: metric_card("Occupancy", f"{occ['percent']:.0f}%")
    st.progress(min(occ["percent"] / 100, 1.0))

    t_entry, t_exit, t_parked, t_hist = st.tabs(
        ["🚗 Entry", "💰 Exit & Billing", "📋 Currently parked", "🕑 History"])
    with t_entry:
        _tab_entry(occ, settings)
    with t_exit:
        _tab_exit(parked, settings)
    with t_parked:
        _tab_parked(parked)
    with t_hist:
        _tab_history(db)
