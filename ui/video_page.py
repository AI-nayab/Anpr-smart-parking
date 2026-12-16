"""
ui/video_page.py
----------------
Phase 2: plate detection on an uploaded video or a local webcam.

Each processed frame runs YOLO + fast OCR; a tracker follows every plate and
votes on its text across frames, so one vehicle gives one result (not one
per frame).
"""

from __future__ import annotations

import os
import tempfile
import time

import pandas as pd
import streamlit as st

from modules.image_processor import bgr_to_rgb, resize_for_display
from modules.pipeline import compact_plate, pretty_plate
from modules.reports import df_to_csv_bytes
from modules.video_processor import get_video_info, open_capture, process_video
from modules.vehicle_tracker import VehicleTracker
from ui.common import get_database, header, load_detector, load_ocr

_STATE = "video_result"


def _run(source, frame_skip: int, max_frames: int | None, settings: dict) -> None:
    """Process the capture, showing live progress; store results in session."""
    try:
        detector, ocr = load_detector(), load_ocr()
    except Exception as exc:
        st.error(f"Model failed to load: {exc}")
        return
    try:
        cap = open_capture(source)
    except RuntimeError as exc:
        st.error(str(exc))
        return

    info = get_video_info(cap)
    expected = None
    if info.total_frames > 0:
        expected = -(-info.total_frames // frame_skip)
        if max_frames:
            expected = min(expected, max_frames)
    elif max_frames:
        expected = max_frames

    preview = st.empty()
    bar = st.progress(0.0)
    status = st.empty()
    started = time.time()
    counter = {"n": 0}

    def on_frame(idx, annotated, tracks):
        counter["n"] += 1
        preview.image(bgr_to_rgb(resize_for_display(annotated, max_width=720)),
                      caption=f"Frame {idx}")
        if expected:
            bar.progress(min(counter["n"] / expected, 1.0))
        status.write(f"Processed **{counter['n']}** frames · "
                     f"**{len(tracks)}** plate(s) in view · "
                     f"{time.time() - started:.0f}s elapsed")

    tracker = VehicleTracker(max_age_frames=max(5, 45 // frame_skip))
    try:
        confirmed, processed = process_video(
            cap, detector, ocr, tracker=tracker, frame_skip=frame_skip,
            max_frames=max_frames, auto_correct=settings.get("auto_correct", True),
            on_frame=on_frame,
        )
    finally:
        cap.release()
    bar.progress(1.0)
    preview.empty()

    rows, crops = [], {}
    for t in confirmed:
        plate = compact_plate(t.plate_text)
        rows.append({
            "Track": t.track_id,
            "Plate": pretty_plate(plate),
            "Valid": "✅" if t.is_valid else "❌",
            "OCR conf": round(t.confidence, 2),
            "YOLO conf": round(t.yolo_conf, 2),
            "Frames seen": t.frame_count,
            "First frame": t.first_frame,
            "Last frame": t.last_frame,
            "_plate": plate,
            "_valid": t.is_valid,
        })
        if t.best_crop is not None:
            crops[t.track_id] = bgr_to_rgb(resize_for_display(t.best_crop, max_width=300))

    # log every confirmed vehicle once, right after processing
    logged = 0
    db, ok = get_database()
    if ok:
        for r in rows:
            if db.log_detection(
                plate_number=r["_plate"], raw_ocr_text=r["_plate"],
                confidence=r["OCR conf"], image_path="video",
                is_valid=r["_valid"], preprocessing_strategy="video",
            ) > 0:
                db.upsert_vehicle(plate_number=r["_plate"], count_visit=False)
                logged += 1

    st.session_state[_STATE] = {
        "rows": rows, "crops": crops, "processed": processed,
        "seconds": time.time() - started, "logged": logged, "db_ok": ok,
        "info": info,
    }


def _show_results(res: dict) -> None:
    st.divider()
    rows = res["rows"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Frames processed", res["processed"])
    c2.metric("Vehicles found", len(rows))
    c3.metric("Valid plates", sum(1 for r in rows if r["_valid"]))
    st.caption(f"Finished in {res['seconds']:.0f}s. "
               + (f"{res['logged']} detection(s) saved to the database."
                  if res["db_ok"] else "Database not connected - nothing was saved."))

    if not rows:
        st.warning("No plate was read in at least 3 processed frames. Try a lower "
                   "'frame skip', a clearer video, or a video where the plate faces the camera.")
        return

    df = pd.DataFrame(rows)
    show = df.drop(columns=["_plate", "_valid"])
    st.dataframe(show, use_container_width=True, hide_index=True)
    st.download_button("⬇️ Download results (CSV)", df_to_csv_bytes(show),
                       "video_detections.csv", "text/csv")

    if res["crops"]:
        st.subheader("Best plate crop per vehicle")
        cols = st.columns(min(4, len(res["crops"])))
        by_track = {r["Track"]: r for r in rows}
        for i, (tid, img) in enumerate(res["crops"].items()):
            with cols[i % len(cols)]:
                st.image(img, caption=f"#{tid} · {by_track[tid]['Plate']}",
                         use_container_width=True)

    # optional: turn detections straight into parking entries
    st.subheader("Register parking entries")
    valid = [r for r in rows if r["_valid"]]
    if not valid:
        st.info("No valid plates to register.")
        return
    options = {r["Plate"]: r["_plate"] for r in valid}
    chosen = st.multiselect("Vehicles entering the lot", list(options), key="video_entry_sel")
    vtype = st.selectbox("Vehicle type", ["Four-Wheeler", "Two-Wheeler", "Heavy Vehicle"],
                         key="video_entry_type")
    if st.button("🅿️ Register selected", disabled=not chosen):
        db, ok = get_database()
        if not ok:
            st.error("Database not connected.")
            return
        done, skipped = 0, []
        for label in chosen:
            plate = options[label]
            if db.get_active_session(plate):
                skipped.append(label)
                continue
            db.upsert_vehicle(plate_number=plate, vehicle_type=vtype, count_visit=True)
            if db.record_entry(plate, vtype) > 0:
                done += 1
        if done:
            st.success(f"Registered {done} vehicle(s).")
        if skipped:
            st.warning("Already parked, skipped: " + ", ".join(skipped))


def page_video_detection(settings: dict) -> None:
    header("📹 Video & Live Detection",
           "Detect and track plates across video frames - one result per vehicle")

    source_kind = st.radio("Source", ["Upload video", "Local webcam"], horizontal=True)
    c1, c2 = st.columns(2)
    frame_skip = c1.slider("Process every Nth frame", 1, 15, 3,
                           help="Higher = faster but may miss quick vehicles")
    max_frames = c2.number_input("Max frames to process (0 = whole video)",
                                 min_value=0, value=300 if source_kind == "Upload video" else 100,
                                 step=50)
    max_frames = int(max_frames) or None

    if source_kind == "Upload video":
        up = st.file_uploader("Choose a video...", type=["mp4", "avi", "mov", "mkv", "webm"])
        if up and st.button("▶️ Process video", type="primary"):
            suffix = os.path.splitext(up.name)[1] or ".mp4"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(up.getvalue())
                path = tmp.name
            try:
                _run(path, frame_skip, max_frames, settings)
            finally:
                try:
                    os.remove(path)
                except OSError:
                    pass
        elif not up:
            st.info("Upload a short video (a few seconds to a minute works best on CPU).")
    else:
        st.caption("Uses the camera of the computer running Streamlit (works when you run "
                   "the app locally). Hold plates in front of the camera during capture.")
        cam = st.number_input("Camera index", min_value=0, value=0, step=1)
        if st.button("🎥 Start capture", type="primary"):
            _run(int(cam), frame_skip, max_frames, settings)

    if _STATE in st.session_state:
        _show_results(st.session_state[_STATE])
