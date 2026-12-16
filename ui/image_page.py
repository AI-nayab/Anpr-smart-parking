"""
ui/image_page.py
----------------
Phase 1: image-based plate detection (upload or camera snapshot).

Detection + OCR run ONCE per image and the result is kept in session_state.
(Streamlit reruns the script on every widget click; without this cache each
keystroke in the correction box would re-run YOLO/OCR and insert duplicate
rows into the database.)
"""

from __future__ import annotations

import streamlit as st
from PIL import Image

from modules.image_processor import (
    all_preprocessed, bgr_to_rgb, crop_roi, draw_detections,
    pil_to_bgr, resize_for_display,
)
from modules.pipeline import compact_plate, pretty_plate, recognise_roi
from modules.validator import validate_plate
from ui.common import (
    file_digest, get_database, header, load_detector, load_ocr,
)

_STATE = "image_analysis"


def _analyse(uploaded, settings: dict) -> dict | None:
    """Run detection + OCR + DB logging for one image; returns result dict."""
    image = Image.open(uploaded)
    bgr = pil_to_bgr(image)

    with st.spinner("🔎 Detecting plates..."):
        try:
            detector = load_detector()
        except Exception as exc:
            st.error(f"YOLO model failed to load: {exc}")
            return None
        detections = detector.detect(bgr)

    result = {"original": image, "plates": [], "annotated": None, "no_plates": False}
    if not detections:
        result["no_plates"] = True
        return result

    with st.spinner("📝 Extracting plate text..."):
        try:
            ocr = load_ocr()
        except Exception as exc:
            st.error(f"OCR engine failed to load: {exc}")
            st.info("Install easyocr: `pip install easyocr`")
            return None

        db, db_ok = get_database()
        boxes, labels, confs = [], [], []
        for det in detections:
            roi = crop_roi(bgr, det["box"], padding=10)
            res = recognise_roi(roi, ocr, auto_correct=settings.get("auto_correct", True))
            plate = compact_plate(res["plate"])

            log_id, db_error = -1, ""
            if db_ok:
                try:
                    log_id = db.log_detection(
                        plate_number=plate,
                        raw_ocr_text=res["raw_text"] or "",
                        confidence=res["ocr_conf"],
                        image_path=getattr(uploaded, "name", ""),
                        is_valid=res["valid"],
                        preprocessing_strategy=res["strategy"] or "original",
                    )
                    if log_id > 0:
                        # registry only: a *visit* is counted on parking entry
                        db.upsert_vehicle(plate_number=plate, count_visit=False)
                    else:
                        db_error = f"Insert returned log_id={log_id}"
                except Exception as exc:
                    db_error = str(exc)

            result["plates"].append({
                **det, **res,
                "plate": plate,
                "roi": roi,
                "preprocessed": all_preprocessed(roi),
                "log_id": log_id,
                "db_saved": log_id > 0,
                "db_error": db_error,
                "db_available": db_ok,
            })
            boxes.append(det["box"])
            labels.append(pretty_plate(plate) or "?")
            confs.append(det["confidence"])

    result["annotated"] = draw_detections(bgr, boxes, labels, confs)
    return result


def _render_plate(i: int, p: dict) -> None:
    v = p["validation"]
    shown = pretty_plate(p["plate"]) or "Unknown"
    with st.expander(
        f"Plate {i}  ·  {shown}  ·  YOLO {p['confidence']:.0%}  ·  OCR {p['ocr_conf']:.0%}",
        expanded=True,
    ):
        left, right = st.columns([3, 2], gap="large")
        with left:
            extra = "" if v["is_valid"] else " plate-invalid"
            st.markdown(f"<div class='plate-box{extra}'>{shown}</div>", unsafe_allow_html=True)

            st.write(f"**YOLO Detection Confidence:** {int(p['confidence'] * 100)}%")
            st.progress(min(p["confidence"], 1.0))
            st.write(f"**OCR Recognition Confidence:** {int(p['ocr_conf'] * 100)}%")
            st.progress(min(p["ocr_conf"], 1.0))

            if v["is_valid"]:
                st.markdown(f"<span class='badge-valid'>✅ Valid Indian Plate - {v['reason']}</span>",
                            unsafe_allow_html=True)
            else:
                st.markdown(f"<span class='badge-invalid'>❌ {v['reason']}</span>",
                            unsafe_allow_html=True)

            st.write(f"**Raw OCR text:** `{p['raw_text']}`")
            st.write(f"**Cleaned text:** `{p['cleaned']}`")
            st.write(f"**Best preprocessing:** `{p['strategy']}`")

            corrected = st.text_input("✏️ Correct plate number (if needed):",
                                      value=shown, key=f"corr_{i}")
            new_plate = compact_plate(corrected)
            if st.button("💾 Save correction", key=f"save_corr_{i}",
                         disabled=(new_plate == p["plate"] or not new_plate)):
                db, ok = get_database()
                nv = validate_plate(new_plate)
                if ok and p["log_id"] > 0 and db.update_detection_plate(
                        p["log_id"], new_plate, nv["is_valid"]):
                    db.upsert_vehicle(plate_number=new_plate, count_visit=False)
                    p["plate"], p["validation"], p["valid"] = new_plate, nv, nv["is_valid"]
                    st.rerun()
                else:
                    st.error("Could not save the correction (database not available).")

            if p["db_saved"]:
                st.success(f"💾 Saved to database (ID: {p['log_id']})")
            elif p["db_available"]:
                st.error(f"💾 Database save failed: {p['db_error']}")
            else:
                st.warning("💾 Database not connected - detection not saved")

        with right:
            st.image(bgr_to_rgb(resize_for_display(p["roi"])),
                     caption="Cropped plate", use_container_width=True)
            items = list(p["preprocessed"].items())[:4]
            if items:
                st.write("**Preprocessing previews:**")
                for name, img in items:
                    badge = "✓ used" if name == p["strategy"] else ""
                    st.image(bgr_to_rgb(resize_for_display(img, max_width=300)),
                             caption=f"{name} {badge}", use_container_width=False)


def page_image_detection(settings: dict) -> None:
    header("🔍 Image-Based Plate Detection",
           "Upload a vehicle image or take a photo to detect and recognise number plates")

    tab_up, tab_cam = st.tabs(["📤 Upload image", "📷 Camera snapshot"])
    with tab_up:
        uploaded = st.file_uploader(
            "Choose an image...", type=["jpg", "jpeg", "png", "webp", "bmp"],
            help="Supported formats: JPG, PNG, WEBP, BMP")
    with tab_cam:
        snap = st.camera_input("Point the camera at a vehicle plate")
    source = uploaded or snap
    if not source:
        st.info("Awaiting image upload...")
        return

    key = (file_digest(source), settings.get("auto_correct", True))
    cached = st.session_state.get(_STATE)
    if cached is None or cached["key"] != key:
        result = _analyse(source, settings)
        if result is None:
            return
        result["key"] = key
        st.session_state[_STATE] = result
    result = st.session_state[_STATE]

    col_img, col_ann = st.columns(2)
    with col_img:
        st.subheader("📤 Original Image")
        st.image(result["original"], use_container_width=True)

    if result["no_plates"]:
        st.warning("No number plates detected in this image.")
        return

    plates = result["plates"]
    st.success(f"Detected {len(plates)} plate(s)")
    with col_ann:
        st.subheader("✅ Annotated Image")
        st.image(bgr_to_rgb(resize_for_display(result["annotated"])), use_container_width=True)

    st.divider()
    st.subheader(f"📋 Detection Results - {len(plates)} plate{'s' if len(plates) != 1 else ''} found")
    for i, p in enumerate(plates, start=1):
        _render_plate(i, p)
