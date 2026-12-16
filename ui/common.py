"""
ui/common.py
------------
Shared UI pieces: theme CSS, cached model loaders, database access and the
"scan a photo for plates" helper used by several pages.
"""

from __future__ import annotations

import hashlib
import logging

import streamlit as st

from modules.database import DatabaseManager, get_db
from modules.detector import PlateDetector
from modules.image_processor import crop_roi, pil_to_bgr
from modules.ocr import PlateOCR
from modules.pipeline import compact_plate, pretty_plate, recognise_roi

logger = logging.getLogger(__name__)

CSS = """
<style>
    .stApp { background-color: #0f1117; }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1d27 0%, #12151f 100%);
        border-right: 1px solid #2d3148;
    }
    .main-header {
        background: linear-gradient(135deg, #1e3a5f 0%, #0d6efd 100%);
        padding: 1.4rem 2rem; border-radius: 12px;
        margin-bottom: 1.4rem; text-align: center;
        box-shadow: 0 4px 20px rgba(13,110,253,0.3);
    }
    .main-header h1 { color: #fff; font-size: 1.9rem; margin: 0; }
    .main-header p  { color: #adb5bd; font-size: 0.9rem; margin: 0.25rem 0 0; }
    .plate-box {
        font-family: 'Courier New', monospace; font-size: 2rem;
        font-weight: 800; letter-spacing: 0.18em; color: #ffc107;
        text-align: center; padding: 0.6rem 1rem; background: #12151f;
        border-radius: 8px; border: 2px solid #ffc107; margin: 0.7rem 0;
    }
    .plate-invalid { border-color: #dc3545; color: #dc3545; }
    .badge-valid   { color: #28a745; font-weight: 700; }
    .badge-invalid { color: #dc3545; font-weight: 700; }
    .metric-card {
        background: #1a1d27; border: 1px solid #2d3148;
        border-radius: 10px; padding: 1rem 1.2rem;
        text-align: center; margin-bottom: 0.8rem;
    }
    .metric-card .value { font-size: 1.8rem; font-weight: 700; color: #0d6efd; }
    .metric-card .label { font-size: 0.8rem; color: #6c757d; margin-top: 0.2rem; }
    hr { border-color: #2d3148; }
    .receipt-fee { font-size: 2.2rem; font-weight: 800; color: #28a745; text-align:center; }
    .strat-badge {
        display: inline-block; background: #1e3a5f; color: #7eb8f7;
        font-size: 0.75rem; font-weight: 600; padding: 2px 10px;
        border-radius: 20px; border: 1px solid #2d6aad;
    }
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def header(title: str, subtitle: str) -> None:
    st.markdown(
        f"<div class='main-header'><h1>{title}</h1><p>{subtitle}</p></div>",
        unsafe_allow_html=True,
    )


def metric_card(label: str, value: str) -> None:
    st.markdown(
        f"<div class='metric-card'><div class='value'>{value}</div>"
        f"<div class='label'>{label}</div></div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Cached heavy resources
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading YOLO model (first run may take ~30 s)...")
def load_detector() -> PlateDetector:
    det = PlateDetector()
    det.load()
    return det


@st.cache_resource(show_spinner="Loading EasyOCR engine (first run may take ~60 s)...")
def load_ocr() -> PlateOCR:
    ocr = PlateOCR()
    ocr.load()
    return ocr


def get_database() -> tuple[DatabaseManager, bool]:
    """Return (db, connected). Reconnects automatically if MySQL came back."""
    db = get_db()
    return db, db.ensure_connected()


def require_database(db: DatabaseManager, ok: bool) -> bool:
    """Show a helpful error and return False when MySQL is unreachable."""
    if ok:
        return True
    st.error("MySQL is not connected, so this page cannot work yet.")
    if db.last_error:
        st.code(db.last_error)
    st.markdown(
        "**Check:** MySQL server is running, and `DB_HOST`, `DB_PORT`, "
        "`DB_USER`, `DB_PASSWORD`, `DB_NAME` are correct in your `.env`. "
        "Then refresh this page (the database and tables are created "
        "automatically)."
    )
    return False


def file_digest(uploaded) -> str:
    """Stable id for an uploaded / camera file (changes when content changes)."""
    return hashlib.md5(uploaded.getvalue()).hexdigest()


# ---------------------------------------------------------------------------
# Scan a photo for plates (used by the Parking Manager)
# ---------------------------------------------------------------------------

def scan_plates(uploaded, auto_correct: bool = True) -> list[dict]:
    """
    Detect + read every plate in an uploaded/camera image.

    Results are cached in session_state per file so Streamlit reruns do not
    repeat the work.  Each item: plate (compact), pretty, valid, ocr_conf.
    """
    key = f"scan_{file_digest(uploaded)}_{auto_correct}"
    if key in st.session_state:
        return st.session_state[key]

    from PIL import Image
    bgr = pil_to_bgr(Image.open(uploaded))
    detector, ocr = load_detector(), load_ocr()
    found = []
    for det in detector.detect(bgr):
        roi = crop_roi(bgr, det["box"], padding=10)
        res = recognise_roi(roi, ocr, auto_correct=auto_correct)
        plate = compact_plate(res["plate"])
        if plate:
            found.append({
                "plate": plate,
                "pretty": pretty_plate(plate),
                "valid": res["valid"],
                "ocr_conf": res["ocr_conf"],
            })
    st.session_state[key] = found
    return found
