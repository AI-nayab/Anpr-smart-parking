"""
app.py
------
Streamlit entry point - AI-Based ANPR Smart Parking Management System.

Pages
  1. Image Detection   - upload / camera, YOLO + OCR + validation
  2. Video Detection   - video file or webcam, tracking + voting
  3. Parking Manager   - entry, exit, billing, occupancy
  4. Analytics         - dashboard and PDF/CSV reports

Run:
    streamlit run app.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

ROOT = Path(__file__).parent.resolve()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

import streamlit as st

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)

st.set_page_config(
    page_title="ANPR Smart Parking",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

from ui.common import get_database, inject_css  # noqa: E402  (after set_page_config)
from ui.image_page import page_image_detection  # noqa: E402
from ui.video_page import page_video_detection  # noqa: E402
from ui.parking_page import page_parking  # noqa: E402
from ui.analytics_page import page_analytics  # noqa: E402

inject_css()

PAGES = {
    "🔍 Image Detection": page_image_detection,
    "📹 Video Detection": page_video_detection,
    "🅿️ Parking Manager": page_parking,
    "📊 Analytics": page_analytics,
    "ℹ️ About": None,
}


def sidebar() -> tuple[str, dict]:
    with st.sidebar:
        st.markdown(
            """
            <div style='text-align:center; padding:1rem 0 0.5rem;'>
                <span style='font-size:3rem;'>🚗</span>
                <h2 style='color:#0d6efd; margin:0.3rem 0 0;'>ANPR System</h2>
                <p style='color:#6c757d; font-size:0.78rem;'>Smart Parking Management</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.divider()
        page = st.radio("Navigation", list(PAGES), label_visibility="collapsed")
        st.divider()
        st.markdown("**Settings**")
        auto_correct = st.checkbox("Auto-correct OCR (position-aware)", value=True)

        db, ok = get_database()
        if ok:
            st.success("✅ MySQL connected")
        else:
            st.warning("⚠️ MySQL not connected")
            if db.last_error:
                st.caption(db.last_error[:160])
    return page, {"auto_correct": auto_correct}


def page_about() -> None:
    from ui.common import header
    header("ℹ️ About", "AI-Based Automatic Number Plate Recognition & Smart Parking Management")
    st.markdown(
        """
        **Technology stack**
        - **Detection:** YOLO (license-plate fine-tuned) via Ultralytics
        - **OCR:** EasyOCR with a multi-preprocessing pipeline
        - **Tracking:** IoU tracker with multi-frame text voting
        - **Validation:** Indian registration format checker (state + BH series)
        - **Database:** MySQL (`anpr_parking`), auto-created on first run
        - **Frontend:** Streamlit, Plotly, fpdf2 for PDF reports
        """
    )


def main() -> None:
    page, settings = sidebar()
    fn = PAGES[page]
    if fn is None:
        page_about()
    else:
        fn(settings)


if __name__ == "__main__":
    main()
