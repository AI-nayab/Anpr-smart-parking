"""
modules/pipeline.py
-------------------
Shared "ROI -> plate text" pipeline used by the image page, the video page
and the parking manager, so all three behave identically.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from modules.ocr import PlateOCR, postprocess_plate_text
from modules.validator import clean_ocr_text, validate_plate


def recognise_roi(
    roi: np.ndarray,
    ocr: PlateOCR,
    auto_correct: bool = True,
    fast: bool = False,
) -> dict:
    """
    Run OCR + correction + validation on one cropped plate.

    ``fast=True`` uses the 2-strategy reader (for video frames);
    otherwise all strategies are tried (best accuracy, for single images).

    Returns a dict with: raw_text, cleaned, plate (display text), ocr_conf,
    strategy, validation (dict from validate_plate) and valid (bool).
    """
    reader = ocr.read_fast if fast else ocr.read_best
    raw_text, ocr_conf, strategy = reader(roi)

    cleaned = postprocess_plate_text(raw_text)
    if auto_correct:
        cleaned = postprocess_plate_text(clean_ocr_text(cleaned))

    validation = validate_plate(cleaned)
    plate = validation["normalised"] or cleaned
    return {
        "raw_text": raw_text,
        "cleaned": cleaned,
        "plate": plate,
        "ocr_conf": float(ocr_conf),
        "strategy": strategy,
        "validation": validation,
        "valid": bool(validation["is_valid"]),
    }


def compact_plate(text: str) -> str:
    """Canonical storage form: upper-case, no spaces or hyphens."""
    return "".join(ch for ch in (text or "").upper() if ch.isalnum())


def pretty_plate(text: str) -> str:
    """Format a compact plate for display, e.g. AP39AB1234 -> AP 39 AB 1234."""
    import re
    t = compact_plate(text)
    # Ordered so ambiguous strings resolve the usual way:
    #   AP39AB1234 -> AP 39 AB 1234   (not 39A + B)
    #   DL3CAB1234 -> DL 3C AB 1234   (district letter, 2-letter series)
    patterns = (
        r"^([A-Z]{2})(\d{1,2})([A-Z]{2})(\d{1,4})$",
        r"^([A-Z]{2})(\d{1,2}[A-Z])([A-Z]{1,2})(\d{1,4})$",
        r"^([A-Z]{2})(\d{1,2})([A-Z]{1,3})(\d{1,4})$",
        r"^(\d{2}BH)(\d{4})([A-Z]{1,2})$",
    )
    for pat in patterns:
        m = re.match(pat, t)
        if m:
            return " ".join(m.groups())
    return t
