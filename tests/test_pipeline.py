"""Tests for modules/pipeline.py using a fake OCR (no models needed)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from modules.pipeline import compact_plate, pretty_plate, recognise_roi


class FakeOCR:
    def __init__(self, text, conf=0.8):
        self.text, self.conf = text, conf

    def read_best(self, roi):
        return self.text, self.conf, "clahe"

    read_fast = read_best


def test_compact_plate():
    assert compact_plate(" ap 39-ab 1234 ") == "AP39AB1234"
    assert compact_plate(None) == ""


def test_pretty_plate_ambiguous_cases():
    assert pretty_plate("AP39AB1234") == "AP 39 AB 1234"
    assert pretty_plate("DL3CAB0001") == "DL 3C AB 0001"
    assert pretty_plate("22BH1234AB") == "22BH 1234 AB"
    assert pretty_plate("garbage") == "GARBAGE"


def test_recognise_valid_plate():
    r = recognise_roi(np.zeros((10, 10, 3), np.uint8), FakeOCR("AP39AB1234"))
    assert r["valid"] and compact_plate(r["plate"]) == "AP39AB1234"


def test_auto_correct_fixes_confused_characters():
    # 'Z' read in the number zone should become '2'
    roi = np.zeros((10, 10, 3), np.uint8)
    r = recognise_roi(roi, FakeOCR("AP39AB1Z34"), auto_correct=True)
    assert compact_plate(r["plate"]) == "AP39AB1234" and r["valid"]
    r2 = recognise_roi(roi, FakeOCR("AP39AB1Z34"), auto_correct=False)
    assert not r2["valid"]


def test_empty_ocr_result():
    r = recognise_roi(np.zeros((10, 10, 3), np.uint8), FakeOCR("", 0.0))
    assert r["plate"] == "" and not r["valid"]
