"""
tests/test_ocr.py
-----------------
Unit tests for modules/ocr.py (postprocess_plate_text only –
no model loading required so tests run offline).

Run with:
    python -m pytest tests/test_ocr.py -v
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from modules.ocr import postprocess_plate_text


class TestPostprocessPlateText:

    def test_uppercase_conversion(self):
        assert postprocess_plate_text("mh12ab1234") == "MH12AB1234"

    def test_remove_special_chars(self):
        result = postprocess_plate_text("MH-12.AB#1234")
        assert all(c.isalnum() or c == " " for c in result)

    def test_collapse_spaces(self):
        result = postprocess_plate_text("MH  12   AB   1234")
        assert "  " not in result

    def test_empty_string(self):
        assert postprocess_plate_text("") == ""

    def test_none_input(self):
        assert postprocess_plate_text(None) == ""

    def test_mixed_case_and_noise(self):
        result = postprocess_plate_text("  Mh 12 Ab 1234!  ")
        assert result == "MH 12 AB 1234"

