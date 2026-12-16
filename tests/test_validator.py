"""
tests/test_validator.py
-----------------------
Unit tests for modules/validator.py

Run with:
    python -m pytest tests/test_validator.py -v
"""

import sys
from pathlib import Path

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).parent.parent))

from modules.validator import validate_plate, clean_ocr_text

# ---------------------------------------------------------------------------
# Valid plates
# ---------------------------------------------------------------------------

class TestValidPlates:
    """Known valid Indian registration numbers."""

    def test_maharashtra_standard(self):
        r = validate_plate("MH 12 AB 1234")
        assert r["is_valid"] is True
        assert r["state_code"] == "MH"
        assert r["format"] == "STATE"

    def test_karnataka_no_spaces(self):
        r = validate_plate("KA05MG9999")
        assert r["is_valid"] is True
        assert r["state_code"] == "KA"

    def test_delhi(self):
        r = validate_plate("DL 3C AB 0001")
        assert r["is_valid"] is True

    def test_bh_series(self):
        r = validate_plate("22BH1234AB")
        assert r["is_valid"] is True
        assert r["format"] == "BH"
        assert r["state_code"] == "BH"

    def test_bh_series_spaced(self):
        r = validate_plate("22 BH 1234 AB")
        assert r["is_valid"] is True

    def test_west_bengal(self):
        r = validate_plate("WB 20 D 1234")
        assert r["is_valid"] is True

    def test_tamil_nadu(self):
        r = validate_plate("TN 22 AZ 9876")
        assert r["is_valid"] is True

    def test_hyphen_separator(self):
        r = validate_plate("GJ-05-BT-1234")
        assert r["is_valid"] is True


# ---------------------------------------------------------------------------
# Invalid plates
# ---------------------------------------------------------------------------

class TestInvalidPlates:
    """Strings that should NOT pass validation."""

    def test_unknown_state_code(self):
        r = validate_plate("ZZ 00 AA 1234")
        assert r["is_valid"] is False

    def test_too_short(self):
        r = validate_plate("AB1")
        assert r["is_valid"] is False

    def test_empty_string(self):
        r = validate_plate("")
        assert r["is_valid"] is False

    def test_none_input(self):
        r = validate_plate(None)
        assert r["is_valid"] is False

    def test_random_text(self):
        r = validate_plate("HELLO WORLD")
        assert r["is_valid"] is False

    def test_special_chars(self):
        r = validate_plate("@#$%^&*()")
        assert r["is_valid"] is False


# ---------------------------------------------------------------------------
# OCR cleaning
# ---------------------------------------------------------------------------

class TestCleanOcrText:
    def test_lowercase_converted(self):
        assert clean_ocr_text("mh12ab1234") == "MH12AB1234"

    def test_special_chars_removed(self):
        result = clean_ocr_text("MH-12 AB!1234")
        assert "!" not in result
        assert "-" not in result

    def test_empty(self):
        assert clean_ocr_text("") == ""

    def test_spaces_preserved(self):
        result = clean_ocr_text("MH 12 AB 1234")
        assert " " in result

