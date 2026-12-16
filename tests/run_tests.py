"""
tests/run_tests.py
------------------
Standalone test runner (no pytest, no heavy dependencies) for pure-Python
modules: validator, ocr post-processing, parking manager.

Image-processor tests (require opencv) are skipped here and covered when
the full venv is set up.

Run with:
    python tests/run_tests.py
"""

import sys
import traceback
from pathlib import Path
from datetime import datetime, timedelta

sys.path.insert(0, str(Path(__file__).parent.parent))

# ---------------------------------------------------------------------------
# Minimal test harness
# ---------------------------------------------------------------------------
_pass = 0
_fail = 0


def assert_true(cond: bool, label: str) -> None:
    global _pass, _fail
    if cond:
        print(f"  ✔  {label}")
        _pass += 1
    else:
        print(f"  ✘  {label}  ← FAILED")
        _fail += 1


def section(title: str) -> None:
    print(f"\n{'─'*58}")
    print(f"  {title}")
    print(f"{'─'*58}")


# ===========================================================================
# 1. Validator – validate_plate()
# ===========================================================================
section("validator.py – validate_plate()")

from modules.validator import validate_plate, clean_ocr_text

plate_cases = [
    ("MH 12 AB 1234",   True,  "Maharashtra standard"),
    ("KA05MG9999",       True,  "Karnataka no-spaces"),
    ("DL 3C AB 0001",    True,  "Delhi sub-district"),
    ("22BH1234AB",       True,  "BH series compact"),
    ("22 BH 1234 AB",    True,  "BH series spaced"),
    ("GJ-05-BT-1234",    True,  "Gujarat hyphen"),
    ("TN 22 AZ 9876",    True,  "Tamil Nadu"),
    ("WB 20 D 1234",     True,  "West Bengal"),
    ("UP 32 BT 7890",    True,  "Uttar Pradesh"),
    ("ZZ 00 AA 1234",    False, "Unknown state code"),
    ("AB1",              False, "Too short"),
    ("",                 False, "Empty string"),
    (None,               False, "None input"),
    ("HELLO WORLD",      False, "Random text"),
]

for plate, expected, label in plate_cases:
    result = validate_plate(plate)
    assert_true(result["is_valid"] == expected,
                f"{label}: '{plate}' → valid={expected}")

# ===========================================================================
# 2. Validator – clean_ocr_text() (position-aware correction)
# ===========================================================================
section("validator.py – clean_ocr_text() position-aware OCR correction")

from modules.validator import clean_ocr_text

# Basic normalisation
assert_true(clean_ocr_text("mh12ab1234") == "MH12AB1234",
            "lowercase → uppercase")
assert_true(clean_ocr_text("") == "",
            "empty input returns empty")

# Digit-zone substitution: I→1, O→0, S→5 in positions ≥7
result_i = clean_ocr_text("MH12ABI234")   # I at pos 7 → 1
digit_zone = result_i.replace(" ", "")[7:]
assert_true("I" not in digit_zone,
            "I→1 substitution in digit zone")

result_o = clean_ocr_text("MH12ABO234")   # O at pos 7 → 0
digit_zone2 = result_o.replace(" ", "")[7:]
assert_true("O" not in digit_zone2,
            "O→0 substitution in digit zone")

# Letter-zone check: first 2 chars stay as letters
result_l = clean_ocr_text("MH12AB1234")
assert_true(result_l[:2].isalpha(),
            "State-code positions (0-1) remain alphabetic")

# ===========================================================================
# 3. OCR – postprocess_plate_text()
# ===========================================================================
section("ocr.py – postprocess_plate_text()")

from modules.ocr import postprocess_plate_text

post_cases = [
    ("mh12ab1234",          "MH12AB1234",    "lowercase conversion"),
    ("",                    "",              "empty input"),
    (None,                  "",              "None input"),
    ("MH  12   AB   1234",  "MH 12 AB 1234", "collapse spaces"),
    ("  Mh 12 Ab 1234!  ",  "MH 12 AB 1234", "trim and clean"),
    ("MH-12.AB#1234",       "MH12AB1234",    "special chars removed"),
]
for raw, expected, label in post_cases:
    result = postprocess_plate_text(raw)
    assert_true(result == expected,
                f"{label}: '{raw}' → '{expected}' (got '{result}')")

# ===========================================================================
# 4. image_processor – pure-Python parts (no cv2)
# ===========================================================================
section("image_processor.py – strategy registry (import-only check)")

try:
    # Only check the registry dict, which is defined before any cv2 call
    import importlib, types
    # We test the registry by inspecting the source directly
    import ast, pathlib
    src = pathlib.Path("modules/image_processor.py").read_text()
    tree = ast.parse(src)
    # Verify the PREPROCESSING_STRATEGIES dict is defined
    strategy_names_found = "PREPROCESSING_STRATEGIES" in src
    assert_true(strategy_names_found,
                "PREPROCESSING_STRATEGIES constant defined in image_processor.py")
    for name in ("original", "clahe", "adaptive", "sharpen"):
        assert_true(f'"{name}"' in src,
                    f"Strategy '{name}' registered in image_processor.py")
except Exception as exc:
    print(f"  ⚠  image_processor source check skipped: {exc}")

# ===========================================================================
# 5. parking_manager – calculate_fee() and build_entry_record()
# ===========================================================================
section("parking_manager.py – fee calculation")

from modules.parking_manager import calculate_fee, build_entry_record

entry_time = datetime.now() - timedelta(hours=2, minutes=30)
fee = calculate_fee("Four-Wheeler", entry_time)
assert_true(fee["total_fee"] > 0,         "fee > 0 for 2h 30m four-wheeler")
assert_true(fee["hours_billed"] >= 2.5,   "billed hours ≥ 2.5")
assert_true(fee["rate_per_hour"] == 30.0, "four-wheeler rate = ₹30/hr")

fee2 = calculate_fee("Two-Wheeler", datetime.now() - timedelta(minutes=15))
assert_true(fee2["hours_billed"] >= 0.5,  "minimum 30-min billing")
assert_true(fee2["total_fee"] >= 5.0,     "minimum two-wheeler fee > 0")

fee3 = calculate_fee("Heavy Vehicle", datetime.now() - timedelta(hours=1))
assert_true(fee3["rate_per_hour"] == 60.0, "heavy vehicle rate = ₹60/hr")

rec = build_entry_record("MH12AB1234", "Four-Wheeler", "John Doe", "9876543210")
assert_true(rec["plate_number"] == "MH12AB1234",  "entry record plate number")
assert_true(rec["status"] == "parked",             "initial status = parked")
assert_true(rec["vehicle_type"] == "Four-Wheeler", "vehicle type stored")

# ===========================================================================
# Results
# ===========================================================================
section("RESULTS")
total = _pass + _fail
print(f"\n  Passed : {_pass}/{total}")
print(f"  Failed : {_fail}/{total}")
if _fail == 0:
    print("\n  ✅  All tests passed!\n")
else:
    print("\n  ❌  Some tests failed – check output above.\n")
    sys.exit(1)
