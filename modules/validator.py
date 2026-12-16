"""
modules/validator.py
--------------------
Validates Indian vehicle registration number formats.

Indian plate format (BH series & state codes):
  State series :  AA 00 AA 0000   (2 letters, 2 digits, 1-3 letters, 4 digits)
  BH series    :  00BH 0000 AA    (year 2 digits, BH, 4 digits, 1-2 letters)

Examples:
  MH 12 AB 1234
  KA 05 MG 9999
  22BH 1234 AB
"""

import re
from typing import Optional

# ---------------------------------------------------------------------------
# Indian state/UT code list (official RTO codes)
# ---------------------------------------------------------------------------
_VALID_STATE_CODES: set[str] = {
    "AN", "AP", "AR", "AS", "BR", "CG", "CH", "DD", "DL", "DN",
    "GA", "GJ", "HP", "HR", "JH", "JK", "KA", "KL", "LA", "LD",
    "MH", "ML", "MN", "MP", "MZ", "NL", "OD", "PB", "PY", "RJ",
    "SK", "TG", "TN", "TR", "TS", "UK", "UP", "WB",  # TG = Telangana (replaced TS in 2024)
}

# ---------------------------------------------------------------------------
# Regex patterns
# ---------------------------------------------------------------------------

# Standard: AA-00[X]-AAA-0000  (spaces/hyphens optional)
# District code: 1-2 digits optionally followed by a letter (e.g. DL 3C, MH 4E)
_STATE_PATTERN = re.compile(
    r"^([A-Z]{2})\s*[-]?\s*(\d{1,2}[A-Z]?)\s*[-]?\s*([A-Z]{1,3})\s*[-]?\s*(\d{1,4})$",
    re.IGNORECASE,
)

# BH series: 00BH0000AA  (year + BH + 4 digits + 1-2 letters)
_BH_PATTERN = re.compile(
    r"^(\d{2})\s*BH\s*(\d{4})\s*([A-Z]{1,2})$",
    re.IGNORECASE,
)


def _normalise(plate: str) -> str:
    """Strip leading/trailing spaces and convert to uppercase."""
    return plate.strip().upper()


def validate_plate(plate: str) -> dict:
    """
    Validate an Indian vehicle registration number.

    Returns a dict:
        {
            "is_valid": bool,
            "normalised": str,        # cleaned-up plate text
            "format": str,            # "STATE" | "BH" | "UNKNOWN"
            "state_code": str | None,
            "reason": str             # human-readable verdict
        }
    """
    result = {
        "is_valid": False,
        "normalised": "",
        "format": "UNKNOWN",
        "state_code": None,
        "reason": "",
    }

    if not plate or not isinstance(plate, str):
        result["reason"] = "Empty or non-string input"
        return result

    normalised = _normalise(plate)
    # Remove common OCR noise characters
    normalised = re.sub(r"[^A-Z0-9\s\-]", "", normalised).strip()
    result["normalised"] = normalised

    if len(normalised) < 5:
        result["reason"] = "Too short to be a valid plate"
        return result

    # --- Try BH series first ---
    bh_match = _BH_PATTERN.match(normalised.replace(" ", "").replace("-", ""))
    if bh_match:
        year, number, letters = bh_match.groups()
        result.update(
            {
                "is_valid": True,
                "format": "BH",
                "state_code": "BH",
                "reason": f"Valid BH-series plate (year {year})",
            }
        )
        return result

    # --- Try standard state series ---
    state_match = _STATE_PATTERN.match(normalised.replace("-", ""))
    if state_match:
        state_code, district, series, number = state_match.groups()
        state_code = state_code.upper()
        if state_code in _VALID_STATE_CODES:
            result.update(
                {
                    "is_valid": True,
                    "format": "STATE",
                    "state_code": state_code,
                    "reason": f"Valid state plate – {state_code}",
                }
            )
        else:
            result.update(
                {
                    "is_valid": False,
                    "format": "STATE",
                    "state_code": state_code,
                    "reason": f"Unknown state code: {state_code}",
                }
            )
        return result

    result["reason"] = "Does not match any known Indian plate format"
    return result


def clean_ocr_text(raw: str) -> str:
    """
    Apply position-aware OCR correction heuristics for Indian number plates.

    Indian plate structure: [2 letters][1-2 digits][1-3 letters][1-4 digits]

    Strategy
    --------
    1. Uppercase + strip non-alphanumeric chars (keep spaces).
    2. Try to split into letter-zone / digit-zone segments.
    3. In letter zones: replace digits that look like letters (0→O, 1→I).
    4. In digit zones: replace letters that look like digits (O→0, I→1,
       S→5, B→8, Z→2, G→6).
    5. If the structure cannot be parsed, return cleaned text as-is so the
       validator can still attempt a match.
    """
    if not raw:
        return ""

    text = _normalise(raw)
    # Keep only alphanumeric and space
    text = re.sub(r"[^A-Z0-9\s]", "", text).strip()
    if not text:
        return ""

    # Collapse spaces for structure analysis, then re-insert them
    compact = text.replace(" ", "")

    # --- Position-aware substitution ---
    # Indian plate token structure (after removing spaces):
    #   [LL][DD?][LLL?][DDDD?]   where L=letter zone, D=digit zone
    # We walk char-by-char and decide zone by position heuristic.

    # Map for letter zones (digit→letter look-alike)
    _D_TO_L = {"0": "O", "1": "I", "5": "S", "8": "B"}
    # Map for digit zones (letter→digit look-alike)
    _L_TO_D = {"O": "0", "I": "1", "S": "5", "B": "8", "Z": "2", "G": "6", "Q": "0"}

    # Determine approximate zone boundaries:
    # Positions 0-1 → letter zone (state code)
    # Positions 2-3 → digit zone (district)
    # Positions 4-6 → letter zone (series)
    # Positions 7+  → digit zone (number)
    # For BH series: 0-1→digit, 2-3→letter("BH"), 4-7→digit, 8-9→letter

    corrected_chars = []
    n = len(compact)

    # Heuristic zone map (position in compact string, 0-indexed):
    #   Full plate (10 chars): MH 12 AB 1234 → "MH12AB1234"
    #   Idx: 0,1=state(L)  2,3=district(D)  4,5,6=series(L)  7,8,9,10=number(D)
    #
    # For the number zone we use the simpler rule:
    #   "last 4 characters of a 9-11 char compact string are digit zone"
    # This avoids mis-classifying I/O in the series run.

    def _zone(idx: int, total: int) -> str:
        if total >= 8:
            # Number zone: last 4 chars
            if idx >= total - 4:
                return "D"
            # District zone: chars at positions 2-3
            if 2 <= idx <= 3:
                return "D"
        # Everything else: letter zone
        return "L"

    for idx, ch in enumerate(compact):
        zone = _zone(idx, n)

        if zone == "L" and ch in _D_TO_L:
            corrected_chars.append(_D_TO_L[ch])
        elif zone == "D" and ch in _L_TO_D:
            corrected_chars.append(_L_TO_D[ch])
        else:
            corrected_chars.append(ch)

    corrected = "".join(corrected_chars)

    # Re-insert spaces if the original had them (preserve spacing style)
    if " " in text:
        # Try to put spaces back at the original positions
        result_chars: list[str] = []
        ci = 0
        for orig_ch in text:
            if orig_ch == " ":
                result_chars.append(" ")
            else:
                if ci < len(corrected):
                    result_chars.append(corrected[ci])
                    ci += 1
        return "".join(result_chars).strip()

    return corrected
