"""
modules/parking_manager.py
--------------------------
Parking management logic: entry / exit, duration, and billing.

This module is stateless – all persistence is delegated to database.py.
Billing rates are loaded from environment variables at import time.
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta
from typing import Optional

# ---------------------------------------------------------------------------
# Rates (₹ per hour)
# ---------------------------------------------------------------------------

def _rate(env_key: str, default: int) -> float:
    try:
        return float(os.getenv(env_key, str(default)))
    except ValueError:
        return float(default)


RATE_TWO_WHEELER  = _rate("PARKING_RATE_TWO_WHEELER", 10)
RATE_FOUR_WHEELER = _rate("PARKING_RATE_FOUR_WHEELER", 30)
RATE_HEAVY        = _rate("PARKING_RATE_HEAVY", 60)

VEHICLE_TYPES = ["Two-Wheeler", "Four-Wheeler", "Heavy Vehicle"]

# Total parking slots in the lot (PARKING_CAPACITY in .env)
def _capacity() -> int:
    try:
        return max(1, int(os.getenv("PARKING_CAPACITY", "50")))
    except ValueError:
        return 50


CAPACITY = _capacity()

_RATE_MAP: dict[str, float] = {
    "Two-Wheeler":    RATE_TWO_WHEELER,
    "Four-Wheeler":   RATE_FOUR_WHEELER,
    "Heavy Vehicle":  RATE_HEAVY,
}

# Minimum billing period (minutes)
_MIN_BILLING_MINUTES = 30


# ---------------------------------------------------------------------------
# Core functions
# ---------------------------------------------------------------------------

def calculate_duration(entry_time: datetime, exit_time: Optional[datetime] = None) -> timedelta:
    """Return the parking duration.  Uses *now* if *exit_time* is None."""
    if exit_time is None:
        exit_time = datetime.now()
    return exit_time - entry_time


def calculate_fee(
    vehicle_type: str,
    entry_time: datetime,
    exit_time: Optional[datetime] = None,
) -> dict:
    """
    Calculate the parking fee.

    Returns::

        {
            "duration":        timedelta,
            "duration_str":    "2h 30m",
            "hours_billed":    float,   # rounded up to nearest 0.5 h
            "rate_per_hour":   float,
            "total_fee":       float,   # ₹
            "vehicle_type":    str,
        }
    """
    duration = calculate_duration(entry_time, exit_time)
    total_minutes = int(duration.total_seconds() / 60)

    # Round up to nearest _MIN_BILLING_MINUTES block
    billed_minutes = max(
        _MIN_BILLING_MINUTES,
        ((-(-total_minutes // _MIN_BILLING_MINUTES)) * _MIN_BILLING_MINUTES),
    )
    hours_billed = billed_minutes / 60.0

    rate = _RATE_MAP.get(vehicle_type, RATE_FOUR_WHEELER)
    total_fee = round(hours_billed * rate, 2)

    # Human-readable duration
    h, rem = divmod(total_minutes, 60)
    duration_str = f"{h}h {rem}m"

    return {
        "duration":      duration,
        "duration_str":  duration_str,
        "hours_billed":  hours_billed,
        "rate_per_hour": rate,
        "total_fee":     total_fee,
        "vehicle_type":  vehicle_type,
    }


def build_entry_record(
    plate_number: str,
    vehicle_type: str,
    owner_name: str = "",
    contact: str = "",
    notes: str = "",
) -> dict:
    """
    Build a dict representing a new parking entry.

    Use ``entry['plate_number']`` / ``entry['vehicle_type']`` with
    database.record_entry().
    """
    return {
        "plate_number": plate_number.upper().strip(),
        "vehicle_type": vehicle_type,
        "owner_name":   owner_name.strip(),
        "contact":      contact.strip(),
        "notes":        notes.strip(),
        "entry_time":   datetime.now(),
        "status":       "parked",
    }


def build_exit_record(entry: dict) -> dict:
    """
    Given an *entry* record dict (from the DB), compute the exit record.

    Returns a dict with fee details merged in.
    """
    exit_time = datetime.now()
    fee_info = calculate_fee(
        vehicle_type=entry.get("vehicle_type", "Four-Wheeler"),
        entry_time=entry["entry_time"],
        exit_time=exit_time,
    )
    return {
        "id":           entry["id"],
        "plate_number": entry["plate_number"],
        "exit_time":    exit_time,
        "status":       "exited",
        **fee_info,
    }



# ---------------------------------------------------------------------------
# Helpers used by the Parking Manager page
# ---------------------------------------------------------------------------

def format_duration(td: timedelta) -> str:
    """'2h 05m' style duration (never negative)."""
    total = max(0, int(td.total_seconds() // 60))
    h, m = divmod(total, 60)
    return f"{h}h {m:02d}m"


def occupancy(parked_count: int, capacity: Optional[int] = None) -> dict:
    """Slot usage summary: used / free / percent / full flag."""
    cap = capacity or CAPACITY
    used = max(0, parked_count)
    return {
        "capacity": cap,
        "used": used,
        "free": max(0, cap - used),
        "percent": min(100.0, round(100.0 * used / cap, 1)),
        "is_full": used >= cap,
    }


def running_bill(session: dict, now: Optional[datetime] = None) -> dict:
    """Fee-so-far for an open session row from parking_records."""
    return calculate_fee(
        vehicle_type=session.get("vehicle_type") or "Four-Wheeler",
        entry_time=session["entry_time"],
        exit_time=now or datetime.now(),
    )
