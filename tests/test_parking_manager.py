"""Tests for billing and occupancy logic in modules/parking_manager.py."""
import sys
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from modules import parking_manager as pm

T0 = datetime(2026, 1, 1, 10, 0)


def fee(vtype, minutes):
    return pm.calculate_fee(vtype, T0, T0 + timedelta(minutes=minutes))


def test_minimum_charge_is_half_hour():
    f = fee("Four-Wheeler", 5)
    assert f["hours_billed"] == 0.5 and f["total_fee"] == 0.5 * pm.RATE_FOUR_WHEELER


def test_rounds_up_to_next_block():
    assert fee("Four-Wheeler", 31)["hours_billed"] == 1.0
    assert fee("Four-Wheeler", 60)["hours_billed"] == 1.0
    assert fee("Four-Wheeler", 61)["hours_billed"] == 1.5


def test_rates_per_type():
    assert fee("Two-Wheeler", 60)["total_fee"] == pm.RATE_TWO_WHEELER
    assert fee("Heavy Vehicle", 120)["total_fee"] == 2 * pm.RATE_HEAVY
    assert fee("Unknown thing", 60)["total_fee"] == pm.RATE_FOUR_WHEELER  # default


def test_duration_string():
    assert fee("Two-Wheeler", 125)["duration_str"] == "2h 5m"
    assert pm.format_duration(timedelta(minutes=125)) == "2h 05m"
    assert pm.format_duration(timedelta(minutes=-5)) == "0h 00m"


def test_occupancy():
    o = pm.occupancy(25, capacity=50)
    assert o == {"capacity": 50, "used": 25, "free": 25, "percent": 50.0, "is_full": False}
    assert pm.occupancy(50, 50)["is_full"]
    assert pm.occupancy(70, 50)["free"] == 0 and pm.occupancy(70, 50)["percent"] == 100.0


def test_running_bill_and_exit_record():
    s = {"id": 3, "plate_number": "AP39AB1234", "vehicle_type": "Two-Wheeler", "entry_time": T0}
    b = pm.running_bill(s, T0 + timedelta(hours=2))
    assert b["total_fee"] == 2 * pm.RATE_TWO_WHEELER
    e = pm.build_exit_record(s)
    assert e["status"] == "exited" and e["id"] == 3
