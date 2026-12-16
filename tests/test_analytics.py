"""Tests for modules/analytics.py and modules/reports.py (pandas only)."""
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from modules import analytics as an
from modules import reports as rp

NOW = pd.Timestamp("2026-06-10 15:00")


def rows():
    n = NOW.to_pydatetime()
    return [
        dict(id=1, plate_number="AP39AB1234", vehicle_type="Four-Wheeler",
             entry_time=n - timedelta(hours=3), exit_time=n - timedelta(hours=1),
             duration_minutes=120, fee=60.0, status="exited"),
        dict(id=2, plate_number="AP39AB1234", vehicle_type="Four-Wheeler",
             entry_time=n - timedelta(days=1, hours=2), exit_time=n - timedelta(days=1),
             duration_minutes=120, fee=60.0, status="exited"),
        dict(id=3, plate_number="KA05MG9999", vehicle_type="Two-Wheeler",
             entry_time=n - timedelta(hours=1), exit_time=None,
             duration_minutes=None, fee=None, status="parked"),
    ]


def test_kpis():
    k = an.kpis(an.sessions_df(rows()), NOW)
    assert k["total_sessions"] == 3 and k["currently_parked"] == 1
    assert k["unique_vehicles"] == 2 and k["total_revenue"] == 120.0
    assert k["today_revenue"] == 60.0 and k["avg_duration_min"] == 120.0


def test_empty_inputs_do_not_crash():
    s = an.sessions_df([])
    assert an.kpis(s, NOW)["total_sessions"] == 0
    assert an.hourly_entries(s)["entries"].sum() == 0
    assert an.top_vehicles(s).empty
    assert len(an.daily_summary(s, 7, NOW)) == 7
    assert an.detection_quality(an.detections_df([]))["total"] == 0


def test_daily_summary_zero_fills_and_counts():
    d = an.daily_summary(an.sessions_df(rows()), 3, NOW)
    assert len(d) == 3 and d["revenue"].sum() == 120.0
    assert d.iloc[-1]["entries"] == 2 and d.iloc[-1]["revenue"] == 60.0


def test_group_functions():
    s = an.sessions_df(rows())
    bt = an.by_vehicle_type(s).set_index("vehicle_type")
    assert bt.loc["Four-Wheeler", "sessions"] == 2 and bt.loc["Two-Wheeler", "revenue"] == 0
    assert an.top_vehicles(s).iloc[0]["plate_number"] == "AP39AB1234"
    assert len(an.hourly_entries(s)) == 24


def test_detection_quality():
    d = an.detections_df([
        dict(id=1, plate_number="A", confidence=0.9, is_valid=1, preprocessing_strategy="clahe"),
        dict(id=2, plate_number="B", confidence=0.5, is_valid=0, preprocessing_strategy="clahe"),
    ])
    q = an.detection_quality(d)
    assert q["total"] == 2 and q["valid_pct"] == 50.0 and abs(q["avg_conf"] - 0.7) < 1e-9
    assert an.strategy_usage(d).iloc[0]["count"] == 2


def test_pdfs_and_csv():
    s = an.sessions_df(rows())
    k = an.kpis(s, NOW)
    pdf = rp.build_summary_pdf("Last 3 days", k, an.daily_summary(s, 3, NOW),
                               an.by_vehicle_type(s), an.top_vehicles(s))
    assert pdf.startswith(b"%PDF")
    receipt = dict(record_id=1, plate_number="AP 39 AB 1234", vehicle_type="Four-Wheeler",
                   entry_time=datetime(2026, 1, 1, 10), exit_time=datetime(2026, 1, 1, 12),
                   duration_str="2h 0m", hours_billed=2.0, rate_per_hour=30.0, total_fee=60.0)
    assert rp.build_receipt_pdf(receipt).startswith(b"%PDF")
    assert b"plate_number" in rp.df_to_csv_bytes(s)
