"""
modules/reports.py
------------------
PDF / CSV report generation (Phase 4) using fpdf2.

fpdf2's built-in fonts only cover Latin-1, so the rupee sign is written as
"Rs." in PDFs (the web UI still shows the real symbol).
"""

from __future__ import annotations

from datetime import datetime

import pandas as pd
from fpdf import FPDF

_TITLE = "ANPR Smart Parking"


def _money(v: float) -> str:
    return f"Rs. {v:,.2f}"


def _safe(text) -> str:
    """Strip characters the core PDF fonts cannot encode."""
    return str(text).encode("latin-1", "replace").decode("latin-1")


def _pdf() -> FPDF:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    return pdf


def build_receipt_pdf(receipt: dict) -> bytes:
    """
    One-page parking receipt.

    receipt keys: plate_number, vehicle_type, entry_time, exit_time,
    duration_str, hours_billed, rate_per_hour, total_fee, record_id
    """
    pdf = _pdf()
    pdf.set_font("Helvetica", "B", 18)
    pdf.cell(0, 10, _safe(_TITLE), new_x="LMARGIN", new_y="NEXT", align="C")
    pdf.set_font("Helvetica", "", 11)
    pdf.cell(0, 7, "Parking Receipt", new_x="LMARGIN", new_y="NEXT", align="C")
    pdf.ln(6)

    rows = [
        ("Receipt No.", f"#{receipt.get('record_id', '-')}"),
        ("Plate Number", receipt["plate_number"]),
        ("Vehicle Type", receipt["vehicle_type"]),
        ("Entry Time", receipt["entry_time"].strftime("%d %b %Y, %H:%M")),
        ("Exit Time", receipt["exit_time"].strftime("%d %b %Y, %H:%M")),
        ("Duration", receipt["duration_str"]),
        ("Billed Hours", f"{receipt['hours_billed']:.1f} h"),
        ("Rate", f"{_money(receipt['rate_per_hour'])} / hour"),
    ]
    pdf.set_font("Helvetica", "", 11)
    for label, value in rows:
        pdf.set_font("Helvetica", "B", 11)
        pdf.cell(55, 8, _safe(label))
        pdf.set_font("Helvetica", "", 11)
        pdf.cell(0, 8, _safe(value), new_x="LMARGIN", new_y="NEXT")

    pdf.ln(4)
    pdf.set_font("Helvetica", "B", 15)
    pdf.cell(55, 12, "TOTAL")
    pdf.cell(0, 12, _money(receipt["total_fee"]), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(8)
    pdf.set_font("Helvetica", "I", 9)
    pdf.cell(0, 6, f"Generated {datetime.now():%d %b %Y %H:%M}. Thank you!",
             new_x="LMARGIN", new_y="NEXT", align="C")
    return bytes(pdf.output())


def _table(pdf: FPDF, df: pd.DataFrame, widths: list[float]) -> None:
    pdf.set_font("Helvetica", "B", 9)
    for col, w in zip(df.columns, widths):
        pdf.cell(w, 7, _safe(col), border=1)
    pdf.ln()
    pdf.set_font("Helvetica", "", 9)
    for _, row in df.iterrows():
        for val, w in zip(row, widths):
            pdf.cell(w, 6, _safe(val)[:28], border=1)
        pdf.ln()


def build_summary_pdf(
    period_label: str,
    kpi: dict,
    daily: pd.DataFrame,
    by_type: pd.DataFrame,
    top: pd.DataFrame,
) -> bytes:
    """Multi-section analytics summary report."""
    pdf = _pdf()
    pdf.set_font("Helvetica", "B", 18)
    pdf.cell(0, 10, _safe(f"{_TITLE} - Summary Report"),
             new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 6, _safe(f"{period_label}  |  generated {datetime.now():%d %b %Y %H:%M}"),
             new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)

    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "Key figures", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    for label, val in [
        ("Total sessions", kpi["total_sessions"]),
        ("Unique vehicles", kpi["unique_vehicles"]),
        ("Currently parked", kpi["currently_parked"]),
        ("Total revenue", _money(kpi["total_revenue"])),
        ("Average fee", _money(kpi["avg_fee"])),
        ("Average stay", f"{kpi['avg_duration_min']:.0f} min"),
    ]:
        pdf.cell(60, 6, _safe(label))
        pdf.cell(0, 6, _safe(val), new_x="LMARGIN", new_y="NEXT")

    pdf.ln(4)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "Revenue by vehicle type", new_x="LMARGIN", new_y="NEXT")
    t = by_type.copy()
    t["revenue"] = t["revenue"].map(_money)
    _table(pdf, t.rename(columns=str.title), [60, 40, 50])

    pdf.ln(4)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "Most frequent vehicles", new_x="LMARGIN", new_y="NEXT")
    tp = top.copy()
    tp["total_fee"] = tp["total_fee"].map(_money)
    _table(pdf, tp.rename(columns={"plate_number": "Plate", "visits": "Visits",
                                   "total_fee": "Total Paid"}), [60, 30, 50])

    pdf.add_page()
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "Daily activity", new_x="LMARGIN", new_y="NEXT")
    d = daily.copy()
    d["date"] = d["date"].dt.strftime("%d %b %Y")
    d["revenue"] = d["revenue"].map(_money)
    _table(pdf, d.rename(columns=str.title), [45, 30, 30, 45])
    return bytes(pdf.output())


def df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """UTF-8 (with BOM so Excel opens it correctly) CSV bytes."""
    return df.to_csv(index=False).encode("utf-8-sig")
