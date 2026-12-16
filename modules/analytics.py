"""
modules/analytics.py
--------------------
Phase 4: pure-pandas analytics over parking sessions and detection logs.

Every function takes plain DataFrames (built from database rows), so the
logic is testable without MySQL.
"""

from __future__ import annotations

import pandas as pd

_HOUR_LABELS = [f"{h:02d}:00" for h in range(24)]


def sessions_df(rows: list[dict]) -> pd.DataFrame:
    """parking_records rows -> typed DataFrame (empty-safe)."""
    cols = ["id", "plate_number", "vehicle_type", "entry_time", "exit_time",
            "duration_minutes", "fee", "status"]
    df = pd.DataFrame(rows, columns=None) if rows else pd.DataFrame(columns=cols)
    for c in cols:
        if c not in df.columns:
            df[c] = None
    df["entry_time"] = pd.to_datetime(df["entry_time"], errors="coerce")
    df["exit_time"] = pd.to_datetime(df["exit_time"], errors="coerce")
    df["fee"] = pd.to_numeric(df["fee"], errors="coerce").fillna(0.0).astype(float)
    df["duration_minutes"] = pd.to_numeric(df["duration_minutes"], errors="coerce")
    return df


def detections_df(rows: list[dict]) -> pd.DataFrame:
    cols = ["id", "plate_number", "raw_ocr_text", "confidence", "image_path",
            "detected_at", "is_valid", "preprocessing_strategy"]
    df = pd.DataFrame(rows) if rows else pd.DataFrame(columns=cols)
    for c in cols:
        if c not in df.columns:
            df[c] = None
    df["detected_at"] = pd.to_datetime(df["detected_at"], errors="coerce")
    df["confidence"] = pd.to_numeric(df["confidence"], errors="coerce")
    df["is_valid"] = pd.to_numeric(df["is_valid"], errors="coerce").fillna(0).astype(int)
    return df


def kpis(sessions: pd.DataFrame, now: pd.Timestamp | None = None) -> dict:
    """Headline numbers for the dashboard."""
    now = now or pd.Timestamp.now()
    exited = sessions[sessions["status"] == "exited"]
    today = now.normalize()
    today_exits = exited[exited["exit_time"] >= today]
    return {
        "total_sessions": int(len(sessions)),
        "currently_parked": int((sessions["status"] == "parked").sum()),
        "unique_vehicles": int(sessions["plate_number"].nunique()),
        "total_revenue": float(exited["fee"].sum()),
        "today_revenue": float(today_exits["fee"].sum()),
        "avg_duration_min": float(exited["duration_minutes"].mean())
        if len(exited) and exited["duration_minutes"].notna().any() else 0.0,
        "avg_fee": float(exited["fee"].mean()) if len(exited) else 0.0,
    }


def daily_summary(sessions: pd.DataFrame, days: int,
                  now: pd.Timestamp | None = None) -> pd.DataFrame:
    """One row per calendar day: entries, exits, revenue (zero-filled)."""
    now = now or pd.Timestamp.now()
    idx = pd.date_range(end=now.normalize(), periods=days, freq="D")
    out = pd.DataFrame(index=idx)
    entries = sessions.dropna(subset=["entry_time"]).copy()
    entries["day"] = entries["entry_time"].dt.normalize()
    exits = sessions[sessions["status"] == "exited"].dropna(subset=["exit_time"]).copy()
    exits["day"] = exits["exit_time"].dt.normalize()
    out["entries"] = entries.groupby("day").size().reindex(idx, fill_value=0)
    out["exits"] = exits.groupby("day").size().reindex(idx, fill_value=0)
    out["revenue"] = exits.groupby("day")["fee"].sum().reindex(idx, fill_value=0.0)
    out.index.name = "date"
    return out.reset_index()


def hourly_entries(sessions: pd.DataFrame) -> pd.DataFrame:
    """Entries by hour of day (all 24 hours present) -> peak-hour chart."""
    s = sessions.dropna(subset=["entry_time"])
    counts = s["entry_time"].dt.hour.value_counts().reindex(range(24), fill_value=0)
    return pd.DataFrame({"hour": _HOUR_LABELS, "entries": counts.sort_index().values})


def by_vehicle_type(sessions: pd.DataFrame) -> pd.DataFrame:
    """Sessions and revenue per vehicle type."""
    s = sessions.copy()
    s["vehicle_type"] = s["vehicle_type"].fillna("Unknown")
    exited = s[s["status"] == "exited"]
    out = s.groupby("vehicle_type").size().rename("sessions").to_frame()
    out["revenue"] = exited.groupby("vehicle_type")["fee"].sum()
    out["revenue"] = out["revenue"].fillna(0.0)
    return out.reset_index().sort_values("sessions", ascending=False)


def top_vehicles(sessions: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """Most frequent plates with total spend."""
    if sessions.empty:
        return pd.DataFrame(columns=["plate_number", "visits", "total_fee"])
    g = sessions.groupby("plate_number").agg(
        visits=("id", "count"), total_fee=("fee", "sum")
    )
    return g.sort_values(["visits", "total_fee"], ascending=False).head(n).reset_index()


def detection_quality(det: pd.DataFrame) -> dict:
    """OCR quality metrics from detection_logs."""
    if det.empty:
        return {"total": 0, "valid_pct": 0.0, "avg_conf": 0.0}
    return {
        "total": int(len(det)),
        "valid_pct": float(100.0 * det["is_valid"].mean()),
        "avg_conf": float(det["confidence"].mean(skipna=True) or 0.0),
    }


def strategy_usage(det: pd.DataFrame) -> pd.DataFrame:
    """Which preprocessing strategy produced the winning OCR read."""
    if det.empty:
        return pd.DataFrame(columns=["strategy", "count"])
    c = det["preprocessing_strategy"].fillna("unknown").value_counts()
    return c.rename_axis("strategy").reset_index(name="count")
