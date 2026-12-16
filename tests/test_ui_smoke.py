"""
End-to-end UI smoke tests with Streamlit's AppTest and an in-memory database.
No MySQL, YOLO or EasyOCR needed. Covers: every page renders, a vehicle can
enter and exit with the right bill, duplicates/invalid plates are rejected.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from streamlit.testing.v1 import AppTest

import ui.common as common
from fakes import FakeDB

APP = str(ROOT / "app.py")


@pytest.fixture()
def at(monkeypatch):
    db = FakeDB()
    monkeypatch.setattr(common, "get_db", lambda: db)
    app = AppTest.from_file(APP, default_timeout=30)
    app.db = db
    app.run()
    assert not app.exception
    return app


def goto(at, page):
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception, at.exception


def test_all_pages_render(at):
    for page in ["🔍 Image Detection", "📹 Video Detection", "🅿️ Parking Manager",
                 "📊 Analytics", "ℹ️ About"]:
        goto(at, page)


def enter(at, plate, vtype="Four-Wheeler", override=False):
    at.text_input(key="entry_plate").set_value(plate)
    at.selectbox(key="entry_type").set_value(vtype)
    if override:
        at.checkbox(key="entry_override").set_value(True)
    next(b for b in at.button if "Register entry" in b.label).click().run()
    assert not at.exception, at.exception


def test_entry_then_exit_with_bill(at):
    goto(at, "🅿️ Parking Manager")
    enter(at, "AP 39 AB 1234")
    assert at.db.get_active_session("AP39AB1234")
    assert any("entered" in s.value for s in at.success)

    # session was back-dated 95 min -> 2h block billing = 2 x 30 = 60 (4-wheeler)
    next(b for b in at.button if "Process exit" in b.label).click().run()
    assert not at.exception, at.exception
    row = at.db.sessions[0]
    assert row["status"] == "exited" and row["fee"] == 60.0
    assert at.session_state["last_receipt"]["plate_number"] == "AP 39 AB 1234"


def test_duplicate_entry_rejected(at):
    goto(at, "🅿️ Parking Manager")
    enter(at, "AP39AB1234")
    enter(at, "AP39AB1234")
    assert len(at.db.sessions) == 1
    assert any("already parked" in e.value for e in at.error)


def test_invalid_plate_needs_override(at):
    goto(at, "🅿️ Parking Manager")
    enter(at, "HELLO123")
    assert at.db.sessions == [] and at.warning
    enter(at, "HELLO123", override=True)
    assert len(at.db.sessions) == 1


def test_full_lot_blocks_entry(at, monkeypatch):
    import modules.parking_manager as pm
    monkeypatch.setattr(pm, "CAPACITY", 1)
    goto(at, "🅿️ Parking Manager")
    enter(at, "AP39AB1234")
    assert any(b.disabled for b in at.button if "Register entry" in b.label)


def test_analytics_with_data(at):
    goto(at, "🅿️ Parking Manager")
    enter(at, "AP39AB1234")
    next(b for b in at.button if "Process exit" in b.label).click().run()
    goto(at, "📊 Analytics")
    assert not at.exception
    assert len(at.markdown) > 5
