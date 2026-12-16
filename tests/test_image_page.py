"""Image page logic with fake models: logs once, stores compact plates, no duplicate visits."""
import io
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import ui.common as common
import ui.image_page as ip
from fakes import FakeDB


class FakeDetector:
    def detect(self, img):
        return [{"box": [10, 10, 120, 50], "confidence": 0.88, "class_id": 0, "class_name": "plate"}]


class FakeOCR:
    def read_best(self, roi):
        return "AP 39 AB 1234", 0.81, "clahe"


def fake_upload():
    buf = io.BytesIO()
    Image.fromarray(np.full((120, 200, 3), 90, np.uint8)).save(buf, "PNG")
    buf.seek(0)
    buf.name = "car.png"
    return buf


def test_analyse_logs_once_with_compact_plate(monkeypatch):
    db = FakeDB()
    monkeypatch.setattr(common, "get_db", lambda: db)
    monkeypatch.setattr(ip, "load_detector", lambda: FakeDetector())
    monkeypatch.setattr(ip, "load_ocr", lambda: FakeOCR())

    res = ip._analyse(fake_upload(), {"auto_correct": True})
    assert len(res["plates"]) == 1
    p = res["plates"][0]
    assert p["plate"] == "AP39AB1234" and p["valid"] and p["db_saved"]
    assert len(db.logs) == 1 and db.logs[0]["plate_number"] == "AP39AB1234"
    # a detection registers the vehicle but is NOT a parking visit
    assert db.vehicles["AP39AB1234"]["total_visits"] == 0
