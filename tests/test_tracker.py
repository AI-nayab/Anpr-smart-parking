"""Tests for modules/vehicle_tracker.py (no models needed)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from modules.vehicle_tracker import VehicleTracker, _iou


def det(box, text="", conf=0.0, valid=False):
    return {"box": box, "plate_text": text, "ocr_conf": conf, "confidence": 0.9, "valid": valid}


def test_iou_basic():
    assert _iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert _iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0
    assert 0 < _iou([0, 0, 10, 10], [5, 5, 15, 15]) < 1


def test_same_plate_one_track_and_confirmed_after_3_frames():
    t = VehicleTracker(min_hits=3)
    for i in range(3):
        t.update([det([100 + i, 100, 200 + i, 140], "AP39AB1234", 0.8, True)], frame_idx=i)
    assert len(t.all_tracks()) == 1
    v = t.confirmed_vehicles()
    assert len(v) == 1 and v[0].plate_text == "AP39AB1234" and v[0].frame_count == 3


def test_not_confirmed_before_min_hits():
    t = VehicleTracker(min_hits=3)
    t.update([det([0, 0, 50, 20], "AP39AB1234", 0.9, True)], frame_idx=0)
    assert t.confirmed_vehicles() == []


def test_voting_beats_single_noisy_read():
    t = VehicleTracker(min_hits=1)
    reads = [("AP39AB1234", 0.6, True)] * 3 + [("AP39A81234", 0.9, False)]
    for i, (txt, c, v) in enumerate(reads):
        t.update([det([10, 10, 110, 50], txt, c, v)], frame_idx=i)
    assert t.all_tracks()[0].plate_text == "AP39AB1234"
    assert t.all_tracks()[0].is_valid


def test_two_plates_two_tracks():
    t = VehicleTracker()
    for i in range(3):
        t.update([det([0, 0, 100, 40], "KA05MG9999", 0.8, True),
                  det([300, 200, 400, 240], "DL3CAB0001", 0.8, True)], frame_idx=i)
    assert {v.plate_text for v in t.confirmed_vehicles()} == {"KA05MG9999", "DL3CAB0001"}


def test_stale_track_closed_but_kept_in_results():
    t = VehicleTracker(max_age_frames=5, min_hits=1)
    t.update([det([0, 0, 100, 40], "AP39AB1234", 0.8, True)], frame_idx=0)
    t.update([], frame_idx=20)                       # long gap -> track closed
    assert t.active_tracks() == []
    assert [v.plate_text for v in t.confirmed_vehicles()] == ["AP39AB1234"]
    # the plate reappearing later is a NEW track
    t.update([det([0, 0, 100, 40], "AP39AB1234", 0.8, True)], frame_idx=21)
    assert len(t.all_tracks()) == 2


def test_match_and_reset():
    t = VehicleTracker()
    t.update([det([0, 0, 100, 40], "X", 0.5)], frame_idx=0)
    assert t.match([2, 2, 98, 38]) is not None
    assert t.match([500, 500, 600, 540]) is None
    t.reset()
    assert t.all_tracks() == []
