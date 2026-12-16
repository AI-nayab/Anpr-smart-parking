"""
Tests for modules/video_processor.py with a fake detector/OCR and a tiny
synthetic video, so no YOLO/EasyOCR weights are needed.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from modules.video_processor import get_video_info, iter_frames, open_capture, process_video


class FakeDetector:
    """Always 'detects' a plate in a fixed spot."""
    calls = 0

    def detect(self, frame):
        FakeDetector.calls += 1
        return [{"box": [20, 20, 120, 60], "confidence": 0.9, "class_id": 0, "class_name": "plate"}]


class FakeOCR:
    """Noisy reader: wrong on every 4th call."""
    n = 0

    def read_fast(self, roi):
        FakeOCR.n += 1
        if FakeOCR.n % 4 == 0:
            return "AP39A81234", 0.9, "clahe"
        return "AP39AB1234", 0.7, "clahe"


def make_video(path, frames=30):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (160, 100))
    for _ in range(frames):
        w.write(np.full((100, 160, 3), 128, np.uint8))
    w.release()


def test_iter_frames_skips(tmp_path):
    p = tmp_path / "v.avi"
    make_video(p, 30)
    cap = open_capture(str(p))
    assert get_video_info(cap).width == 160
    assert [i for i, _ in iter_frames(cap, frame_skip=5)] == [0, 5, 10, 15, 20, 25]
    cap.release()


def test_one_vehicle_one_result_and_noise_is_voted_out(tmp_path):
    p = tmp_path / "v.avi"
    make_video(p, 30)
    cap = open_capture(str(p))
    FakeOCR.n = FakeDetector.calls = 0
    seen = []
    tracks, processed = process_video(
        cap, FakeDetector(), FakeOCR(), frame_skip=2,
        on_frame=lambda i, img, t: seen.append(i))
    cap.release()
    assert processed == 15 and len(seen) == 15
    assert len(tracks) == 1                      # one plate -> one track
    assert tracks[0].plate_text == "AP39AB1234"  # noisy reads lose the vote
    assert tracks[0].is_valid
    assert FakeOCR.n < 15                        # settled track skipped some OCR calls


def test_max_frames_and_stop(tmp_path):
    p = tmp_path / "v.avi"
    make_video(p, 30)
    cap = open_capture(str(p))
    _, processed = process_video(cap, FakeDetector(), FakeOCR(), frame_skip=1, max_frames=4)
    assert processed == 4
    cap.release()
    cap = open_capture(str(p))
    _, processed = process_video(cap, FakeDetector(), FakeOCR(), frame_skip=1,
                                 should_stop=lambda: True)
    assert processed == 0
    cap.release()


def test_open_capture_bad_path():
    import pytest
    with pytest.raises(RuntimeError):
        open_capture("/nonexistent/video.mp4")
