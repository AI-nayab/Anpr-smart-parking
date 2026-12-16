"""
tests/test_detector.py
----------------------
Unit tests for modules/detector.py

These tests cover the resolver logic and model availability check only –
no actual YOLO inference (which requires the model file and GPU/CPU time).

Run with:
    python -m pytest tests/test_detector.py -v
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from modules.detector import PlateDetector


class TestPlateDetectorInit:

    def test_default_model_path_fallback(self):
        """Without any config, falls back to models/license_plate_detector.pt"""
        det = PlateDetector()
        assert det._model_path is not None
        assert "license_plate_detector" in det._model_path

    def test_custom_model_path(self):
        det = PlateDetector(model_path="/tmp/my_model.pt")
        assert det._model_path == "/tmp/my_model.pt"

    def test_env_var_model_path(self, monkeypatch):
        monkeypatch.setenv("YOLO_MODEL_PATH", "/env/path/model.pt")
        det = PlateDetector()
        assert det._model_path == "/env/path/model.pt"

    def test_not_loaded_initially(self):
        det = PlateDetector()
        assert not det.is_loaded()

    def test_conf_iou_defaults(self):
        det = PlateDetector()
        assert 0 < det.conf <= 1
        assert 0 < det.iou <= 1

