"""
modules/detector.py
-------------------
YOLO-based license-plate detector.

Uses a **dedicated** license-plate detection model, NOT the generic COCO
weights.  On first run the model is downloaded automatically via the
Ultralytics / HuggingFace Hub.

Supported model sources
-----------------------
1. Local .pt file   → set YOLO_MODEL_PATH in .env
2. Auto-download    → keremberke/yolov8n-license-plate-detection (HF Hub)
   This is a YOLOv8n model fine-tuned only on license plates; it is fully
   compatible with the ultralytics library that ships with YOLO11 support.
"""

from __future__ import annotations

import os
import logging
from pathlib import Path
from typing import Optional

try:
    import cv2  # type: ignore
except ImportError:
    cv2 = None  # cv2 is optional for the detector module

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Lazy imports – ultralytics is optional at import time (not all envs have it)
# ---------------------------------------------------------------------------
try:
    from ultralytics import YOLO

    _ULTRALYTICS_AVAILABLE = True
except ImportError:
    _ULTRALYTICS_AVAILABLE = False
    
try:
    from huggingface_hub import hf_hub_download
    _HF_AVAILABLE = True
except ImportError:
    _HF_AVAILABLE = False
    logger.warning("huggingface_hub not installed – model auto‑download disabled.")


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
# Public HF‑Hub model ID for license‑plate detection (no training required)
_HF_MODEL_ID = "joker5914/yolov8n-license-plate"
_DEFAULT_LOCAL_PATH = Path("models") / "license_plate_detector.pt"
_CONF_THRESHOLD = 0.30
_IOU_THRESHOLD = 0.45


class PlateDetector:
    """
    Wraps a YOLO model for number-plate detection.

    Usage::

        detector = PlateDetector()          # loads / downloads model
        results = detector.detect(image)    # image: np.ndarray (BGR)
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        conf: float = _CONF_THRESHOLD,
        iou: float = _IOU_THRESHOLD,
    ) -> None:
        self.conf = conf
        self.iou = iou
        self._model = None
        self._model_path = self._resolve_model_path(model_path)

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def load(self) -> "PlateDetector":
        """Load the YOLO model (lazy – call before first detect())."""
        if not _ULTRALYTICS_AVAILABLE:
            raise RuntimeError(
                "ultralytics is not installed.  Run: pip install ultralytics"
            )

        path = self._model_path
        if path and Path(path).exists():
            logger.info("Loading local model from: %s", path)
            self._model = YOLO(str(path))
        else:
            logger.info("Local model not found.  Downloading from HuggingFace Hub…")
            if not _HF_AVAILABLE:
                raise RuntimeError("huggingface_hub not installed – run: pip install huggingface_hub")
            try:
                # Download the weights (best.pt) to the default local path directory
                weights_path = hf_hub_download(repo_id=_HF_MODEL_ID, filename="best.pt", local_dir=Path("models"))
                logger.info("Model downloaded to %s", weights_path)
                self._model = YOLO(weights_path)
                # Save a copy to the configured path if different
                if path and str(weights_path) != str(path):
                    Path(path).parent.mkdir(parents=True, exist_ok=True)
                    # copy the downloaded file to the desired location
                    import shutil
                    shutil.copy2(weights_path, path)
                    logger.info("Model saved to: %s", path)
            except Exception as exc:
                logger.error("Failed to download or load model: %s", exc)
                raise
        return self

    def detect(self, image: np.ndarray) -> list[dict]:
        """
        Run plate detection on a single BGR image.

        Returns a list of dicts, one per detected plate::

            {
                "box":        [x1, y1, x2, y2],   # pixel coordinates
                "confidence": float,
                "class_id":   int,
                "class_name": str,
            }
        """
        if self._model is None:
            self.load()

        results = self._model.predict(
            source=image,
            conf=self.conf,
            iou=self.iou,
            verbose=False,
            device="cpu",
        )

        detections: list[dict] = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for box in boxes:
                xyxy = box.xyxy[0].tolist()
                detections.append(
                    {
                        "box": [int(v) for v in xyxy],
                        "confidence": float(box.conf[0]),
                        "class_id": int(box.cls[0]),
                        "class_name": result.names.get(int(box.cls[0]), "plate"),
                    }
                )
        return detections

    def is_loaded(self) -> bool:
        return self._model is not None

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_model_path(user_path: Optional[str]) -> Optional[str]:
        """
        Determine where to look for / save the model weights.

        Priority:
          1. user_path argument
          2. YOLO_MODEL_PATH env var
          3. default local path
        """
        if user_path:
            return user_path
        env_path = os.getenv("YOLO_MODEL_PATH", "")
        if env_path:
            return env_path
        return str(_DEFAULT_LOCAL_PATH)


# ---------------------------------------------------------------------------
# Module-level singleton (optional convenience)
# ---------------------------------------------------------------------------
_detector_singleton: Optional[PlateDetector] = None


def get_detector() -> PlateDetector:
    """Return (and cache) a module-level PlateDetector instance."""
    global _detector_singleton
    if _detector_singleton is None:
        _detector_singleton = PlateDetector()
    return _detector_singleton

