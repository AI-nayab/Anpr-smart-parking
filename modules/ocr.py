"""
modules/ocr.py
--------------
EasyOCR-based text extraction from cropped plate images.

The reader is initialised once (lazy) and cached for the session lifetime to
avoid reloading the ~100 MB neural network on every call.

Best-of-N strategy
------------------
read_best() runs every preprocessing strategy (original, clahe, adaptive,
sharpen, bilateral, morphological) and returns the OCR result with the highest confidence.
This significantly improves recognition accuracy on difficult plates.
"""

from __future__ import annotations

import logging
import os
import re
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

try:
    import easyocr

    _EASYOCR_AVAILABLE = True
except ImportError:
    _EASYOCR_AVAILABLE = False
    logger.warning("easyocr not installed – OCR will not work.")

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
_DEFAULT_LANGUAGES = ["en"]
_MIN_CONFIDENCE = 0.25   # lowered slightly to catch partial reads


class PlateOCR:
    """
    Wraps EasyOCR for license-plate text extraction.

    Usage::

        ocr = PlateOCR()
        text, confidence, strategy = ocr.read_best(plate_roi)
    """

    def __init__(
        self,
        languages: Optional[list[str]] = None,
        gpu: bool = False,
    ) -> None:
        if not _EASYOCR_AVAILABLE:
            raise RuntimeError(
                "easyocr is not installed.  Run: pip install easyocr"
            )

        env_langs = os.getenv("OCR_LANGUAGES", "")
        if languages is None:
            languages = (
                [lang.strip() for lang in env_langs.split(",") if lang.strip()]
                if env_langs
                else _DEFAULT_LANGUAGES
            )

        self._languages = languages
        self._gpu = gpu
        self._reader: Optional["easyocr.Reader"] = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def load(self) -> "PlateOCR":
        """Initialise the EasyOCR reader (downloads models on first use)."""
        if self._reader is None:
            logger.info(
                "Initialising EasyOCR reader (languages: %s)…", self._languages
            )
            self._reader = easyocr.Reader(self._languages, gpu=self._gpu)
            logger.info("EasyOCR ready.")
        return self

    def is_loaded(self) -> bool:
        return self._reader is not None

    # ------------------------------------------------------------------
    # Core read (single image)
    # ------------------------------------------------------------------

    def read(self, image: np.ndarray) -> tuple[str, float]:
        """
        Extract text from a plate image (BGR NumPy array).

        Returns:
            (text, confidence)  – combined string and mean confidence.
            Returns ("", 0.0) on failure.
        """
        if self._reader is None:
            self.load()

        if image is None or image.size == 0:
            return "", 0.0

        try:
            results = self._reader.readtext(
                image,
                detail=1,
                paragraph=False,
                # Hint EasyOCR that we expect alphanumeric plate text
                allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 ",
            )
        except Exception as exc:
            logger.error("EasyOCR readtext failed: %s", exc)
            return "", 0.0

        if not results:
            return "", 0.0

        texts, confs = [], []
        for (_bbox, text, conf) in results:
            if conf >= _MIN_CONFIDENCE:
                texts.append(text.strip())
                confs.append(conf)

        if not texts:
            return "", 0.0

        combined = " ".join(t for t in texts if t)
        mean_conf = float(sum(confs) / len(confs))
        return combined, mean_conf

    # ------------------------------------------------------------------
    # Best-of-N: try all preprocessing strategies, return highest-confidence
    # ------------------------------------------------------------------

    def read_best(
        self, raw_roi: np.ndarray
    ) -> tuple[str, float, str]:
        """
        Run OCR on every preprocessing strategy and return the best result.

        Selection logic:
          1. Run OCR on all preprocessed variants.
          2. Among candidates that validate as Indian plates, pick highest conf.
          3. If no valid candidate, pick highest confidence overall.

        Args:
            raw_roi: Unprocessed plate crop (BGR NumPy array).

        Returns:
            (text, confidence, strategy_name)
            strategy_name is the preprocessing that gave the best result.
        """
        # Import here to avoid circular imports at module load time
        from modules.image_processor import all_preprocessed
        from modules.validator import validate_plate

        preprocessed = all_preprocessed(raw_roi)
        if not preprocessed:
            return "", 0.0, "none"

        candidates: list[tuple[str, float, str]] = []

        for strategy_name, img in preprocessed.items():
            text, conf = self.read(img)
            if text:
                candidates.append((text, conf, strategy_name))

        if not candidates:
            return "", 0.0, "none"

        # Prefer candidates that validate as Indian plates
        valid_candidates = []
        for text, conf, strat in candidates:
            cleaned = postprocess_plate_text(text)
            v = validate_plate(cleaned)
            if v["is_valid"]:
                valid_candidates.append((text, conf, strat))

        if valid_candidates:
            # Pick highest confidence among valid candidates
            valid_candidates.sort(key=lambda x: x[1], reverse=True)
            return valid_candidates[0]

        # Fallback: highest confidence overall
        candidates.sort(key=lambda x: x[1], reverse=True)
        return candidates[0]

    # ------------------------------------------------------------------
    # Fast read for video: only the two cheapest strategies
    # ------------------------------------------------------------------

    def read_fast(self, raw_roi: np.ndarray) -> tuple[str, float, str]:
        """Quick OCR for video frames (2 strategies instead of 6).

        Returns (text, confidence, strategy_name) like :meth:`read_best`.
        """
        from modules.image_processor import preprocess_plate_roi
        from modules.validator import validate_plate

        best: tuple[str, float, str] = ("", 0.0, "none")
        best_valid = False
        for strategy in ("clahe", "original"):
            try:
                img = preprocess_plate_roi(raw_roi, strategy)
            except Exception as exc:  # defensive: bad crop
                logger.debug("preprocess %s failed: %s", strategy, exc)
                continue
            text, conf = self.read(img)
            if not text:
                continue
            valid = validate_plate(postprocess_plate_text(text))["is_valid"]
            if (valid, conf) > (best_valid, best[1]):
                best, best_valid = (text, conf, strategy), valid
            if valid:
                break  # good enough, skip the second pass
        return best

    # ------------------------------------------------------------------
    # Detail read (returns all segments with bounding boxes)
    # ------------------------------------------------------------------

    def read_all(self, image: np.ndarray) -> list[dict]:
        """
        Return all detected text segments with their bounding boxes.

        Each element::

            {
                "bbox":       [[x1,y1],[x2,y1],[x2,y2],[x1,y2]],
                "text":       str,
                "confidence": float,
            }
        """
        if self._reader is None:
            self.load()

        if image is None or image.size == 0:
            return []

        try:
            results = self._reader.readtext(
                image,
                detail=1,
                allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 ",
            )
        except Exception as exc:
            logger.error("EasyOCR readtext failed: %s", exc)
            return []

        return [
            {"bbox": bbox, "text": text, "confidence": float(conf)}
            for (bbox, text, conf) in results
        ]


# ---------------------------------------------------------------------------
# Post-processing helpers
# ---------------------------------------------------------------------------

def postprocess_plate_text(raw: str) -> str:
    """
    Clean raw OCR output for Indian plate text.

    Steps:
      - Uppercase
      - Remove non-alphanumeric characters (keep spaces)
      - Collapse multiple spaces to one
    """
    if not raw:
        return ""

    text = raw.upper()
    text = re.sub(r"[^A-Z0-9 ]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------
_ocr_singleton: Optional[PlateOCR] = None


def get_ocr() -> PlateOCR:
    """Return (and cache) a module-level PlateOCR instance."""
    global _ocr_singleton
    if _ocr_singleton is None:
        _ocr_singleton = PlateOCR()
    return _ocr_singleton

