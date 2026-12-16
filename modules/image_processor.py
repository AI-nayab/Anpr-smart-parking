"""
modules/image_processor.py
--------------------------
Pre- and post-processing utilities for number-plate images.
All functions are pure (no global state) and work on NumPy arrays (BGR).

Preprocessing strategies
------------------------
Four named strategies are exposed so the OCR module can try each and
pick the result with the highest confidence:

  "original"  – no changes, raw crop
  "clahe"     – upscale + CLAHE + Gaussian denoise + Otsu threshold
  "adaptive"  – upscale + greyscale + adaptive threshold
  "sharpen"   – upscale + unsharp-mask sharpening
"""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image


# ---------------------------------------------------------------------------
# Format helpers
# ---------------------------------------------------------------------------

def pil_to_bgr(pil_image: Image.Image) -> np.ndarray:
    """Convert a PIL Image (RGB) to a NumPy BGR array for OpenCV."""
    return cv2.cvtColor(np.array(pil_image.convert("RGB")), cv2.COLOR_RGB2BGR)


def bgr_to_pil(bgr: np.ndarray) -> Image.Image:
    """Convert a NumPy BGR array to a PIL Image (RGB)."""
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def bgr_to_rgb(bgr: np.ndarray) -> np.ndarray:
    """Return an RGB copy of a BGR image."""
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _upscale_if_small(roi: np.ndarray, min_width: int = 300) -> np.ndarray:
    """Upscale *roi* so its width is at least *min_width* pixels.

    A higher minimum width improves OCR resolution.
    """
    h, w = roi.shape[:2]
    if w < min_width:
        scale = min_width / w
        roi = cv2.resize(roi, None, fx=scale, fy=scale,
                         interpolation=cv2.INTER_CUBIC)
    return roi


def _to_grey(roi: np.ndarray) -> np.ndarray:
    if len(roi.shape) == 3:
        return cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    return roi.copy()


def _to_bgr3ch(grey: np.ndarray) -> np.ndarray:
    """Return a 3-channel BGR image from a greyscale array."""
    return cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR)


# ---------------------------------------------------------------------------
# Individual preprocessing strategies
# ---------------------------------------------------------------------------

def _strategy_original(roi: np.ndarray) -> np.ndarray:
    """Return a resized copy with no other processing."""
    return _upscale_if_small(roi.copy())


def _strategy_clahe(roi: np.ndarray) -> np.ndarray:
    """
    CLAHE contrast enhancement + Gaussian denoise + Otsu binarisation.
    Best for low-contrast or uneven-lighting plates.
    """
    roi = _upscale_if_small(roi)
    grey = _to_grey(roi)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    grey = clahe.apply(grey)
    grey = cv2.GaussianBlur(grey, (3, 3), 0)
    _, binary = cv2.threshold(grey, 0, 255,
                              cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return _to_bgr3ch(binary)


def _strategy_adaptive(roi: np.ndarray) -> np.ndarray:
    """
    Adaptive thresholding.
    Good for plates with shadows or non-uniform backgrounds.
    """
    roi = _upscale_if_small(roi)
    grey = _to_grey(roi)
    grey = cv2.GaussianBlur(grey, (3, 3), 0)
    binary = cv2.adaptiveThreshold(
        grey, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=11,
        C=2,
    )
    return _to_bgr3ch(binary)


def _strategy_sharpen(roi: np.ndarray) -> np.ndarray:
    """
    Unsharp-mask sharpening.
    Helps when plate text is blurry but contrast is adequate.
    """
    roi = _upscale_if_small(roi)
    grey = _to_grey(roi)
    # Unsharp mask: sharpened = original + weight*(original - blurred)
    blurred = cv2.GaussianBlur(grey, (0, 0), sigmaX=3)
    sharpened = cv2.addWeighted(grey, 1.5, blurred, -0.5, 0)
    sharpened = np.clip(sharpened, 0, 255).astype(np.uint8)
    return _to_bgr3ch(sharpened)


def _strategy_bilateral(roi: np.ndarray) -> np.ndarray:
    """
    Bilateral filter + CLAHE + Otsu.
    Preserves edges (plate chars) while smoothing noise.
    """
    roi = _upscale_if_small(roi)
    grey = _to_grey(roi)
    # Bilateral filter preserves edges better than Gaussian
    grey = cv2.bilateralFilter(grey, 11, 17, 17)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    grey = clahe.apply(grey)
    _, binary = cv2.threshold(grey, 0, 255,
                              cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return _to_bgr3ch(binary)


def _strategy_morphological(roi: np.ndarray) -> np.ndarray:
    """
    Morphological cleaning after adaptive threshold.
    Good for removing small noise dots while keeping text.
    """
    roi = _upscale_if_small(roi)
    grey = _to_grey(roi)
    grey = cv2.GaussianBlur(grey, (3, 3), 0)
    binary = cv2.adaptiveThreshold(
        grey, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=15,
        C=4,
    )
    # Open (remove small noise) then close (fill small gaps in chars)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)
    return _to_bgr3ch(binary)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

#: All available strategies in the order they are tried by default.
PREPROCESSING_STRATEGIES: dict[str, callable] = {
    "original":      _strategy_original,
    "clahe":         _strategy_clahe,
    "adaptive":      _strategy_adaptive,
    "sharpen":       _strategy_sharpen,
    "bilateral":     _strategy_bilateral,
    "morphological": _strategy_morphological,
}


def preprocess_plate_roi(roi: np.ndarray, strategy: str = "clahe") -> np.ndarray:
    """
    Enhance a cropped plate region to improve OCR accuracy.

    Args:
        roi:      Cropped plate BGR image (NumPy array).
        strategy: One of "original", "clahe", "adaptive", "sharpen".

    Returns:
        Enhanced BGR image (same number of channels as input if greyscale
        conversion is applied, returned as 3-channel BGR for consistency).
    """
    if roi is None or roi.size == 0:
        return roi
    fn = PREPROCESSING_STRATEGIES.get(strategy, _strategy_clahe)
    return fn(roi)


def all_preprocessed(roi: np.ndarray) -> dict[str, np.ndarray]:
    """
    Apply every preprocessing strategy to *roi* and return a dict mapping
    strategy name → preprocessed image.  Used by the OCR best-of-N picker.
    """
    if roi is None or roi.size == 0:
        return {}
    return {name: fn(roi) for name, fn in PREPROCESSING_STRATEGIES.items()}


def resize_for_display(image: np.ndarray, max_width: int = 800) -> np.ndarray:
    """Resize image so that its width does not exceed *max_width* pixels."""
    h, w = image.shape[:2]
    if w <= max_width:
        return image
    scale = max_width / w
    new_h = int(h * scale)
    return cv2.resize(image, (max_width, new_h), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------------------
# Annotation helpers
# ---------------------------------------------------------------------------

def draw_detections(
    image: np.ndarray,
    boxes: list[list[int]],
    labels: list[str],
    confidences: list[float],
    color: tuple[int, int, int] = (0, 200, 80),
    thickness: int = 2,
) -> np.ndarray:
    """
    Draw bounding boxes with labels on *image* (BGR).

    Args:
        image:       Input BGR image (copied, not modified in-place).
        boxes:       List of [x1, y1, x2, y2] in pixel coordinates.
        labels:      Plate text for each detection.
        confidences: Confidence scores (0–1) for each detection.
        color:       BGR tuple for box and label background.
        thickness:   Line thickness.

    Returns:
        Annotated BGR image.
    """
    annotated = image.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.65
    text_thickness = 2

    for box, label, conf in zip(boxes, labels, confidences):
        x1, y1, x2, y2 = [int(v) for v in box]

        # Choose colour based on confidence
        if conf >= 0.70:
            box_color = (0, 200, 80)    # green
        elif conf >= 0.45:
            box_color = (0, 165, 255)   # orange
        else:
            box_color = (0, 80, 220)    # red-ish

        # Bounding box
        cv2.rectangle(annotated, (x1, y1), (x2, y2), box_color, thickness)

        # Label text
        display_text = f"{label}  {conf:.0%}"
        (tw, th), baseline = cv2.getTextSize(
            display_text, font, font_scale, text_thickness
        )
        label_y = max(y1 - 6, th + 6)
        cv2.rectangle(
            annotated,
            (x1, label_y - th - baseline - 2),
            (x1 + tw + 6, label_y + baseline),
            box_color,
            cv2.FILLED,
        )
        cv2.putText(
            annotated,
            display_text,
            (x1 + 3, label_y),
            font,
            font_scale,
            (0, 0, 0),
            text_thickness,
            cv2.LINE_AA,
        )
    return annotated


def crop_roi(image: np.ndarray, box: list[int], padding: int = 4) -> np.ndarray:
    """
    Crop a region of interest from *image* given a [x1, y1, x2, y2] box.
    An optional *padding* (pixels) is added on all sides.
    """
    h, w = image.shape[:2]
    x1, y1, x2, y2 = box
    x1 = max(0, x1 - padding)
    y1 = max(0, y1 - padding)
    x2 = min(w, x2 + padding)
    y2 = min(h, y2 + padding)
    return image[y1:y2, x1:x2]

