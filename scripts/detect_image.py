"""
Command-line plate reader (no Streamlit).
    python scripts/detect_image.py path/to/car.jpg
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from dotenv import load_dotenv
load_dotenv(ROOT / ".env")

import cv2

from modules.detector import PlateDetector
from modules.image_processor import crop_roi
from modules.ocr import PlateOCR
from modules.pipeline import pretty_plate, recognise_roi

if len(sys.argv) != 2:
    sys.exit(__doc__)
img = cv2.imread(sys.argv[1])
if img is None:
    sys.exit(f"Could not read image: {sys.argv[1]}")

detector, ocr = PlateDetector().load(), PlateOCR().load()
plates = detector.detect(img)
print(f"{len(plates)} plate(s) detected")
for d in plates:
    r = recognise_roi(crop_roi(img, d["box"], padding=10), ocr)
    print(f"  {pretty_plate(r['plate']) or '?':<18} valid={r['valid']} "
          f"ocr={r['ocr_conf']:.0%} yolo={d['confidence']:.0%} strategy={r['strategy']}")
