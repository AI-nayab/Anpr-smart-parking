"""Check that the YOLO plate model loads.   Run:  python scripts/check_model.py"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)  # model path in .env is relative to the project root

from dotenv import load_dotenv
load_dotenv(ROOT / ".env")

from modules.detector import get_detector

det = get_detector()
try:
    det.load()
    print("Model loaded, is_loaded =", det.is_loaded())
except Exception as exc:
    print("Error during loading:", exc)
    sys.exit(1)
