"""Quick MySQL connectivity check.   Run:  python scripts/check_db.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
load_dotenv(ROOT / ".env")

from modules.database import get_db

db = get_db()
print("Connecting...")
if not db.connect():
    print("FAILED:", db.last_error)
    sys.exit(1)
print("Connected. Tables verified/created.")
log_id = db.log_detection(plate_number="TEST1234", raw_ocr_text="TEST1234",
                          confidence=0.99, image_path="check_db.py", is_valid=False,
                          preprocessing_strategy="original")
print("Inserted test detection log id:", log_id)
