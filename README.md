# AI-Based ANPR & Smart Parking Management System

Automatic Number Plate Recognition (ANPR) plus a complete parking workflow, built with
Python, YOLO, EasyOCR, MySQL and Streamlit.

| Phase | Capability | Status |
|-------|-----------|--------|
| 1 | Image / camera-snapshot plate detection, OCR, Indian plate validation, manual correction | ✅ |
| 2 | Video-file and local-webcam detection with multi-frame tracking and text voting | ✅ |
| 3 | Parking manager: entry, exit, billing, receipts (PDF), live occupancy, history | ✅ |
| 4 | Analytics dashboard (revenue, peak hours, vehicle mix, OCR quality) + CSV / PDF reports | ✅ |

## How it works

```
image / video frame
   -> YOLO plate detector          (modules/detector.py)
   -> crop + preprocessing         (modules/image_processor.py)
   -> EasyOCR, best of N variants  (modules/ocr.py)
   -> position-aware correction    (modules/validator.py: O<->0, I<->1, ...)
   -> Indian plate validation      (state codes incl. TG, BH series)
   -> tracker votes across frames  (modules/vehicle_tracker.py)   [video]
   -> MySQL: detections, vehicles, parking sessions (modules/database.py)
```

Plates are stored in compact form (`AP39AB1234`) and displayed formatted (`AP 39 AB 1234`).

## Project structure

```
ANPR/
├── app.py                    # Streamlit entry point (navigation + settings)
├── ui/                       # one file per page
│   ├── common.py             # CSS, cached model loaders, DB helpers
│   ├── image_page.py         # Phase 1
│   ├── video_page.py         # Phase 2
│   ├── parking_page.py       # Phase 3
│   └── analytics_page.py     # Phase 4
├── modules/
│   ├── detector.py           # YOLO plate detection
│   ├── ocr.py                # EasyOCR (read_best for images, read_fast for video)
│   ├── validator.py          # Indian plate validation + OCR correction
│   ├── image_processor.py    # preprocessing / drawing helpers
│   ├── pipeline.py           # shared ROI -> plate text pipeline
│   ├── vehicle_tracker.py    # IoU tracker with confidence-weighted voting
│   ├── video_processor.py    # video / webcam processing loop
│   ├── parking_manager.py    # billing, occupancy
│   ├── database.py           # MySQL layer (auto-creates DB + tables)
│   ├── analytics.py          # pandas analytics
│   └── reports.py            # PDF receipts / summary, CSV
├── scripts/                  # check_db.py, check_model.py, detect_image.py (CLI)
├── tests/                    # 90+ tests (no MySQL / model weights needed)
├── models/                   # YOLO weights (not committed)
├── .env.example
└── requirements.txt
```

## Quick start (Windows)

```bat
cd ANPR
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

copy .env.example .env
rem edit .env: set DB_PASSWORD (and rates / capacity if you like)

streamlit run app.py
```

Linux / macOS: `source .venv/bin/activate` and `cp .env.example .env`.

Requirements: Python 3.12+, MySQL 8+ running locally. The first run downloads the
EasyOCR models (~100 MB). The database `anpr_parking` and all tables are **created
automatically** on first connection.

### YOLO model

Put a license-plate detection `.pt` file at the path in `YOLO_MODEL_PATH`
(default `models/license_plate_detector.pt`). If the file is missing, the detector downloads
`joker5914/yolov8n-license-plate` from Hugging Face automatically.
Verify with `python scripts/check_model.py`.

## Using the app

- **Image Detection** - upload a photo or take a camera snapshot. Each plate shows YOLO/OCR
  confidence, validity, the cropped plate and preprocessing previews. Edit the text and press
  *Save correction* to fix a misread; the correction is stored in the database.
- **Video Detection** - upload a video (or use the local webcam). Frames are sampled
  (*every Nth frame*), plates are tracked and the text is voted across frames, so you get one
  result per vehicle. Results can be downloaded as CSV or registered as parking entries.
  Tip: on CPU use a short clip and a higher frame-skip.
- **Parking Manager** - *Entry* (type or scan the plate; invalid formats need an explicit
  override; duplicates and a full lot are blocked), *Exit & Billing* (live fee preview, PDF
  receipt), *Currently parked*, *History* (search by plate).
- **Analytics** - 7/30/90-day KPIs, revenue and traffic charts, busiest hours, vehicle mix,
  frequent vehicles, OCR quality, and CSV / PDF exports.

### Billing rules

Fee = rate for the vehicle type × time billed. Time is rounded **up to 30-minute blocks**
with a **30-minute minimum**. Example: 95 minutes -> 2.0 h billed.
Rates and lot size come from `.env`.

## Environment variables

| Variable | Default | Description |
|----------|---------|-------------|
| `DB_HOST` / `DB_PORT` | `localhost` / `3306` | MySQL server |
| `DB_NAME` | `anpr_parking` | Database name (auto-created) |
| `DB_USER` / `DB_PASSWORD` | `root` / - | MySQL credentials (**never commit `.env`**) |
| `YOLO_MODEL_PATH` | `models/license_plate_detector.pt` | YOLO weights |
| `OCR_LANGUAGES` | `en` | EasyOCR language codes |
| `PARKING_RATE_TWO_WHEELER` | `10` | ₹/hour |
| `PARKING_RATE_FOUR_WHEELER` | `30` | ₹/hour |
| `PARKING_RATE_HEAVY` | `60` | ₹/hour |
| `PARKING_CAPACITY` | `50` | Total parking slots |

## Testing

```bash
python -m pytest tests -v
```

The suite runs offline: MySQL, YOLO and EasyOCR are replaced by fakes, and the Streamlit UI is
exercised with Streamlit's `AppTest` (entry -> exit -> bill, duplicate / invalid / full-lot
handling, every page rendering).

## Troubleshooting

| Problem | Fix |
|---------|-----|
| Sidebar shows "MySQL not connected" | Start MySQL, check `.env`, refresh the page (it reconnects automatically). The error text is shown in the sidebar. |
| Wrong characters in plates (e.g. `8` vs `B`) | Keep *Auto-correct OCR* on; use a sharper / closer photo; fix manually with *Save correction*. |
| Video is slow | Raise "Process every Nth frame", lower "Max frames", use a shorter clip. |
| Webcam does not open | Webcam capture only works when Streamlit runs on the same computer as the camera; try camera index 1. |

## License

MIT © 2026
