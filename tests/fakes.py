"""In-memory stand-in for DatabaseManager, used by UI smoke tests."""
from datetime import datetime, timedelta


class FakeDB:
    last_error = ""

    def __init__(self):
        self.sessions, self.vehicles, self.logs = [], {}, []
        self._id = 0

    def _next(self):
        self._id += 1
        return self._id

    # connection
    def ensure_connected(self): return True
    def is_connected(self): return True

    # writes
    def log_detection(self, plate_number, raw_ocr_text="", confidence=0.0, image_path="",
                      is_valid=False, preprocessing_strategy="original"):
        i = self._next()
        self.logs.append(dict(id=i, plate_number=plate_number, raw_ocr_text=raw_ocr_text,
                              confidence=confidence, image_path=image_path,
                              detected_at=datetime.now(), is_valid=int(is_valid),
                              preprocessing_strategy=preprocessing_strategy))
        return i

    def upsert_vehicle(self, plate_number, vehicle_type="", owner_name="", contact="",
                       count_visit=True):
        v = self.vehicles.setdefault(plate_number, dict(
            id=self._next(), plate_number=plate_number, vehicle_type=vehicle_type,
            owner_name=owner_name, contact=contact, first_seen=datetime.now(),
            last_seen=datetime.now(), total_visits=0))
        v["total_visits"] += 1 if count_visit else 0
        return v["id"]

    def record_entry(self, plate_number, vehicle_type="Four-Wheeler"):
        i = self._next()
        self.sessions.append(dict(id=i, plate_number=plate_number, vehicle_type=vehicle_type,
                                  entry_time=datetime.now() - timedelta(minutes=95),
                                  exit_time=None, duration_minutes=None, fee=None,
                                  status="parked"))
        return i

    def record_exit(self, record_id, fee, exit_time=None):
        for s in self.sessions:
            if s["id"] == record_id:
                exit_time = exit_time or datetime.now()
                s.update(exit_time=exit_time, fee=fee, status="exited",
                         duration_minutes=int((exit_time - s["entry_time"]).total_seconds() // 60))
                return True
        return False

    def update_detection_plate(self, log_id, plate_number, is_valid):
        return True

    # reads
    def get_vehicle(self, plate): return self.vehicles.get(plate)
    def get_active_session(self, plate):
        return next((s for s in self.sessions if s["plate_number"] == plate
                     and s["status"] == "parked"), None)
    def get_history(self, plate, limit=20):
        return [s for s in reversed(self.sessions) if s["plate_number"] == plate][:limit]
    def get_currently_parked(self):
        return [s for s in self.sessions if s["status"] == "parked"]
    def get_sessions(self, days=30): return list(self.sessions)
    def get_detection_logs(self, days=30, limit=1000): return list(reversed(self.logs))
    def get_vehicles(self, limit=500): return list(self.vehicles.values())
