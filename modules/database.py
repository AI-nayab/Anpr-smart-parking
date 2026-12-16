"""
modules/database.py
-------------------
MySQL database manager for the ANPR Smart Parking System.

Tables managed here:
  • vehicles          – known plates and owner details
  • parking_records   – entry / exit sessions with fee
  • detection_logs    – every OCR detection event

Design decisions:
  • Credentials exclusively from environment variables (never hard-coded).
  • All SQL uses parameterized queries (no f-string / %-concat SQL).
  • Every write is wrapped in an explicit transaction with rollback on error.
  • Lazy singleton via get_db() – safe to call from Streamlit @st.cache_resource.
  • Graceful ImportError when mysql-connector-python is absent.
"""

from __future__ import annotations

import logging
import os
from contextlib import contextmanager
from datetime import datetime, timedelta
from typing import Generator, Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Optional dependency guard
# ---------------------------------------------------------------------------
try:
    import mysql.connector
    from mysql.connector import MySQLConnection
    from mysql.connector.cursor import MySQLCursor
    _CONNECTOR_AVAILABLE = True
except ImportError:
    mysql = None                        # type: ignore[assignment]
    MySQLConnection = object            # type: ignore[assignment,misc]
    MySQLCursor = object                # type: ignore[assignment,misc]
    _CONNECTOR_AVAILABLE = False
    logger.warning(
        "mysql-connector-python not installed. "
        "Install it with:  pip install mysql-connector-python>=9.0.0"
    )

# ---------------------------------------------------------------------------
# DDL – table schemas
# ---------------------------------------------------------------------------
_DDL_VEHICLES = """
CREATE TABLE IF NOT EXISTS vehicles (
    id           INT AUTO_INCREMENT PRIMARY KEY,
    plate_number VARCHAR(20)  UNIQUE NOT NULL,
    vehicle_type VARCHAR(30),
    owner_name   VARCHAR(100),
    contact      VARCHAR(20),
    first_seen   DATETIME,
    last_seen    DATETIME,
    total_visits INT DEFAULT 0
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
"""

_DDL_PARKING_RECORDS = """
CREATE TABLE IF NOT EXISTS parking_records (
    id               INT AUTO_INCREMENT PRIMARY KEY,
    plate_number     VARCHAR(20)  NOT NULL,
    vehicle_type     VARCHAR(30),
    entry_time       DATETIME     NOT NULL,
    exit_time        DATETIME,
    duration_minutes INT,
    fee              DECIMAL(10,2),
    status           ENUM('parked','exited') DEFAULT 'parked',
    created_at       DATETIME DEFAULT CURRENT_TIMESTAMP,
    INDEX idx_plate (plate_number),
    INDEX idx_status (status)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
"""

_DDL_DETECTION_LOGS = """
CREATE TABLE IF NOT EXISTS detection_logs (
    id                    INT AUTO_INCREMENT PRIMARY KEY,
    plate_number          VARCHAR(20),
    raw_ocr_text          VARCHAR(100),
    confidence            FLOAT,
    image_path            VARCHAR(500),
    detected_at           DATETIME DEFAULT CURRENT_TIMESTAMP,
    is_valid              TINYINT(1) DEFAULT 0,
    preprocessing_strategy VARCHAR(30),
    INDEX idx_plate (plate_number),
    INDEX idx_detected_at (detected_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
"""

_ALL_DDL = [_DDL_VEHICLES, _DDL_PARKING_RECORDS, _DDL_DETECTION_LOGS]


# ===========================================================================
# DatabaseManager
# ===========================================================================

class DatabaseManager:
    """Manages a single MySQL connection for the ANPR parking system."""

    def __init__(self) -> None:
        # Load config from environment variables only.
        self._config: dict = {
            "host":     os.getenv("DB_HOST", "localhost"),
            "port":     int(os.getenv("DB_PORT", "3306")),
            "database": os.getenv("DB_NAME", "anpr_parking"),
            "user":     os.getenv("DB_USER", "root"),
            "password": os.getenv("DB_PASSWORD", ""),
            "autocommit": False,
            "connection_timeout": 10,
            "charset": "utf8mb4",
        }
        self._conn: Optional[MySQLConnection] = None
        self.last_error: str = ""

    # ------------------------------------------------------------------
    # Connection lifecycle
    # ------------------------------------------------------------------

    def connect(self) -> bool:
        """Open a connection and create tables if they do not exist.

        If the configured database does not exist yet it is created.
        Returns True on success and False on failure (the error is logged
        and kept in ``last_error`` so the UI can display it).
        """
        if not _CONNECTOR_AVAILABLE:
            self.last_error = "mysql-connector-python is not installed"
            logger.error(self.last_error)
            return False
        try:
            try:
                self._conn = mysql.connector.connect(**self._config)
            except Exception as exc:
                # MySQL error 1049 = unknown database -> create it and retry
                if getattr(exc, "errno", None) != 1049:
                    raise
                self._create_database()
                self._conn = mysql.connector.connect(**self._config)
            logger.info(
                "Connected to MySQL %s:%s/%s",
                self._config["host"],
                self._config["port"],
                self._config["database"],
            )
            self._ensure_tables()
            self.last_error = ""
            return True
        except Exception as exc:
            logger.error("DB connection failed: %s", exc)
            self.last_error = str(exc)
            self._conn = None
            return False

    def ensure_connected(self) -> bool:
        """Return True if connected, trying to (re)connect once if not."""
        if self.is_connected():
            return True
        return self.connect()

    def _create_database(self) -> None:
        """Create the configured database (used on first run)."""
        cfg = {k: v for k, v in self._config.items() if k != "database"}
        name = self._config["database"]
        if not name.replace("_", "").isalnum():
            raise ValueError(f"Invalid database name: {name!r}")
        conn = mysql.connector.connect(**cfg)
        try:
            cur = conn.cursor()
            cur.execute(
                f"CREATE DATABASE IF NOT EXISTS `{name}` "
                "CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
            )
            conn.commit()
            cur.close()
            logger.info("Created database %s", name)
        finally:
            conn.close()

    def disconnect(self) -> None:
        """Close the connection cleanly."""
        if self._conn is not None:
            try:
                self._conn.close()
                logger.info("MySQL connection closed.")
            except Exception:
                pass
            finally:
                self._conn = None

    def is_connected(self) -> bool:
        """Return True if the connection is open and alive."""
        if self._conn is None:
            return False
        try:
            self._conn.ping(reconnect=True, attempts=1, delay=0)
            return True
        except Exception:
            return False

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @contextmanager
    def _cursor(self) -> Generator[MySQLCursor, None, None]:
        """Context manager that yields a cursor and auto-commits or rolls back."""
        if not self.is_connected():
            raise RuntimeError("Database is not connected.")
        cur = self._conn.cursor(dictionary=True)  # type: ignore[union-attr]
        try:
            yield cur
            self._conn.commit()                   # type: ignore[union-attr]
        except Exception:
            self._conn.rollback()                 # type: ignore[union-attr]
            raise
        finally:
            cur.close()

    def _ensure_tables(self) -> None:
        """Create all tables (if they do not already exist)."""
        cur = self._conn.cursor()                 # type: ignore[union-attr]
        try:
            for ddl in _ALL_DDL:
                cur.execute(ddl)
            self._conn.commit()                   # type: ignore[union-attr]
            logger.info("Tables verified / created.")
        except Exception as exc:
            self._conn.rollback()                 # type: ignore[union-attr]
            logger.error("Failed to create tables: %s", exc)
            raise
        finally:
            cur.close()

    # ------------------------------------------------------------------
    # Detection log
    # ------------------------------------------------------------------

    def log_detection(
        self,
        plate_number: str,
        raw_ocr_text: str = "",
        confidence: float = 0.0,
        image_path: str = "",
        is_valid: bool = False,
        preprocessing_strategy: str = "original",
    ) -> int:
        """Insert a detection event into detection_logs.

        Returns the auto-incremented ``id`` of the new row, or -1 on error.
        """
        sql = (
            "INSERT INTO detection_logs "
            "(plate_number, raw_ocr_text, confidence, image_path, "
            " detected_at, is_valid, preprocessing_strategy) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s)"
        )
        params = (
            plate_number,
            raw_ocr_text,
            float(confidence),
            image_path,
            datetime.now(),
            int(is_valid),
            preprocessing_strategy,
        )
        try:
            with self._cursor() as cur:
                cur.execute(sql, params)
                return cur.lastrowid or -1
        except Exception as exc:
            logger.error("log_detection failed: %s", exc)
            return -1

    # ------------------------------------------------------------------
    # Vehicle registry
    # ------------------------------------------------------------------

    def upsert_vehicle(
        self,
        plate_number: str,
        vehicle_type: str = "",
        owner_name: str = "",
        contact: str = "",
        count_visit: bool = True,
    ) -> int:
        """Insert a vehicle or update last_seen / total_visits on duplicate plate.

        ``count_visit=False`` refreshes last_seen without counting a visit
        (used for plain detections; a visit is counted on parking entry).

        Returns the vehicle ``id``, or -1 on error.
        """
        now = datetime.now()
        visits = 1 if count_visit else 0
        sql = (
            "INSERT INTO vehicles "
            "(plate_number, vehicle_type, owner_name, contact, first_seen, last_seen, total_visits) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s) "
            "ON DUPLICATE KEY UPDATE "
            "  last_seen    = VALUES(last_seen), "
            "  total_visits = total_visits + VALUES(total_visits), "
            "  vehicle_type = IF(VALUES(vehicle_type) != '', VALUES(vehicle_type), vehicle_type), "
            "  owner_name   = IF(VALUES(owner_name)   != '', VALUES(owner_name),   owner_name), "
            "  contact      = IF(VALUES(contact)       != '', VALUES(contact),       contact)"
        )
        params = (plate_number, vehicle_type, owner_name, contact, now, now, visits)
        try:
            with self._cursor() as cur:
                cur.execute(sql, params)
                # For ON DUPLICATE KEY UPDATE, lastrowid is the existing id.
                return cur.lastrowid or -1
        except Exception as exc:
            logger.error("upsert_vehicle failed: %s", exc)
            return -1

    def get_vehicle(self, plate_number: str) -> Optional[dict]:
        """Return the vehicles row for *plate_number*, or None if not found."""
        sql = "SELECT * FROM vehicles WHERE plate_number = %s LIMIT 1"
        try:
            with self._cursor() as cur:
                cur.execute(sql, (plate_number,))
                return cur.fetchone()
        except Exception as exc:
            logger.error("get_vehicle failed: %s", exc)
            return None

    # ------------------------------------------------------------------
    # Parking records
    # ------------------------------------------------------------------

    def record_entry(
        self,
        plate_number: str,
        vehicle_type: str = "Four-Wheeler",
    ) -> int:
        """Create a new parking_records row for a vehicle entering the lot.

        Returns the new record ``id``, or -1 on error.
        """
        sql = (
            "INSERT INTO parking_records "
            "(plate_number, vehicle_type, entry_time, status, created_at) "
            "VALUES (%s, %s, %s, 'parked', %s)"
        )
        now = datetime.now()
        params = (plate_number, vehicle_type, now, now)
        try:
            with self._cursor() as cur:
                cur.execute(sql, params)
                return cur.lastrowid or -1
        except Exception as exc:
            logger.error("record_entry failed: %s", exc)
            return -1

    def record_exit(
        self, record_id: int, fee: float, exit_time: Optional[datetime] = None
    ) -> bool:
        """Mark a parking session as exited, set exit_time, duration, and fee.

        Returns True on success.
        """
        # First fetch entry_time so we can compute duration
        fetch_sql = "SELECT entry_time FROM parking_records WHERE id = %s LIMIT 1"
        update_sql = (
            "UPDATE parking_records "
            "SET exit_time = %s, "
            "    duration_minutes = %s, "
            "    fee = %s, "
            "    status = 'exited' "
            "WHERE id = %s"
        )
        try:
            with self._cursor() as cur:
                cur.execute(fetch_sql, (record_id,))
                row = cur.fetchone()
                if not row:
                    logger.warning("record_exit: record %s not found.", record_id)
                    return False
                entry_time: datetime = row["entry_time"]
                exit_time = exit_time or datetime.now()
                duration_minutes = max(
                    1,
                    int((exit_time - entry_time).total_seconds() / 60),
                )
                cur.execute(update_sql, (exit_time, duration_minutes, fee, record_id))
            return True
        except Exception as exc:
            logger.error("record_exit failed: %s", exc)
            return False

    def get_active_session(self, plate_number: str) -> Optional[dict]:
        """Return the most recent 'parked' record for *plate_number*, or None."""
        sql = (
            "SELECT * FROM parking_records "
            "WHERE plate_number = %s AND status = 'parked' "
            "ORDER BY entry_time DESC LIMIT 1"
        )
        try:
            with self._cursor() as cur:
                cur.execute(sql, (plate_number,))
                return cur.fetchone()
        except Exception as exc:
            logger.error("get_active_session failed: %s", exc)
            return None

    def get_history(self, plate_number: str, limit: int = 20) -> list[dict]:
        """Return the last *limit* parking_records rows for *plate_number*."""
        sql = (
            "SELECT * FROM parking_records "
            "WHERE plate_number = %s "
            "ORDER BY entry_time DESC LIMIT %s"
        )
        try:
            with self._cursor() as cur:
                cur.execute(sql, (plate_number, limit))
                return cur.fetchall() or []
        except Exception as exc:
            logger.error("get_history failed: %s", exc)
            return []


    # ------------------------------------------------------------------
    # Queries for the parking manager and analytics pages
    # ------------------------------------------------------------------

    def _fetch_all(self, sql: str, params: tuple = ()) -> list[dict]:
        try:
            with self._cursor() as cur:
                cur.execute(sql, params)
                return cur.fetchall() or []
        except Exception as exc:
            logger.error("query failed: %s", exc)
            return []

    def get_currently_parked(self) -> list[dict]:
        """All sessions that have not exited yet, oldest first."""
        return self._fetch_all(
            "SELECT * FROM parking_records WHERE status = 'parked' "
            "ORDER BY entry_time ASC"
        )

    def get_sessions(self, days: int = 30) -> list[dict]:
        """Parking sessions that started in the last *days* days."""
        since = datetime.now() - timedelta(days=days)
        return self._fetch_all(
            "SELECT * FROM parking_records WHERE entry_time >= %s "
            "ORDER BY entry_time ASC",
            (since,),
        )

    def get_detection_logs(self, days: int = 30, limit: int = 1000) -> list[dict]:
        """Detection events from the last *days* days (newest first)."""
        since = datetime.now() - timedelta(days=days)
        return self._fetch_all(
            "SELECT * FROM detection_logs WHERE detected_at >= %s "
            "ORDER BY detected_at DESC LIMIT %s",
            (since, int(limit)),
        )

    def get_vehicles(self, limit: int = 500) -> list[dict]:
        """Known vehicles, most frequent visitors first."""
        return self._fetch_all(
            "SELECT * FROM vehicles ORDER BY total_visits DESC, last_seen DESC "
            "LIMIT %s",
            (int(limit),),
        )

    def update_detection_plate(
        self, log_id: int, plate_number: str, is_valid: bool
    ) -> bool:
        """Store a manual correction on an existing detection log row."""
        try:
            with self._cursor() as cur:
                cur.execute(
                    "UPDATE detection_logs SET plate_number = %s, is_valid = %s "
                    "WHERE id = %s",
                    (plate_number, int(is_valid), log_id),
                )
            return True
        except Exception as exc:
            logger.error("update_detection_plate failed: %s", exc)
            return False


# ===========================================================================
# Module-level singleton
# ===========================================================================

_db_instance: Optional[DatabaseManager] = None


def get_db() -> DatabaseManager:
    """Return the shared DatabaseManager singleton.

    Call ``get_db().connect()`` before using.  Safe to call from
    Streamlit's ``@st.cache_resource``.
    """
    global _db_instance
    if _db_instance is None:
        _db_instance = DatabaseManager()
    return _db_instance
