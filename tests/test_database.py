"""
tests/test_database.py
----------------------
Unit tests for modules/database.py.

All tests run WITHOUT a live MySQL connection – mysql.connector.connect is
mocked so the test suite passes even when no DB server is available or
mysql-connector-python is not installed.

Run:
    python tests/test_database.py
"""

from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch, call

# ---------------------------------------------------------------------------
# Ensure project root is on sys.path
# ---------------------------------------------------------------------------
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))


# ---------------------------------------------------------------------------
# Build a minimal mysql.connector stub so the import never fails,
# then force-import database.py with the stub in place.
# ---------------------------------------------------------------------------

def _make_mysql_stub() -> types.ModuleType:
    """Return a fake mysql.connector module with the symbols database.py needs."""
    connector_mod = types.ModuleType("mysql.connector")
    connector_mod.connect = MagicMock()         # replaced per-test via patch
    connector_mod.Error = Exception

    mysql_mod = types.ModuleType("mysql")
    mysql_mod.connector = connector_mod         # type: ignore[attr-defined]

    sys.modules["mysql"] = mysql_mod
    sys.modules["mysql.connector"] = connector_mod

    cursor_mod = types.ModuleType("mysql.connector.cursor")
    cursor_mod.MySQLCursor = object             # type: ignore[attr-defined]
    sys.modules["mysql.connector.cursor"] = cursor_mod

    return connector_mod


_connector_stub = _make_mysql_stub()

# Remove a previously-cached database module so the reload picks up the stub
import importlib
sys.modules.pop("modules.database", None)
import modules.database as db_mod
# Patch the module-level mysql reference so connect() calls go through stub
db_mod.mysql = sys.modules["mysql"]             # type: ignore[attr-defined]
db_mod._CONNECTOR_AVAILABLE = True              # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# Helper: build a fully-wired mock connection + cursor
# ---------------------------------------------------------------------------

def _mock_connection(lastrowid: int = 1, fetchone_data: dict | None = None):
    """Return (mock_conn, mock_cursor) pair ready for use."""
    mock_cur = MagicMock()
    mock_cur.lastrowid = lastrowid
    mock_cur.fetchone.return_value = fetchone_data
    mock_cur.fetchall.return_value = []
    mock_cur.__enter__ = MagicMock(return_value=mock_cur)
    mock_cur.__exit__ = MagicMock(return_value=False)

    mock_conn = MagicMock()
    mock_conn.cursor.return_value = mock_cur
    mock_conn.ping = MagicMock()               # is_connected ping

    return mock_conn, mock_cur


# ===========================================================================
# Test cases
# ===========================================================================

class TestDatabaseManagerInit(unittest.TestCase):
    """DatabaseManager reads config exclusively from env vars."""

    def test_reads_env_vars(self):
        env = {
            "DB_HOST": "db.example.com",
            "DB_PORT": "5506",
            "DB_NAME": "parking_test",
            "DB_USER": "admin",
            "DB_PASSWORD": "secret123",
        }
        with patch.dict("os.environ", env, clear=False):
            mgr = db_mod.DatabaseManager()
        self.assertEqual(mgr._config["host"], "db.example.com")
        self.assertEqual(mgr._config["port"], 5506)
        self.assertEqual(mgr._config["database"], "parking_test")
        self.assertEqual(mgr._config["user"], "admin")
        self.assertEqual(mgr._config["password"], "secret123")

    def test_defaults_without_env(self):
        """Defaults must not expose a hard-coded password."""
        keys_to_remove = ["DB_HOST", "DB_PORT", "DB_NAME", "DB_USER", "DB_PASSWORD"]
        clean_env = {k: v for k, v in __import__("os").environ.items()
                     if k not in keys_to_remove}
        with patch.dict("os.environ", clean_env, clear=True):
            mgr = db_mod.DatabaseManager()
        self.assertEqual(mgr._config["host"], "localhost")
        self.assertEqual(mgr._config["port"], 3306)
        # Password default must be empty string (never a real password)
        self.assertEqual(mgr._config["password"], "")

    def test_starts_disconnected(self):
        mgr = db_mod.DatabaseManager()
        self.assertIsNone(mgr._conn)


class TestConnect(unittest.TestCase):
    """connect() calls mysql.connector.connect and creates tables."""

    def setUp(self):
        # Reset singleton between tests
        db_mod._db_instance = None

    def test_connect_success(self):
        mock_conn, mock_cur = _mock_connection()
        with patch.object(sys.modules["mysql.connector"], "connect", return_value=mock_conn):
            mgr = db_mod.DatabaseManager()
            result = mgr.connect()
        self.assertTrue(result)
        self.assertIsNotNone(mgr._conn)

    def test_connect_calls_ensure_tables(self):
        mock_conn, mock_cur = _mock_connection()
        with patch.object(sys.modules["mysql.connector"], "connect", return_value=mock_conn):
            mgr = db_mod.DatabaseManager()
            mgr.connect()
        # cursor() is called at least once (for _ensure_tables)
        self.assertTrue(mock_conn.cursor.called)

    def test_connect_failure_returns_false(self):
        with patch.object(sys.modules["mysql.connector"], "connect",
                          side_effect=Exception("refused")):
            mgr = db_mod.DatabaseManager()
            result = mgr.connect()
        self.assertFalse(result)
        self.assertIsNone(mgr._conn)


class TestEnsureTables(unittest.TestCase):
    """_ensure_tables() must execute CREATE TABLE IF NOT EXISTS for all 3 tables."""

    def test_creates_all_three_tables(self):
        mock_conn, mock_cur = _mock_connection()
        with patch.object(sys.modules["mysql.connector"], "connect", return_value=mock_conn):
            mgr = db_mod.DatabaseManager()
            mgr.connect()

        # Collect all SQL statements passed to cur.execute
        execute_calls = mock_cur.execute.call_args_list
        all_sql = " ".join(
            str(c.args[0]) for c in execute_calls if c.args
        ).upper()

        self.assertIn("VEHICLES", all_sql)
        self.assertIn("PARKING_RECORDS", all_sql)
        self.assertIn("DETECTION_LOGS", all_sql)
        # Every table uses CREATE TABLE IF NOT EXISTS
        self.assertIn("IF NOT EXISTS", all_sql)


class TestLogDetection(unittest.TestCase):
    """log_detection() uses a parameterized INSERT."""

    def _make_mgr(self, mock_conn):
        mgr = db_mod.DatabaseManager()
        mgr._conn = mock_conn
        return mgr

    def test_returns_lastrowid(self):
        mock_conn, mock_cur = _mock_connection(lastrowid=42)
        mock_conn.ping = MagicMock()
        mgr = self._make_mgr(mock_conn)
        row_id = mgr.log_detection(
            plate_number="MH12AB1234",
            raw_ocr_text="MH12AB1234",
            confidence=0.92,
            image_path="/tmp/img.jpg",
            is_valid=True,
            preprocessing_strategy="clahe",
        )
        self.assertEqual(row_id, 42)

    def test_uses_parameterized_query(self):
        mock_conn, mock_cur = _mock_connection(lastrowid=1)
        mock_conn.ping = MagicMock()
        mgr = self._make_mgr(mock_conn)
        mgr.log_detection("KA05MG9999", confidence=0.75, is_valid=True)

        # Find the INSERT call
        insert_call = None
        for c in mock_cur.execute.call_args_list:
            sql = str(c.args[0]).upper() if c.args else ""
            if "INSERT" in sql and "DETECTION_LOGS" in sql:
                insert_call = c
                break

        self.assertIsNotNone(insert_call, "INSERT into detection_logs not found")
        # Must pass a tuple/list as second argument (parameterized)
        self.assertGreater(len(insert_call.args), 1,
                           "execute() called without params tuple")
        params = insert_call.args[1]
        self.assertIsInstance(params, tuple, "params should be a tuple")
        # Plate number must be the first param, not embedded in SQL string
        self.assertIn("KA05MG9999", params)
        # SQL itself must NOT contain the plate value as a literal
        self.assertNotIn("KA05MG9999", insert_call.args[0])

    def test_rollback_on_exception(self):
        mock_conn, mock_cur = _mock_connection()
        mock_conn.ping = MagicMock()
        mock_cur.execute.side_effect = Exception("DB error")
        mgr = self._make_mgr(mock_conn)
        result = mgr.log_detection("XX00AA0000")
        self.assertEqual(result, -1)
        mock_conn.rollback.assert_called()


class TestUpsertVehicle(unittest.TestCase):
    """upsert_vehicle() uses INSERT … ON DUPLICATE KEY UPDATE."""

    def _make_mgr(self, mock_conn):
        mgr = db_mod.DatabaseManager()
        mgr._conn = mock_conn
        return mgr

    def test_on_duplicate_key_update_in_sql(self):
        mock_conn, mock_cur = _mock_connection(lastrowid=5)
        mock_conn.ping = MagicMock()
        mgr = self._make_mgr(mock_conn)
        result = mgr.upsert_vehicle("TN22AZ9876", vehicle_type="Four-Wheeler")
        self.assertEqual(result, 5)

        # Verify SQL pattern
        insert_call = None
        for c in mock_cur.execute.call_args_list:
            sql = str(c.args[0]).upper() if c.args else ""
            if "INSERT" in sql and "VEHICLES" in sql:
                insert_call = c
                break
        self.assertIsNotNone(insert_call)
        self.assertIn("ON DUPLICATE KEY UPDATE", insert_call.args[0].upper())

    def test_plate_passed_as_param(self):
        mock_conn, mock_cur = _mock_connection(lastrowid=3)
        mock_conn.ping = MagicMock()
        mgr = self._make_mgr(mock_conn)
        mgr.upsert_vehicle("GJ05BT1234")

        for c in mock_cur.execute.call_args_list:
            if c.args and "INSERT" in str(c.args[0]).upper():
                self.assertIn("GJ05BT1234", c.args[1])
                self.assertNotIn("GJ05BT1234", c.args[0])
                break


class TestRecordEntry(unittest.TestCase):
    """record_entry() inserts a row with status='parked'."""

    def _make_mgr(self, mock_conn):
        mgr = db_mod.DatabaseManager()
        mgr._conn = mock_conn
        return mgr

    def test_returns_lastrowid(self):
        mock_conn, mock_cur = _mock_connection(lastrowid=99)
        mock_conn.ping = MagicMock()
        mgr = self._make_mgr(mock_conn)
        result = mgr.record_entry("MH12AB1234", "Four-Wheeler")
        self.assertEqual(result, 99)

    def test_status_parked_in_sql(self):
        mock_conn, mock_cur = _mock_connection(lastrowid=1)
        mock_conn.ping = MagicMock()
        mgr = self._make_mgr(mock_conn)
        mgr.record_entry("MH12AB1234")

        insert_call = None
        for c in mock_cur.execute.call_args_list:
            sql = str(c.args[0]).upper() if c.args else ""
            if "INSERT" in sql and "PARKING_RECORDS" in sql:
                insert_call = c
                break
        self.assertIsNotNone(insert_call)
        self.assertIn("parked", insert_call.args[0])


class TestRecordExit(unittest.TestCase):
    """record_exit() fetches entry_time, computes duration, updates the row."""

    def _make_mgr(self, mock_conn):
        mgr = db_mod.DatabaseManager()
        mgr._conn = mock_conn
        return mgr

    def test_success_returns_true(self):
        from datetime import datetime, timedelta
        entry_time = datetime.now() - timedelta(hours=1)
        mock_conn, mock_cur = _mock_connection(
            fetchone_data={"entry_time": entry_time}
        )
        mock_conn.ping = MagicMock()
        mgr = self._make_mgr(mock_conn)
        result = mgr.record_exit(record_id=7, fee=30.0)
        self.assertTrue(result)

    def test_missing_record_returns_false(self):
        mock_conn, mock_cur = _mock_connection(fetchone_data=None)
        mock_conn.ping = MagicMock()
        mgr = self._make_mgr(mock_conn)
        result = mgr.record_exit(record_id=999, fee=0.0)
        self.assertFalse(result)

    def test_rollback_on_error(self):
        mock_conn, mock_cur = _mock_connection()
        mock_conn.ping = MagicMock()
        mock_cur.execute.side_effect = Exception("lock timeout")
        mgr = self._make_mgr(mock_conn)
        result = mgr.record_exit(record_id=1, fee=50.0)
        self.assertFalse(result)
        mock_conn.rollback.assert_called()


class TestGetVehicle(unittest.TestCase):
    def _make_mgr(self, mock_conn):
        mgr = db_mod.DatabaseManager()
        mgr._conn = mock_conn
        return mgr

    def test_returns_dict_when_found(self):
        vehicle_row = {"id": 1, "plate_number": "DL3CAB0001", "total_visits": 5}
        mock_conn, mock_cur = _mock_connection(fetchone_data=vehicle_row)
        mock_conn.ping = MagicMock()
        mgr = self._make_mgr(mock_conn)
        result = mgr.get_vehicle("DL3CAB0001")
        self.assertEqual(result["plate_number"], "DL3CAB0001")

    def test_returns_none_when_not_found(self):
        mock_conn, mock_cur = _mock_connection(fetchone_data=None)
        mock_conn.ping = MagicMock()
        mgr = self._make_mgr(mock_conn)
        result = mgr.get_vehicle("XX99ZZ9999")
        self.assertIsNone(result)


class TestSingleton(unittest.TestCase):
    """get_db() must always return the same DatabaseManager instance."""

    def setUp(self):
        db_mod._db_instance = None

    def test_singleton_identity(self):
        a = db_mod.get_db()
        b = db_mod.get_db()
        self.assertIs(a, b)

    def test_returns_database_manager_instance(self):
        mgr = db_mod.get_db()
        self.assertIsInstance(mgr, db_mod.DatabaseManager)


# ===========================================================================
# Runner
# ===========================================================================

class TestConnectionHelpers(unittest.TestCase):
    """ensure_connected(), auto-creating the database, last_error."""

    def setUp(self):
        db_mod._db_instance = None

    def test_failure_sets_last_error(self):
        with patch.object(sys.modules["mysql.connector"], "connect",
                          side_effect=Exception("boom")):
            mgr = db_mod.DatabaseManager()
            self.assertFalse(mgr.connect())
        self.assertIn("boom", mgr.last_error)

    def test_unknown_database_is_created_then_connected(self):
        class UnknownDb(Exception):
            errno = 1049
        mock_conn, _ = _mock_connection()
        calls = []

        def fake_connect(**cfg):
            calls.append(dict(cfg))
            if "database" in cfg and len(calls) == 1:
                raise UnknownDb("Unknown database")
            return mock_conn

        with patch.object(sys.modules["mysql.connector"], "connect", side_effect=fake_connect):
            mgr = db_mod.DatabaseManager()
            self.assertTrue(mgr.connect())
        # 1) fails, 2) server-level connect without 'database', 3) retry succeeds
        self.assertEqual(len(calls), 3)
        self.assertNotIn("database", calls[1])
        executed = " ".join(str(c.args[0]) for c in mock_conn.cursor.return_value.execute.call_args_list)
        self.assertIn("CREATE DATABASE", executed)

    def test_ensure_connected_reconnects_when_down(self):
        mock_conn, _ = _mock_connection()
        with patch.object(sys.modules["mysql.connector"], "connect", return_value=mock_conn) as c:
            mgr = db_mod.DatabaseManager()
            self.assertTrue(mgr.ensure_connected())   # not connected -> connects
            self.assertTrue(mgr.ensure_connected())   # alive -> no new connect
            self.assertEqual(c.call_count, 1)


class TestNewQueries(unittest.TestCase):
    def _mgr(self, rows=None, lastrowid=1):
        mock_conn, mock_cur = _mock_connection(lastrowid=lastrowid)
        mock_cur.fetchall.return_value = rows or []
        mgr = db_mod.DatabaseManager()
        mgr._conn = mock_conn
        return mgr, mock_cur

    def test_record_exit_uses_given_exit_time(self):
        from datetime import datetime, timedelta
        entry = datetime(2026, 1, 1, 10, 0)
        mgr, cur = self._mgr()
        cur.fetchone.return_value = {"entry_time": entry}
        exit_t = entry + timedelta(minutes=90)
        self.assertTrue(mgr.record_exit(5, 60.0, exit_time=exit_t))
        update = [c for c in cur.execute.call_args_list if "UPDATE" in c.args[0]][0]
        self.assertEqual(update.args[1][0], exit_t)       # exit_time
        self.assertEqual(update.args[1][1], 90)           # duration_minutes

    def test_upsert_vehicle_without_visit_count(self):
        mgr, cur = self._mgr()
        mgr.upsert_vehicle("AP39AB1234", count_visit=False)
        params = cur.execute.call_args.args[1]
        self.assertEqual(params[-1], 0)
        mgr.upsert_vehicle("AP39AB1234")
        self.assertEqual(cur.execute.call_args.args[1][-1], 1)

    def test_currently_parked_filters_status(self):
        mgr, cur = self._mgr(rows=[{"id": 1}])
        self.assertEqual(mgr.get_currently_parked(), [{"id": 1}])
        self.assertIn("status = 'parked'", cur.execute.call_args.args[0])

    def test_queries_return_empty_list_on_error(self):
        mgr, cur = self._mgr()
        cur.execute.side_effect = Exception("db down")
        self.assertEqual(mgr.get_sessions(7), [])
        self.assertEqual(mgr.get_detection_logs(7), [])

    def test_update_detection_plate(self):
        mgr, cur = self._mgr()
        self.assertTrue(mgr.update_detection_plate(3, "AP39AB1234", True))
        self.assertEqual(cur.execute.call_args.args[1], ("AP39AB1234", 1, 3))



if __name__ == "__main__":
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromModule(sys.modules[__name__])
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
