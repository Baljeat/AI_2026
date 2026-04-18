import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Optional


RECORDS_DIR = Path("records")
RECORDS_DIR.mkdir(exist_ok=True)
DATABASE_PATH = RECORDS_DIR / "session_log.db"


class SessionLogger:
    def __init__(self):
        self.connection = sqlite3.connect(str(DATABASE_PATH), check_same_thread=False)
        self.connection.row_factory = sqlite3.Row
        self.lock = threading.Lock()
        self.active_session_id: Optional[int] = None
        self.session_start_time: Optional[datetime] = None
        self._create_schema()

    def _create_schema(self):
        with self.lock:
            self.connection.executescript("""
                CREATE TABLE IF NOT EXISTS driving_sessions (
                    id               INTEGER PRIMARY KEY AUTOINCREMENT,
                    started_at       TEXT,
                    ended_at         TEXT,
                    duration_seconds REAL    DEFAULT 0,
                    drowsy_count     INTEGER DEFAULT 0,
                    yawn_count       INTEGER DEFAULT 0,
                    hand_cover_count INTEGER DEFAULT 0,
                    head_drop_count  INTEGER DEFAULT 0,
                    phone_count      INTEGER DEFAULT 0,
                    smoking_count    INTEGER DEFAULT 0,
                    total_alerts     INTEGER DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS detection_alerts (
                    id           INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id   INTEGER,
                    timestamp    TEXT,
                    alert_type   TEXT,
                    severity     TEXT,
                    FOREIGN KEY (session_id) REFERENCES driving_sessions(id)
                );
            """)

    def start_session(self):
        self.session_start_time = datetime.now()
        with self.lock:
            cursor = self.connection.execute(
                "INSERT INTO driving_sessions (started_at) VALUES (?)",
                (self.session_start_time.isoformat(),),
            )
            self.connection.commit()
            self.active_session_id = cursor.lastrowid

    begin_trip = start_session

    def log_alert(self, alert_type: str, severity: str = "HIGH"):
        if self.active_session_id is None:
            return

        alert_column_map = {
            "DROWSY": "drowsy_count",
            "YAWNING": "yawn_count",
            "MOUTH_COVERED": "hand_cover_count",
            "HEAD_DOWN": "head_drop_count",
            "USING_PHONE": "phone_count",
            "SMOKING": "smoking_count",
        }

        column_name = alert_column_map.get(alert_type, "total_alerts")

        with self.lock:
            self.connection.execute(
                "INSERT INTO detection_alerts (session_id, timestamp, alert_type, severity) "
                "VALUES (?, ?, ?, ?)",
                (self.active_session_id, datetime.now().isoformat(), alert_type, severity),
            )
            self.connection.execute(
                f"UPDATE driving_sessions SET {column_name} = {column_name} + 1, "
                f"total_alerts = total_alerts + 1 WHERE id = ?",
                (self.active_session_id,),
            )
            self.connection.commit()

    record_alert = log_alert

    def end_session(self):
        if self.active_session_id is None:
            return

        elapsed_seconds = (datetime.now() - self.session_start_time).total_seconds()
        with self.lock:
            self.connection.execute(
                "UPDATE driving_sessions SET ended_at = ?, duration_seconds = ? WHERE id = ?",
                (datetime.now().isoformat(), elapsed_seconds, self.active_session_id),
            )
            self.connection.commit()

        self.active_session_id = None

    close_trip = end_session

    def clear_all_data(self):
        with self.lock:
            self.connection.executescript("""
                DELETE FROM detection_alerts;
                DELETE FROM driving_sessions;
                DELETE FROM sqlite_sequence WHERE name='detection_alerts';
                DELETE FROM sqlite_sequence WHERE name='driving_sessions';
            """)
        self.active_session_id = None

    wipe_data = clear_all_data

    def fetch_all_sessions(self) -> List[Dict]:
        with self.lock:
            rows = self.connection.execute(
                "SELECT * FROM driving_sessions ORDER BY started_at DESC"
            ).fetchall()
        return [dict(row) for row in rows]

    fetch_all_trips = fetch_all_sessions

    def fetch_session_alerts(self, session_id: int) -> List[Dict]:
        with self.lock:
            rows = self.connection.execute(
                "SELECT * FROM detection_alerts WHERE session_id = ? ORDER BY timestamp",
                (session_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def fetch_session(self, session_id: int) -> Optional[Dict]:
        with self.lock:
            row = self.connection.execute(
                "SELECT * FROM driving_sessions WHERE id = ?", (session_id,)
            ).fetchone()
        return dict(row) if row else None

    fetch_trip = fetch_session
    fetch_trip_alerts = fetch_session_alerts
