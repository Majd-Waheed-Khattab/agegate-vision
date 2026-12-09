import sqlite3
from datetime import datetime, timezone
from typing import Any, Dict, List

from src.config import settings
from src.schemas import AnalysisResponse


class StorageManager:
    """إدارة قاعدة بيانات SQLite لتسجيل نتائج التحليل والإحصائيات."""

    def __init__(self, db_path: str = settings.database_path) -> None:
        self.db_path = db_path
        self.init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def init_db(self) -> None:
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS analysis_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    source_name TEXT NOT NULL,
                    total_faces INTEGER NOT NULL,
                    minors_count INTEGER NOT NULL,
                    check_count INTEGER NOT NULL,
                    adults_count INTEGER NOT NULL,
                    latency_ms REAL NOT NULL,
                    privacy_mode TEXT NOT NULL
                )
                """)
            conn.commit()

    def log_analysis(self, source_name: str, result: AnalysisResponse) -> int:
        timestamp = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO analysis_logs (
                    timestamp, source_name, total_faces, minors_count,
                    check_count, adults_count, latency_ms, privacy_mode
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    timestamp,
                    source_name,
                    result.total_faces,
                    result.minors_count,
                    result.check_count,
                    result.adults_count,
                    result.latency_ms,
                    result.privacy_mode.value,
                ),
            )
            conn.commit()
            return int(cursor.lastrowid)

    def get_recent_logs(self, limit: int = 20) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM analysis_logs ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(row) for row in rows]

    def get_summary_stats(self) -> Dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute("""
                SELECT
                    COUNT(*) AS total_requests,
                    COALESCE(SUM(total_faces), 0) AS total_faces,
                    COALESCE(SUM(minors_count), 0) AS total_minors,
                    COALESCE(ROUND(AVG(latency_ms), 2), 0.0) AS avg_latency_ms
                FROM analysis_logs
                """).fetchone()
            return dict(row)
