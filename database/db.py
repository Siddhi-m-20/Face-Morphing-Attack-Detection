"""
Database access layer for Morphing Attack Detection (MAD) history & analytics.
Uses SQLite for zero-configuration, robust local logging.
Biometric Privacy Guarantee: Never stores raw face image buffers by default.
"""

import csv
import io
import json
import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import config

logger = logging.getLogger(__name__)


def get_connection(db_path: Optional[Path] = None) -> sqlite3.Connection:
    """Get a SQLite database connection with row factory enabled."""
    path = db_path or config.DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Optional[Path] = None) -> None:
    """Initialize database tables and indices."""
    conn = get_connection(db_path)
    try:
        with conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS scan_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    module_type TEXT NOT NULL,
                    filename TEXT,
                    verdict TEXT NOT NULL,
                    confidence REAL,
                    bonafide_prob REAL,
                    morphed_prob REAL,
                    threshold_used REAL,
                    similarity_score REAL,
                    face_detected INTEGER DEFAULT 1,
                    processing_time_ms REAL,
                    metadata_json TEXT
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_timestamp ON scan_history(timestamp DESC)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_module ON scan_history(module_type)")
        logger.info("Database initialized successfully at %s", db_path or config.DB_PATH)
    finally:
        conn.close()


def record_prediction(
    *,
    module_type: str,
    verdict: str,
    confidence: Optional[float] = None,
    bonafide_prob: Optional[float] = None,
    morphed_prob: Optional[float] = None,
    filename: Optional[str] = None,
    threshold_used: Optional[float] = None,
    similarity_score: Optional[float] = None,
    face_detected: int = 1,
    processing_time_ms: Optional[float] = None,
    metadata: Optional[Dict[str, Any]] = None,
    db_path: Optional[Path] = None,
) -> int:
    """Record a prediction event to the database.

    Returns the new record ID.
    """
    conn = get_connection(db_path)
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    meta_str = json.dumps(metadata) if metadata else "{}"

    try:
        with conn:
            cursor = conn.execute(
                """
                INSERT INTO scan_history (
                    timestamp, module_type, filename, verdict, confidence,
                    bonafide_prob, morphed_prob, threshold_used,
                    similarity_score, face_detected, processing_time_ms, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    timestamp,
                    module_type,
                    filename or "live_or_direct_stream",
                    verdict,
                    confidence,
                    bonafide_prob,
                    morphed_prob,
                    threshold_used if threshold_used is not None else config.MAD_DECISION_THRESHOLD,
                    similarity_score,
                    face_detected,
                    processing_time_ms,
                    meta_str,
                ),
            )
            return cursor.lastrowid or 0
    except Exception as exc:
        logger.error("Failed to write scan history: %s", exc)
        return -1
    finally:
        conn.close()


def get_history(
    limit: int = 50,
    offset: int = 0,
    module_type: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Retrieve paginated scan records."""
    conn = get_connection(db_path)
    try:
        if module_type:
            cursor = conn.execute(
                """
                SELECT * FROM scan_history
                WHERE module_type = ?
                ORDER BY id DESC
                LIMIT ? OFFSET ?
                """,
                (module_type, limit, offset),
            )
        else:
            cursor = conn.execute(
                """
                SELECT * FROM scan_history
                ORDER BY id DESC
                LIMIT ? OFFSET ?
                """,
                (limit, offset),
            )
        return [dict(row) for row in cursor.fetchall()]
    finally:
        conn.close()


def get_summary_stats(db_path: Optional[Path] = None) -> Dict[str, Any]:
    """Calculate aggregated stats for dashboard metrics."""
    conn = get_connection(db_path)
    try:
        total_scans = conn.execute("SELECT COUNT(*) FROM scan_history").fetchone()[0]
        bona_fide_count = conn.execute(
            "SELECT COUNT(*) FROM scan_history WHERE verdict = 'Bona fide'"
        ).fetchone()[0]
        morphed_count = conn.execute(
            "SELECT COUNT(*) FROM scan_history WHERE verdict = 'Morphed'"
        ).fetchone()[0]
        matching_count = conn.execute(
            "SELECT COUNT(*) FROM scan_history WHERE module_type IN ('face_matching', 'combined')"
        ).fetchone()[0]
        avg_confidence_row = conn.execute(
            "SELECT AVG(confidence) FROM scan_history WHERE confidence IS NOT NULL"
        ).fetchone()
        avg_confidence = avg_confidence_row[0] if avg_confidence_row and avg_confidence_row[0] else 0.0

        # Query recent 7 days scan volume distribution
        daily_activity = conn.execute(
            """
            SELECT substr(timestamp, 1, 10) as scan_date, COUNT(*) as cnt
            FROM scan_history
            GROUP BY scan_date
            ORDER BY scan_date DESC
            LIMIT 7
            """
        ).fetchall()

        return {
            "total_scans": total_scans,
            "bona_fide_count": bona_fide_count,
            "morphed_count": morphed_count,
            "matching_count": matching_count,
            "avg_confidence": round(float(avg_confidence), 2),
            "recent_activity": [dict(r) for r in daily_activity],
        }
    finally:
        conn.close()


def _csv_safe(value: Any) -> Any:
    """Prevent spreadsheet formula injection in exported CSV cells."""
    if isinstance(value, str) and value and value[0] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + value
    return value


def export_csv(db_path: Optional[Path] = None) -> str:
    """Generate a CSV string representation of all scan history records."""
    conn = get_connection(db_path)
    try:
        cursor = conn.execute("SELECT * FROM scan_history ORDER BY id DESC")
        rows = cursor.fetchall()

        output = io.StringIO()
        writer = csv.writer(output)
        # Write CSV Header
        headers = [
            "ID",
            "Timestamp (UTC)",
            "Module",
            "Filename",
            "Verdict",
            "Confidence (%)",
            "Bona Fide Prob (%)",
            "Morphed Prob (%)",
            "Threshold Used",
            "Similarity Score",
            "Face Detected",
            "Processing Time (ms)",
            "Metadata",
        ]
        writer.writerow(headers)

        for row in rows:
            writer.writerow([
                row["id"],
                _csv_safe(row["timestamp"]),
                _csv_safe(row["module_type"]),
                _csv_safe(row["filename"]),
                _csv_safe(row["verdict"]),
                f"{row['confidence']:.2f}" if row["confidence"] is not None else "",
                f"{row['bonafide_prob']:.2f}" if row["bonafide_prob"] is not None else "",
                f"{row['morphed_prob']:.2f}" if row["morphed_prob"] is not None else "",
                row["threshold_used"],
                f"{row['similarity_score']:.4f}" if row["similarity_score"] is not None else "",
                row["face_detected"],
                f"{row['processing_time_ms']:.1f}" if row["processing_time_ms"] is not None else "",
                _csv_safe(row["metadata_json"]),
            ])

        return output.getvalue()
    finally:
        conn.close()
