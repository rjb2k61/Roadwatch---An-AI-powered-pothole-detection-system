"""
SQLite Persistence Layer for RoadWatch (`src/database.py`).

Stores road inspection records, ward/road segment metadata, severity metrics,
repair cost estimates, and GPS coordinates so users can track city-wide potholes,
view an aggregated Folium heatmap/pin map, and export historical data.
"""

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from src.severity import SeveritySummary
from src.urgency import estimate_repair_area_and_cost, get_urgency_tier


DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "roadwatch_history.db"
HISTORY_IMAGES_DIR = Path(__file__).resolve().parent.parent / "data" / "history_images"


def init_db(db_path: Path = DEFAULT_DB_PATH) -> None:
    """Create the `inspections` table if it does not already exist."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS inspections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                source_name TEXT NOT NULL,
                road_name TEXT DEFAULT 'Unspecified Road',
                ward_name TEXT DEFAULT 'General Ward',
                image_width INTEGER NOT NULL,
                image_height INTEGER NOT NULL,
                pothole_count INTEGER NOT NULL,
                total_area_ratio REAL NOT NULL,
                overall_severity TEXT NOT NULL,
                priority_score REAL NOT NULL,
                urgency_tier TEXT NOT NULL,
                estimated_sqm REAL NOT NULL,
                estimated_cost_inr REAL NOT NULL,
                classifier_prob REAL DEFAULT 0.0,
                inference_time_ms REAL DEFAULT 0.0,
                latitude REAL,
                longitude REAL,
                detections_json TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS gov_tickets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticket_ref TEXT UNIQUE NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                inspection_id INTEGER,
                zone_name TEXT NOT NULL,
                ward_name TEXT NOT NULL,
                road_name TEXT NOT NULL,
                pothole_count INTEGER NOT NULL,
                total_area_ratio REAL NOT NULL,
                severity TEXT NOT NULL,
                priority_score REAL NOT NULL,
                urgency_tier TEXT NOT NULL,
                estimated_sqm REAL NOT NULL,
                estimated_cost_inr REAL NOT NULL,
                latitude REAL,
                longitude REAL,
                reporter_name TEXT DEFAULT 'RoadWatch AI Citizen',
                reporter_contact TEXT DEFAULT '',
                description TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'SUBMITTED',
                pdf_filename TEXT NOT NULL,
                pdf_path TEXT NOT NULL,
                upload_channel TEXT NOT NULL DEFAULT 'http_api',
                open311_payload_json TEXT NOT NULL
            )
            """
        )
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS user_sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                token_hash TEXT UNIQUE NOT NULL,
                created_at TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS detection_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                source_name TEXT NOT NULL,
                road_name TEXT DEFAULT 'Unspecified Road',
                ward_name TEXT DEFAULT 'General Ward',
                location_text TEXT DEFAULT '',
                latitude REAL,
                longitude REAL,
                pothole_count INTEGER NOT NULL,
                max_confidence REAL DEFAULT 0.0,
                avg_confidence REAL DEFAULT 0.0,
                overall_severity TEXT NOT NULL,
                priority_score REAL NOT NULL,
                urgency_tier TEXT NOT NULL,
                estimated_cost_inr REAL NOT NULL,
                image_filename TEXT DEFAULT '',
                detections_json TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_detection_history_user_date ON detection_history(user_id, created_at DESC)"
        )
        conn.commit()


def save_inspection(
    summary: SeveritySummary,
    source_name: str,
    road_name: str = "MG Road / Ward Segment",
    ward_name: str = "Ward 12",
    classifier_prob: float = 0.0,
    inference_time_ms: float = 0.0,
    latitude: Optional[float] = None,
    longitude: Optional[float] = None,
    db_path: Path = DEFAULT_DB_PATH,
) -> int:
    """
    Save an inspection result to the SQLite database and return the inserted row ID.
    """
    init_db(db_path)
    tier_label, _, _ = get_urgency_tier(summary.overall_severity, summary.priority_score)
    est_sqm, est_cost = estimate_repair_area_and_cost(summary.total_area_ratio)

    det_list = [
        {
            "id": d.id,
            "bbox": list(d.bbox),
            "confidence": d.confidence,
            "area_px": d.area_px,
            "area_ratio": d.area_ratio,
            "severity": d.severity,
        }
        for d in summary.detections
    ]

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with sqlite3.connect(str(db_path)) as conn:
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO inspections (
                created_at, source_name, road_name, ward_name,
                image_width, image_height, pothole_count, total_area_ratio,
                overall_severity, priority_score, urgency_tier,
                estimated_sqm, estimated_cost_inr,
                classifier_prob, inference_time_ms,
                latitude, longitude, detections_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                now_str,
                source_name,
                road_name.strip() or "Unspecified Road",
                ward_name.strip() or "General Ward",
                summary.image_width,
                summary.image_height,
                summary.pothole_count,
                summary.total_area_ratio,
                summary.overall_severity,
                summary.priority_score,
                tier_label,
                est_sqm,
                est_cost,
                classifier_prob,
                inference_time_ms,
                latitude,
                longitude,
                json.dumps(det_list),
            ),
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS gov_tickets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticket_ref TEXT UNIQUE NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                inspection_id INTEGER,
                zone_name TEXT NOT NULL,
                ward_name TEXT NOT NULL,
                road_name TEXT NOT NULL,
                pothole_count INTEGER NOT NULL,
                total_area_ratio REAL NOT NULL,
                severity TEXT NOT NULL,
                priority_score REAL NOT NULL,
                urgency_tier TEXT NOT NULL,
                estimated_sqm REAL NOT NULL,
                estimated_cost_inr REAL NOT NULL,
                latitude REAL,
                longitude REAL,
                reporter_name TEXT DEFAULT 'RoadWatch AI Citizen',
                reporter_contact TEXT DEFAULT '',
                description TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'SUBMITTED',
                pdf_filename TEXT NOT NULL,
                pdf_path TEXT NOT NULL,
                upload_channel TEXT NOT NULL DEFAULT 'http_api',
                open311_payload_json TEXT NOT NULL
            )
            """
        )
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS user_sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                token_hash TEXT UNIQUE NOT NULL,
                created_at TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS detection_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                source_name TEXT NOT NULL,
                road_name TEXT DEFAULT 'Unspecified Road',
                ward_name TEXT DEFAULT 'General Ward',
                location_text TEXT DEFAULT '',
                latitude REAL,
                longitude REAL,
                pothole_count INTEGER NOT NULL,
                max_confidence REAL DEFAULT 0.0,
                avg_confidence REAL DEFAULT 0.0,
                overall_severity TEXT NOT NULL,
                priority_score REAL NOT NULL,
                urgency_tier TEXT NOT NULL,
                estimated_cost_inr REAL NOT NULL,
                image_filename TEXT DEFAULT '',
                detections_json TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_detection_history_user_date ON detection_history(user_id, created_at DESC)"
        )
        conn.commit()
        return int(cur.lastrowid)


def list_inspections(
    limit: int = 200,
    db_path: Path = DEFAULT_DB_PATH,
) -> List[Dict[str, Any]]:
    """
    Return recent inspections ordered by priority_score DESC, created_at DESC.
    """
    init_db(db_path)
    with sqlite3.connect(str(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT * FROM inspections
            ORDER BY priority_score DESC, id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]


def inspections_to_dataframe(db_path: Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Return all logged inspections as a clean pandas DataFrame for the UI/CSV export."""
    records = list_inspections(db_path=db_path)
    if not records:
        return pd.DataFrame()
    df = pd.DataFrame(records)
    if "detections_json" in df.columns:
        df = df.drop(columns=["detections_json"])
    return df


def delete_all_inspections(db_path: Path = DEFAULT_DB_PATH) -> None:
    """Clear all logged inspections from the database."""
    init_db(db_path)
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute("DELETE FROM inspections")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS gov_tickets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticket_ref TEXT UNIQUE NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                inspection_id INTEGER,
                zone_name TEXT NOT NULL,
                ward_name TEXT NOT NULL,
                road_name TEXT NOT NULL,
                pothole_count INTEGER NOT NULL,
                total_area_ratio REAL NOT NULL,
                severity TEXT NOT NULL,
                priority_score REAL NOT NULL,
                urgency_tier TEXT NOT NULL,
                estimated_sqm REAL NOT NULL,
                estimated_cost_inr REAL NOT NULL,
                latitude REAL,
                longitude REAL,
                reporter_name TEXT DEFAULT 'RoadWatch AI Citizen',
                reporter_contact TEXT DEFAULT '',
                description TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'SUBMITTED',
                pdf_filename TEXT NOT NULL,
                pdf_path TEXT NOT NULL,
                upload_channel TEXT NOT NULL DEFAULT 'http_api',
                open311_payload_json TEXT NOT NULL
            )
            """
        )
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS user_sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                token_hash TEXT UNIQUE NOT NULL,
                created_at TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS detection_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                source_name TEXT NOT NULL,
                road_name TEXT DEFAULT 'Unspecified Road',
                ward_name TEXT DEFAULT 'General Ward',
                location_text TEXT DEFAULT '',
                latitude REAL,
                longitude REAL,
                pothole_count INTEGER NOT NULL,
                max_confidence REAL DEFAULT 0.0,
                avg_confidence REAL DEFAULT 0.0,
                overall_severity TEXT NOT NULL,
                priority_score REAL NOT NULL,
                urgency_tier TEXT NOT NULL,
                estimated_cost_inr REAL NOT NULL,
                image_filename TEXT DEFAULT '',
                detections_json TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_detection_history_user_date ON detection_history(user_id, created_at DESC)"
        )
        conn.commit()


def seed_demo_inspections_if_empty(db_path: Path = DEFAULT_DB_PATH) -> int:
    """
    Populate the SQLite database with 5 realistic Bengaluru municipal road segment
    inspections if the database is currently empty, so the City Map & History dashboard
    works immediately during live demos.
    """
    existing = list_inspections(limit=1, db_path=db_path)
    if existing:
        return 0

    from src.severity import evaluate_severity

    samples = [
        {
            "source_name": "outer_ring_road_bellandur.jpg",
            "road_name": "Outer Ring Road (Bellandur Flyover)",
            "ward_name": "Ward 150 - Bellandur",
            "boxes": [(120, 260, 410, 450), (490, 310, 680, 440), (210, 460, 350, 540)],
            "confs": [0.91, 0.84, 0.77],
            "lat": 12.9304,
            "lon": 77.6784,
        },
        {
            "source_name": "jc_road_junction.jpg",
            "road_name": "JC Road Main Junction",
            "ward_name": "Ward 118 - Sudhamanagar",
            "boxes": [(220, 300, 430, 430), (510, 350, 620, 440)],
            "confs": [0.86, 0.72],
            "lat": 12.9610,
            "lon": 77.5836,
        },
        {
            "source_name": "indiranagar_100ft_rd.jpg",
            "road_name": "100 Feet Road Indiranagar",
            "ward_name": "Ward 80 - Hoysala Nagar",
            "boxes": [(310, 360, 430, 430)],
            "confs": [0.68],
            "lat": 12.9784,
            "lon": 77.6408,
        },
        {
            "source_name": "hebbal_service_road.jpg",
            "road_name": "Hebbal Kempapura Service Road",
            "ward_name": "Ward 7 - Byatarayanapura",
            "boxes": [(90, 240, 420, 470), (460, 270, 740, 460)],
            "confs": [0.94, 0.89],
            "lat": 13.0358,
            "lon": 77.5970,
        },
        {
            "source_name": "jayanagar_4th_block.jpg",
            "road_name": "11th Main Road Jayanagar 4th Block",
            "ward_name": "Ward 168 - Pattabhiram Nagar",
            "boxes": [],
            "confs": [],
            "lat": 12.9279,
            "lon": 77.5831,
        },
    ]

    for item in samples:
        summary = evaluate_severity(
            boxes=item["boxes"],
            confidences=item["confs"],
            image_width=900,
            image_height=600,
        )
        save_inspection(
            summary=summary,
            source_name=item["source_name"],
            road_name=item["road_name"],
            ward_name=item["ward_name"],
            classifier_prob=0.92 if item["boxes"] else 0.08,
            inference_time_ms=38.4,
            latitude=item["lat"],
            longitude=item["lon"],
            db_path=db_path,
        )
    return len(samples)


def generate_ticket_ref(db_path: Path = DEFAULT_DB_PATH) -> str:
    """Generate a sequential, collision-safe municipal ticket reference (e.g. BBMP-RW-2026-0001)."""
    init_db(db_path)
    year = datetime.now().year
    with sqlite3.connect(str(db_path)) as conn:
        row = conn.execute("SELECT COUNT(*), COALESCE(MAX(id), 0) FROM gov_tickets").fetchone()
        seq = max(int(row[0]), int(row[1])) + 1
        candidate = f"BBMP-RW-{year}-{seq:04d}"
        while conn.execute("SELECT 1 FROM gov_tickets WHERE ticket_ref = ?", (candidate,)).fetchone():
            seq += 1
            candidate = f"BBMP-RW-{year}-{seq:04d}"
        return candidate


def save_gov_ticket(
    ticket_data: Dict[str, Any],
    db_path: Path = DEFAULT_DB_PATH,
) -> Dict[str, Any]:
    """Persist a submitted mock government grievance ticket and return the stored record."""
    init_db(db_path)
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ticket_ref = str(ticket_data.get("ticket_ref") or generate_ticket_ref(db_path))
    with sqlite3.connect(str(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO gov_tickets (
                ticket_ref, created_at, updated_at, inspection_id,
                zone_name, ward_name, road_name, pothole_count, total_area_ratio,
                severity, priority_score, urgency_tier,
                estimated_sqm, estimated_cost_inr, latitude, longitude,
                reporter_name, reporter_contact, description, status,
                pdf_filename, pdf_path, upload_channel, open311_payload_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ticket_ref,
                ticket_data.get("created_at") or now_str,
                ticket_data.get("updated_at") or now_str,
                ticket_data.get("inspection_id"),
                str(ticket_data.get("zone_name") or "East Zone"),
                str(ticket_data.get("ward_name") or "General Ward"),
                str(ticket_data.get("road_name") or "Unspecified Road"),
                int(ticket_data.get("pothole_count", 0)),
                float(ticket_data.get("total_area_ratio", 0.0)),
                str(ticket_data.get("severity") or "Low"),
                float(ticket_data.get("priority_score", 0.0)),
                str(ticket_data.get("urgency_tier") or "Preventive Seal & Patch"),
                float(ticket_data.get("estimated_sqm", 0.0)),
                float(ticket_data.get("estimated_cost_inr", 0.0)),
                ticket_data.get("latitude"),
                ticket_data.get("longitude"),
                str(ticket_data.get("reporter_name") or "RoadWatch AI Citizen"),
                str(ticket_data.get("reporter_contact") or ""),
                str(ticket_data.get("description") or ""),
                str(ticket_data.get("status") or "SUBMITTED"),
                str(ticket_data.get("pdf_filename") or f"{ticket_ref}.pdf"),
                str(ticket_data.get("pdf_path") or ""),
                str(ticket_data.get("upload_channel") or "http_api"),
                str(ticket_data.get("open311_payload_json") or "{}"),
            ),
        )
        conn.commit()
        row = conn.execute("SELECT * FROM gov_tickets WHERE id = ?", (cur.lastrowid,)).fetchone()
        return dict(row)


def list_gov_tickets(
    limit: int = 100,
    status: Optional[str] = None,
    zone_name: Optional[str] = None,
    db_path: Path = DEFAULT_DB_PATH,
) -> List[Dict[str, Any]]:
    """Return submitted mock government grievance tickets ordered by newest first."""
    init_db(db_path)
    clauses = []
    params: List[Any] = []
    if status:
        clauses.append("status = ?")
        params.append(status)
    if zone_name:
        clauses.append("zone_name = ?")
        params.append(zone_name)
    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(limit)
    with sqlite3.connect(str(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            f"SELECT * FROM gov_tickets {where_sql} ORDER BY id DESC LIMIT ?",
            tuple(params),
        ).fetchall()
        return [dict(r) for r in rows]


def get_gov_ticket(
    ticket_ref: str,
    db_path: Path = DEFAULT_DB_PATH,
) -> Optional[Dict[str, Any]]:
    """Fetch a single mock government ticket by reference ID."""
    init_db(db_path)
    with sqlite3.connect(str(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT * FROM gov_tickets WHERE ticket_ref = ?",
            (ticket_ref,),
        ).fetchone()
        return dict(row) if row else None


def update_gov_ticket_status(
    ticket_ref: str,
    new_status: str,
    db_path: Path = DEFAULT_DB_PATH,
) -> Optional[Dict[str, Any]]:
    """Update status and updated_at of a mock government ticket; return updated row or None."""
    init_db(db_path)
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with sqlite3.connect(str(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.execute(
            "UPDATE gov_tickets SET status = ?, updated_at = ? WHERE ticket_ref = ?",
            (new_status, now_str, ticket_ref),
        )
        conn.commit()
        if cur.rowcount == 0:
            return None
        row = conn.execute(
            "SELECT * FROM gov_tickets WHERE ticket_ref = ?",
            (ticket_ref,),
        ).fetchone()
        return dict(row) if row else None


def delete_all_gov_tickets(db_path: Path = DEFAULT_DB_PATH) -> None:
    """Delete all mock government tickets (used in tests/reset)."""
    init_db(db_path)
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute("DELETE FROM gov_tickets")
        conn.commit()


# ===========================================================================
# USER AUTHENTICATION, SESSIONS & USER-SPECIFIC DETECTION HISTORY
# ===========================================================================


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def create_user(
    name: str,
    email: str,
    password_hash: str,
    db_path: Path = DEFAULT_DB_PATH,
) -> Dict[str, Any]:
    """Insert a new user record and return its public fields."""
    init_db(db_path)
    now_str = _utc_now_iso()
    clean_name = name.strip()
    clean_email = email.strip().lower()
    with sqlite3.connect(str(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.execute(
            """
            INSERT INTO users (name, email, password_hash, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (clean_name, clean_email, password_hash, now_str),
        )
        conn.commit()
        row = conn.execute(
            "SELECT id, name, email, created_at FROM users WHERE id = ?",
            (cur.lastrowid,),
        ).fetchone()
        return dict(row)


def get_user_by_email(
    email: str, db_path: Path = DEFAULT_DB_PATH
) -> Optional[Dict[str, Any]]:
    """Fetch a user row (including password_hash for verification) by normalized email."""
    init_db(db_path)
    clean_email = email.strip().lower()
    with sqlite3.connect(str(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT id, name, email, password_hash, created_at FROM users WHERE email = ?",
            (clean_email,),
        ).fetchone()
        return dict(row) if row else None


def get_user_by_id(
    user_id: int, db_path: Path = DEFAULT_DB_PATH
) -> Optional[Dict[str, Any]]:
    """Fetch public user fields by user ID."""
    init_db(db_path)
    with sqlite3.connect(str(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT id, name, email, created_at FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()
        return dict(row) if row else None


def create_session(
    user_id: int,
    token_hash: str,
    ttl_days: int = 7,
    db_path: Path = DEFAULT_DB_PATH,
) -> None:
    """Persist a hashed session token with an expiration timestamp."""
    init_db(db_path)
    now = datetime.now(timezone.utc)
    expires = now + timedelta(days=ttl_days)
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute(
            """
            INSERT INTO user_sessions (user_id, token_hash, created_at, expires_at)
            VALUES (?, ?, ?, ?)
            """,
            (
                user_id,
                token_hash,
                now.strftime("%Y-%m-%dT%H:%M:%SZ"),
                expires.strftime("%Y-%m-%dT%H:%M:%SZ"),
            ),
        )
        conn.commit()


def get_user_by_session_hash(
    token_hash: str, db_path: Path = DEFAULT_DB_PATH
) -> Optional[Dict[str, Any]]:
    """Resolve an active, non-expired session token hash to its user."""
    init_db(db_path)
    now_iso = _utc_now_iso()
    with sqlite3.connect(str(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            """
            SELECT u.id, u.name, u.email, u.created_at, s.expires_at
            FROM user_sessions s
            JOIN users u ON u.id = s.user_id
            WHERE s.token_hash = ?
            """,
            (token_hash,),
        ).fetchone()
        if not row:
            return None
        if row["expires_at"] <= now_iso:
            conn.execute("DELETE FROM user_sessions WHERE token_hash = ?", (token_hash,))
            conn.commit()
            return None
        return {
            "id": row["id"],
            "name": row["name"],
            "email": row["email"],
            "created_at": row["created_at"],
        }


def delete_session_by_token_hash(
    token_hash: str, db_path: Path = DEFAULT_DB_PATH
) -> None:
    """Revoke a session token by deleting its hash."""
    init_db(db_path)
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute("DELETE FROM user_sessions WHERE token_hash = ?", (token_hash,))
        conn.commit()


def get_user_detection_stats(
    user_id: int, db_path: Path = DEFAULT_DB_PATH
) -> Dict[str, int]:
    """Return total detection records and total potholes detected for a user."""
    init_db(db_path)
    with sqlite3.connect(str(db_path)) as conn:
        row = conn.execute(
            """
            SELECT COUNT(*) AS total_detections,
                   COALESCE(SUM(pothole_count), 0) AS total_potholes
            FROM detection_history
            WHERE user_id = ?
            """,
            (user_id,),
        ).fetchone()
        return {
            "total_detections": int(row[0]),
            "total_potholes_detected": int(row[1]),
        }


def get_user_profile(
    user_id: int, db_path: Path = DEFAULT_DB_PATH
) -> Optional[Dict[str, Any]]:
    """Return user metadata combined with their detection statistics."""
    user = get_user_by_id(user_id, db_path=db_path)
    if not user:
        return None
    stats = get_user_detection_stats(user_id, db_path=db_path)
    return {**user, **stats}


def save_user_detection(
    user_id: int,
    summary: SeveritySummary,
    source_name: str,
    road_name: str = "Unspecified Road",
    ward_name: str = "General Ward",
    latitude: Optional[float] = None,
    longitude: Optional[float] = None,
    image_bytes: Optional[bytes] = None,
    db_path: Path = DEFAULT_DB_PATH,
    images_dir: Path = HISTORY_IMAGES_DIR,
) -> Dict[str, Any]:
    """
    Persist a pothole detection record strictly owned by `user_id`.
    Optionally saves an annotated JPEG preview under `images_dir/<user_id>/<id>.jpg`.
    """
    init_db(db_path)
    tier_label, _, _ = get_urgency_tier(summary.overall_severity, summary.priority_score)
    _, est_cost = estimate_repair_area_and_cost(summary.total_area_ratio)

    det_list = [
        {
            "id": d.id,
            "bbox": list(d.bbox),
            "confidence": round(float(d.confidence), 4),
            "area_px": d.area_px,
            "area_ratio": d.area_ratio,
            "severity": d.severity,
        }
        for d in summary.detections
    ]
    confs = [float(d.confidence) for d in summary.detections]
    max_conf = max(confs) if confs else 0.0
    avg_conf = sum(confs) / len(confs) if confs else 0.0

    clean_road = (road_name or "").strip() or "Unspecified Road"
    clean_ward = (ward_name or "").strip() or "General Ward"
    location_parts = [p for p in (clean_road, clean_ward) if p]
    location_text = " — ".join(location_parts)
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with sqlite3.connect(str(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        cur = conn.execute(
            """
            INSERT INTO detection_history (
                user_id, created_at, source_name, road_name, ward_name,
                location_text, latitude, longitude, pothole_count,
                max_confidence, avg_confidence, overall_severity,
                priority_score, urgency_tier, estimated_cost_inr,
                image_filename, detections_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                now_str,
                source_name,
                clean_road,
                clean_ward,
                location_text,
                latitude,
                longitude,
                summary.pothole_count,
                round(max_conf, 4),
                round(avg_conf, 4),
                summary.overall_severity,
                summary.priority_score,
                tier_label,
                est_cost,
                "",
                json.dumps(det_list),
            ),
        )
        detection_id = int(cur.lastrowid)

        image_filename = ""
        if image_bytes:
            user_dir = images_dir / str(user_id)
            user_dir.mkdir(parents=True, exist_ok=True)
            image_filename = f"det_{detection_id}.jpg"
            (user_dir / image_filename).write_bytes(image_bytes)
            conn.execute(
                "UPDATE detection_history SET image_filename = ? WHERE id = ? AND user_id = ?",
                (image_filename, detection_id, user_id),
            )

        conn.commit()
        row = conn.execute(
            "SELECT * FROM detection_history WHERE id = ? AND user_id = ?",
            (detection_id, user_id),
        ).fetchone()
        return _format_history_row(dict(row))


def _format_history_row(row: Dict[str, Any]) -> Dict[str, Any]:
    detections_raw = row.pop("detections_json", "[]")
    try:
        row["detections"] = json.loads(detections_raw)
    except Exception:
        row["detections"] = []
    row["has_image"] = bool(row.get("image_filename"))
    row["image_url"] = f"/api/v1/history/{row['id']}/image" if row["has_image"] else None
    return row


def list_user_detections(
    user_id: int,
    search: Optional[str] = None,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    limit: int = 100,
    offset: int = 0,
    db_path: Path = DEFAULT_DB_PATH,
) -> List[Dict[str, Any]]:
    """Return detection history records strictly belonging to `user_id`."""
    init_db(db_path)
    clauses = ["user_id = ?"]
    params: List[Any] = [user_id]

    if search and search.strip():
        like = f"%{search.strip()}%"
        clauses.append(
            "(road_name LIKE ? OR ward_name LIKE ? OR location_text LIKE ? OR source_name LIKE ? OR overall_severity LIKE ?)"
        )
        params.extend([like, like, like, like, like])
    if date_from and date_from.strip():
        clauses.append("substr(created_at, 1, 10) >= ?")
        params.append(date_from.strip()[:10])
    if date_to and date_to.strip():
        clauses.append("substr(created_at, 1, 10) <= ?")
        params.append(date_to.strip()[:10])

    where_sql = " AND ".join(clauses)
    params.extend([limit, offset])

    with sqlite3.connect(str(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            f"""
            SELECT * FROM detection_history
            WHERE {where_sql}
            ORDER BY id DESC
            LIMIT ? OFFSET ?
            """,
            tuple(params),
        ).fetchall()
        return [_format_history_row(dict(r)) for r in rows]


def get_user_detection(
    detection_id: int,
    user_id: int,
    db_path: Path = DEFAULT_DB_PATH,
) -> Optional[Dict[str, Any]]:
    """Fetch a single detection record ONLY if owned by `user_id`."""
    init_db(db_path)
    with sqlite3.connect(str(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT * FROM detection_history WHERE id = ? AND user_id = ?",
            (detection_id, user_id),
        ).fetchone()
        return _format_history_row(dict(row)) if row else None


def get_user_detection_image_path(
    detection_id: int,
    user_id: int,
    db_path: Path = DEFAULT_DB_PATH,
    images_dir: Path = HISTORY_IMAGES_DIR,
) -> Optional[Path]:
    """Return the filesystem path for a detection's preview image ONLY if owned by `user_id`."""
    record = get_user_detection(detection_id, user_id, db_path=db_path)
    if not record or not record.get("image_filename"):
        return None
    candidate = (images_dir / str(user_id) / record["image_filename"]).resolve()
    base = (images_dir / str(user_id)).resolve()
    if not str(candidate).startswith(str(base)) or not candidate.exists():
        return None
    return candidate


def delete_user_detection(
    detection_id: int,
    user_id: int,
    db_path: Path = DEFAULT_DB_PATH,
    images_dir: Path = HISTORY_IMAGES_DIR,
) -> bool:
    """Delete a detection record and its image file ONLY if owned by `user_id`."""
    init_db(db_path)
    with sqlite3.connect(str(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT image_filename FROM detection_history WHERE id = ? AND user_id = ?",
            (detection_id, user_id),
        ).fetchone()
        if not row:
            return False
        image_filename = row["image_filename"]
        cur = conn.execute(
            "DELETE FROM detection_history WHERE id = ? AND user_id = ?",
            (detection_id, user_id),
        )
        conn.commit()
        if cur.rowcount == 0:
            return False

    if image_filename:
        img_path = images_dir / str(user_id) / image_filename
        if img_path.exists():
            try:
                img_path.unlink()
            except OSError:
                pass
    return True
