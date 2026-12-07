"""
Tests for RoadWatch User Authentication, Persistent Sessions, Profile Stats,
and User-Specific Detection History Isolation (`tests/test_auth_history.py`).
"""

import io
import os
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
os.environ.setdefault("YOLO_CONFIG_DIR", str(_REPO_ROOT / ".ultralytics"))

import api
import src.auth as auth_mod
import src.database as db_mod


@pytest.fixture()
def isolated_env(tmp_path, monkeypatch):
    """Use an isolated temporary SQLite DB and history image directory per test."""
    test_db = tmp_path / "test_auth_history.db"
    test_imgs = tmp_path / "history_images"
    monkeypatch.setattr(db_mod, "DEFAULT_DB_PATH", test_db)
    monkeypatch.setattr(db_mod, "HISTORY_IMAGES_DIR", test_imgs)
    monkeypatch.setattr(auth_mod, "DEFAULT_DB_PATH", test_db)

    # Patch default argument values already bound at function definition time
    for fn in (
        db_mod.init_db,
        db_mod.create_user,
        db_mod.get_user_by_email,
        db_mod.get_user_by_id,
        db_mod.create_session,
        db_mod.get_user_by_session_hash,
        db_mod.delete_session_by_token_hash,
        db_mod.get_user_detection_stats,
        db_mod.get_user_profile,
        db_mod.save_user_detection,
        db_mod.list_user_detections,
        db_mod.get_user_detection,
        db_mod.get_user_detection_image_path,
        db_mod.delete_user_detection,
        auth_mod.issue_user_session,
        auth_mod.revoke_user_session,
        auth_mod.resolve_user_from_token,
    ):
        if fn.__defaults__:
            new_defaults = tuple(
                test_db if d == Path(__file__).resolve().parent.parent / "data" / "roadwatch_history.db"
                else test_imgs if d == Path(__file__).resolve().parent.parent / "data" / "history_images"
                else d
                for d in fn.__defaults__
            )
            fn.__defaults__ = new_defaults

    db_mod.init_db(test_db)
    return test_db, test_imgs


def _make_sample_road_bytes() -> bytes:
    img = api._build_synthetic_road()
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG")
    return buf.getvalue()


def test_registration_password_hashing_and_duplicate_rejection(isolated_env):
    test_db, _ = isolated_env
    client = TestClient(api.app)

    # Weak password rejected
    bad_pw = client.post(
        "/api/v1/auth/register",
        json={"name": "Alice", "email": "alice@example.com", "password": "short"},
    )
    assert bad_pw.status_code == 400

    # Valid registration
    res = client.post(
        "/api/v1/auth/register",
        json={"name": "Alice Road", "email": "Alice@Example.com", "password": "StrongPassword123!"},
    )
    assert res.status_code == 201
    body = res.json()
    assert body["user"]["email"] == "alice@example.com"
    assert body["user"]["name"] == "Alice Road"
    assert body["token"]

    # Password must NOT be stored in plaintext
    with sqlite3.connect(str(test_db)) as conn:
        row = conn.execute(
            "SELECT password_hash FROM users WHERE email = ?", ("alice@example.com",)
        ).fetchone()
        assert row is not None
        assert row[0].startswith("pbkdf2_sha256$")
        assert "StrongPassword123!" not in row[0]

    # Duplicate email rejected
    dup = client.post(
        "/api/v1/auth/register",
        json={"name": "Alice 2", "email": "alice@example.com", "password": "StrongPassword123!"},
    )
    assert dup.status_code == 409


def test_login_logout_and_persistent_session(isolated_env):
    client = TestClient(api.app)
    client.post(
        "/api/v1/auth/register",
        json={"name": "Bob", "email": "bob@example.com", "password": "SecretPass123!"},
    )
    client.post("/api/v1/auth/logout")

    # Wrong password -> 401
    bad_login = client.post(
        "/api/v1/auth/login",
        json={"email": "bob@example.com", "password": "WrongPassword"},
    )
    assert bad_login.status_code == 401

    # Correct login
    ok_login = client.post(
        "/api/v1/auth/login",
        json={"email": "bob@example.com", "password": "SecretPass123!"},
    )
    assert ok_login.status_code == 200
    token = ok_login.json()["token"]
    headers = {"Authorization": f"Bearer {token}"}

    # Persistent session check via /api/v1/auth/me
    me = client.get("/api/v1/auth/me", headers=headers)
    assert me.status_code == 200
    assert me.json()["user"]["email"] == "bob@example.com"

    # Logout revokes token
    out = client.post("/api/v1/auth/logout", headers=headers)
    assert out.status_code == 200

    me_after = client.get("/api/v1/auth/me", headers=headers)
    assert me_after.status_code == 401


def test_detection_auto_save_isolation_filter_and_delete(isolated_env):
    _, test_imgs = isolated_env
    client = TestClient(api.app)

    # Unauthenticated access to history must be blocked (401)
    assert client.get("/api/v1/history").status_code == 401
    assert client.get("/api/v1/history/1").status_code == 401
    assert client.get("/api/v1/history/1/image").status_code == 401
    assert client.delete("/api/v1/history/1").status_code == 401

    # Register User A and User B
    reg_a = client.post(
        "/api/v1/auth/register",
        json={"name": "User A", "email": "usera@example.com", "password": "PasswordA123!"},
    ).json()
    headers_a = {"Authorization": f"Bearer {reg_a['token']}"}

    reg_b = client.post(
        "/api/v1/auth/register",
        json={"name": "User B", "email": "userb@example.com", "password": "PasswordB123!"},
    ).json()
    headers_b = {"Authorization": f"Bearer {reg_b['token']}"}

    # User A runs a pothole detection via /api/v1/analyze
    road_bytes = _make_sample_road_bytes()
    analyze_res = client.post(
        "/api/v1/analyze",
        headers=headers_a,
        files={"file": ("mg_road_test.jpg", road_bytes, "image/jpeg")},
        data={
            "conf_threshold": "0.30",
            "save_to_db": "false",
            "include_images": "true",
            "road_name": "MG Road Corridor",
            "ward_name": "Ward 111",
            "manual_lat": "12.9716",
            "manual_lon": "77.5946",
        },
    )
    assert analyze_res.status_code == 200
    a_data = analyze_res.json()
    assert a_data["pothole_count"] > 0
    hist_id = a_data["saved_history_id"]
    assert hist_id is not None

    # User A sees their detection in history & profile totals
    hist_a = client.get("/api/v1/history", headers=headers_a)
    assert hist_a.status_code == 200
    assert hist_a.json()["count"] == 1
    rec = hist_a.json()["detections"][0]
    assert rec["id"] == hist_id
    assert rec["road_name"] == "MG Road Corridor"
    assert rec["latitude"] == pytest.approx(12.9716)
    assert rec["longitude"] == pytest.approx(77.5946)
    assert rec["max_confidence"] > 0.0
    assert rec["has_image"] is True

    # User A can fetch their detection image and detail
    assert client.get(f"/api/v1/history/{hist_id}", headers=headers_a).status_code == 200
    img_res = client.get(f"/api/v1/history/{hist_id}/image", headers=headers_a)
    assert img_res.status_code == 200
    assert img_res.headers["content-type"].startswith("image/jpeg")

    # Search filter works
    assert client.get("/api/v1/history?search=Corridor", headers=headers_a).json()["count"] == 1
    assert client.get("/api/v1/history?search=NonExistentRoad", headers=headers_a).json()["count"] == 0

    # User B CANNOT see, access, fetch image of, or delete User A's record
    hist_b = client.get("/api/v1/history", headers=headers_b)
    assert hist_b.status_code == 200
    assert hist_b.json()["count"] == 0
    assert client.get(f"/api/v1/history/{hist_id}", headers=headers_b).status_code == 404
    assert client.get(f"/api/v1/history/{hist_id}/image", headers=headers_b).status_code == 404
    assert client.delete(f"/api/v1/history/{hist_id}", headers=headers_b).status_code == 404

    # Logout and log back in as User A -> history persists!
    client.post("/api/v1/auth/logout", headers=headers_a)
    login_a = client.post(
        "/api/v1/auth/login",
        json={"email": "usera@example.com", "password": "PasswordA123!"},
    )
    headers_a2 = {"Authorization": f"Bearer {login_a.json()['token']}"}
    assert client.get("/api/v1/history", headers=headers_a2).json()["count"] == 1
    profile_a = client.get("/api/v1/auth/me", headers=headers_a2).json()["user"]
    assert profile_a["total_potholes_detected"] == a_data["pothole_count"]

    # Delete detection as User A
    del_res = client.delete(f"/api/v1/history/{hist_id}", headers=headers_a2)
    assert del_res.status_code == 200
    assert client.get("/api/v1/history", headers=headers_a2).json()["count"] == 0
    assert not (test_imgs / str(reg_a["user"]["id"]) / f"det_{hist_id}.jpg").exists()
