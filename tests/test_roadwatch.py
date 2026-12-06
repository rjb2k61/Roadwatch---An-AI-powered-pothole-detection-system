"""
Unit and functional tests for the full-stack RoadWatch pipeline:
- Severity Engine (`src/severity.py`)
- Engineering Urgency Tiers & Repair Cost Estimation (`src/urgency.py`)
- Privacy Redaction (`src/privacy.py`)
- SQLite Municipal History Persistence (`src/database.py`)
- Preprocessing & Validation (`src/preprocess.py`)
- Trained Stage A MobileNetV2 + Grad-CAM & Stage B YOLOv8 (`src/gradcam.py`, `src/infer.py`)
- Report Generation (`src/report.py`)
- Evaluation & Error Analysis Data (`src/evaluation_data.py`)
- FastAPI REST Endpoints (`api.py`)
"""

import io
import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
os.environ.setdefault("YOLO_CONFIG_DIR", str(_REPO_ROOT / ".ultralytics"))

from src.database import (
    delete_all_inspections,
    init_db,
    inspections_to_dataframe,
    list_inspections,
    seed_demo_inspections_if_empty,
)
from src.evaluation_data import (
    get_confidence_threshold_sweep_df,
    get_error_analysis_taxonomy,
    get_model_comparison_df,
)
from src.gradcam import generate_gradcam_heatmap
from src.infer import RoadWatchModelService, _heuristic_contour_detect
from src.preprocess import extract_gps_exif, load_and_preprocess_image, validate_file
from src.privacy import redact_privacy_regions
from src.report import detections_to_dataframe, generate_csv_report, generate_pdf_report
from src.severity import classify_ratio, compute_box_area, evaluate_severity
from src.urgency import estimate_repair_area_and_cost, get_urgency_tier


# ---------------------------------------------------------------------------
# 1. Severity & Urgency Engine Tests
# ---------------------------------------------------------------------------

def test_classify_ratio_thresholds():
    assert classify_ratio(0.0) == "None"
    assert classify_ratio(0.005) == "Low"
    assert classify_ratio(0.0199) == "Low"
    assert classify_ratio(0.02) == "Medium"
    assert classify_ratio(0.05) == "Medium"
    assert classify_ratio(0.08) == "High"
    assert classify_ratio(0.25) == "High"


def test_urgency_and_cost_estimation():
    tier_none, _, _ = get_urgency_tier("None", 0.0)
    assert "Routine" in tier_none

    tier_high, _, _ = get_urgency_tier("High", 85.0)
    assert "48 hrs" in tier_high

    sqm, cost = estimate_repair_area_and_cost(0.05)
    assert sqm > 0.0
    assert cost > 0.0


def test_compute_box_area_clipping():
    assert compute_box_area([10, 10, 30, 40], 100, 100) == 600.0
    assert compute_box_area([-10, -10, 50, 50], 100, 100) == 2500.0


def test_evaluate_severity_empty_and_populated():
    empty_summary = evaluate_severity([], [], 1000, 1000)
    assert empty_summary.pothole_count == 0
    assert empty_summary.total_area_ratio == 0.0
    assert empty_summary.overall_severity == "None"
    assert empty_summary.priority_score == 0.0

    summary = evaluate_severity(
        boxes=[(100, 100, 300, 250), (500, 500, 600, 600)],
        confidences=[0.85, 0.65],
        image_width=1000,
        image_height=1000,
    )
    assert summary.pothole_count == 2
    assert pytest.approx(summary.total_area_ratio, rel=1e-4) == 0.04
    assert summary.overall_severity == "Medium"
    assert summary.priority_score > 0.0
    assert len(summary.detections) == 2


# ---------------------------------------------------------------------------
# 2. Preprocessing, Privacy Redaction & SQLite Persistence Tests
# ---------------------------------------------------------------------------

def test_validate_file():
    ok, _ = validate_file("road_photo.jpg", file_size_bytes=1024 * 500)
    assert ok is True

    ok_ext, _ = validate_file("malware.exe", file_size_bytes=1024)
    assert ok_ext is False

    ok_empty, _ = validate_file("empty.png", file_size_bytes=0)
    assert ok_empty is False


def test_privacy_redaction_preserves_shape():
    img = np.full((300, 500, 3), 120, dtype=np.uint8)
    redacted, faces, plates = redact_privacy_regions(img)
    assert redacted.shape == img.shape
    assert faces >= 0
    assert plates >= 0


def test_sqlite_database_lifecycle(tmp_path: Path):
    test_db = tmp_path / "test_roadwatch.db"
    init_db(test_db)
    seeded = seed_demo_inspections_if_empty(test_db)
    assert seeded == 5

    records = list_inspections(db_path=test_db)
    assert len(records) == 5

    df = inspections_to_dataframe(db_path=test_db)
    assert len(df) == 5

    delete_all_inspections(test_db)
    assert len(list_inspections(db_path=test_db)) == 0


# ---------------------------------------------------------------------------
# 3. Heuristic Fallback + Trained ML Pipeline & CPU Latency Tests
# ---------------------------------------------------------------------------

def test_heuristic_fallback_on_synthetic_dark_depression():
    img = np.full((600, 800, 3), 120, dtype=np.uint8)
    img[320:420, 300:460] = 20

    boxes, confs = _heuristic_contour_detect(img, conf_threshold=0.30)
    assert len(boxes) >= 1
    assert len(confs) == len(boxes)


def test_trained_models_and_gradcam_performance():
    service = RoadWatchModelService()
    assert service.yolo_model is not None, "Expected trained models/best.pt to load"
    assert service.classifier_model is not None, "Expected trained models/classifier_mobilenetv2.pt to load"

    test_img_dir = _REPO_ROOT / "data" / "processed" / "images" / "test"
    real_imgs = sorted(
        p for p in test_img_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    assert len(real_imgs) > 0, "Expected Kaggle test images in data/processed/images/test"

    rgb, _ = load_and_preprocess_image(real_imgs[0])
    # Warm up once if needed, then measure steady-state CPU latency
    _ = service.predict(rgb, conf_threshold=0.35)
    t0 = time.perf_counter()
    res = service.predict(rgb, conf_threshold=0.35)
    elapsed_sec = time.perf_counter() - t0

    assert res.annotated_rgb.shape == rgb.shape
    assert res.gradcam_overlay_rgb.shape == rgb.shape
    assert 0.0 <= res.classifier_pothole_prob <= 1.0
    assert elapsed_sec <= 3.0

    overlay, heatmap, prob = generate_gradcam_heatmap(rgb, model=service.classifier_model)
    assert overlay.shape == rgb.shape
    assert heatmap.shape == rgb.shape
    assert 0.0 <= prob <= 1.0


# ---------------------------------------------------------------------------
# 4. Report Generation & Evaluation Data Tests
# ---------------------------------------------------------------------------

def test_csv_and_pdf_report_generation():
    summary = evaluate_severity(
        boxes=[(50, 50, 200, 180)],
        confidences=[0.88],
        image_width=800,
        image_height=600,
    )
    df = detections_to_dataframe(summary)
    assert len(df) == 1

    csv_text = generate_csv_report(
        summary,
        source_name="test_road.jpg",
        road_name="MG Road",
        ward_name="Ward 11",
        gps_coords={"latitude": 12.9716, "longitude": 77.5946},
    )
    assert "test_road.jpg" in csv_text
    assert "MG Road" in csv_text

    dummy_img = np.full((300, 400, 3), 100, dtype=np.uint8)
    pdf_bytes = generate_pdf_report(
        summary,
        source_name="test_road.jpg",
        road_name="MG Road",
        ward_name="Ward 11",
        classifier_prob=0.91,
        inference_time_ms=42.5,
        gps_coords={"latitude": 12.9716, "longitude": 77.5946},
        annotated_rgb=dummy_img,
        gradcam_rgb=dummy_img,
    )
    assert isinstance(pdf_bytes, bytes)
    assert pdf_bytes.startswith(b"%PDF")


def test_evaluation_tables():
    comp_df = get_model_comparison_df()
    assert len(comp_df) >= 4
    sweep_df = get_confidence_threshold_sweep_df()
    assert len(sweep_df) >= 5
    assert len(get_error_analysis_taxonomy()) == 6


# ---------------------------------------------------------------------------
# 5. FastAPI REST Endpoint Tests
# ---------------------------------------------------------------------------

def test_fastapi_endpoints():
    from fastapi.responses import HTMLResponse
    from api import (
        app,
        get_benchmarks,
        get_logged_inspections,
        health_check,
        run_sample_demo,
        serve_web_portal,
        _run_analysis_pipeline,
    )
    from src.database import init_db, seed_demo_inspections_if_empty
    from src.preprocess import load_and_preprocess_image
    from src.severity import HIGH_THRESHOLD, LOW_THRESHOLD

    def _call_sync(fn, *args, **kwargs):
        res = fn(*args, **kwargs)
        if hasattr(res, "send"):
            try:
                res.send(None)
            except StopIteration as exc:
                return exc.value
            finally:
                res.close()
        return res

    init_db()
    seed_demo_inspections_if_empty()

    registered_paths = {getattr(r, "path", None) for r in app.routes}
    for expected in (
        "/",
        "/api/v1/health",
        "/api/v1/analyze",
        "/api/v1/sample-demo",
        "/api/v1/benchmarks",
        "/api/v1/inspections",
    ):
        assert expected in registered_paths

    r_root = _call_sync(serve_web_portal)
    assert isinstance(r_root, HTMLResponse)
    assert "ROADWATCH" in r_root.body.decode("utf-8")

    h_json = _call_sync(health_check)
    assert h_json["status"] == "ok"
    assert h_json["yolo_weights_loaded"] is True
    assert h_json["classifier_weights_loaded"] is True

    d_res = _call_sync(
        run_sample_demo,
        conf_threshold=0.35,
        apply_privacy_blur=True,
        save_to_db=False,
        road_name="MG Road Demo",
        ward_name="Ward 111",
    )
    assert d_res.annotated_image_b64.startswith("data:image/jpeg;base64,")
    assert d_res.gradcam_image_b64.startswith("data:image/jpeg;base64,")
    assert d_res.inference_time_ms <= 3000.0

    b_json = _call_sync(get_benchmarks)
    assert len(b_json["model_comparison"]) >= 4
    assert len(b_json["confidence_sweep"]) == 7
    assert len(b_json["error_taxonomy"]) == 6

    i_json = _call_sync(get_logged_inspections, limit=50)
    assert "inspections" in i_json

    test_img_dir = _REPO_ROOT / "data" / "processed" / "images" / "test"
    sample_path = next(
        p for p in sorted(test_img_dir.iterdir())
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    rgb, _ = load_and_preprocess_image(sample_path)
    a_res = _run_analysis_pipeline(
        rgb_img=rgb,
        source_name=sample_path.name,
        road_name="Test Road",
        ward_name="Ward 1",
        conf_threshold=0.35,
        low_thresh=LOW_THRESHOLD,
        high_thresh=HIGH_THRESHOLD,
        apply_privacy_blur=True,
        save_to_db=False,
        include_images=True,
        lat=None,
        lon=None,
    )
    assert a_res.source_name == sample_path.name
    assert a_res.annotated_image_b64.startswith("data:image/jpeg;base64,")
    assert a_res.inference_time_ms <= 3000.0


# ---------------------------------------------------------------------------
# 6. Mock Government Civic Grievance Portal & Automated Upload Tests
# ---------------------------------------------------------------------------

def test_gov_tickets_db_lifecycle(tmp_path):
    from src.database import (
        delete_all_gov_tickets,
        generate_ticket_ref,
        get_gov_ticket,
        init_db,
        list_gov_tickets,
        save_gov_ticket,
        update_gov_ticket_status,
    )

    test_db = tmp_path / "gov_tickets.db"
    init_db(db_path=test_db)

    ref1 = generate_ticket_ref(db_path=test_db)
    assert ref1.startswith("BBMP-RW-")
    saved = save_gov_ticket(
        {
            "ticket_ref": ref1,
            "zone_name": "Mahadevpura Zone",
            "ward_name": "Ward 150 - Bellandur",
            "road_name": "Outer Ring Road",
            "pothole_count": 3,
            "total_area_ratio": 0.09,
            "severity": "High",
            "priority_score": 82.0,
            "urgency_tier": "Immediate Action (< 48 hrs)",
            "estimated_sqm": 1.17,
            "estimated_cost_inr": 1696.0,
            "latitude": 12.9304,
            "longitude": 77.6784,
            "description": "Automated test grievance",
            "pdf_filename": f"{ref1}.pdf",
            "pdf_path": str(tmp_path / f"{ref1}.pdf"),
        },
        db_path=test_db,
    )
    assert saved["ticket_ref"] == ref1
    assert saved["status"] == "SUBMITTED"

    listed = list_gov_tickets(zone_name="Mahadevpura Zone", db_path=test_db)
    assert len(listed) == 1
    assert listed[0]["ticket_ref"] == ref1

    fetched = get_gov_ticket(ref1, db_path=test_db)
    assert fetched is not None
    assert fetched["road_name"] == "Outer Ring Road"

    updated = update_gov_ticket_status(ref1, "CREW_ASSIGNED", db_path=test_db)
    assert updated is not None
    assert updated["status"] == "CREW_ASSIGNED"

    delete_all_gov_tickets(db_path=test_db)
    assert list_gov_tickets(db_path=test_db) == []


def test_gov_portal_api_pdf_upload_and_status():
    import sqlite3
    from pathlib import Path
    from fastapi.testclient import TestClient
    from api import app
    from src.database import DEFAULT_DB_PATH

    client = TestClient(app)

    r_html = client.get("/gov-portal")
    assert r_html.status_code == 200
    assert "Mock Government" in r_html.text

    r_zones = client.get("/api/v1/gov-portal/zones")
    assert r_zones.status_code == 200
    assert "Mahadevpura Zone" in r_zones.json()["zones"]

    fake_pdf = b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog >>\nendobj\ntrailer\n<< /Root 1 0 R >>\n%%EOF\n"
    created_ref = None
    created_pdf_path = None
    try:
        r_post = client.post(
            "/api/v1/gov-portal/tickets",
            data={
                "road_name": "Kundalahalli Gate Test Road",
                "ward_name": "Ward 85 - Doddanekundi",
                "zone_name": "Mahadevpura Zone",
                "pothole_count": "2",
                "total_area_ratio": "0.05",
                "severity": "Medium",
                "priority_score": "48.5",
                "urgency_tier": "Scheduled Maintenance (1-2 Weeks)",
                "estimated_sqm": "0.65",
                "estimated_cost_inr": "943",
                "latitude": "12.961",
                "longitude": "77.715",
            },
            files={"report_pdf": ("test_report.pdf", fake_pdf, "application/pdf")},
        )
        assert r_post.status_code == 201
        tk = r_post.json()
        created_ref = tk["ticket_ref"]
        created_pdf_path = Path(tk["pdf_path"])
        assert created_ref.startswith("BBMP-RW-")
        assert created_pdf_path.exists()

        r_pdf = client.get(tk["pdf_url"])
        assert r_pdf.status_code == 200
        assert r_pdf.headers["content-type"].startswith("application/pdf")
        assert r_pdf.content.startswith(b"%PDF-")

        r_patch = client.patch(
            f"/api/v1/gov-portal/tickets/{created_ref}/status",
            json={"status": "CREW_ASSIGNED"},
        )
        assert r_patch.status_code == 200
        assert r_patch.json()["status"] == "CREW_ASSIGNED"
    finally:
        if created_pdf_path is not None:
            created_pdf_path.unlink(missing_ok=True)
        if created_ref is not None and DEFAULT_DB_PATH.exists():
            with sqlite3.connect(str(DEFAULT_DB_PATH)) as conn:
                conn.execute("DELETE FROM gov_tickets WHERE ticket_ref = ?", (created_ref,))
                conn.commit()


def test_grievance_auto_submit_endpoint():
    import sqlite3
    from pathlib import Path
    from fastapi.testclient import TestClient
    from api import app
    from src.database import DEFAULT_DB_PATH

    client = TestClient(app)
    created_ref = None
    created_pdf_path = None
    created_insp_id = None
    try:
        r_auto = client.post(
            "/api/v1/grievance/auto-submit",
            data={
                "use_sample_demo": "true",
                "road_name": "ITPL Main Rd Auto-Test",
                "ward_name": "Ward 84 - Hagadur",
            },
        )
        assert r_auto.status_code == 200
        payload = r_auto.json()
        analysis = payload["analysis"]
        tk = payload["gov_ticket"]

        assert analysis["pothole_count"] >= 1
        created_insp_id = analysis.get("saved_inspection_id")
        created_ref = tk["ticket_ref"]
        created_pdf_path = Path(tk["pdf_path"])
        assert created_ref.startswith("BBMP-RW-")
        assert tk["zone_name"] == "Mahadevpura Zone"

        r_pdf = client.get(tk["pdf_url"])
        assert r_pdf.status_code == 200
        assert r_pdf.content.startswith(b"%PDF-")
    finally:
        if created_pdf_path is not None:
            created_pdf_path.unlink(missing_ok=True)
        if DEFAULT_DB_PATH.exists():
            with sqlite3.connect(str(DEFAULT_DB_PATH)) as conn:
                if created_ref is not None:
                    conn.execute("DELETE FROM gov_tickets WHERE ticket_ref = ?", (created_ref,))
                if created_insp_id is not None:
                    conn.execute("DELETE FROM inspections WHERE id = ?", (created_insp_id,))
                conn.commit()


def test_upload_report_fallback_when_api_offline(tmp_path):
    from src.database import get_gov_ticket
    from src.gov_portal import upload_report_to_mock_gov_portal

    fake_pdf = b"%PDF-1.4\n%%OfflineFallbackTest\n"
    test_db = tmp_path / "offline_portal.db"
    reports_dir = tmp_path / "portal_pdfs"

    tk = upload_report_to_mock_gov_portal(
        pdf_bytes=fake_pdf,
        road_name="Whitefield Borewell Rd",
        ward_name="Ward 82 - Garudacharpalya",
        pothole_count=4,
        total_area_ratio=0.11,
        severity="High",
        priority_score=89.0,
        urgency_tier="Immediate Action (< 48 hrs)",
        estimated_sqm=1.43,
        estimated_cost_inr=2074.0,
        portal_api_url="http://127.0.0.1:19999/api/v1/gov-portal/tickets",
        timeout_sec=0.5,
        db_path=test_db,
        reports_dir=reports_dir,
    )
    assert tk["upload_channel"] == "local_direct"
    assert tk["zone_name"] == "Mahadevpura Zone"
    assert (reports_dir / tk["pdf_filename"]).read_bytes() == fake_pdf
    assert get_gov_ticket(tk["ticket_ref"], db_path=test_db) is not None
