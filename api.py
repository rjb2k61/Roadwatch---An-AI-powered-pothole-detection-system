"""
FastAPI REST API Backend & Evadus-Styled Web Portal for RoadWatch (`api.py`).

Exposes:
- `GET  /`: Evadus-inspired cyberpunk terminal web interface (`static/index.html`)
- `GET  /docs`: Interactive Swagger UI
- `GET  /api/v1/health`: Health check and active ML model backend info
- `POST /api/v1/analyze`: Upload a road image, run two-stage ML inference, optional privacy redaction,
  and optionally return base64 annotated + Grad-CAM images and log to SQLite
- `POST /api/v1/sample-demo`: Run 1-click synthetic road sample inspection
- `GET  /api/v1/inspections`: List logged road inspections sorted by priority score
- `GET  /api/v1/benchmarks`: Return Section 8 evaluation tables & error taxonomy
- `POST /api/v1/inspections/seed`: Seed sample municipal road inspections
- `DELETE /api/v1/inspections`: Clear inspection history
"""

import base64
import io
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from fastapi import Cookie, Depends, FastAPI, File, Form, Header, HTTPException, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel

from src.auth import (
    SESSION_COOKIE_NAME,
    SESSION_TTL_DAYS,
    extract_token_from_request,
    get_current_user,
    get_optional_user,
    hash_password,
    issue_user_session,
    normalize_email,
    revoke_user_session,
    validate_registration_input,
    verify_password,
)
from src.database import (
    create_user,
    delete_all_inspections,
    delete_user_detection,
    get_gov_ticket,
    get_user_by_email,
    get_user_detection,
    get_user_detection_image_path,
    get_user_detection_stats,
    get_user_profile,
    init_db,
    list_gov_tickets,
    list_inspections,
    list_user_detections,
    save_inspection,
    save_user_detection,
    seed_demo_inspections_if_empty,
    update_gov_ticket_status,
)
from src.evaluation_data import (
    get_confidence_threshold_sweep_df,
    get_error_analysis_taxonomy,
    get_model_comparison_df,
)
from src.gov_portal import (
    BBMP_ZONES,
    VALID_TICKET_STATUSES,
    enrich_ticket_urls,
    infer_zone_from_ward,
    persist_gov_ticket_with_pdf,
)
from src.infer import get_model_service
from src.preprocess import extract_gps_exif, load_and_preprocess_image, validate_file
from src.privacy import redact_privacy_regions
from src.report import generate_pdf_report
from src.severity import HIGH_THRESHOLD, LOW_THRESHOLD, evaluate_severity
from src.urgency import estimate_repair_area_and_cost, get_urgency_tier


STATIC_DIR = Path(__file__).parent / "static"

@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    seed_demo_inspections_if_empty()
    yield


app = FastAPI(
    title="RoadWatch API — Deep Learning Pothole Detection & Severity Engine",
    description=(
        "REST API for **RoadWatch** (VTU 1BCP308 Community/Societal Project). "
        "Provides Stage A MobileNetV2 classification + Grad-CAM, Stage B YOLOv8 detection, "
        "Stage C severity & repair priority scoring, privacy redaction, and municipal SQLite logging."
    ),
    version="1.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class DetectionItemResponse(BaseModel):
    id: int
    bbox: List[float]
    confidence: float
    area_px: float
    area_ratio: float
    severity: str


class AnalyzeResponse(BaseModel):
    source_name: str
    road_name: str
    ward_name: str
    image_width: int
    image_height: int
    pothole_count: int
    total_area_ratio: float
    overall_severity: str
    priority_score: float
    urgency_tier: str
    recommended_action: str
    estimated_damaged_sqm: float
    estimated_cost_inr: float
    classifier_label: str
    classifier_pothole_prob: float
    inference_time_ms: float
    backend_used: str
    faces_blurred: int
    plates_blurred: int
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    saved_inspection_id: Optional[int] = None
    saved_history_id: Optional[int] = None
    annotated_image_b64: Optional[str] = None
    gradcam_image_b64: Optional[str] = None
    original_image_b64: Optional[str] = None
    detections: List[DetectionItemResponse]


def _encode_rgb_jpeg_bytes(rgb: np.ndarray) -> bytes:
    """Encode an RGB uint8 numpy image as JPEG bytes."""
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=88)
    return buf.getvalue()


def _encode_rgb_b64(rgb: np.ndarray) -> str:
    """Encode an RGB uint8 numpy image as a data-URI JPEG string."""
    b64 = base64.b64encode(_encode_rgb_jpeg_bytes(rgb)).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _decode_b64_rgb(data_uri: Optional[str]) -> Optional[np.ndarray]:
    """Decode a base64 or data-URI JPEG/PNG image back into an RGB numpy array."""
    if not data_uri:
        return None
    try:
        raw_b64 = data_uri.split(",", 1)[1] if "," in data_uri else data_uri
        raw_bytes = base64.b64decode(raw_b64)
        return np.array(Image.open(io.BytesIO(raw_bytes)).convert("RGB"))
    except Exception:
        return None


def _build_synthetic_road() -> np.ndarray:
    """Generate a realistic synthetic paved road image with 3 simulated potholes."""
    h, w = 600, 900
    rng = np.random.default_rng(42)

    img = np.zeros((h, w, 3), dtype=np.uint8)
    horizon = int(h * 0.22)
    img[:horizon, :] = (185, 205, 225)

    asphalt_base = np.full((h - horizon, w, 3), 115, dtype=np.int16)
    grain = rng.integers(-12, 13, size=(h - horizon, w, 1), dtype=np.int16)
    img[horizon:, :] = np.clip(asphalt_base + grain, 70, 160).astype(np.uint8)

    cv2.line(img, (80, h - 10), (340, horizon + 20), (220, 220, 220), 5)
    cv2.line(img, (w - 80, h - 10), (w - 340, horizon + 20), (220, 220, 220), 5)

    potholes = [
        ((380, 390), (85, 42), 12),
        ((570, 470), (65, 34), -8),
        ((310, 260), (42, 22), 5),
    ]
    for center, axes, angle in potholes:
        cv2.ellipse(img, center, (axes[0] + 6, axes[1] + 5), angle, 0, 360, (68, 68, 70), -1)
        cv2.ellipse(img, center, axes, angle, 0, 360, (24, 24, 26), -1)
        cv2.ellipse(
            img,
            (center[0] - 8, center[1] - 4),
            (int(axes[0] * 0.65), int(axes[1] * 0.6)),
            angle,
            0,
            360,
            (15, 15, 18),
            -1,
        )
    return img


def _run_analysis_pipeline(
    rgb_img: np.ndarray,
    source_name: str,
    road_name: str,
    ward_name: str,
    conf_threshold: float,
    low_thresh: float,
    high_thresh: float,
    apply_privacy_blur: bool,
    save_to_db: bool,
    include_images: bool,
    lat: Optional[float],
    lon: Optional[float],
    current_user: Optional[Dict[str, Any]] = None,
) -> AnalyzeResponse:
    """Shared execution path for uploaded road images and synthetic demo runs."""
    faces_blurred, plates_blurred = 0, 0
    if apply_privacy_blur:
        rgb_img, faces_blurred, plates_blurred = redact_privacy_regions(rgb_img)

    service = get_model_service()
    res = service.predict(
        rgb_img,
        conf_threshold=conf_threshold,
        low_thresh=low_thresh,
        high_thresh=high_thresh,
    )
    summary = res.severity_summary
    tier_label, rec_action, _ = get_urgency_tier(
        summary.overall_severity, summary.priority_score
    )
    est_sqm, est_cost = estimate_repair_area_and_cost(summary.total_area_ratio)

    saved_id: Optional[int] = None
    if save_to_db:
        saved_id = save_inspection(
            summary=summary,
            source_name=source_name,
            road_name=road_name,
            ward_name=ward_name,
            classifier_prob=res.classifier_pothole_prob,
            inference_time_ms=res.inference_time_ms,
            latitude=lat,
            longitude=lon,
        )

    saved_history_id: Optional[int] = None
    if current_user is not None and summary.pothole_count > 0:
        history_rec = save_user_detection(
            user_id=current_user["id"],
            summary=summary,
            source_name=source_name,
            road_name=road_name,
            ward_name=ward_name,
            latitude=lat,
            longitude=lon,
            image_bytes=_encode_rgb_jpeg_bytes(res.annotated_rgb),
        )
        saved_history_id = history_rec["id"]

    return AnalyzeResponse(
        source_name=source_name,
        road_name=road_name,
        ward_name=ward_name,
        image_width=summary.image_width,
        image_height=summary.image_height,
        pothole_count=summary.pothole_count,
        total_area_ratio=summary.total_area_ratio,
        overall_severity=summary.overall_severity,
        priority_score=summary.priority_score,
        urgency_tier=tier_label,
        recommended_action=rec_action,
        estimated_damaged_sqm=est_sqm,
        estimated_cost_inr=est_cost,
        classifier_label=res.classifier_label,
        classifier_pothole_prob=res.classifier_pothole_prob,
        inference_time_ms=res.inference_time_ms,
        backend_used=res.backend_used,
        faces_blurred=faces_blurred,
        plates_blurred=plates_blurred,
        latitude=lat,
        longitude=lon,
        saved_inspection_id=saved_id,
        saved_history_id=saved_history_id,
        original_image_b64=_encode_rgb_b64(rgb_img) if include_images else None,
        annotated_image_b64=_encode_rgb_b64(res.annotated_rgb) if include_images else None,
        gradcam_image_b64=_encode_rgb_b64(res.gradcam_overlay_rgb) if include_images else None,
        detections=[
            DetectionItemResponse(
                id=d.id,
                bbox=list(d.bbox),
                confidence=d.confidence,
                area_px=d.area_px,
                area_ratio=d.area_ratio,
                severity=d.severity,
            )
            for d in summary.detections
        ],
    )


@app.get("/", include_in_schema=False)
async def serve_web_portal():
    """Serve the Evadus-styled RoadWatch web UI."""
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        return JSONResponse({"message": "RoadWatch API active. Visit /docs for Swagger UI."})
    return HTMLResponse(index_file.read_text(encoding="utf-8"))


@app.get("/api/v1/health")
async def health_check() -> Dict[str, Any]:
    """Return service status and active ML backend details."""
    service = get_model_service()
    return {
        "status": "ok",
        "service": "RoadWatch API",
        "version": "1.1.0",
        "active_detector_backend": service.backend_name,
        "yolo_weights_loaded": service.yolo_model is not None,
        "classifier_weights_loaded": service.classifier_model is not None,
    }


@app.post("/api/v1/analyze", response_model=AnalyzeResponse)
async def analyze_road_image(
    file: UploadFile = File(...),
    conf_threshold: float = Form(0.35),
    low_thresh: float = Form(LOW_THRESHOLD),
    high_thresh: float = Form(HIGH_THRESHOLD),
    apply_privacy_blur: bool = Form(True),
    save_to_db: bool = Form(True),
    include_images: bool = Form(False),
    road_name: str = Form("Unspecified Road"),
    ward_name: str = Form("General Ward"),
    manual_lat: Optional[float] = Form(None),
    manual_lon: Optional[float] = Form(None),
    current_user: Optional[Dict[str, Any]] = Depends(get_optional_user),
) -> AnalyzeResponse:
    """
    Upload a road image, run pothole detection & severity analysis, and optionally
    persist the record to the municipal SQLite database.
    """
    raw_bytes = await file.read()
    filename = file.filename or "uploaded_image.jpg"

    is_valid, msg = validate_file(filename, len(raw_bytes), allow_video=False)
    if not is_valid:
        raise HTTPException(status_code=400, detail=msg)

    rgb_img, _ = load_and_preprocess_image(raw_bytes)
    gps = extract_gps_exif(raw_bytes)
    lat = gps["latitude"] if gps else manual_lat
    lon = gps["longitude"] if gps else manual_lon

    return _run_analysis_pipeline(
        rgb_img=rgb_img,
        source_name=filename,
        road_name=road_name,
        ward_name=ward_name,
        conf_threshold=conf_threshold,
        low_thresh=low_thresh,
        high_thresh=high_thresh,
        apply_privacy_blur=apply_privacy_blur,
        save_to_db=save_to_db,
        include_images=include_images,
        lat=lat,
        lon=lon,
        current_user=current_user,
    )


@app.post("/api/v1/sample-demo", response_model=AnalyzeResponse)
async def run_sample_demo(
    conf_threshold: float = Form(0.35),
    apply_privacy_blur: bool = Form(True),
    save_to_db: bool = Form(False),
    road_name: str = Form("MG Road Eastbound (Demo)"),
    ward_name: str = Form("Ward 111 - Shantala Nagar"),
    current_user: Optional[Dict[str, Any]] = Depends(get_optional_user),
) -> AnalyzeResponse:
    """Run a 1-click synthetic road inspection demo with base64 visual outputs."""
    rgb_img = _build_synthetic_road()
    return _run_analysis_pipeline(
        rgb_img=rgb_img,
        source_name="sample_road_demo.jpg",
        road_name=road_name,
        ward_name=ward_name,
        conf_threshold=conf_threshold,
        low_thresh=LOW_THRESHOLD,
        high_thresh=HIGH_THRESHOLD,
        apply_privacy_blur=apply_privacy_blur,
        save_to_db=save_to_db,
        include_images=True,
        lat=12.9716,
        lon=77.5946,
        current_user=current_user,
    )


@app.get("/api/v1/benchmarks")
async def get_benchmarks() -> Dict[str, Any]:
    """Return Section 8 evaluation comparison tables and error analysis taxonomy."""
    return {
        "model_comparison": get_model_comparison_df().to_dict(orient="records"),
        "confidence_sweep": get_confidence_threshold_sweep_df().to_dict(orient="records"),
        "error_taxonomy": get_error_analysis_taxonomy(),
    }


@app.get("/api/v1/inspections")
async def get_logged_inspections(limit: int = 100) -> Dict[str, Any]:
    """Retrieve logged municipal road inspections ordered by priority score descending."""
    records = list_inspections(limit=limit)
    return {"count": len(records), "inspections": records}


@app.post("/api/v1/inspections/seed")
async def seed_inspections() -> Dict[str, Any]:
    """Seed realistic sample road segment inspections if database is empty."""
    added = seed_demo_inspections_if_empty()
    return {"seeded": added, "total": len(list_inspections())}


@app.delete("/api/v1/inspections")
async def clear_inspections() -> Dict[str, str]:
    """Delete all logged road inspections."""
    delete_all_inspections()
    return {"status": "cleared"}


# ===========================================================================
# MOCK GOVERNMENT CIVIC GRIEVANCE PORTAL & AUTOMATED REPORT UPLOAD ENDPOINTS
# ===========================================================================


class TicketStatusUpdateRequest(BaseModel):
    status: str


class SubmitResultRequest(BaseModel):
    source_name: str = "uploaded_image.jpg"
    road_name: str = "Unspecified Road"
    ward_name: str = "General Ward"
    zone_name: Optional[str] = None
    image_width: int = 900
    image_height: int = 600
    classifier_pothole_prob: float = 0.0
    inference_time_ms: float = 0.0
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    saved_inspection_id: Optional[int] = None
    reporter_name: str = "RoadWatch AI Citizen"
    reporter_contact: str = ""
    description: Optional[str] = None
    low_thresh: float = LOW_THRESHOLD
    high_thresh: float = HIGH_THRESHOLD
    annotated_image_b64: Optional[str] = None
    gradcam_image_b64: Optional[str] = None
    detections: List[DetectionItemResponse] = []


@app.get("/gov-portal", include_in_schema=False)
async def serve_mock_gov_portal():
    """Serve the simulated BBMP / Municipal Civic Grievance Intake Web Portal."""
    portal_file = STATIC_DIR / "gov_portal.html"
    if not portal_file.exists():
        raise HTTPException(status_code=404, detail="Mock Government Portal UI not found.")
    return HTMLResponse(portal_file.read_text(encoding="utf-8"))


@app.get("/api/v1/gov-portal/zones")
async def get_gov_portal_zones() -> Dict[str, Any]:
    """Return supported municipal zones and grievance workflow statuses."""
    return {
        "zones": BBMP_ZONES,
        "statuses": list(VALID_TICKET_STATUSES),
    }


@app.post("/api/v1/gov-portal/tickets", status_code=201)
async def receive_gov_portal_ticket(
    report_pdf: UploadFile = File(...),
    road_name: str = Form(...),
    ward_name: str = Form(...),
    zone_name: str = Form("East Zone"),
    pothole_count: int = Form(0),
    total_area_ratio: float = Form(0.0),
    severity: str = Form("Low"),
    priority_score: float = Form(0.0),
    urgency_tier: str = Form("Preventive Seal & Patch (Monthly Queue)"),
    estimated_sqm: float = Form(0.0),
    estimated_cost_inr: float = Form(0.0),
    latitude: Optional[float] = Form(None),
    longitude: Optional[float] = Form(None),
    reporter_name: str = Form("RoadWatch AI Citizen"),
    reporter_contact: str = Form(""),
    description: str = Form(""),
    inspection_id: Optional[int] = Form(None),
) -> Dict[str, Any]:
    """Mock government HTTP intake gateway accepting multipart PDF grievance reports."""
    pdf_bytes = await report_pdf.read()
    if not pdf_bytes:
        raise HTTPException(status_code=400, detail="Uploaded report_pdf file is empty.")

    return persist_gov_ticket_with_pdf(
        pdf_bytes=pdf_bytes,
        road_name=road_name,
        ward_name=ward_name,
        zone_name=zone_name,
        pothole_count=pothole_count,
        total_area_ratio=total_area_ratio,
        severity=severity,
        priority_score=priority_score,
        urgency_tier=urgency_tier,
        estimated_sqm=estimated_sqm,
        estimated_cost_inr=estimated_cost_inr,
        latitude=latitude,
        longitude=longitude,
        reporter_name=reporter_name,
        reporter_contact=reporter_contact,
        description=description,
        inspection_id=inspection_id,
        upload_channel="http_api",
    )


@app.get("/api/v1/gov-portal/tickets")
async def get_gov_portal_tickets(
    limit: int = 100,
    status: Optional[str] = None,
    zone: Optional[str] = None,
) -> Dict[str, Any]:
    """List submitted civic grievance tickets with summary KPI counts."""
    tickets = [
        enrich_ticket_urls(t)
        for t in list_gov_tickets(limit=limit, status=status or None, zone_name=zone or None)
    ]
    all_rows = list_gov_tickets(limit=500)
    summary = {
        "total": len(all_rows),
        "high_severity": sum(1 for r in all_rows if r["severity"] == "High"),
        "active": sum(1 for r in all_rows if r["status"] in ("SUBMITTED", "UNDER_REVIEW", "CREW_ASSIGNED")),
        "resolved": sum(1 for r in all_rows if r["status"] == "RESOLVED"),
    }
    return {"count": len(tickets), "summary": summary, "tickets": tickets}


@app.get("/api/v1/gov-portal/tickets/{ticket_ref}/report.pdf")
async def download_gov_ticket_pdf(ticket_ref: str):
    """Serve the PDF inspection report uploaded for a specific mock government ticket."""
    ticket = get_gov_ticket(ticket_ref)
    if not ticket:
        raise HTTPException(status_code=404, detail=f"Ticket '{ticket_ref}' not found.")
    pdf_path = Path(ticket["pdf_path"])
    if not pdf_path.exists():
        raise HTTPException(status_code=404, detail=f"Stored PDF report missing for ticket '{ticket_ref}'.")
    return FileResponse(
        path=str(pdf_path),
        media_type="application/pdf",
        filename=f"{ticket_ref}.pdf",
        headers={"Content-Disposition": f'inline; filename="{ticket_ref}.pdf"'},
    )


@app.patch("/api/v1/gov-portal/tickets/{ticket_ref}/status")
async def patch_gov_ticket_status(ticket_ref: str, body: TicketStatusUpdateRequest) -> Dict[str, Any]:
    """Update a submitted grievance ticket's status on the mock municipal officer desk."""
    next_status = body.status.strip().upper()
    if next_status not in VALID_TICKET_STATUSES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid status '{body.status}'. Must be one of {list(VALID_TICKET_STATUSES)}.",
        )
    updated = update_gov_ticket_status(ticket_ref, next_status)
    if not updated:
        raise HTTPException(status_code=404, detail=f"Ticket '{ticket_ref}' not found.")
    return enrich_ticket_urls(updated)


@app.post("/api/v1/grievance/submit-result")
async def submit_inspection_result_to_gov(payload: SubmitResultRequest) -> Dict[str, Any]:
    """
    Generate an official RoadWatch PDF report from an existing inspection response and
    upload it directly into the Mock Government Civic Grievance Portal.
    """
    summary = evaluate_severity(
        boxes=[tuple(d.bbox) for d in payload.detections],
        confidences=[d.confidence for d in payload.detections],
        image_width=max(1, payload.image_width),
        image_height=max(1, payload.image_height),
        low_thresh=payload.low_thresh,
        high_thresh=payload.high_thresh,
    )
    tier_label, _, _ = get_urgency_tier(summary.overall_severity, summary.priority_score)
    est_sqm, est_cost = estimate_repair_area_and_cost(summary.total_area_ratio)
    gps_coords = (
        {"latitude": payload.latitude, "longitude": payload.longitude}
        if payload.latitude is not None and payload.longitude is not None
        else None
    )

    pdf_bytes = generate_pdf_report(
        summary=summary,
        source_name=payload.source_name,
        road_name=payload.road_name,
        ward_name=payload.ward_name,
        classifier_prob=payload.classifier_pothole_prob,
        inference_time_ms=payload.inference_time_ms,
        gps_coords=gps_coords,
        annotated_rgb=_decode_b64_rgb(payload.annotated_image_b64),
        gradcam_rgb=_decode_b64_rgb(payload.gradcam_image_b64),
    )

    zone = payload.zone_name or infer_zone_from_ward(payload.ward_name, payload.road_name)
    ticket = persist_gov_ticket_with_pdf(
        pdf_bytes=pdf_bytes,
        road_name=payload.road_name,
        ward_name=payload.ward_name,
        zone_name=zone,
        pothole_count=summary.pothole_count,
        total_area_ratio=summary.total_area_ratio,
        severity=summary.overall_severity,
        priority_score=summary.priority_score,
        urgency_tier=tier_label,
        estimated_sqm=est_sqm,
        estimated_cost_inr=est_cost,
        latitude=payload.latitude,
        longitude=payload.longitude,
        reporter_name=payload.reporter_name,
        reporter_contact=payload.reporter_contact,
        description=payload.description,
        inspection_id=payload.saved_inspection_id,
        upload_channel="http_api",
    )
    return {"gov_ticket": ticket}


@app.post("/api/v1/grievance/auto-submit")
async def auto_analyze_and_submit_to_gov(
    file: Optional[UploadFile] = File(None),
    use_sample_demo: bool = Form(False),
    conf_threshold: float = Form(0.35),
    apply_privacy_blur: bool = Form(True),
    road_name: str = Form("MG Road Eastbound"),
    ward_name: str = Form("Ward 111 - Shantala Nagar"),
    zone_name: Optional[str] = Form(None),
    reporter_name: str = Form("RoadWatch AI Citizen"),
    reporter_contact: str = Form(""),
    manual_lat: Optional[float] = Form(None),
    manual_lon: Optional[float] = Form(None),
    current_user: Optional[Dict[str, Any]] = Depends(get_optional_user),
) -> Dict[str, Any]:
    """
    One-shot pipeline: inspect uploaded road photo (or synthetic demo), generate
    official PDF report with visuals, and directly submit grievance to the Mock Gov Portal.
    """
    if file is not None:
        raw_bytes = await file.read()
        source_name = file.filename or "uploaded_image.jpg"
        is_valid, msg = validate_file(source_name, len(raw_bytes), allow_video=False)
        if not is_valid:
            raise HTTPException(status_code=400, detail=msg)
        rgb_img, _ = load_and_preprocess_image(raw_bytes)
        gps = extract_gps_exif(raw_bytes)
        lat = gps["latitude"] if gps else manual_lat
        lon = gps["longitude"] if gps else manual_lon
    elif use_sample_demo:
        rgb_img = _build_synthetic_road()
        source_name = "sample_road_demo.jpg"
        lat = manual_lat if manual_lat is not None else 12.9716
        lon = manual_lon if manual_lon is not None else 77.5946
    else:
        raise HTTPException(status_code=400, detail="Provide an image 'file' or set use_sample_demo=true.")

    analysis = _run_analysis_pipeline(
        rgb_img=rgb_img,
        source_name=source_name,
        road_name=road_name,
        ward_name=ward_name,
        conf_threshold=conf_threshold,
        low_thresh=LOW_THRESHOLD,
        high_thresh=HIGH_THRESHOLD,
        apply_privacy_blur=apply_privacy_blur,
        save_to_db=True,
        include_images=True,
        lat=lat,
        lon=lon,
        current_user=current_user,
    )

    submit_payload = SubmitResultRequest(
        source_name=analysis.source_name,
        road_name=analysis.road_name,
        ward_name=analysis.ward_name,
        zone_name=zone_name,
        image_width=analysis.image_width,
        image_height=analysis.image_height,
        classifier_pothole_prob=analysis.classifier_pothole_prob,
        inference_time_ms=analysis.inference_time_ms,
        latitude=analysis.latitude,
        longitude=analysis.longitude,
        saved_inspection_id=analysis.saved_inspection_id,
        reporter_name=reporter_name,
        reporter_contact=reporter_contact,
        annotated_image_b64=analysis.annotated_image_b64,
        gradcam_image_b64=analysis.gradcam_image_b64,
        detections=analysis.detections,
    )
    gov_res = await submit_inspection_result_to_gov(submit_payload)
    return {
        "analysis": analysis.model_dump(),
        "gov_ticket": gov_res["gov_ticket"],
    }


# ===========================================================================
# USER AUTHENTICATION, PROFILE & USER-SPECIFIC DETECTION HISTORY ENDPOINTS
# ===========================================================================


class RegisterRequest(BaseModel):
    name: str
    email: str
    password: str


class LoginRequest(BaseModel):
    email: str
    password: str


def _set_session_cookie(response: Response, token: str) -> None:
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        httponly=True,
        samesite="lax",
        max_age=SESSION_TTL_DAYS * 86400,
        path="/",
    )


@app.post("/api/v1/auth/register", status_code=201)
async def register_user(payload: RegisterRequest, response: Response) -> Dict[str, Any]:
    """Register a new user account with salted PBKDF2 password hashing and persistent session."""
    is_valid, err_msg = validate_registration_input(
        payload.name, payload.email, payload.password
    )
    if not is_valid:
        raise HTTPException(status_code=400, detail=err_msg)

    clean_email = normalize_email(payload.email)
    if get_user_by_email(clean_email):
        raise HTTPException(
            status_code=409,
            detail="An account with this email address already exists.",
        )

    pw_hash = hash_password(payload.password)
    user = create_user(
        name=payload.name.strip(),
        email=clean_email,
        password_hash=pw_hash,
    )
    token = issue_user_session(user["id"])
    _set_session_cookie(response, token)
    profile = get_user_profile(user["id"]) or user
    return {"user": profile, "token": token}


@app.post("/api/v1/auth/login")
async def login_user(payload: LoginRequest, response: Response) -> Dict[str, Any]:
    """Authenticate an existing user and issue a persistent session token."""
    clean_email = normalize_email(payload.email)
    if not clean_email or not payload.password:
        raise HTTPException(
            status_code=400,
            detail="Email and password are required.",
        )

    user_row = get_user_by_email(clean_email)
    if not user_row or not verify_password(payload.password, user_row["password_hash"]):
        raise HTTPException(
            status_code=401,
            detail="Invalid email or password.",
        )

    token = issue_user_session(user_row["id"])
    _set_session_cookie(response, token)
    profile = get_user_profile(user_row["id"])
    return {"user": profile, "token": token}


@app.post("/api/v1/auth/logout")
async def logout_user(
    response: Response,
    authorization: Optional[str] = Header(default=None),
    roadwatch_session: Optional[str] = Cookie(default=None),
) -> Dict[str, str]:
    """Revoke the current session token and clear the session cookie."""
    token = extract_token_from_request(authorization, roadwatch_session)
    revoke_user_session(token)
    response.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
    return {"status": "logged_out"}


@app.get("/api/v1/auth/me")
async def get_authenticated_profile(
    current_user: Dict[str, Any] = Depends(get_current_user),
) -> Dict[str, Any]:
    """Return the authenticated user's profile and detection totals."""
    profile = get_user_profile(current_user["id"])
    if not profile:
        raise HTTPException(status_code=404, detail="User profile not found.")
    return {"user": profile}


@app.get("/api/v1/history")
async def get_my_detection_history(
    search: Optional[str] = None,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    limit: int = 100,
    offset: int = 0,
    current_user: Dict[str, Any] = Depends(get_current_user),
) -> Dict[str, Any]:
    """Return detection history strictly scoped to the authenticated user."""
    records = list_user_detections(
        user_id=current_user["id"],
        search=search,
        date_from=date_from,
        date_to=date_to,
        limit=max(1, min(limit, 500)),
        offset=max(0, offset),
    )
    stats = get_user_detection_stats(current_user["id"])
    return {
        "count": len(records),
        "stats": stats,
        "detections": records,
    }


@app.get("/api/v1/history/{detection_id}")
async def get_my_detection_detail(
    detection_id: int,
    current_user: Dict[str, Any] = Depends(get_current_user),
) -> Dict[str, Any]:
    """Return a single detection record ONLY if owned by the authenticated user."""
    record = get_user_detection(detection_id, current_user["id"])
    if not record:
        raise HTTPException(status_code=404, detail="Detection record not found.")
    return {"detection": record}


@app.get("/api/v1/history/{detection_id}/image")
async def get_my_detection_image(
    detection_id: int,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    """Serve the stored pothole image ONLY if owned by the authenticated user."""
    img_path = get_user_detection_image_path(detection_id, current_user["id"])
    if not img_path:
        raise HTTPException(status_code=404, detail="Detection image not found.")
    return FileResponse(path=str(img_path), media_type="image/jpeg")


@app.delete("/api/v1/history/{detection_id}")
async def delete_my_detection_record(
    detection_id: int,
    current_user: Dict[str, Any] = Depends(get_current_user),
) -> Dict[str, Any]:
    """Delete a detection record ONLY if owned by the authenticated user."""
    deleted = delete_user_detection(detection_id, current_user["id"])
    if not deleted:
        raise HTTPException(status_code=404, detail="Detection record not found.")
    return {"status": "deleted", "id": detection_id}
