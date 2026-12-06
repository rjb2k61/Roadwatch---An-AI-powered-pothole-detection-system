"""
Mock Government Civic Grievance Portal Intake & Automated PDF Uploader (`src/gov_portal.py`).

Simulates a civic municipal grievance intake API (modeled after Open311 GeoReport v2 and
BBMP Sahaaya workflows) because live Indian government grievance portals (BBMP Sahaaya 2.0,
CPGRAMS, NHAI Rajmargyatra) do not expose open public REST APIs for third-party uploads.
"""

import json
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.database import DEFAULT_DB_PATH, generate_ticket_ref, save_gov_ticket

BBMP_ZONES: List[str] = [
    "Mahadevpura Zone",
    "East Zone",
    "South Zone",
    "West Zone",
    "Bommanahalli Zone",
    "Yelahanka Zone",
    "Rajarajeshwari Nagar Zone",
    "Dasarahalli Zone",
    "NHAI / National Highway",
]

VALID_TICKET_STATUSES: Tuple[str, ...] = (
    "SUBMITTED",
    "UNDER_REVIEW",
    "CREW_ASSIGNED",
    "RESOLVED",
)

GOV_REPORTS_DIR: Path = Path(__file__).resolve().parent.parent / "data" / "gov_portal_reports"
DEFAULT_MOCK_GOV_API_URL: str = "http://127.0.0.1:8000/api/v1/gov-portal/tickets"


def infer_zone_from_ward(ward_name: str, road_name: str = "") -> str:
    """Map a Bengaluru ward or road name to an administrative municipal zone."""
    text = f"{ward_name} {road_name}".lower()
    if any(k in text for k in ("bellandur", "whitefield", "kundalahalli", "mahadevpura", "marathahalli", "itpl", "outer ring road")):
        return "Mahadevpura Zone"
    if any(k in text for k in ("mg road", "indiranagar", "shantala", "hoysala", "halasuru", "ulsoor", "east")):
        return "East Zone"
    if any(k in text for k in ("jayanagar", "jc road", "sudhamanagar", "pattabhiram", "basavanagudi", "south")):
        return "South Zone"
    if any(k in text for k in ("hebbal", "yelahanka", "byatarayanapura")):
        return "Yelahanka Zone"
    if any(k in text for k in ("bommanahalli", "hsr", "btm", "koramangala")):
        return "Bommanahalli Zone"
    if any(k in text for k in ("rajajinagar", "malleshwaram", "vijayanagar", "west")):
        return "West Zone"
    if any(k in text for k in ("rajarajeshwari", "rr nagar", "kengeri")):
        return "Rajarajeshwari Nagar Zone"
    if any(k in text for k in ("dasarahalli", "peenya", "jalahalli")):
        return "Dasarahalli Zone"
    if any(k in text for k in ("highway", "nh-", "nh ", "nh44", "nh75", "expressway")):
        return "NHAI / National Highway"
    return "East Zone"


def build_open311_payload(
    *,
    zone_name: str,
    ward_name: str,
    road_name: str,
    pothole_count: int,
    total_area_ratio: float,
    severity: str,
    priority_score: float,
    urgency_tier: str,
    estimated_sqm: float,
    estimated_cost_inr: float,
    latitude: Optional[float] = None,
    longitude: Optional[float] = None,
    reporter_name: str = "RoadWatch AI Citizen",
    reporter_contact: str = "",
    description: Optional[str] = None,
) -> Dict[str, Any]:
    """Build a structured Open311 GeoReport v2 style JSON payload for municipal intake."""
    maps_url = (
        f"https://maps.google.com/?q={latitude},{longitude}"
        if latitude is not None and longitude is not None
        else None
    )
    auto_desc = (
        description.strip()
        if description and description.strip()
        else (
            f"Automated RoadWatch AI detection on {road_name} ({ward_name}, {zone_name}): "
            f"{pothole_count} pothole(s) detected, {total_area_ratio * 100:.2f}% affected road area, "
            f"Severity: {severity}, Priority Score: {priority_score:.1f}/100, "
            f"SLA: {urgency_tier}, Est. Repair: {estimated_sqm:.2f} m^2 (INR {estimated_cost_inr:,.0f})."
        )
    )
    return {
        "jurisdiction_id": "bbmp.bengaluru.mock.gov.in",
        "service_code": "ROAD_POTHOLE",
        "service_name": "Road Pothole Repair",
        "zone_name": zone_name,
        "ward_name": ward_name,
        "address_string": f"{road_name}, {ward_name}, Bengaluru",
        "lat": latitude,
        "long": longitude,
        "maps_url": maps_url,
        "pothole_count": int(pothole_count),
        "total_area_ratio": round(float(total_area_ratio), 6),
        "severity": severity,
        "priority_score": round(float(priority_score), 1),
        "urgency_tier": urgency_tier,
        "estimated_sqm": round(float(estimated_sqm), 2),
        "estimated_cost_inr": round(float(estimated_cost_inr), 0),
        "reporter_name": reporter_name,
        "reporter_contact": reporter_contact,
        "description": auto_desc,
    }


def enrich_ticket_urls(ticket: Dict[str, Any]) -> Dict[str, Any]:
    """Attach convenience portal & PDF download URLs onto a stored ticket dict."""
    ref = ticket["ticket_ref"]
    enriched = dict(ticket)
    enriched["pdf_url"] = f"/api/v1/gov-portal/tickets/{ref}/report.pdf"
    enriched["portal_url"] = f"/gov-portal?ticket={ref}"
    return enriched


def persist_gov_ticket_with_pdf(
    *,
    pdf_bytes: bytes,
    road_name: str,
    ward_name: str,
    zone_name: Optional[str] = None,
    pothole_count: int = 0,
    total_area_ratio: float = 0.0,
    severity: str = "Low",
    priority_score: float = 0.0,
    urgency_tier: str = "Preventive Seal & Patch (Monthly Queue)",
    estimated_sqm: float = 0.0,
    estimated_cost_inr: float = 0.0,
    latitude: Optional[float] = None,
    longitude: Optional[float] = None,
    reporter_name: str = "RoadWatch AI Citizen",
    reporter_contact: str = "",
    description: Optional[str] = None,
    inspection_id: Optional[int] = None,
    upload_channel: str = "http_api",
    db_path: Path = DEFAULT_DB_PATH,
    reports_dir: Path = GOV_REPORTS_DIR,
) -> Dict[str, Any]:
    """
    Save an uploaded RoadWatch PDF report to the Mock Government Portal storage directory
    and record the grievance ticket in SQLite.
    """
    if not pdf_bytes:
        raise ValueError("Uploaded PDF report payload cannot be empty.")

    resolved_zone = zone_name.strip() if zone_name and zone_name.strip() else infer_zone_from_ward(ward_name, road_name)
    ticket_ref = generate_ticket_ref(db_path=db_path)

    reports_dir.mkdir(parents=True, exist_ok=True)
    pdf_filename = f"{ticket_ref}.pdf"
    pdf_file_path = (reports_dir / pdf_filename).resolve()
    pdf_file_path.write_bytes(pdf_bytes)

    open311_payload = build_open311_payload(
        zone_name=resolved_zone,
        ward_name=ward_name,
        road_name=road_name,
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
    )

    stored = save_gov_ticket(
        {
            "ticket_ref": ticket_ref,
            "inspection_id": inspection_id,
            "zone_name": resolved_zone,
            "ward_name": ward_name,
            "road_name": road_name,
            "pothole_count": int(pothole_count),
            "total_area_ratio": float(total_area_ratio),
            "severity": severity,
            "priority_score": float(priority_score),
            "urgency_tier": urgency_tier,
            "estimated_sqm": float(estimated_sqm),
            "estimated_cost_inr": float(estimated_cost_inr),
            "latitude": latitude,
            "longitude": longitude,
            "reporter_name": reporter_name,
            "reporter_contact": reporter_contact,
            "description": open311_payload["description"],
            "status": "SUBMITTED",
            "pdf_filename": pdf_filename,
            "pdf_path": str(pdf_file_path),
            "upload_channel": upload_channel,
            "open311_payload_json": json.dumps(open311_payload),
        },
        db_path=db_path,
    )
    return enrich_ticket_urls(stored)


def _encode_multipart_formdata(
    fields: Dict[str, Any],
    file_field: str,
    filename: str,
    file_bytes: bytes,
    content_type: str = "application/pdf",
) -> Tuple[bytes, str]:
    """Encode multipart/form-data body using Python stdlib only."""
    boundary = f"----RoadWatchBoundary{uuid.uuid4().hex}"
    chunks: List[bytes] = []

    for key, val in fields.items():
        if val is None:
            continue
        chunks.append(f"--{boundary}\r\n".encode("utf-8"))
        chunks.append(f'Content-Disposition: form-data; name="{key}"\r\n\r\n'.encode("utf-8"))
        chunks.append(f"{val}\r\n".encode("utf-8"))

    chunks.append(f"--{boundary}\r\n".encode("utf-8"))
    chunks.append(
        f'Content-Disposition: form-data; name="{file_field}"; filename="{filename}"\r\n'.encode("utf-8")
    )
    chunks.append(f"Content-Type: {content_type}\r\n\r\n".encode("utf-8"))
    chunks.append(file_bytes)
    chunks.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))

    body = b"".join(chunks)
    header_ct = f"multipart/form-data; boundary={boundary}"
    return body, header_ct


def upload_report_to_mock_gov_portal(
    *,
    pdf_bytes: bytes,
    road_name: str,
    ward_name: str,
    zone_name: Optional[str] = None,
    pothole_count: int = 0,
    total_area_ratio: float = 0.0,
    severity: str = "Low",
    priority_score: float = 0.0,
    urgency_tier: str = "Preventive Seal & Patch (Monthly Queue)",
    estimated_sqm: float = 0.0,
    estimated_cost_inr: float = 0.0,
    latitude: Optional[float] = None,
    longitude: Optional[float] = None,
    reporter_name: str = "RoadWatch AI Citizen",
    reporter_contact: str = "",
    description: Optional[str] = None,
    inspection_id: Optional[int] = None,
    portal_api_url: str = DEFAULT_MOCK_GOV_API_URL,
    timeout_sec: float = 4.0,
    db_path: Path = DEFAULT_DB_PATH,
    reports_dir: Path = GOV_REPORTS_DIR,
) -> Dict[str, Any]:
    """
    Upload a generated PDF report directly to the Mock Government Portal HTTP endpoint.

    If the standalone FastAPI portal server is unreachable (e.g., running Streamlit standalone
    during a viva), falls back gracefully to writing into the shared SQLite gov_tickets ledger
    and portal reports folder (`upload_channel='local_direct'`).
    """
    resolved_zone = zone_name.strip() if zone_name and zone_name.strip() else infer_zone_from_ward(ward_name, road_name)
    fields: Dict[str, Any] = {
        "road_name": road_name,
        "ward_name": ward_name,
        "zone_name": resolved_zone,
        "pothole_count": int(pothole_count),
        "total_area_ratio": float(total_area_ratio),
        "severity": severity,
        "priority_score": float(priority_score),
        "urgency_tier": urgency_tier,
        "estimated_sqm": float(estimated_sqm),
        "estimated_cost_inr": float(estimated_cost_inr),
        "reporter_name": reporter_name,
        "reporter_contact": reporter_contact,
    }
    if latitude is not None:
        fields["latitude"] = latitude
    if longitude is not None:
        fields["longitude"] = longitude
    if description:
        fields["description"] = description
    if inspection_id is not None:
        fields["inspection_id"] = inspection_id

    body, content_type = _encode_multipart_formdata(
        fields=fields,
        file_field="report_pdf",
        filename="roadwatch_report.pdf",
        file_bytes=pdf_bytes,
    )
    req = urllib.request.Request(
        portal_api_url,
        data=body,
        headers={"Content-Type": content_type},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            if 200 <= resp.status < 300:
                payload = json.loads(resp.read().decode("utf-8"))
                return enrich_ticket_urls(payload)
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError):
        pass

    return persist_gov_ticket_with_pdf(
        pdf_bytes=pdf_bytes,
        road_name=road_name,
        ward_name=ward_name,
        zone_name=resolved_zone,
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
        upload_channel="local_direct",
        db_path=db_path,
        reports_dir=reports_dir,
    )
