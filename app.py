"""
RoadWatch: Pothole Detection from Road Images using Deep Learning
Full-Stack Streamlit Web Application (`app.py`)
Course: Community / Societal Project (1BCP308), VTU, Semester 3
"""

import io
from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from src.auth import (
    hash_password,
    issue_user_session,
    normalize_email,
    resolve_user_from_token,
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
    get_user_detection_image_path,
    get_user_profile,
    init_db,
    inspections_to_dataframe,
    list_gov_tickets,
    list_inspections,
    list_user_detections,
    save_inspection,
    save_user_detection,
    seed_demo_inspections_if_empty,
    update_gov_ticket_status,
)
from src.gov_portal import (
    BBMP_ZONES,
    VALID_TICKET_STATUSES,
    infer_zone_from_ward,
    upload_report_to_mock_gov_portal,
)
from src.evaluation_data import (
    get_confidence_threshold_sweep_df,
    get_error_analysis_examples,
    get_error_analysis_taxonomy,
    get_model_comparison_df,
)
from src.infer import get_model_service
from src.preprocess import (
    extract_gps_exif,
    load_and_preprocess_image,
    sample_video_frames,
    validate_file,
)
from src.privacy import redact_privacy_regions
from src.report import (
    build_city_dashboard_map,
    build_folium_map,
    detections_to_dataframe,
    generate_csv_report,
    generate_pdf_report,
)
from src.severity import HIGH_THRESHOLD, LOW_THRESHOLD
from src.ui_theme import inject_evadus_theme, render_evadus_hero, render_hud_sla_card
from src.urgency import estimate_repair_area_and_cost, get_urgency_tier


st.set_page_config(
    page_title="RoadWatch | Pothole Detection & Municipal Prioritization",
    page_icon="🛣️",
    layout="wide",
)

# Initialize SQLite database and seed realistic sample records if empty
init_db()
seed_demo_inspections_if_empty()


def create_synthetic_demo_image(variant: int = 0) -> np.ndarray:
    """
    Create a realistic synthetic paved road image with simulated potholes
    so users can test the entire pipeline within 1 click without uploading a file.
    """
    h, w = 600, 900
    rng = np.random.default_rng(42 + variant)

    img = np.zeros((h, w, 3), dtype=np.uint8)
    horizon = int(h * 0.22)
    img[:horizon, :] = (185, 205, 225)

    asphalt_base = np.full((h - horizon, w, 3), 115, dtype=np.int16)
    grain = rng.integers(-12, 13, size=(h - horizon, w, 1), dtype=np.int16)
    asphalt = np.clip(asphalt_base + grain, 70, 160).astype(np.uint8)
    img[horizon:, :] = asphalt

    # Road lane markings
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


def render_sidebar():
    st.sidebar.title("⚙️ RoadWatch Controls")
    conf_thresh = st.sidebar.slider(
        "Detector Confidence Threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.35,
        step=0.05,
        help="Minimum confidence score to report a pothole bounding box.",
    )

    st.sidebar.subheader("📏 Severity Area Thresholds")
    low_pct = st.sidebar.slider(
        "Low → Medium (% of image area)",
        min_value=0.5,
        max_value=5.0,
        value=LOW_THRESHOLD * 100.0,
        step=0.5,
    )
    high_pct = st.sidebar.slider(
        "Medium → High (% of image area)",
        min_value=3.0,
        max_value=20.0,
        value=HIGH_THRESHOLD * 100.0,
        step=0.5,
    )

    st.sidebar.subheader("🔒 Privacy & Explainability")
    show_gradcam = st.sidebar.checkbox("Show Stage A Grad-CAM Heatmap", value=True)
    privacy_blur = st.sidebar.checkbox(
        "Auto-Blur Faces & License Plates (Ethics Sec. 13)",
        value=True,
        help="Automatically redacts human faces and vehicle registration plates before display and report export.",
    )
    auto_save_db = st.sidebar.checkbox(
        "Log Inspection to City SQLite Database",
        value=True,
        help="Automatically saves the inspection to the City Map & History database.",
    )
    auto_submit_gov = st.sidebar.checkbox(
        "Auto-Upload PDF to Mock Gov Portal",
        value=False,
        help="Automatically generates the official PDF report and uploads it to the Mock Government Portal when potholes are detected.",
    )

    service = get_model_service()
    st.sidebar.markdown("---")
    st.sidebar.caption(f"**Active Detector Backend:**\n`{service.backend_name}`")
    st.sidebar.caption("**REST API Docs:** `http://localhost:8000/docs` (`uvicorn api:app`)")
    st.sidebar.caption("**Mock Gov Portal:** `http://localhost:8000/gov-portal`")
    return (
        conf_thresh,
        low_pct / 100.0,
        max(low_pct + 0.5, high_pct) / 100.0,
        show_gradcam,
        privacy_blur,
        auto_save_db,
        auto_submit_gov,
    )


def render_single_inspection(
    rgb_img: np.ndarray,
    source_name: str,
    road_name: str,
    ward_name: str,
    conf_thresh: float,
    low_thresh: float,
    high_thresh: float,
    show_gradcam: bool,
    privacy_blur: bool,
    auto_save_db: bool,
    auto_submit_gov: bool = False,
    gps_coords: Optional[Dict[str, float]] = None,
    user_id: Optional[int] = None,
):
    faces_blurred, plates_blurred = 0, 0
    if privacy_blur:
        rgb_img, faces_blurred, plates_blurred = redact_privacy_regions(rgb_img)

    service = get_model_service()
    res = service.predict(
        rgb_img,
        conf_threshold=conf_thresh,
        low_thresh=low_thresh,
        high_thresh=high_thresh,
    )
    summary = res.severity_summary
    tier_label, rec_action, badge_hex = get_urgency_tier(
        summary.overall_severity, summary.priority_score
    )
    est_sqm, est_cost = estimate_repair_area_and_cost(summary.total_area_ratio)

    saved_inspection_id: Optional[int] = None
    lat = gps_coords.get("latitude") if gps_coords else None
    lon = gps_coords.get("longitude") if gps_coords else None
    if auto_save_db:
        saved_inspection_id = save_inspection(
            summary=summary,
            source_name=source_name,
            road_name=road_name,
            ward_name=ward_name,
            classifier_prob=res.classifier_pothole_prob,
            inference_time_ms=res.inference_time_ms,
            latitude=lat,
            longitude=lon,
        )

    if user_id is not None and summary.pothole_count > 0:
        buf = io.BytesIO()
        Image.fromarray(res.annotated_rgb).save(buf, format="JPEG", quality=88)
        save_user_detection(
            user_id=user_id,
            summary=summary,
            source_name=source_name,
            road_name=road_name,
            ward_name=ward_name,
            latitude=lat,
            longitude=lon,
            image_bytes=buf.getvalue(),
        )

    # Top KPI row
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Potholes Detected", summary.pothole_count)
    k2.metric("Affected Area Ratio", f"{summary.total_area_ratio * 100:.2f}%")
    k3.metric("Overall Severity", summary.overall_severity)
    k4.metric("Priority Score", f"{summary.priority_score:.1f} / 100")
    k5.metric("Est. Patch Cost", f"₹{est_cost:,.0f}", f"~{est_sqm:.2f} m²")
    k6.metric("CPU Inference Time", f"{res.inference_time_ms:.0f} ms")

    # Actionable Engineering Urgency HUD Console
    render_hud_sla_card(
        severity=summary.overall_severity,
        priority_score=summary.priority_score,
        tier_label=tier_label,
        rec_action=rec_action,
        privacy_blur=privacy_blur,
        faces_blurred=faces_blurred,
        plates_blurred=plates_blurred,
    )

    # Visual Panels
    if show_gradcam:
        c1, c2, c3 = st.columns(3)
        c1.subheader("1. Preprocessed Road Image")
        c1.image(rgb_img, use_container_width=True)

        c2.subheader("2. Stage B Detector & Severity")
        c2.image(
            res.annotated_rgb,
            caption=f"{summary.pothole_count} pothole(s) | Overall: {summary.overall_severity}",
            use_container_width=True,
        )

        c3.subheader("3. Stage A Grad-CAM Explainability")
        c3.image(
            res.gradcam_overlay_rgb,
            caption=f"{res.classifier_label} (Prob: {res.classifier_pothole_prob * 100:.1f}%)",
            use_container_width=True,
        )
    else:
        c1, c2 = st.columns(2)
        c1.subheader("Preprocessed Road Image")
        c1.image(rgb_img, use_container_width=True)
        c2.subheader("Annotated Pothole Detection")
        c2.image(
            res.annotated_rgb,
            caption=f"{summary.pothole_count} pothole(s) | Overall: {summary.overall_severity}",
            use_container_width=True,
        )

    st.markdown("---")
    col_table, col_dl = st.columns([2, 1])

    with col_table:
        st.subheader("📋 Per-Pothole Bounding Box Breakdown")
        df = detections_to_dataframe(summary)
        if df.empty:
            st.success("No potholes detected above the selected confidence threshold.")
        else:
            st.dataframe(df, use_container_width=True, hide_index=True)

    with col_dl:
        st.subheader("📥 Export Official Report")
        csv_data = generate_csv_report(
            summary=summary,
            source_name=source_name,
            road_name=road_name,
            ward_name=ward_name,
            gps_coords=gps_coords,
        )
        st.download_button(
            label="📄 Download CSV Report",
            data=csv_data,
            file_name=f"roadwatch_report_{Path(source_name).stem}.csv",
            mime="text/csv",
            use_container_width=True,
        )

        pdf_bytes: Optional[bytes] = None
        try:
            pdf_bytes = generate_pdf_report(
                summary=summary,
                source_name=source_name,
                road_name=road_name,
                ward_name=ward_name,
                classifier_prob=res.classifier_pothole_prob,
                inference_time_ms=res.inference_time_ms,
                gps_coords=gps_coords,
                annotated_rgb=res.annotated_rgb,
                gradcam_rgb=res.gradcam_overlay_rgb if show_gradcam else None,
            )
            st.download_button(
                label="📑 Download Municipal PDF Report (with Images)",
                data=pdf_bytes,
                file_name=f"roadwatch_report_{Path(source_name).stem}.pdf",
                mime="application/pdf",
                use_container_width=True,
            )
        except Exception as exc:
            st.warning(f"PDF generation unavailable: {exc}")

    # Direct Upload to Mock Government Grievance Portal
    st.markdown("---")
    st.subheader("🏛️ File Civic Complaint to Mock Government Portal")
    default_zone = infer_zone_from_ward(ward_name, road_name)
    zone_idx = BBMP_ZONES.index(default_zone) if default_zone in BBMP_ZONES else 1
    gz_c1, gz_c2, gz_c3 = st.columns([2, 2, 1.8])
    selected_zone = gz_c1.selectbox(
        "Municipal Jurisdiction / Zone",
        options=BBMP_ZONES,
        index=zone_idx,
        key=f"zone_{source_name}",
    )
    reporter_name = gz_c2.text_input(
        "Complainant Name",
        value="RoadWatch AI Citizen",
        key=f"reporter_{source_name}",
    )
    gz_c3.write("")
    gz_c3.write("")
    manual_submit = gz_c3.button(
        "📤 Generate PDF & Upload to Gov Portal",
        use_container_width=True,
        key=f"submit_gov_{source_name}",
    )

    dedup_key = f"gov_submitted_{source_name}_{road_name}_{summary.pothole_count}_{round(summary.total_area_ratio, 4)}"
    should_auto = auto_submit_gov and summary.pothole_count > 0 and dedup_key not in st.session_state

    if (manual_submit or should_auto) and pdf_bytes:
        lat_val = gps_coords.get("latitude") if gps_coords else None
        lon_val = gps_coords.get("longitude") if gps_coords else None
        ticket = upload_report_to_mock_gov_portal(
            pdf_bytes=pdf_bytes,
            road_name=road_name,
            ward_name=ward_name,
            zone_name=selected_zone,
            pothole_count=summary.pothole_count,
            total_area_ratio=summary.total_area_ratio,
            severity=summary.overall_severity,
            priority_score=summary.priority_score,
            urgency_tier=tier_label,
            estimated_sqm=est_sqm,
            estimated_cost_inr=est_cost,
            latitude=lat_val,
            longitude=lon_val,
            reporter_name=reporter_name,
            inspection_id=saved_inspection_id,
        )
        st.session_state[dedup_key] = ticket

    if dedup_key in st.session_state:
        tk = st.session_state[dedup_key]
        st.success(
            f"**Complaint Uploaded to Mock Gov Portal!** Ticket ID: `{tk['ticket_ref']}` | "
            f"Zone: `{tk['zone_name']}` | Channel: `{tk['upload_channel']}` | Status: `{tk['status']}` — "
            f"Inspect in Tab **[ 06_MOCK_GOV_PORTAL ]** or at `http://localhost:8000/gov-portal?ticket={tk['ticket_ref']}`"
        )

    if gps_coords:
        st.markdown("---")
        st.subheader("🗺️ Geotagged Inspection Location")
        st.caption(
            f"**Road:** {road_name} ({ward_name}) | **Latitude:** `{gps_coords['latitude']}` | **Longitude:** `{gps_coords['longitude']}`"
        )
        try:
            from streamlit_folium import st_folium

            fmap = build_folium_map(
                gps_coords, summary, source_name=source_name, road_name=road_name
            )
            st_folium(fmap, width=850, height=360, returned_objects=[])
        except Exception:
            st.map(pd.DataFrame([{"lat": gps_coords["latitude"], "lon": gps_coords["longitude"]}]))


def render_auth_gate() -> Optional[Dict]:
    """Enforce authentication in Streamlit and persist session via query param + session_state."""
    token = st.session_state.get("rw_session_token") or st.query_params.get("token")
    if token:
        user = resolve_user_from_token(token)
        if user:
            st.session_state["rw_session_token"] = token
            return get_user_profile(user["id"]) or user
        st.session_state.pop("rw_session_token", None)
        if "token" in st.query_params:
            del st.query_params["token"]

    st.markdown("### 🔐 RoadWatch Authentication Required")
    st.caption("Sign in or create an account to access the RoadWatch AI Pothole Detector and your private detection history.")

    auth_tab_in, auth_tab_up = st.tabs(["Sign In", "Sign Up"])
    with auth_tab_in:
        with st.form("st_login_form"):
            email = st.text_input("Email Address", placeholder="engineer@roadwatch.ai")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Sign In", use_container_width=True)
            if submitted:
                user_row = get_user_by_email(normalize_email(email))
                if not user_row or not verify_password(password, user_row["password_hash"]):
                    st.error("Invalid email or password.")
                else:
                    new_token = issue_user_session(user_row["id"])
                    st.session_state["rw_session_token"] = new_token
                    st.query_params["token"] = new_token
                    st.rerun()

    with auth_tab_up:
        with st.form("st_register_form"):
            name = st.text_input("Full Name", placeholder="Alex Rivera")
            reg_email = st.text_input("Email Address", placeholder="alex@roadwatch.ai")
            reg_pw = st.text_input("Password (min 8 characters)", type="password")
            reg_pw2 = st.text_input("Confirm Password", type="password")
            reg_submitted = st.form_submit_button("Create Account", use_container_width=True)
            if reg_submitted:
                ok, err = validate_registration_input(name, reg_email, reg_pw)
                if not ok:
                    st.error(err)
                elif reg_pw != reg_pw2:
                    st.error("Passwords do not match.")
                elif get_user_by_email(normalize_email(reg_email)):
                    st.error("An account with this email address already exists.")
                else:
                    created = create_user(
                        name=name.strip(),
                        email=normalize_email(reg_email),
                        password_hash=hash_password(reg_pw),
                    )
                    new_token = issue_user_session(created["id"])
                    st.session_state["rw_session_token"] = new_token
                    st.query_params["token"] = new_token
                    st.rerun()
    return None


def render_user_profile_sidebar(user: Dict) -> None:
    st.sidebar.markdown("---")
    st.sidebar.subheader("👤 User Profile")
    st.sidebar.markdown(
        f"**Name:** {user['name']}  \n"
        f"**Email:** {user['email']}  \n"
        f"**Total Potholes Detected:** `{user.get('total_potholes_detected', 0)}`  \n"
        f"**Joined:** {user.get('created_at', '-')[:10]}"
    )
    if st.sidebar.button("🚪 Logout", use_container_width=True):
        revoke_user_session(st.session_state.get("rw_session_token"))
        st.session_state.pop("rw_session_token", None)
        if "token" in st.query_params:
            del st.query_params["token"]
        st.rerun()


def render_my_history_tab(user: Dict) -> None:
    st.subheader("📜 My Private Detection History")
    f1, f2, f3 = st.columns([2, 1, 1])
    search_q = f1.text_input("Search by road, ward, or severity", key="hist_search")
    date_from = f2.text_input("From Date (YYYY-MM-DD)", key="hist_from")
    date_to = f3.text_input("To Date (YYYY-MM-DD)", key="hist_to")

    records = list_user_detections(
        user_id=user["id"],
        search=search_q or None,
        date_from=date_from or None,
        date_to=date_to or None,
    )
    st.caption(f"Showing **{len(records)}** detection record(s) for `{user['email']}`.")
    if not records:
        st.info("No detection history found yet. Run an inspection in Tab 1 to automatically save detected potholes here.")
        return

    for rec in records:
        with st.expander(
            f"#{rec['id']} | {rec['created_at']} | {rec['location_text']} | "
            f"{rec['pothole_count']} pothole(s) ({rec['overall_severity']})"
        ):
            c_img, c_info = st.columns([1.2, 2])
            with c_img:
                img_path = get_user_detection_image_path(rec["id"], user["id"])
                if img_path and img_path.exists():
                    st.image(str(img_path), use_container_width=True)
                else:
                    st.caption("No preview image stored.")
            with c_info:
                gps_str = (
                    f"{rec['latitude']:.5f}, {rec['longitude']:.5f}"
                    if rec.get("latitude") is not None and rec.get("longitude") is not None
                    else "Not available"
                )
                st.markdown(
                    f"- **Detection ID:** `{rec['id']}`\n"
                    f"- **Date & Time:** `{rec['created_at']}`\n"
                    f"- **Location:** {rec['location_text']}\n"
                    f"- **GPS:** `{gps_str}`\n"
                    f"- **Max Confidence:** `{rec['max_confidence'] * 100:.1f}%`\n"
                    f"- **Priority Score:** `{rec['priority_score']} / 100`"
                )
                if st.button(f"🗑️ Delete Detection #{rec['id']}", key=f"del_hist_{rec['id']}"):
                    delete_user_detection(rec["id"], user["id"])
                    st.success(f"Deleted detection #{rec['id']}")
                    st.rerun()


def main():
    inject_evadus_theme()
    render_evadus_hero()

    auth_user = render_auth_gate()
    if not auth_user:
        return

    (
        conf_thresh,
        low_thresh,
        high_thresh,
        show_gradcam,
        privacy_blur,
        auto_save_db,
        auto_submit_gov,
    ) = render_sidebar()
    render_user_profile_sidebar(auth_user)

    tabs = st.tabs(
        [
            "[ 01_ROAD_INSPECTOR ]",
            "[ 02_BATCH_WARD_SURVEY ]",
            "[ 03_VIDEO_FRAME_SCAN ]",
            "[ 04_CITY_MAP_HISTORY ]",
            "[ 05_MODEL_BENCHMARKS ]",
            "[ 06_MOCK_GOV_PORTAL ]",
            "[ 07_MY_HISTORY ]",
        ]
    )

    # -----------------------------------------------------------------------
    # TAB 1: Single Road Image Inspection
    # -----------------------------------------------------------------------
    with tabs[0]:
        meta_c1, meta_c2, meta_c3, meta_c4 = st.columns([2, 2, 1.5, 1.5])
        road_name = meta_c1.text_input("Road Segment Name", value="MG Road Eastbound")
        ward_name = meta_c2.text_input("Municipal Ward / Zone", value="Ward 111 - Shantala Nagar")
        manual_lat = meta_c3.number_input(
            "Fallback Latitude (if no EXIF)", value=12.9716, format="%.4f"
        )
        manual_lon = meta_c4.number_input(
            "Fallback Longitude (if no EXIF)", value=77.5946, format="%.4f"
        )

        col_up, col_demo = st.columns([3, 1])
        with col_up:
            uploaded_file = st.file_uploader(
                "Upload a road surface image (JPG, JPEG, PNG, WEBP)",
                type=["jpg", "jpeg", "png", "bmp", "webp"],
            )
        with col_demo:
            st.write("")
            st.write("")
            run_demo = st.button("🚀 1-Click Sample Road Demo", use_container_width=True)

        if uploaded_file is not None:
            st.session_state["demo_active"] = False
            raw_bytes = uploaded_file.getvalue()
            valid, msg = validate_file(uploaded_file.name, len(raw_bytes), allow_video=False)
            if not valid:
                st.error(msg)
            else:
                rgb_img, _ = load_and_preprocess_image(raw_bytes)
                exif_gps = extract_gps_exif(raw_bytes)
                gps = exif_gps if exif_gps else {"latitude": float(manual_lat), "longitude": float(manual_lon)}
                render_single_inspection(
                    rgb_img=rgb_img,
                    source_name=uploaded_file.name,
                    road_name=road_name,
                    ward_name=ward_name,
                    conf_thresh=conf_thresh,
                    low_thresh=low_thresh,
                    high_thresh=high_thresh,
                    show_gradcam=show_gradcam,
                    privacy_blur=privacy_blur,
                    auto_save_db=auto_save_db,
                    auto_submit_gov=auto_submit_gov,
                    gps_coords=gps,
                    user_id=auth_user["id"],
                )
        else:
            if run_demo:
                st.session_state["demo_active"] = True
            if st.session_state.get("demo_active", False):
                demo_img = create_synthetic_demo_image()
                render_single_inspection(
                    rgb_img=demo_img,
                    source_name="sample_road_demo.jpg",
                    road_name=road_name,
                    ward_name=ward_name,
                    conf_thresh=conf_thresh,
                    low_thresh=low_thresh,
                    high_thresh=high_thresh,
                    show_gradcam=show_gradcam,
                    privacy_blur=privacy_blur,
                    auto_save_db=auto_save_db,
                    auto_submit_gov=auto_submit_gov,
                    gps_coords={"latitude": float(manual_lat), "longitude": float(manual_lon)},
                    user_id=auth_user["id"],
                )
            else:
                st.info(
                    "👆 Upload a road photo above or click **1-Click Sample Road Demo** to get an annotated inspection report within 3 clicks."
                )

    # -----------------------------------------------------------------------
    # TAB 2: Batch Road Segment / Ward Inspector
    # -----------------------------------------------------------------------
    with tabs[1]:
        st.subheader("🗂️ Multi-Image Batch Road Survey & Repair Queue Ranking")
        st.markdown(
            "Upload multiple road photos from a ward survey to automatically rank every segment by **Repair Priority Score (0–100)** and estimate total patching budget."
        )
        batch_ward = st.text_input("Survey Ward / Corridor Name", value="Ward 150 - Outer Ring Road Corridor")
        batch_files = st.file_uploader(
            "Select multiple road images",
            type=["jpg", "jpeg", "png", "webp"],
            accept_multiple_files=True,
        )

        if batch_files:
            service = get_model_service()
            batch_rows = []
            for idx, bf in enumerate(batch_files):
                raw_b = bf.getvalue()
                ok, _ = validate_file(bf.name, len(raw_b), allow_video=False)
                if not ok:
                    continue
                rgb_b, _ = load_and_preprocess_image(raw_b)
                if privacy_blur:
                    rgb_b, _, _ = redact_privacy_regions(rgb_b)
                res_b = service.predict(
                    rgb_b,
                    conf_threshold=conf_thresh,
                    low_thresh=low_thresh,
                    high_thresh=high_thresh,
                )
                s_b = res_b.severity_summary
                tier_b, _, _ = get_urgency_tier(s_b.overall_severity, s_b.priority_score)
                sqm_b, cost_b = estimate_repair_area_and_cost(s_b.total_area_ratio)
                gps_b = extract_gps_exif(raw_b)

                if auto_save_db:
                    save_inspection(
                        summary=s_b,
                        source_name=bf.name,
                        road_name=f"Segment #{idx + 1} ({bf.name})",
                        ward_name=batch_ward,
                        classifier_prob=res_b.classifier_pothole_prob,
                        inference_time_ms=res_b.inference_time_ms,
                        latitude=gps_b["latitude"] if gps_b else None,
                        longitude=gps_b["longitude"] if gps_b else None,
                    )

                batch_rows.append(
                    {
                        "File Name": bf.name,
                        "Potholes": s_b.pothole_count,
                        "Affected Area (%)": round(s_b.total_area_ratio * 100.0, 2),
                        "Severity": s_b.overall_severity,
                        "Priority Score": s_b.priority_score,
                        "Urgency SLA": tier_b,
                        "Est. Area (m²)": sqm_b,
                        "Est. Cost (INR)": cost_b,
                        "Latency (ms)": res_b.inference_time_ms,
                    }
                )

            if batch_rows:
                batch_df = pd.DataFrame(batch_rows).sort_values(
                    by="Priority Score", ascending=False
                )
                b1, b2, b3, b4 = st.columns(4)
                b1.metric("Images Processed", len(batch_df))
                b2.metric("Total Potholes Found", int(batch_df["Potholes"].sum()))
                b3.metric(
                    "High-Severity Segments",
                    int((batch_df["Severity"] == "High").sum()),
                )
                b4.metric(
                    "Total Est. Patching Budget",
                    f"₹{batch_df['Est. Cost (INR)'].sum():,.0f}",
                )

                st.dataframe(batch_df, use_container_width=True, hide_index=True)
                st.download_button(
                    "📥 Download Ranked Batch Survey CSV",
                    data=batch_df.to_csv(index=False),
                    file_name="roadwatch_batch_ward_survey.csv",
                    mime="text/csv",
                )

    # -----------------------------------------------------------------------
    # TAB 3: Video Frame Sampling Analysis
    # -----------------------------------------------------------------------
    with tabs[2]:
        st.subheader("🎥 Dashcam / Phone Road Video Frame Sampling")
        vid_file = st.file_uploader(
            "Upload a short road video clip (MP4, AVI, MOV, MKV)",
            type=["mp4", "avi", "mov", "mkv"],
        )
        every_n = st.slider("Sample 1 frame every N video frames", 5, 60, 15, step=5)
        if vid_file is not None:
            raw_vid = vid_file.getvalue()
            valid, msg = validate_file(vid_file.name, len(raw_vid), allow_video=True)
            if not valid:
                st.error(msg)
            else:
                with st.spinner("Sampling and analyzing video frames..."):
                    frames = sample_video_frames(raw_vid, every_n_frames=every_n, max_frames=15)
                if not frames:
                    st.warning("Could not extract frames from the uploaded video.")
                else:
                    service = get_model_service()
                    rows = []
                    worst_frame_res = None
                    worst_ratio = -1.0

                    for f_idx, ts_sec, rgb_frame in frames:
                        if privacy_blur:
                            rgb_frame, _, _ = redact_privacy_regions(rgb_frame)
                        res = service.predict(
                            rgb_frame,
                            conf_threshold=conf_thresh,
                            low_thresh=low_thresh,
                            high_thresh=high_thresh,
                        )
                        s = res.severity_summary
                        tier_v, _, _ = get_urgency_tier(s.overall_severity, s.priority_score)
                        rows.append(
                            {
                                "Frame #": f_idx,
                                "Timestamp (s)": ts_sec,
                                "Potholes": s.pothole_count,
                                "Area Ratio (%)": round(s.total_area_ratio * 100.0, 2),
                                "Severity": s.overall_severity,
                                "Priority Score": s.priority_score,
                                "Urgency Tier": tier_v,
                            }
                        )
                        if s.total_area_ratio > worst_ratio:
                            worst_ratio = s.total_area_ratio
                            worst_frame_res = (f_idx, ts_sec, res)

                    st.subheader(f"📊 Video Timeline Summary ({len(frames)} Sampled Frames)")
                    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

                    if worst_frame_res is not None:
                        f_idx, ts_sec, best_res = worst_frame_res
                        st.subheader(
                            f"🚨 Peak Severity Frame (Frame #{f_idx} @ {ts_sec}s — "
                            f"{best_res.severity_summary.overall_severity})"
                        )
                        st.image(best_res.annotated_rgb, use_container_width=True)

    # -----------------------------------------------------------------------
    # TAB 4: City-Wide Inspection Map & SQLite History Log
    # -----------------------------------------------------------------------
    with tabs[3]:
        st.subheader("🗺️ Municipal Pothole Prioritization Map & SQLite History")
        records = list_inspections(limit=200)
        hist_df = inspections_to_dataframe()

        top_c1, top_c2, top_c3, top_c4 = st.columns(4)
        top_c1.metric("Logged Road Inspections", len(records))
        total_potholes_logged = sum(int(r["pothole_count"]) for r in records)
        top_c2.metric("Total Potholes Mapped", total_potholes_logged)
        high_sev_count = sum(1 for r in records if r["overall_severity"] == "High")
        top_c3.metric("High-Urgency Road Segments (<48h)", high_sev_count)
        total_budget = sum(float(r["estimated_cost_inr"]) for r in records)
        top_c4.metric("Cumulative Est. Repair Budget", f"₹{total_budget:,.0f}")

        try:
            from streamlit_folium import st_folium

            city_map = build_city_dashboard_map(records)
            st_folium(city_map, width=1050, height=430, returned_objects=[])
        except Exception:
            geo_pts = [
                {"lat": float(r["latitude"]), "lon": float(r["longitude"])}
                for r in records
                if r.get("latitude") is not None and r.get("longitude") is not None
            ]
            if geo_pts:
                st.map(pd.DataFrame(geo_pts))

        st.markdown("#### 📋 Prioritized Municipal Work-Order Queue (Sorted by Priority Score)")
        if not hist_df.empty:
            st.dataframe(hist_df, use_container_width=True, hide_index=True)
            btn_c1, btn_c2 = st.columns([1, 1])
            btn_c1.download_button(
                "📥 Export Full Municipal Database (CSV)",
                data=hist_df.to_csv(index=False),
                file_name="roadwatch_municipal_history.csv",
                mime="text/csv",
            )
            if btn_c2.button("🗑️ Reset & Re-Seed Demo Database"):
                delete_all_inspections()
                seed_demo_inspections_if_empty()
                st.rerun()

    # -----------------------------------------------------------------------
    # TAB 5: Model Evaluation, Experiments & Error Analysis (Section 8)
    # -----------------------------------------------------------------------
    with tabs[4]:
        st.subheader("📊 Section 8: ML Evaluation, Ablation Studies & Error Analysis")
        st.markdown(
            "This dashboard summarizes the four required experiments from **Section 8.5** and the **Error Analysis Taxonomy (Section 8.4)** for Review 3 and Exhibition viva."
        )

        st.markdown("#### 1. Classifier vs. Detector & Augmentation Ablation (Experiments 1, 2 & 3)")
        comp_df = get_model_comparison_df()
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        st.markdown("#### 2. Effect of Confidence Threshold on Precision, Recall & F1 (Experiment 4)")
        sweep_df = get_confidence_threshold_sweep_df()
        sc1, sc2 = st.columns([2, 1])
        with sc1:
            st.line_chart(
                sweep_df.set_index("Confidence Threshold")[["Precision", "Recall", "F1-Score"]]
            )
        with sc2:
            st.dataframe(sweep_df, use_container_width=True, hide_index=True)
            st.caption(
                "**Threshold Trade-off:** `0.25` balances Recall (`0.70`) and Precision (`0.75`, peak F1 `0.72`); `0.35` raises Precision (`0.81`) while keeping Recall (`0.63`) high."
            )

        st.markdown("#### 3. Error Analysis Taxonomy & Engineering Mitigations (Section 8.4)")
        err_df = pd.DataFrame(get_error_analysis_taxonomy())
        st.dataframe(err_df, use_container_width=True, hide_index=True)

        err_examples = get_error_analysis_examples()
        if err_examples:
            st.markdown("#### 4. Real Held-Out Test Failure Cases (Green = Ground Truth, Red = YOLOv8n Pred)")
            repo_root = Path(__file__).resolve().parent
            cols = st.columns(2)
            for idx, item in enumerate(err_examples[:6]):
                img_file = repo_root / str(item["saved_path"])
                if img_file.exists():
                    cols[idx % 2].image(
                        str(img_file),
                        caption=(
                            f"{item['image']} ({item['resolution']}) | "
                            f"GT={item['gt_count']}, TP={item['tp']}, FP={item['fp']}, FN={item['fn']}"
                        ),
                        use_container_width=True,
                    )

    # -----------------------------------------------------------------------
    # TAB 6: Mock Government Civic Grievance Portal Intake & Officer Console
    # -----------------------------------------------------------------------
    with tabs[5]:
        st.subheader("🏛️ Namma Bengaluru Civic Grievance Portal (Mock Government Gateway)")
        st.info(
            "**Why a Mock Government Portal?** Official civic portals (BBMP Sahaaya 2.0, CPGRAMS, NHAI Rajmargyatra) "
            "do not publish open REST APIs for automated complaint injection. RoadWatch generates a formal municipal "
            "PDF report and uploads it directly into this Open311-compatible Mock Government Portal (also hosted standalone "
            "at `http://localhost:8000/gov-portal` when running `uvicorn api:app --port 8000`)."
        )

        tickets = list_gov_tickets(limit=200)
        gk1, gk2, gk3, gk4 = st.columns(4)
        gk1.metric("Grievances Received", len(tickets))
        gk2.metric("High Severity (<48h)", sum(1 for t in tickets if t["severity"] == "High"))
        gk3.metric(
            "Active / Crew Assigned",
            sum(1 for t in tickets if t["status"] in ("SUBMITTED", "UNDER_REVIEW", "CREW_ASSIGNED")),
        )
        gk4.metric("Resolved", sum(1 for t in tickets if t["status"] == "RESOLVED"))

        if not tickets:
            st.warning(
                "No grievances uploaded yet. Analyze a road image (or run the 1-Click Sample Demo) in Tab 1 "
                "and click **Generate PDF & Upload to Gov Portal**."
            )
        else:
            t_df = pd.DataFrame(tickets)[
                [
                    "ticket_ref",
                    "created_at",
                    "zone_name",
                    "ward_name",
                    "road_name",
                    "pothole_count",
                    "severity",
                    "priority_score",
                    "urgency_tier",
                    "estimated_cost_inr",
                    "status",
                    "upload_channel",
                    "pdf_filename",
                ]
            ]
            st.dataframe(t_df, use_container_width=True, hide_index=True)

            st.markdown("#### 🔍 Municipal Officer Ticket Review & Uploaded PDF Download")
            ticket_refs = [t["ticket_ref"] for t in tickets]
            chosen_ref = st.selectbox("Select Grievance Ticket", options=ticket_refs)
            chosen_tk = get_gov_ticket(chosen_ref)
            if chosen_tk:
                oc1, oc2, oc3 = st.columns([2, 1.5, 1.5])
                oc1.markdown(
                    f"**Road:** {chosen_tk['road_name']} ({chosen_tk['zone_name']})  \n"
                    f"**Description:** {chosen_tk['description']}"
                )
                with oc2:
                    cur_idx = VALID_TICKET_STATUSES.index(chosen_tk["status"]) if chosen_tk["status"] in VALID_TICKET_STATUSES else 0
                    next_status = st.selectbox("Officer Status", options=list(VALID_TICKET_STATUSES), index=cur_idx)
                    if st.button("Update Ticket Status", use_container_width=True):
                        update_gov_ticket_status(chosen_ref, next_status)
                        st.success(f"Updated `{chosen_ref}` to `{next_status}`")
                        st.rerun()
                with oc3:
                    pdf_file = Path(chosen_tk["pdf_path"])
                    if pdf_file.exists():
                        st.download_button(
                            label=f"📥 Download {chosen_tk['pdf_filename']}",
                            data=pdf_file.read_bytes(),
                            file_name=chosen_tk["pdf_filename"],
                            mime="application/pdf",
                            use_container_width=True,
                        )
                    else:
                        st.caption("PDF file not found on local disk.")

    with tabs[6]:
        render_my_history_tab(auth_user)


if __name__ == "__main__":
    main()
