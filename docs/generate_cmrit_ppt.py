"""
Generate the final CMRIT Mini Project PowerPoint presentation
(`RoadWatch_Final_CMRIT_Presentation.pptx`) built directly on top of the
official uploaded `MiniProject-Template.pptx`, preserving CMRIT masters, logos,
fonts, and slide numbers.
"""

import json
from pathlib import Path
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE_PPTX = Path(
    r"C:\Users\Admin\.gemini\antigravity\brain\f39537e2-aa82-4ac4-a197-aa09790eafb1\.user_uploaded\media_1796370978768_bddbdcb4.pptx"
)
OUT_PPTX = ROOT / "docs" / "RoadWatch_Final_CMRIT_Presentation.pptx"
FIG_DIR = ROOT / "docs" / "report_figures"
YOLO_DIR = ROOT / "runs" / "detect" / "roadwatch_yolov8n_aug"

NAVY = RGBColor(30, 58, 138)
DARK = RGBColor(15, 23, 42)
MUTED = RGBColor(71, 85, 105)
ACCENT = RGBColor(2, 132, 199)
WHITE = RGBColor(255, 255, 255)
ROW_ALT = RGBColor(241, 245, 249)


def replace_shape_lines(shape, lines, font_size=None, color=None, bold=None, align=None):
    tf = shape.text_frame
    tf.word_wrap = True
    # Capture styling from first existing paragraph/run if available
    base_font = "Century Gothic"
    base_size = font_size or 22
    base_color = color
    if tf.paragraphs and tf.paragraphs[0].runs:
        r0 = tf.paragraphs[0].runs[0]
        if r0.font.name:
            base_font = r0.font.name
        if not font_size and r0.font.size:
            base_size = r0.font.size.pt
        if color is None and r0.font.color and r0.font.color.type == 1:
            base_color = r0.font.color.rgb

    # Clear extra paragraphs cleanly
    for p in list(tf.paragraphs)[1:]:
        p._p.getparent().remove(p._p)

    for idx, line in enumerate(lines):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.text = ""
        if align is not None:
            p.alignment = align
        r = p.add_run()
        r.text = line
        r.font.name = base_font
        r.font.size = Pt(base_size)
        if base_color is not None:
            r.font.color.rgb = base_color
        if bold is not None:
            r.font.bold = bold


def delete_slide(prs: Presentation, index: int):
    sldIdLst = prs.slides._sldIdLst
    sldId = list(sldIdLst)[index]
    rId = sldId.rId
    prs.part.drop_rel(rId)
    sldIdLst.remove(sldId)


def new_content_slide(prs: Presentation, title_text: str):
    layout = prs.slide_masters[1].slide_layouts[2]  # TITLE_ONLY with CMRIT master/logo
    slide = prs.slides.add_slide(layout)
    for ph in slide.placeholders:
        if ph.placeholder_format.idx == 0:  # TITLE
            ph.text = title_text
            for p in ph.text_frame.paragraphs:
                p.alignment = PP_ALIGN.LEFT
                for r in p.runs:
                    r.font.name = "Century Gothic"
                    r.font.size = Pt(24)
                    r.font.bold = True
                    r.font.color.rgb = NAVY
    return slide


def add_bullets_box(slide, left, top, width, height, items, font_size=15.5, space_after=8):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.2
        if lead:
            r1 = p.add_run()
            r1.text = f"• {lead}: "
            r1.font.name = "Century Gothic"
            r1.font.size = Pt(font_size)
            r1.font.bold = True
            r1.font.color.rgb = NAVY
        r2 = p.add_run()
        r2.text = body if lead else f"• {body}"
        r2.font.name = "Century Gothic"
        r2.font.size = Pt(font_size)
        r2.font.color.rgb = DARK
    return tb


def add_card(slide, left, top, width, height, title, lines, title_color=NAVY, bg_rgb=RGBColor(248, 250, 252)):
    shape = slide.shapes.add_shape(1, Inches(left), Inches(top), Inches(width), Inches(height))
    shape.fill.solid()
    shape.fill.fore_color.rgb = bg_rgb
    shape.line.color.rgb = RGBColor(203, 213, 225)
    shape.line.width = Pt(1.0)
    tf = shape.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.TOP
    tf.margin_left = Inches(0.16)
    tf.margin_right = Inches(0.16)
    tf.margin_top = Inches(0.12)
    p0 = tf.paragraphs[0]
    p0.space_after = Pt(6)
    rt = p0.add_run()
    rt.text = title
    rt.font.name = "Century Gothic"
    rt.font.size = Pt(15)
    rt.font.bold = True
    rt.font.color.rgb = title_color
    for ln in lines:
        p = tf.add_paragraph()
        p.space_after = Pt(4)
        r = p.add_run()
        r.text = f"• {ln}"
        r.font.name = "Century Gothic"
        r.font.size = Pt(13)
        r.font.color.rgb = DARK


def add_styled_table(slide, left, top, width, height, headers, rows, font_size=12.5, col_widths=None):
    tbl_shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(left), Inches(top), Inches(width), Inches(height))
    tbl = tbl_shape.table
    if col_widths:
        for idx, cw in enumerate(col_widths):
            tbl.columns[idx].width = Inches(cw)
    for j, h in enumerate(headers):
        cell = tbl.cell(0, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER if j == 0 else PP_ALIGN.LEFT
        r = p.add_run()
        r.text = str(h)
        r.font.name = "Century Gothic"
        r.font.size = Pt(font_size)
        r.font.bold = True
        r.font.color.rgb = WHITE
    for i, rdata in enumerate(rows):
        bg = ROW_ALT if i % 2 == 1 else WHITE
        for j, val in enumerate(rdata):
            cell = tbl.cell(i + 1, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER if j == 0 else PP_ALIGN.LEFT
            r = p.add_run()
            r.text = str(val)
            r.font.name = "Century Gothic"
            r.font.size = Pt(font_size - 0.5)
            r.font.color.rgb = DARK


def build_presentation():
    with open(ROOT / "data" / "metrics_classifier.json", "r", encoding="utf-8") as f:
        mc = json.load(f)
    with open(ROOT / "data" / "metrics_yolo.json", "r", encoding="utf-8") as f:
        my = json.load(f)

    prs = Presentation(str(TEMPLATE_PPTX))

    # --- Slide 1: Update Title Slide in-place ---
    s1 = prs.slides[0]
    for sh in s1.shapes:
        if not sh.has_text_frame:
            continue
        txt = sh.text_frame.text.strip()
        if "STATIC AND DYNAMIC" in txt:
            replace_shape_lines(
                sh,
                ["ROADWATCH: POTHOLE DETECTION FROM ROAD IMAGES USING DEEP LEARNING"],
                font_size=30,
                bold=True,
                align=PP_ALIGN.CENTER,
            )
        elif "PRESENTED BY" in txt:
            replace_shape_lines(
                sh,
                [
                    "PRESENTED BY :",
                    "RIJUL BHATTACHARJEE (1CR25AI095)",
                    "SHRIJAN KUMAR OJHA (1CR25AI113)",
                    "RAVI VADONI (1CR25AI094)",
                    "AIML Department",
                ],
                font_size=19,
                bold=True,
                align=PP_ALIGN.RIGHT,
            )
        elif "Mentor" in txt:
            replace_shape_lines(
                sh,
                ["Mentor : Ms. Priya Trivedi"],
                font_size=20,
                color=RGBColor(0, 255, 0),
                bold=True,
                align=PP_ALIGN.LEFT,
            )

    # --- Remove extra template Slides 3..6 (indices 2..5 descending) ---
    for idx in range(len(prs.slides) - 1, 1, -1):
        delete_slide(prs, idx)

    # --- Slide 2: Update CONTENTS in-place ---
    s2 = prs.slides[1]
    for sh in s2.shapes:
        if sh.is_placeholder and sh.placeholder_format.idx == 0:
            replace_shape_lines(sh, ["CONTENTS"], font_size=26, color=NAVY, bold=True, align=PP_ALIGN.LEFT)
        elif sh.has_text_frame and not sh.is_placeholder and sh.text_frame.text.strip():
            replace_shape_lines(
                sh,
                [
                    "1. INTRODUCTION & COMMUNITY RELEVANCE",
                    "2. PROBLEM STATEMENT & OBJECTIVES",
                    "3. LITERATURE SURVEY",
                    "4. SYSTEM ARCHITECTURE & METHODOLOGY",
                    "5. DATASET CURATION & TWO-STAGE ML PIPELINE",
                    "6. EXPERIMENTAL RESULTS, ABLATIONS & ERROR ANALYSIS",
                    "7. FULL-STACK DEPLOYMENT, MOCK GOV PORTAL & TESTING",
                    "8. CONCLUSION & FUTURE SCOPE",
                ],
                font_size=20,
                color=DARK,
                bold=False,
                align=PP_ALIGN.LEFT,
            )

    # --- Slide 3: Introduction & Community Relevance ---
    s3 = new_content_slide(prs, "INTRODUCTION & COMMUNITY RELEVANCE")
    add_bullets_box(
        s3, 0.55, 2.05, 5.5, 4.9,
        [
            ("Urban Safety Hazard", "Unremediated road potholes cause severe two-wheeler accidents, suspension damage, and monsoon traffic bottlenecks."),
            ("National Scale (MoRTH)", "9,438 deaths and 19,956 injuries reported across 23,056 pothole-related accidents in India (2020–2024)."),
            ("Rising Fatality Trend", "Annual pothole fatalities increased over 53% between 2020 (1,555 deaths) and 2024 (2,385 deaths)."),
            ("Community Goal", "Empower commuters & municipal engineers (VTU 1BCP308) with camera-only AI road damage triage."),
        ],
        font_size=15.5,
    )
    s3.shapes.add_picture(str(FIG_DIR / "fig1_1_morth_fatalities.png"), Inches(6.2), Inches(2.0), width=Inches(6.6))

    # --- Slide 4: Problem Statement & Objectives ---
    s4 = new_content_slide(prs, "PROBLEM STATEMENT & OBJECTIVES")
    add_card(
        s4, 0.55, 1.95, 5.9, 2.55,
        "Problem Identified",
        [
            "Manual visual road patrols are slow, subjective, and non-auditable.",
            "Laser-equipped survey vehicles are prohibitively costly for local wards.",
            "Citizens hesitate to upload raw photos showing faces or number plates.",
            "Civic teams lack urgency ranking & cost estimates for batch dispatch.",
        ],
        title_color=RGBColor(185, 28, 28),
    )
    add_card(
        s4, 6.75, 1.95, 6.0, 2.55,
        "Project Objectives",
        [
            "Curate deduplicated multi-source pothole datasets (1,826 det / 1,047 cls).",
            "Build Stage A MobileNetV2 + Grad-CAM explainability & Stage B YOLOv8n.",
            "Compute normalized damaged-area severity (Low/Medium/High) & SLA tier.",
            "Deploy Streamlit UI, FastAPI REST, SQLite & Mock Gov Portal PDF Upload.",
        ],
        title_color=NAVY,
    )
    s4.shapes.add_picture(str(FIG_DIR / "fig2_1_community_workflow.png"), Inches(1.4), Inches(4.65), width=Inches(10.5))

    # --- Slide 5: Literature Survey (Matches CMRIT Blue Header Table) ---
    s5 = new_content_slide(prs, "LITERATURE SURVEY")
    lit_rows = [
        ["1", "C. Koch & I. Brilakis (2011)", "Pothole detection in asphalt pavement images (Adv. Eng. Inform.)", "Classical histogram & elliptic texture regression; sensitive to shadows & wet spots."],
        ["2", "H. Maeda et al. (2018) / D. Arya et al. (2022)", "Smartphone Road Damage Detection RDD2018 & CRDDC'2022 (IEEE Big Data)", "Multi-country smartphone benchmarks; heavy ensemble models limit CPU speed."],
        ["3", "A. Dhiman & R. Klette (2020)", "Pothole Detection Using Computer Vision and Learning (IEEE TITS)", "Evaluated stereo rigs vs. monocular DL; stereo cameras remain costly for citizens."],
        ["4", "N. Bhavana et al. (2024)", "POT-YOLO: Edge Segmentation-Based YOLOv8 Network (IEEE Sensors J.)", "High accuracy on asphalt cavities; lacks Grad-CAM, privacy redaction, or SLA queue."],
    ]
    add_styled_table(
        s5, 0.55, 2.0, 12.2, 4.7,
        ["Sl. No.", "Author(s) & Year", "Title / Publication", "Remarks & Gap Addressed by RoadWatch"],
        lit_rows,
        font_size=13,
        col_widths=[0.85, 2.75, 4.1, 4.5],
    )

    # --- Slide 6: System Architecture ---
    s6 = new_content_slide(prs, "SYSTEM ARCHITECTURE")
    s6.shapes.add_picture(str(FIG_DIR / "fig5_1_system_architecture.png"), Inches(1.45), Inches(1.75), width=Inches(10.4))

    # --- Slide 7: Methodology & Severity Math ---
    s7 = new_content_slide(prs, "METHODOLOGY & SEVERITY SCORING ENGINE")
    s7.shapes.add_picture(str(FIG_DIR / "fig5_2_pipeline_flowchart.png"), Inches(1.2), Inches(1.78), width=Inches(10.9))
    add_card(
        s7, 0.55, 5.25, 3.9, 1.85,
        "Area Ratio & Severity",
        [
            "R_area = Sum(Box Area) / (W x H)",
            "Low < 2% | Medium 2–8% | High >= 8%",
        ],
    )
    add_card(
        s7, 4.7, 5.25, 4.0, 1.85,
        "Repair Priority (0–100)",
        [
            "55% Area + 25% Count + 20% Conf",
            "Auto-ranks municipal ward queues",
        ],
    )
    add_card(
        s7, 8.95, 5.25, 3.8, 1.85,
        "SLA & Cost Decision Support",
        [
            "Immediate (<48h) / 1–2 Wk / Preventive",
            "0.72 factor * 18 m² * 1,450 INR/m²",
        ],
    )

    # --- Slide 8: Dataset Curation ---
    s8 = new_content_slide(prs, "DATASET CURATION & PREPARATION")
    s8.shapes.add_picture(str(FIG_DIR / "fig6_1_dataset_distribution.png"), Inches(0.55), Inches(1.85), width=Inches(12.2))
    add_bullets_box(
        s8, 0.65, 5.45, 12.0, 1.65,
        [
            ("Multi-Source Consolidation", "andrewmvd/pothole-detection (VOC XML), anggadwisunarto/yolov8 (TXT + clean negatives), atulyakumar98 (Classification)."),
            ("Zero Data Leakage", "MD5 checksum verification confirmed 0 duplicate images across Train (70%), Validation (15%), and Test (15%) splits."),
        ],
        font_size=13.5, space_after=4,
    )

    # --- Slide 9: Results & Training Curves ---
    s9 = new_content_slide(prs, "EXPERIMENTAL RESULTS: STAGE A & STAGE B")
    cls_w = mc["with_aug"]["test"]
    cls_n = mc["no_aug"]["test"]
    det_w = my["yolov8n_with_aug"]["test"]
    det_n = my["yolov8n_no_aug"]["test"]
    add_styled_table(
        s9, 0.5, 1.95, 6.1, 1.9,
        ["Stage A Classifier (n=159)", "Acc", "F1", "AUC", "CPU (ms)"],
        [
            ["MobileNetV2 (no_aug)", f"{cls_n['accuracy']*100:.2f}%", f"{cls_n['f1']:.4f}", f"{cls_n['roc_auc']:.4f}", f"{cls_n['cpu_latency_ms']:.1f}"],
            ["MobileNetV2 (with_aug)*", f"{cls_w['accuracy']*100:.2f}%", f"{cls_w['f1']:.4f}", f"{cls_w['roc_auc']:.4f}", f"{cls_w['cpu_latency_ms']:.1f}"],
        ],
        font_size=11.5, col_widths=[2.5, 0.9, 0.9, 0.9, 0.9],
    )
    add_styled_table(
        s9, 0.5, 4.15, 6.1, 2.0,
        ["Stage B Detector (n=274)", "P", "R", "mAP50", "F1", "ms"],
        [
            ["YOLOv8n (no_aug, 15 ep)", f"{det_n['precision']:.3f}", f"{det_n['recall']:.3f}", f"{det_n['map50']:.3f}", f"{det_n['f1']:.3f}", f"{det_n['cpu_latency_ms']:.1f}"],
            ["YOLOv8n (with_aug, 20 ep)*", f"{det_w['precision']:.3f}", f"{det_w['recall']:.3f}", f"{det_w['map50']:.3f}", f"{det_w['f1']:.3f}", f"{det_w['cpu_latency_ms']:.1f}"],
        ],
        font_size=11.5, col_widths=[2.4, 0.72, 0.72, 0.8, 0.72, 0.74],
    )
    s9.shapes.add_picture(str(YOLO_DIR / "results.png"), Inches(6.75), Inches(1.95), width=Inches(6.05))

    # --- Slide 10: Confidence Sweep & Error Analysis ---
    s10 = new_content_slide(prs, "THRESHOLD TUNING & ERROR ANALYSIS")
    s10.shapes.add_picture(str(FIG_DIR / "fig8_4_confidence_sweep.png"), Inches(0.5), Inches(1.95), width=Inches(6.05))
    s10.shapes.add_picture(str(FIG_DIR / "fig8_5_error_analysis_montage.png"), Inches(6.75), Inches(1.9), width=Inches(6.05))
    add_bullets_box(
        s10, 0.55, 5.55, 6.0, 1.45,
        [
            ("Threshold 0.35 Default", "Yields 80.96% precision while cutting false positives from 334 (conf 0.15) down to 123."),
        ],
        font_size=13,
    )

    # --- Slide 11: Live Inference Output & Software Stack ---
    s11 = new_content_slide(prs, "LIVE INFERENCE OUTPUT & SYSTEM VERIFICATION")
    s11.shapes.add_picture(str(FIG_DIR / "fig8_1_live_inference_demo.png"), Inches(0.5), Inches(1.95), width=Inches(7.35))
    add_card(
        s11, 8.05, 1.95, 4.7, 4.85,
        "Full-Stack Verification",
        [
            "Streamlit 6-Tab Dashboard (incl. [06_MOCK_GOV_PORTAL])",
            "FastAPI Evadus UI (/) + Mock Gov Portal (/gov-portal)",
            "Auto PDF Generation (fpdf2) & Multipart Open311 Upload",
            "Haar-Cascade Privacy Blur + Folium City Map + SQLite",
            "Offline local_direct Fallback When API Server Stopped",
            "Pytest Verification: 16 / 16 Automated Tests Passing",
        ],
        title_color=NAVY,
    )

    # --- Slide 12: Mock Government Portal & Automated Upload ---
    s12_gov = new_content_slide(prs, "MOCK GOVERNMENT PORTAL & AUTOMATED PDF UPLOAD")
    add_card(
        s12_gov, 0.55, 2.0, 5.9, 4.6,
        "Why a Mock Government Portal?",
        [
            "Live Indian portals (BBMP Sahaaya 2.0, CPGRAMS, NHAI Rajmargyatra) do NOT publish open REST APIs.",
            "Public portals enforce citizen mobile OTP logins, CAPTCHAs, or institutional NIC MoUs.",
            "Bypassing OTP/CAPTCHA is unreliable and outside platform terms.",
            "Solution: Built an Open311-compatible Civic Grievance Gateway (/gov-portal) to demonstrate true end-to-end automated filing.",
        ],
        title_color=RGBColor(185, 28, 28),
    )
    add_card(
        s12_gov, 6.75, 2.0, 6.0, 4.6,
        "Automated PDF Upload & Officer Desk",
        [
            "Generates formal FPDF2 report with bounding boxes, Grad-CAM & INR estimate.",
            "Automatically uploads via POST /api/v1/gov-portal/tickets (multipart/form-data PDF + Open311 JSON).",
            "Assigns sequential BBMP-RW-2026-xxxx Ticket IDs sorted by BBMP Zone.",
            "Officer console supports inline PDF viewing, map pins & status tracking (SUBMITTED -> RESOLVED).",
        ],
        title_color=NAVY,
    )

    # --- Slide 13: Conclusion & Future Scope ---
    s12 = new_content_slide(prs, "CONCLUSION & FUTURE SCOPE")
    add_card(
        s12, 0.55, 2.0, 5.9, 4.6,
        "Conclusion & Societal Impact",
        [
            "Delivered RoadWatch end-to-end with zero special hardware required.",
            "MobileNetV2 (98.74% Acc) + Grad-CAM makes predictions transparent.",
            "Augmented YOLOv8n achieves 0.7544 test mAP@0.5 (+9.95 pts over baseline).",
            "Automated PDF grievance upload & 16/16 automated pytest suite pass.",
            "Directly advances UN SDGs 3 (Road Safety), 9 (Infrastructure), and 11.",
        ],
        title_color=NAVY,
    )
    add_card(
        s12, 6.75, 2.0, 6.0, 4.6,
        "Limitations & Future Work",
        [
            "2D RGB imagery uses area proxy rather than true physical cavity depth (cm).",
            "Future: Integrate monocular depth estimation (MiDaS / Depth Anything).",
            "Expand training set with night-time, glare, and flooded Indian monsoon roads.",
            "Quantize weights (ONNX / TFLite INT8) for offline mobile field apps.",
            "Plug Open311 webhook into live BBMP Sahaaya / CPGRAMS APIs upon institutional approval.",
        ],
        title_color=ACCENT,
    )

    # --- Slide 14: Thank You ---
    s13 = new_content_slide(prs, "THANK YOU")
    add_card(
        s13, 1.4, 2.25, 10.5, 3.9,
        "RoadWatch — Deep Learning Pothole Detection & Municipal Triage",
        [
            "Team: Rijul Bhattacharjee (1CR25AI095) | Shrijan Kumar Ojha (1CR25AI113) | Ravi Vadoni (1CR25AI094)",
            "Department of Artificial Intelligence and Machine Learning, CMRIT, Bengaluru",
            "Faculty Mentor: Ms. Priya Trivedi | HoD: Dr. Rajalakshmi B",
            "GitHub: https://github.com/rjb2k61/Roadwatch---An-AI-powered-pothole-detection-system.git",
            "Questions & Live Localhost Demonstration Welcome",
        ],
        title_color=NAVY,
    )

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    print(f"Successfully generated CMRIT Final PPTX: {OUT_PPTX} ({OUT_PPTX.stat().st_size:,} bytes, {len(prs.slides)} slides)")


if __name__ == "__main__":
    build_presentation()
