"""
Generate the complete 9-Chapter VTU Mini Project Report Body DOCX
(`RoadWatch_VTU_Report_Body.docx`) using `4._Report_body.docx` as the structural template
and strictly adhering to all VTU/CMRIT typography, figure, table, equation, and citation rules.
"""

import json
from pathlib import Path
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE_DOCX = Path(
    r"C:\Users\Admin\.gemini\antigravity\brain\f39537e2-aa82-4ac4-a197-aa09790eafb1\.user_uploaded\media_1796370830356_bf502e3b.docx"
)
OUT_DOCX = ROOT / "docs" / "RoadWatch_VTU_Report_Body.docx"
FIG_DIR = ROOT / "docs" / "report_figures"
YOLO_RUN_DIR = ROOT / "runs" / "detect" / "roadwatch_yolov8n_aug"


def set_run_font(run, size_pt=12, bold=False, italic=False, color_rgb=(0, 0, 0), font_name="Times New Roman"):
    run.font.name = font_name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), font_name)
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    run.font.color.rgb = RGBColor(*color_rgb)


def set_cell_shading(cell, fill_hex: str):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill_hex)
    tcPr.append(shd)


def set_table_borders(table, color="94A3B8", sz="4"):
    tblPr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), sz)
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), color)
        borders.append(el)
    tblPr.append(borders)


def add_chapter(doc: Document, num: int, title: str, first: bool = False):
    if not first:
        doc.add_page_break()
    p1 = doc.add_paragraph()
    p1.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p1.paragraph_format.space_before = Pt(4)
    p1.paragraph_format.space_after = Pt(4)
    r1 = p1.add_run(f"CHAPTER {num}")
    set_run_font(r1, size_pt=16, bold=True)

    p2 = doc.add_paragraph()
    p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p2.paragraph_format.space_before = Pt(2)
    p2.paragraph_format.space_after = Pt(12)
    r2 = p2.add_run(title.upper())
    set_run_font(r2, size_pt=18, bold=True)


def add_heading(doc: Document, text: str, level: int = 1):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(10 if level == 1 else 7)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    set_run_font(r, size_pt=15 if level == 1 else 14, bold=True)


def add_body(doc: Document, text: str, bold_prefix: str = ""):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_after = Pt(6)
    if bold_prefix:
        rp = p.add_run(bold_prefix)
        set_run_font(rp, size_pt=12, bold=True)
    r = p.add_run(text)
    set_run_font(r, size_pt=12, bold=False)
    return p


def add_bullet(doc: Document, bold_prefix: str, text: str):
    p = doc.add_paragraph(style="List Paragraph")
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.35
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.left_indent = Inches(0.35)
    rb = p.add_run(f"• {bold_prefix}")
    set_run_font(rb, size_pt=12, bold=True)
    rt = p.add_run(text)
    set_run_font(rt, size_pt=12, bold=False)


def add_figure(doc: Document, img_path: Path, caption: str, width_in: float = 5.75):
    if not img_path.exists():
        raise FileNotFoundError(f"Missing figure: {img_path}")
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(3)
    p_img.paragraph_format.keep_with_next = True
    run = p_img.add_run()
    run.add_picture(str(img_path), width=Inches(width_in))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_after = Pt(8)
    rc = p_cap.add_run(caption)
    set_run_font(rc, size_pt=10.5, bold=True, italic=True)


def add_table(doc: Document, caption: str, headers, rows, col_widths=None):
    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(8)
    p_cap.paragraph_format.space_after = Pt(4)
    p_cap.paragraph_format.keep_with_next = True
    rc = p_cap.add_run(caption)
    set_run_font(rc, size_pt=10.5, bold=True)

    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(tbl)

    # Header row
    hdr_cells = tbl.rows[0].cells
    for j, h_text in enumerate(headers):
        hdr_cells[j].text = ""
        set_cell_shading(hdr_cells[j], "1E3A8A")
        hdr_cells[j].vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = hdr_cells[j].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER if j > 0 else WD_ALIGN_PARAGRAPH.LEFT
        r = p.add_run(str(h_text))
        set_run_font(r, size_pt=10, bold=True, color_rgb=(255, 255, 255))
        if col_widths:
            hdr_cells[j].width = Inches(col_widths[j])

    for i, row_data in enumerate(rows):
        row_cells = tbl.rows[i + 1].cells
        bg = "F8FAFC" if i % 2 == 1 else "FFFFFF"
        for j, val in enumerate(row_data):
            row_cells[j].text = ""
            set_cell_shading(row_cells[j], bg)
            row_cells[j].vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = row_cells[j].paragraphs[0]
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(2)
            r = p.add_run(str(val))
            set_run_font(r, size_pt=9.8, bold=False)
            if col_widths:
                row_cells[j].width = Inches(col_widths[j])

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_after = Pt(4)


def add_equation(doc: Document, expr: str, eq_num: str):
    """Add natively typed centered equation with flush-right equation number."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.tab_stops.add_tab_stop(Inches(3.01), WD_TAB_ALIGNMENT.CENTER)
    p.paragraph_format.tab_stops.add_tab_stop(Inches(6.02), WD_TAB_ALIGNMENT.RIGHT)
    r = p.add_run(f"\t{expr}\t({eq_num})")
    set_run_font(r, size_pt=11.5, bold=False, italic=True)


def add_code_block(doc: Document, code_text: str):
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(tbl, color="CBD5E1", sz="4")
    cell = tbl.rows[0].cells[0]
    set_cell_shading(cell, "F1F5F9")
    cell.width = Inches(6.0)
    p = cell.paragraphs[0]
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.15
    r = p.add_run(code_text.strip())
    set_run_font(r, size_pt=8.8, bold=False, color_rgb=(15, 23, 42), font_name="Consolas")
    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(4)


def clear_template_body_and_update_hdr_ftr(doc: Document):
    body = doc._body._body
    for child in list(body):
        if not child.tag.endswith("sectPr"):
            body.remove(child)

    for sec in doc.sections:
        for hdr in (sec.header, sec.first_page_header, sec.even_page_header):
            for p in hdr.paragraphs:
                if "{{Title of the Project}}" in p.text:
                    for r in p.runs:
                        if "{{Title of the Project}}" in r.text:
                            r.text = r.text.replace(
                                "{{Title of the Project}}",
                                "RoadWatch: Pothole Detection from Road Images using Deep Learning",
                            )
                            set_run_font(r, size_pt=9.5, italic=True, color_rgb=(71, 85, 105))
        for ftr in (sec.footer, sec.first_page_footer, sec.even_page_footer):
            for p in ftr.paragraphs:
                for r in p.runs:
                    r.text = r.text.replace("{{dept}}", "AI & ML").replace("{{20**-20**}}", "2025-2026")
                    set_run_font(r, size_pt=9.5, color_rgb=(71, 85, 105))


def build_report_body():
    with open(ROOT / "data" / "metrics_classifier.json", "r", encoding="utf-8") as f:
        mc = json.load(f)
    with open(ROOT / "data" / "metrics_yolo.json", "r", encoding="utf-8") as f:
        my = json.load(f)
    with open(ROOT / "data" / "dataset_summary.json", "r", encoding="utf-8") as f:
        ds = json.load(f)

    doc = Document(str(TEMPLATE_DOCX))
    clear_template_body_and_update_hdr_ftr(doc)

    # =========================================================================
    # CHAPTER 1: INTRODUCTION
    # =========================================================================
    add_chapter(doc, 1, "INTRODUCTION", first=True)

    add_heading(doc, "1.1 Relevance of the Project", level=1)
    add_body(
        doc,
        "Urban and semi-urban roadways serve as the primary arteries of daily commuting, freight logistics, and emergency "
        "services. Across rapidly developing metropolitan regions, seasonal monsoon waterlogging, heavy vehicular axle loads, "
        "and delayed preventive maintenance frequently cause localized asphalt fatigue that rapidly deteriorates into open "
        "potholes. Unremediated potholes endanger two-wheeler riders and pedestrians, damage vehicle suspension assemblies, "
        "reduce average corridor speeds, and increase emergency braking collisions.",
    )
    add_body(
        doc,
        "Official road accident data compiled by the Transport Research Wing of the Ministry of Road Transport and Highways "
        "(MoRTH), Government of India, and tabled in Parliament highlights the growing urgency of automated road hazard "
        "management [1]. Between 2020 and 2024, India recorded 23,056 pothole-related road accidents, resulting in 19,956 injuries "
        "and 9,438 fatalities—an increase of over 53% in annual deaths from 1,555 in 2020 to 2,385 in 2024. As illustrated in "
        "Fig. 1.1, annual fatalities have climbed steadily following pandemic mobility restrictions, underscoring the need for "
        "proactive, data-driven municipal intervention.",
    )
    add_figure(
        doc,
        FIG_DIR / "fig1_1_morth_fatalities.png",
        "Fig. 1.1 Pothole-Related Road Accident Fatalities in India (MoRTH, 2020–2024)",
    )

    add_heading(doc, "1.2 Problem Statement", level=1)
    add_body(
        doc,
        "Municipal corporations and road authorities currently rely on reactive citizen complaints or periodic manual visual "
        "inspections to catalogue pavement damage. Manual patrolling is slow, subjective, and difficult to audit quantitatively, "
        "while specialized laser-profilometer survey vehicles cost millions of rupees and remain impractical for neighborhood "
        "ward roads. Consequently, severe road hazards often remain unprioritized alongside minor cosmetic cracks. There is a "
        "clear societal need for an accessible, camera-only software platform that converts everyday road photographs or dashcam "
        "videos into objective, privacy-safe severity assessments and maintenance work orders.",
    )

    add_heading(doc, "1.3 Objectives", level=1)
    add_body(doc, "The RoadWatch community project addresses the following measurable engineering objectives:")
    add_bullet(doc, "Dataset Consolidation: ", "Assemble a deduplicated, multi-source dataset of 1,826 detection images (5,899 pothole bounding boxes) and 1,047 classification images with zero cross-split leakage.")
    add_bullet(doc, "Two-Stage Computer Vision Pipeline: ", "Train and evaluate a MobileNetV2 classifier with Grad-CAM visual explanations (Stage A) alongside an augmented YOLOv8n object detector (Stage B) plus an offline OpenCV fallback.")
    add_bullet(doc, "Quantitative Severity & SLA Engine: ", "Compute a normalized damaged-area ratio, assign Low/Medium/High severity labels, calculate a 0-100 Repair Priority Score, and map segments to municipal Service-Level Agreements (Stage C).")
    add_bullet(doc, "Privacy Compliance, Full-Stack Deployment & Mock Gov Upload: ", "Integrate automatic face and license-plate redaction, SQLite persistence, interactive Folium GPS mapping, and automated CSV/PDF generation + direct upload to an Open311-compatible Mock Government Portal across both a 6-tab Streamlit portal and FastAPI REST API.")

    add_heading(doc, "1.4 Scope of the Project", level=1)
    add_body(
        doc,
        "RoadWatch operates strictly on 2D RGB road images (JPG, PNG, WEBP) and dashcam video clips (MP4, AVI, MOV) captured "
        "from smartphones or dashboard cameras. To avoid over-engineering within a single-semester academic timeframe, the system "
        "excludes dedicated hardware sensors such as LiDAR, accelerometers, or millimeter-wave radar. All bounding-box area ratios, "
        "surface-area estimates (m^2), and patching cost estimates (INR) are structured strictly as decision-support indicators; "
        "certified municipal civil engineers remain responsible for structural field verification before major asphalt excavation.",
    )

    add_heading(doc, "1.5 Methodology", level=1)
    add_body(
        doc,
        "The project follows an iterative engineering workflow structured across four phases: (1) community problem analysis and "
        "requirement framing; (2) multi-source Kaggle data curation, Pascal VOC XML-to-YOLO format conversion, and MD5 "
        "deduplication; (3) baseline classification training (MobileNetV2), augmented single-stage object detection training "
        "(YOLOv8n), confidence threshold sweeping, and error taxonomy inspection; and (4) modular software integration across "
        "the severity engine, privacy filter, SQLite storage, automated pytest verification suite, and dual web frontends.",
    )

    add_heading(doc, "1.6 Tools and Technologies", level=1)
    add_body(
        doc,
        "Table 1.1 summarizes the open-source languages, deep learning frameworks, web backends, and reporting libraries "
        "utilized to implement RoadWatch end-to-end.",
    )
    add_table(
        doc,
        "Table 1.1 Tools, Frameworks, and Libraries Used in RoadWatch",
        ["Layer / Component", "Tools & Libraries", "Primary Role in System"],
        [
            ["Deep Learning & Vision", "PyTorch, TorchVision, Ultralytics YOLOv8, OpenCV", "MobileNetV2 classification, YOLOv8n detection, fallback contour analysis, Haar redaction"],
            ["Explainability & Math", "Custom Grad-CAM (PyTorch hooks), NumPy, Scikit-learn", "Activation heatmaps, ROC-AUC/F1 metrics, bounding-box geometry"],
            ["Web Application & API", "Streamlit, FastAPI, Uvicorn, Pydantic", "Interactive 6-tab dashboard, Evadus UI (/), Mock Gov Portal (/gov-portal) & REST API"],
            ["Persistence & GIS Mapping", "SQLite3, Pandas, Folium, Pillow", "Municipal inspections & gov_tickets ledgers, EXIF GPS extraction, city map markers"],
            ["Reporting & Verification", "FPDF2, Matplotlib, Pytest, Git", "Automated PDF/CSV work orders, multipart portal upload, 16-test automated suite"],
        ],
        col_widths=[1.6, 2.2, 2.2],
    )

    add_heading(doc, "1.7 Chapter-Wise Summary", level=1)
    add_body(
        doc,
        "Chapter 2 examines the stakeholder ecosystem and community interaction methodology; Chapter 3 surveys prior computer "
        "vision and deep learning studies; Chapter 4 details the project timeline, team roles, and feasibility analysis; "
        "Chapter 5 presents system architecture and mathematical formulations; Chapter 6 describes dataset and module "
        "implementation; Chapter 7 documents test plans and verification outcomes; Chapter 8 evaluates experimental metrics, "
        "confidence sweeps, and failure modes; and Chapter 9 concludes with societal impact and future extensions. In accordance "
        "with VTU academic integrity norms, assistive AI tools were used strictly for drafting support while all datasets, code, "
        "model weights, experimental outputs, and verified citations remain validated by the student team.",
    )

    # =========================================================================
    # CHAPTER 2: COMMUNITY INTERACTION AND PROBLEM ANALYSIS
    # =========================================================================
    add_chapter(doc, 2, "COMMUNITY INTERACTION AND PROBLEM ANALYSIS")

    add_heading(doc, "2.1 Community Profile", level=1)
    add_body(
        doc,
        "The target community encompasses daily urban road users—specifically two-wheeler commuters, college students, ride-share "
        "drivers, and pedestrians—alongside local ward-level road maintenance engineers across East Bengaluru corridors such as "
        "Kundalahalli, ITPL Main Road, and Brookefield. Rapid urban construction, utility trenching, and monsoon runoff place "
        "continuous stress on arterial and feeder roads surrounding educational campuses and technology parks.",
    )

    add_heading(doc, "2.2 Stakeholder Identification", level=1)
    add_bullet(doc, "Daily Commuters & Residents (Primary End Users): ", "Two-wheeler riders and motorists directly exposed to sudden pothole impacts, water-filled surface hazards, and traffic bottlenecks.")
    add_bullet(doc, "Municipal Ward Engineers & Public Works Staff (Decision Makers): ", "Field inspectors and civic officers responsible for triaging citizen complaints and dispatching asphalt repair crews.")
    add_bullet(doc, "Civic & Traffic Safety Volunteers (Contributors): ", "Campus commuters and road-safety groups collecting photographic road-condition evidence across local stretches.")

    add_heading(doc, "2.3 Stakeholder Interaction Process", level=1)
    add_body(
        doc,
        "To connect technological design with ground reality, RoadWatch adopts a closed-loop citizen-to-municipality triage "
        "workflow as depicted in Fig. 2.1. Citizens capture ordinary smartphone photos without specialized sensors; RoadWatch "
        "blurs bystander faces and vehicle plates, scores hazard urgency, and produces structured CSV/PDF dispatches for ward "
        "maintenance crews.",
    )
    add_figure(
        doc,
        FIG_DIR / "fig2_1_community_workflow.png",
        "Fig. 2.1 Community-to-Municipality Closed-Loop Pothole Triage Workflow",
    )

    add_heading(doc, "2.4 Survey Methodology", level=1)
    add_body(
        doc,
        "A structured field inquiry instrument was designed to gather authentic stakeholder feedback across local commuters and "
        "campus faculty/transport coordinators. Key themes include: (Q1) frequency of encountering hazardous potholes on daily "
        "routes, (Q2) willingness to report hazards using a browser photo upload, (Q3) privacy concerns regarding visible number "
        "plates or pedestrians in uploaded street images, and (Q4) utility of GPS-tagged PDF severity reports for municipal follow-up.",
    )
    add_body(
        doc,
        "[TEAM ACTION REQUIRED BEFORE FINAL BINDING: Replace this notice with your team's verified field visit dates, "
        "survey sample count (N), respondent tallies for Q1–Q4, and 1–2 consented photographs of community interaction/road spots "
        "captured by your team. No synthetic survey statistics have been generated or assumed in this document.]",
        bold_prefix="Authentic Field Documentation Note: ",
    )

    add_heading(doc, "2.5 Identified Community Challenges & Finalized Problem Statement", level=1)
    add_bullet(doc, "Lack of Objective Triage: ", "Unstructured WhatsApp or text complaints do not distinguish an ankle-deep cluster of potholes from minor surface wear.")
    add_bullet(doc, "Citizen Privacy Hesitation: ", "Commuters hesitate to submit dashcam stills containing identifiable vehicle registration plates or bystanders.")
    add_bullet(doc, "Fragmented Follow-Up: ", "Municipal teams lack centralized ward maps and cost/area summaries for batch dispatching.")
    add_body(
        doc,
        "Finalized Problem Statement: Design and deploy an open, software-only computer vision web platform that turns ordinary "
        "road photographs into privacy-redacted, explainable, and priority-ranked pothole work orders suitable for municipal "
        "ward engineers.",
    )

    # =========================================================================
    # CHAPTER 3: LITERATURE REVIEW AND EXISTING SOLUTIONS
    # =========================================================================
    add_chapter(doc, 3, "LITERATURE REVIEW AND EXISTING SOLUTIONS")

    add_heading(doc, "3.1 Introduction", level=1)
    add_body(
        doc,
        "Automated pavement condition assessment has evolved significantly over the past fifteen years, progressing from "
        "handcrafted image-processing heuristics and stereo-vision geometry to deep convolutional classifiers and real-time "
        "single-stage object detectors. This chapter reviews landmark peer-reviewed studies and benchmark datasets to identify "
        "practical implementation gaps addressed by RoadWatch.",
    )

    add_heading(doc, "3.2 Review of Existing Solutions", level=1)
    add_body(
        doc,
        "Classical Computer Vision Methods: Koch and Brilakis [2] pioneered automated 2D pavement pothole detection in asphalt "
        "images by combining histogram shape-based thresholding, morphological thinning, elliptic regression, and texture variance "
        "comparison between candidate defect regions and surrounding undamaged pavement. While computationally lightweight and "
        "training-free, purely morphological methods struggle under harsh tree shadows, oil stains, and water reflections.",
    )
    add_body(
        doc,
        "Smartphone Crowdsensing & Deep Object Detectors: Maeda et al. [3] introduced large-scale smartphone-captured road damage "
        "benchmarks (RDD2018), demonstrating that deep neural networks trained on consumer vehicle-mounted camera imagery can "
        "classify longitudinal cracks, transverse cracks, alligator cracks, and potholes. Building on this benchmark, Arya et al. "
        "[4] organized the Global and Crowdsensing-based Road Damage Detection Challenges (GRDDC'2020 and CRDDC'2022), scaling "
        "benchmarks to 26,336 images across three countries and 47,420 images across six countries (India, Japan, Czech Republic, "
        "Norway, United States, and China), establishing YOLO-family and Faster R-CNN ensembles as leading baselines.",
    )
    add_body(
        doc,
        "Lightweight Mobile Backbones, Explainability & YOLOv8 Variants: Dhiman and Klette [5] contrasted stereo-vision depth "
        "methods with learning-based detectors in IEEE Transactions on Intelligent Transportation Systems, highlighting trade-offs "
        "between 3D hardware cost and 2D monocular generalization. For resource-constrained execution, Sandler et al. [6] "
        "proposed MobileNetV2 with inverted residuals and linear bottlenecks, enabling rapid CPU inference, while Selvaraju et al. "
        "[7] introduced Grad-CAM to visualize convolutional spatial attention without architectural modification. Most recently, "
        "Ultralytics YOLOv8 [8] streamlined anchor-free detection, and Bhavana et al. [9] proposed POT-YOLO using edge-segmentation "
        "YOLOv8 enhancements in IEEE Sensors Journal (achieving 97.6% precision and 93.52% recall on their target pavement benchmark).",
    )

    add_heading(doc, "3.3 Comparison of Existing Approaches", level=1)
    add_body(
        doc,
        "Table 3.1 compares classical image processing, smartphone/CNN backbones, two-stage detectors, and modern YOLOv8 pipelines "
        "against municipal deployment requirements.",
    )
    add_table(
        doc,
        "Table 3.1 Comparison of Existing Pothole Detection Approaches",
        ["Reference / Approach", "Core Technique", "Strengths", "Key Limitations"],
        [
            ["Koch & Brilakis [2]", "Histogram thresholding + elliptic morphological regression", "Zero training required; interpretable texture cue", "Sensitive to shadows, puddles, and asphalt patchwork"],
            ["Maeda et al. [3] / Arya et al. [4]", "Smartphone RDD2020/2022 + CNN/YOLO ensembles", "Multi-national dataset diversity; real dashcam perspective", "Heavy multi-model ensembles unsuitable for edge/CPU web portals"],
            ["Dhiman & Klette [5]", "Stereo-vision geometry vs. deep object detectors", "Captures physical road depth profiles", "Requires calibrated stereo rigs unavailable to citizens"],
            ["Bhavana et al. [9]", "POT-YOLO (YOLOv8 + edge segmentation)", "High precision/recall on asphalt cracks & potholes", "Focuses on box accuracy without SLA triage or privacy blurring"],
        ],
        col_widths=[1.3, 1.5, 1.6, 1.6],
    )

    add_heading(doc, "3.4 Identified Research Gap & Proposed Approach", level=1)
    add_body(
        doc,
        "Most academic prototypes terminate once bounding-box mAP is logged in a research notebook. Rarely do prior systems connect "
        "deep detection outputs to: (1) human-interpretable visual verification (Grad-CAM), (2) automatic citizen privacy redaction, "
        "(3) normalized damaged-area severity scoring and municipal SLA urgency queues, and (4) reproducible full-stack REST + web "
        "export tooling. RoadWatch bridges this translation gap by combining MobileNetV2 + Grad-CAM, YOLOv8n (with OpenCV contour "
        "fallback), Haar-cascade privacy redaction, and an end-to-end SQLite/Folium/PDF decision-support suite.",
    )

    # =========================================================================
    # CHAPTER 4: PROJECT PLANNING AND FEASIBILITY ANALYSIS
    # =========================================================================
    add_chapter(doc, 4, "PROJECT PLANNING AND FEASIBILITY ANALYSIS")

    add_heading(doc, "4.1 Project Plan and Timeline", level=1)
    add_body(
        doc,
        "Development was structured across a 14-week VTU Semester 3 community project cycle, summarized in Table 4.1.",
    )
    add_table(
        doc,
        "Table 4.1 14-Week Project Plan and Milestone Schedule",
        ["Phase", "Weeks", "Primary Activities & Deliverables"],
        [
            ["1. Community Study & Scoping", "Weeks 1–3", "Stakeholder analysis, problem framing, VTU 1BCP308 plan formulation"],
            ["2. Dataset Acquisition & Prep", "Weeks 4–5", "Kaggle dataset ingestion, XML-to-YOLO parsing, MD5 cross-split deduplication"],
            ["3. Model Training & Ablations", "Weeks 6–9", "MobileNetV2 (no_aug vs with_aug), YOLOv8n training, confidence sweep & error taxonomy"],
            ["4. Full-Stack Engineering", "Weeks 10–12", "Severity/SLA engine, privacy filter, 6-tab Streamlit UI, FastAPI, Mock Gov Portal & PDF auto-upload"],
            ["5. Verification & Documentation", "Weeks 13–14", "16 automated pytest cases, live HTTP/UI validation, GitHub push, CMRIT Report & PPT"],
        ],
        col_widths=[1.8, 1.0, 3.2],
    )

    add_heading(doc, "4.2 Team Roles and Responsibilities", level=1)
    add_body(doc, "Responsibilities were divided equally across all three student members as listed in Table 4.2.")
    add_table(
        doc,
        "Table 4.2 Team Roles and Responsibilities",
        ["Team Member & USN", "Primary Engineering Focus", "Key Deliverables"],
        [
            ["Rijul Bhattacharjee (1CR25AI095)", "Deep Learning Pipeline, Data Curation & FastAPI Backend", "Kaggle prep scripts, MobileNetV2 + YOLOv8n training, FastAPI/Evadus portal, pytest suite"],
            ["Shrijan Kumar Ojha (1CR25AI113)", "Severity/SLA Engine, Privacy Filter & Streamlit UI", "Stage C severity math, Haar redaction, 6-tab Streamlit dashboard, Folium city mapping"],
            ["Ravi Vadoni (1CR25AI094)", "Database Persistence, PDF/CSV Reporting & Evaluation", "SQLite roadwatch.db schema, FPDF2 work orders, error analysis documentation & report prep"],
        ],
        col_widths=[1.9, 1.9, 2.2],
    )

    add_heading(doc, "4.3 Feasibility Analysis", level=1)
    add_heading(doc, "4.3.1 Technical Feasibility", level=2)
    add_body(
        doc,
        "All model training, evaluation, and inference execute cleanly using Python 3.14, PyTorch CPU wheels, TorchVision "
        "MobileNetV2, and Ultralytics YOLOv8n without requiring cloud GPU subscriptions. Standard Haar cascades and morphological "
        "OpenCV operations keep dependencies self-contained and offline-capable.",
    )
    add_heading(doc, "4.3.2 Economic Feasibility", level=2)
    add_body(
        doc,
        "Total software licensing and dataset acquisition cost is zero INR, leveraging open Kaggle datasets and permissive "
        "open-source Python packages. Municipalities can deploy the portal on existing ward office workstations using ordinary "
        "smartphone photos instead of procuring proprietary laser road-profiling hardware.",
    )
    add_heading(doc, "4.3.3 Operational and Schedule Feasibility", level=2)
    add_body(
        doc,
        "Both citizen uploads (drag-and-drop web form + 1-click synthetic sample demo) and municipal engineer workflows (PDF/CSV "
        "exports, interactive city map, confidence slider) require minimal training. The scoped two-stage architecture fit cleanly "
        "within the 14-week academic semester.",
    )

    add_heading(doc, "4.4 Selection of Final Solution", level=1)
    add_body(
        doc,
        "Table 4.3 evaluates three candidate architectures—rule-based thresholding, heavy two-stage Faster R-CNN, and our hybrid "
        "MobileNetV2 + YOLOv8n cascade—leading to selection of the hybrid two-stage pipeline for optimal CPU latency and visual explainability.",
    )
    add_table(
        doc,
        "Table 4.3 Multi-Criteria Selection of Final Architecture",
        ["Criterion", "Pure OpenCV Heuristics", "Faster R-CNN (ResNet-50)", "MobileNetV2 + YOLOv8n (Selected)"],
        [
            ["Localization Accuracy", "Low on shadows/stains", "High", "Strong (0.7544 test mAP@0.5)"],
            ["CPU Inference Latency", "< 10 ms", "> 600 ms / image", "~18.85 ms YOLO + Grad-CAM explainability"],
            ["Visual Explainability", "Binary contours only", "Boxes only", "Bounding boxes + Stage A Grad-CAM heatmap"],
            ["Offline Resilience", "Standalone", "Fails without weights", "Falls back cleanly to OpenCV blackhat detector"],
        ],
        col_widths=[1.4, 1.4, 1.5, 1.7],
    )

    # =========================================================================
    # CHAPTER 5: SYSTEM DESIGN & ARCHITECTURE
    # =========================================================================
    add_chapter(doc, 5, "SYSTEM DESIGN & ARCHITECTURE")

    add_heading(doc, "5.1 System Architecture", level=1)
    add_body(
        doc,
        "RoadWatch follows a modular layered architecture separating user interfaces (`app.py` and `api.py`) from vision inference "
        "(`src/infer.py`), domain severity logic (`src/severity.py`, `src/urgency.py`), privacy protection (`src/privacy.py`), and "
        "SQLite/PDF persistence (`src/database.py`, `src/report.py`). Fig. 5.1 illustrates the complete data flow from image/video "
        "ingestion to municipal dispatch exports.",
    )
    add_figure(
        doc,
        FIG_DIR / "fig5_1_system_architecture.png",
        "Fig. 5.1 RoadWatch Full-Stack System Architecture",
    )

    add_heading(doc, "5.2 Processing Flowchart and Mathematical Formulation", level=1)
    add_body(
        doc,
        "Fig. 5.2 depicts the sequential decision pipeline from Stage 0 privacy redaction through Stage A screening, Stage B "
        "bounding-box localization, and Stage C severity classification. When YOLOv8n detects K bounding boxes on an image of "
        "dimensions W x H pixels, each box k with coordinates (x_1,k, y_1,k, x_2,k, y_2,k) clipped to image bounds contributes a "
        "pixel area A_k, and total normalized damaged area ratio R_area is computed using Eq. 5.1.",
    )
    add_figure(
        doc,
        FIG_DIR / "fig5_2_pipeline_flowchart.png",
        "Fig. 5.2 Two-Stage Inference and Municipal Severity Assignment Flowchart",
    )
    add_equation(doc, "R_area = (1 / (W * H)) * Sum_{k=1..K} max(0, x_2,k - x_1,k) * max(0, y_2,k - y_1,k)", "5.1")
    add_body(
        doc,
        "As computed in `src/severity.py`, segments with R_area = 0 are labeled 'None', R_area < 0.02 (2%) are labeled 'Low', "
        "0.02 <= R_area < 0.08 (2% to 8%) are labeled 'Medium', and R_area >= 0.08 (>= 8%) are labeled 'High'. To rank competing "
        "road segments fairly on municipal queues, the normalized Repair Priority Score S_priority in [0, 100] combines area "
        "coverage (55% weight, saturating at 1.5 * high_thresh = 12%), pothole multiplicity (25% weight, saturating at 5 potholes), "
        "and maximum detector confidence C_max (20% weight), defined in Eq. 5.2.",
    )
    add_equation(doc, "S_priority = round(min(100, 55 * min(1, R_area / (1.5 * T_high)) + 25 * min(1, K / 5) + 20 * C_max), 1)", "5.2")
    add_body(
        doc,
        "Indicative decision-support patching area A_est (m^2) and material/labor cost estimate C_INR (INR) in `src/urgency.py` "
        "apply a 0.72 elliptical packing factor over an assumed 18.0 m^2 road camera footprint at 1,450 INR/m^2, shown in Eq. 5.3 and Eq. 5.4.",
    )
    add_equation(doc, "A_est = max(0.05, R_area * 18.0 * 0.72)    [for R_area > 0]", "5.3")
    add_equation(doc, "C_INR = round(A_est * 1450.0, 0)", "5.4")

    add_heading(doc, "5.3 System Requirements & Municipal SLA Tiers", level=1)
    add_body(
        doc,
        "Hardware requirements are modest: any 64-bit x86 workstation or laptop with >= 4 GB RAM, 2 GB disk space, and Python 3.10+ "
        "(verified on Python 3.14.7) executes full CPU inference comfortably. Table 5.1 specifies how severity labels and Priority "
        "Scores map deterministically to municipal maintenance SLA tiers in `src/urgency.py`.",
    )
    add_table(
        doc,
        "Table 5.1 Municipal Maintenance SLA Tier Mapping",
        ["Severity / Priority Condition", "Assigned SLA Tier", "Recommended Field Action"],
        [
            ["severity == 'None' or Score <= 0", "Routine Monitoring", "No immediate patching required; retain in seasonal survey"],
            ["severity == 'Low' and Score < 30", "Preventive Seal & Patch (Monthly Queue)", "Crack sealing / surface dressing before monsoon ingress"],
            ["severity == 'Medium' or 30 <= Score < 65", "Scheduled Maintenance (1–2 Weeks)", "Assign to ward crew queue for cold-mix / semi-permanent patch"],
            ["severity == 'High' or Score >= 65", "Immediate Action (< 48 hrs)", "Deploy warning signage and hot-mix asphalt repair within 48 hours"],
        ],
        col_widths=[1.8, 1.9, 2.3],
    )

    add_heading(doc, "5.4 Mock Government Civic Grievance Portal & Automated Upload", level=1)
    add_body(
        doc,
        "Official Indian civic grievance platforms—including BBMP Sahaaya 2.0, Fix My Street, CPGRAMS (pgportal.gov.in), "
        "Swachhata-MoHUA, and NHAI Rajmargyatra—do not publish open public REST APIs for automated third-party ticket "
        "injection and instead enforce mobile OTP login, CAPTCHA gates, or institutional NIC credentials. To complete the "
        "end-to-end automated reporting workflow legally and deterministically, RoadWatch implements an Open311-compatible "
        "Mock Government Civic Grievance Portal (`/gov-portal` and `/api/v1/gov-portal/tickets`). Once ML detection completes, "
        "RoadWatch generates the official FPDF2 report and dispatches it via multipart/form-data HTTP POST (`src/gov_portal.py`), "
        "storing an Open311 JSON payload and assigning sequential ticket references (`BBMP-RW-YYYY-xxxx`) in SQLite (`gov_tickets`), "
        "with automatic `local_direct` persistence fallback if Streamlit runs standalone without the FastAPI server.",
    )

    # =========================================================================
    # CHAPTER 6: IMPLEMENTATION
    # =========================================================================
    add_chapter(doc, 6, "IMPLEMENTATION")

    add_heading(doc, "6.1 Data Curation & Preprocessing Pipeline", level=1)
    add_body(
        doc,
        "Using `scripts/download_kaggle_data.py` and `scripts/prepare_dataset.py`, three public Kaggle datasets were ingested, "
        "normalized, and audited via MD5 hashing to guarantee zero cross-split image leakage. Table 6.1 summarizes source formats "
        "and counts, while Fig. 6.1 visualizes the exact 70% train / 15% validation / 15% test split distribution across both "
        f"Stage B detection ({ds['total_detection_images']:,} images, {ds['total_pothole_instances']:,} bounding boxes) and "
        f"Stage A classification ({ds['total_classification_images']:,} images).",
    )
    add_table(
        doc,
        "Table 6.1 Consolidated Kaggle Dataset Sources and Integrity Checks",
        ["Kaggle Dataset Slug", "Original Format", "Task Usage & Contribution"],
        [
            ["andrewmvd/pothole-detection", "Pascal VOC XML", "Converted to normalized YOLO bounding boxes (CC0 Public Domain)"],
            ["anggadwisunarto/potholes-detection-yolov8", "YOLOv8 TXT", "Pre-annotated YOLO labels & clean road negatives (236 total negatives)"],
            ["atulyakumar98/pothole-detection-dataset", "Image Folders (normal/potholes)", "Stage A MobileNetV2 binary split (349 normal, 698 pothole = 1,047)"],
        ],
        col_widths=[2.1, 1.4, 2.5],
    )
    add_figure(
        doc,
        FIG_DIR / "fig6_1_dataset_distribution.png",
        "Fig. 6.1 Consolidated Detection and Classification Dataset Split Distribution",
    )

    add_heading(doc, "6.2 Stage A: MobileNetV2 Classifier & Grad-CAM Explainability", level=1)
    add_body(
        doc,
        "`scripts/train_classifier.py` fine-tunes ImageNet-pretrained `torchvision.models.mobilenet_v2` with a 2-class linear "
        "classification head (`classifier[1]`), saving checkpoints to `models/classifier_mobilenetv2.pt`. During inference, "
        "`src/gradcam.py` attaches forward and backward hooks onto the final convolutional block (`features[-1]`) to compute "
        "channel-weighted activation maps overlaid onto the RGB pavement image via a JET colormap.",
    )

    add_heading(doc, "6.3 Stage B: YOLOv8n Object Detector & Offline OpenCV Fallback", level=1)
    add_body(
        doc,
        "`scripts/train_yolo.py` trains Ultralytics `yolov8n.pt` at 416x416 resolution across 20 epochs with photometric/geometric "
        "augmentations (`best.pt`). Crucially, `src/infer.py` implements `_heuristic_contour_detect` combining multi-scale "
        "morphological blackhat filtering with road-median luminance contrast (ignoring the upper 20% horizon) so the application "
        "remains functional even in constrained environments without custom weights.",
    )

    add_heading(doc, "6.4 Stage C: Privacy Redaction, Web UI, REST API & Mock Gov Portal", level=1)
    add_body(
        doc,
        "In `src/privacy.py`, OpenCV Haar cascades (`haarcascade_frontalface_default.xml` and `haarcascade_russian_plate_number.xml`) "
        "automatically Gaussian-blur faces and license plates prior to image display or PDF export. Application access is served "
        "simultaneously through a 6-tab Evadus-themed Streamlit application (`app.py`: Single Inspection, Batch Survey, Video "
        "Scan, City Map & History, Model Benchmarks, and Mock Gov Portal) and an asynchronous FastAPI service (`api.py` exposing "
        "`/`, `/gov-portal`, `/api/v1/health`, `/api/v1/analyze`, `/api/v1/sample-demo`, `/api/v1/benchmarks`, "
        "`/api/v1/inspections`, `/api/v1/gov-portal/tickets`, `/api/v1/grievance/submit-result`, and `/api/v1/grievance/auto-submit`) "
        "backed by SQLite (`inspections` and `gov_tickets`), Open311 PDF upload helpers (`src/gov_portal.py`), and `static/gov_portal.html`.",
    )

    # =========================================================================
    # CHAPTER 7: TESTING
    # =========================================================================
    add_chapter(doc, 7, "TESTING")

    add_heading(doc, "7.1 Test Plan & Strategy", level=1)
    add_body(
        doc,
        "Verification follows a layered automated testing strategy implemented in `tests/test_roadwatch.py` via `pytest`, "
        "spanning unit verification of mathematical equations, privacy shape preservation, SQLite CRUD lifecycle, end-to-end "
        "trained weight inference, PDF/CSV serialization, and FastAPI endpoint validation via `TestClient`.",
    )

    add_heading(doc, "7.2 Representative Test Cases & Execution Results", level=1)
    add_body(
        doc,
        "Table 7.1 documents the 16 automated test functions executed after integrating the Mock Government Portal and automated "
        "PDF upload flow. All 16 test cases passed without skipped or relaxed assertions (`16 passed` via "
        "`pytest roadwatch/tests/test_roadwatch.py -v`). Additionally, live server verification confirmed `/gov-portal` (HTTP 200), "
        "1-shot `/api/v1/grievance/auto-submit` creating ticket `BBMP-RW-2026-0001`, inline PDF serving (`application/pdf`, `%PDF-`), "
        "and Streamlit `AppTest` executing all 6 tabs with zero exceptions.",
    )
    add_table(
        doc,
        "Table 7.1 Representative Test Cases and Automated Verification Results",
        ["Test Function (`tests/test_roadwatch.py`)", "Target Module", "Verified Behavior & Expected Outcome", "Status"],
        [
            ["test_classify_ratio_thresholds", "src/severity.py", "Low (<2%), Medium (2-8%), High (>8%) boundary logic", "Pass"],
            ["test_urgency_and_cost_estimation", "src/urgency.py", "SLA tier labels, packing factor 0.72, INR cost math", "Pass"],
            ["test_compute_box_area_clipping", "src/severity.py", "Out-of-bounds box clipping and validation errors", "Pass"],
            ["test_evaluate_severity_empty_and_populated", "src/severity.py", "Zero-box vs. multi-box priority score aggregation", "Pass"],
            ["test_validate_file & test_privacy_redaction", "src/preprocess.py, privacy.py", "File size/type rejection & BGR/RGB shape preservation", "Pass"],
            ["test_sqlite_database_lifecycle", "src/database.py", "Insert, query, status update, and delete persistence", "Pass"],
            ["test_heuristic_fallback_on_synthetic_dark_depression", "src/infer.py", "Offline OpenCV detection when custom weights absent", "Pass"],
            ["test_trained_models_and_gradcam_performance", "src/infer.py, gradcam.py", "Real YOLOv8n + MobileNetV2 + Grad-CAM overlay integrity", "Pass"],
            ["test_csv_and_pdf_report_generation", "src/report.py", "Valid non-empty CSV bytes and `%PDF-` binary output", "Pass"],
            ["test_evaluation_tables & test_fastapi_endpoints", "src/evaluation_data.py, api.py", "JSON metrics schema & HTTP 200 across API routes", "Pass"],
            ["test_gov_tickets_db_lifecycle", "src/database.py", "gov_tickets CRUD, ticket_ref generation & status updates", "Pass"],
            ["test_gov_portal_api_pdf_upload_and_status", "api.py, static/gov_portal.html", "Multipart PDF upload (201), inline PDF fetch & PATCH status", "Pass"],
            ["test_grievance_auto_submit_endpoint", "api.py, src/gov_portal.py", "1-shot ML detection -> PDF generation -> Mock Gov ticket", "Pass"],
            ["test_upload_report_fallback_when_api_offline", "src/gov_portal.py", "Graceful local_direct fallback when HTTP server offline", "Pass"],
        ],
        col_widths=[1.9, 1.3, 2.2, 0.6],
    )

    # =========================================================================
    # CHAPTER 8: RESULTS AND DISCUSSION
    # =========================================================================
    add_chapter(doc, 8, "RESULTS AND DISCUSSION")

    add_heading(doc, "8.1 Functional Results & Live Output Analysis", level=1)
    add_body(
        doc,
        "Fig. 8.1 demonstrates live end-to-end execution of the trained RoadWatch pipeline on an unseen Kaggle test image "
        "(`andrewmvd_test_00005.png`). Stage B (`best.pt`) localizes 5 distinct potholes with bounding boxes tagged per severity, "
        "yielding a cumulative damaged-area ratio of 17.62% (`High` severity) and a Priority Score of 95.8/100 (`Immediate Action "
        "< 48 hrs`). Simultaneously, Stage A MobileNetV2 predicts pothole presence at 99.9% probability while Grad-CAM visually "
        "highlights the fractured asphalt cavities responsible for the classification decision.",
    )
    add_figure(
        doc,
        FIG_DIR / "fig8_1_live_inference_demo.png",
        "Fig. 8.1 Live End-to-End Inference Output and Grad-CAM Explanation on Test Image",
    )

    add_heading(doc, "8.2 Quantitative Model Performance Evaluation", level=1)
    add_body(
        doc,
        "Stage A Classification Ablation: Table 8.1 reports held-out test performance (`n = 159`: 53 normal, 106 pothole) from "
        "`data/metrics_classifier.json`. Both configurations achieve > 0.999 ROC-AUC with ~10.3 ms CPU inference latency. "
        "The augmented checkpoint (`with_aug`) was deployed for stronger spatial robustness on varied road angles, yielding "
        "98.74% accuracy and confusion matrix [[52, 1], [1, 105]].",
    )
    add_table(
        doc,
        "Table 8.1 Stage A MobileNetV2 Classifier Quantitative Evaluation (Test Split, n=159)",
        ["Configuration", "Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "CPU Latency (ms)"],
        [
            [
                "MobileNetV2 (no_aug)",
                f"{mc['no_aug']['test']['accuracy']:.4f}",
                f"{mc['no_aug']['test']['precision']:.4f}",
                f"{mc['no_aug']['test']['recall']:.4f}",
                f"{mc['no_aug']['test']['f1']:.4f}",
                f"{mc['no_aug']['test']['roc_auc']:.4f}",
                f"{mc['no_aug']['test']['cpu_latency_ms']:.2f}",
            ],
            [
                "MobileNetV2 (with_aug, Deployed)",
                f"{mc['with_aug']['test']['accuracy']:.4f}",
                f"{mc['with_aug']['test']['precision']:.4f}",
                f"{mc['with_aug']['test']['recall']:.4f}",
                f"{mc['with_aug']['test']['f1']:.4f}",
                f"{mc['with_aug']['test']['roc_auc']:.4f}",
                f"{mc['with_aug']['test']['cpu_latency_ms']:.2f}",
            ],
        ],
        col_widths=[1.7, 0.7, 0.7, 0.7, 0.7, 0.75, 0.75],
    )

    add_body(
        doc,
        "Stage B Detection Training & Validation: Fig. 8.2 presents the real 20-epoch Ultralytics training and validation "
        "loss/metric curves (`box_loss`, `cls_loss`, `dfl_loss`, mAP@0.5, mAP@0.5:0.95) for `yolov8n_with_aug` at 416x416, "
        "reaching validation mAP@0.5 = 0.6655 and mAP@0.5:0.95 = 0.4062. Fig. 8.3 displays the corresponding validation "
        "Precision–Recall curve.",
    )
    add_figure(
        doc,
        YOLO_RUN_DIR / "results.png",
        "Fig. 8.2 YOLOv8n Training and Validation Loss / mAP Curves (20 Epochs)",
    )
    add_figure(
        doc,
        YOLO_RUN_DIR / "BoxPR_curve.png",
        "Fig. 8.3 YOLOv8n Precision–Recall Curve on Validation Split",
        width_in=4.8,
    )

    add_heading(doc, "8.3 Comparative Ablation, Confidence Sweep & Error Analysis", level=1)
    add_body(
        doc,
        "Table 8.2 compares `yolov8n_no_aug` (15 epochs) against `yolov8n_with_aug` (20 epochs) on the unseen 274-image test split "
        "(828 ground-truth potholes). Data augmentation yields a substantial +9.95 percentage-point improvement in mAP@0.5 "
        "(0.6549 -> 0.7544) and +5.11 points in F1-score while maintaining 18.85 ms average CPU inference latency. (A heavier "
        "`yolov8s` variant was bypassed to stay within local CPU training budgets.)",
    )
    t_no = my["yolov8n_no_aug"]["test"]
    t_aug = my["yolov8n_with_aug"]["test"]
    add_table(
        doc,
        "Table 8.2 Stage B YOLOv8n Object Detector Ablation on Test Split (n=274, 828 boxes)",
        ["Model Variant", "Epochs", "Precision", "Recall", "F1-Score", "mAP@0.5", "mAP@0.5:0.95", "Latency (ms)"],
        [
            ["YOLOv8n (no_aug)", "15", f"{t_no['precision']:.4f}", f"{t_no['recall']:.4f}", f"{t_no['f1']:.4f}", f"{t_no['map50']:.4f}", f"{t_no['map50_95']:.4f}", f"{t_no['cpu_latency_ms']:.2f}"],
            ["YOLOv8n (with_aug, Deployed)", "20", f"{t_aug['precision']:.4f}", f"{t_aug['recall']:.4f}", f"{t_aug['f1']:.4f}", f"{t_aug['map50']:.4f}", f"{t_aug['map50_95']:.4f}", f"{t_aug['cpu_latency_ms']:.2f}"],
        ],
        col_widths=[1.45, 0.55, 0.68, 0.65, 0.68, 0.68, 0.72, 0.6],
    )

    add_body(
        doc,
        "Fig. 8.4 and Table 8.3 show how municipal engineers can tune the confidence slider in RoadWatch across 0.15–0.75: "
        "threshold 0.25 maximizes F1 (0.7232), while the default operating point 0.35 balances 80.96% precision with 63.16% recall "
        "(123 false positives vs. 334 at 0.15) to avoid overwhelming maintenance crews with false alerts.",
    )
    add_figure(
        doc,
        FIG_DIR / "fig8_4_confidence_sweep.png",
        "Fig. 8.4 YOLOv8n Precision–Recall–F1 Trade-Off Across Confidence Thresholds",
    )
    sweep_rows = [
        [f"{r['threshold']:.2f}", f"{r['precision']:.4f}", f"{r['recall']:.4f}", f"{r['f1']:.4f}", r["tp"], r["fp"], r["fn"]]
        for r in my["confidence_sweep"]
    ]
    add_table(
        doc,
        "Table 8.3 Confidence Threshold Sweep on Test Split (828 Ground-Truth Boxes)",
        ["Conf Threshold", "Precision", "Recall", "F1-Score", "True Positives", "False Positives", "False Negatives"],
        sweep_rows,
        col_widths=[0.95, 0.8, 0.75, 0.75, 0.9, 0.9, 0.95],
    )

    add_body(
        doc,
        "Fig. 8.5 inspects four actual test-set error analysis cases stored in `docs/error_analysis/`. Primary failure modes "
        "occur in dense, heavily fractured multi-pothole scenes (`anggad_test_00067.jpg`, `00049.jpg`, `00050.jpg`) where "
        "tiny background cavities are missed (FN) or sealed asphalt patches mimic shallow depressions (FP).",
    )
    add_figure(
        doc,
        FIG_DIR / "fig8_5_error_analysis_montage.png",
        "Fig. 8.5 Representative Test-Set Error Analysis Montage (Green=GT, Red=Prediction)",
    )

    add_heading(doc, "8.4 Discussion & Limitations", level=1)
    add_body(
        doc,
        "RoadWatch achieves practical real-time screening on ordinary CPU hardware without specialized depth sensors. Known "
        "limitations include: (1) 2D monocular cameras cannot directly measure physical pothole depth in centimeters, making surface "
        "area a visual proxy; (2) severe night-time low-light or muddy flooded surfaces degrade detection confidence; and (3) "
        "patched bitumen seams occasionally induce low-confidence false positives below threshold 0.30.",
    )

    # =========================================================================
    # CHAPTER 9: CONCLUSION AND FUTURE WORK
    # =========================================================================
    add_chapter(doc, 9, "CONCLUSION AND FUTURE WORK")

    add_heading(doc, "9.1 Contribution to the Community & Key Learnings", level=1)
    add_body(
        doc,
        "RoadWatch delivers a low-cost, privacy-aware, end-to-end civic software tool enabling citizens and ward engineers to "
        "document, explain, prioritize, and dispatch road pothole repairs from ordinary smartphone images. Through this project, "
        "the team gained practical mastery over cross-dataset deduplication, CNN transfer learning, Grad-CAM explainability, "
        "anchor-free YOLOv8 evaluation, REST API engineering, and automated regression testing.",
    )

    add_heading(doc, "9.2 Conclusion & Future Work", level=1)
    add_body(
        doc,
        "All core objectives of the RoadWatch community mini project were fulfilled: Stage A achieved 98.74% test accuracy and "
        "0.9995 ROC-AUC, Stage B achieved 0.7544 mAP@0.5 at 18.85 ms CPU latency, Stage C unified severity/SLA triage with "
        "automated PDF generation and direct upload to an Open311-compatible Mock Government Portal, and all 16 automated software "
        "tests passed. Future enhancements include: (1) monocular depth-estimation integration (e.g., Depth Anything / MiDaS) to "
        "estimate cavity volume alongside 2D area; (2) fine-tuning on night-time and monsoon-wet Indian road imagery; (3) INT8 "
        "ONNX/TFLite quantization for offline Android edge deployment; and (4) swapping the Mock Gov Portal webhook URL for live "
        "BBMP Sahaaya / CPGRAMS APIs once institutional MoU credentials are approved.",
    )

    # =========================================================================
    # REFERENCES (IEEE STYLE)
    # =========================================================================
    doc.add_page_break()
    p_ref = doc.add_paragraph()
    p_ref.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_ref.paragraph_format.space_after = Pt(12)
    r_ref = p_ref.add_run("REFERENCES")
    set_run_font(r_ref, size_pt=18, bold=True)

    refs = [
        "[1] Ministry of Road Transport and Highways (MoRTH), Transport Research Wing, Government of India, \"Road Accidents in India — Pothole-Related Accident & Fatality Statistics (2020–2024),\" Parliamentary Data Releases, 2025.",
        "[2] C. Koch and I. Brilakis, \"Pothole detection in asphalt pavement images,\" Advanced Engineering Informatics, vol. 25, no. 3, pp. 507–515, 2011.",
        "[3] H. Maeda, Y. Sekimoto, T. Seto, T. Kashiyama, and H. Omata, \"Road Damage Detection Using Deep Neural Networks with Images Captured Through a Smartphone,\" Computer-Aided Civil and Infrastructure Engineering, vol. 33, no. 12, pp. 1127–1141, 2018.",
        "[4] D. Arya, H. Maeda, S. K. Ghosh, D. Toshniwal, H. Omata, T. Kashiyama, and Y. Sekimoto, \"Crowdsensing-based Road Damage Detection Challenge (CRDDC'2022),\" in Proc. IEEE Int. Conf. on Big Data (Big Data), pp. 6378–6386, 2022.",
        "[5] A. Dhiman and R. Klette, \"Pothole Detection Using Computer Vision and Learning,\" IEEE Transactions on Intelligent Transportation Systems, vol. 21, no. 8, pp. 3536–3550, 2020.",
        "[6] M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, and L.-C. Chen, \"MobileNetV2: Inverted Residuals and Linear Bottlenecks,\" in Proc. IEEE/CVF Conf. on Computer Vision and Pattern Recognition (CVPR), pp. 4510–4520, 2018.",
        "[7] R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh, and D. Batra, \"Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization,\" in Proc. IEEE Int. Conf. on Computer Vision (ICCV), pp. 618–626, 2017.",
        "[8] G. Jocher, A. Chaurasia, and J. Qiu, \"Ultralytics YOLOv8,\" Version 8.0.0, 2023. [Online]. Available: https://github.com/ultralytics/ultralytics",
        "[9] N. Bhavana, M. M. Kodabagi, B. M. Kumar, P. Ajay, N. Muthukumaran, and A. Ahilan, \"POT-YOLO: Real-Time Road Potholes Detection Using Edge Segmentation-Based Yolo V8 Network,\" IEEE Sensors Journal, 2024.",
        "[10] Kaggle Open Datasets: \"andrewmvd/pothole-detection\" (CC0 Public Domain), \"anggadwisunarto/potholes-detection-yolov8\", and \"atulyakumar98/pothole-detection-dataset\".",
    ]
    for rf in refs:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.line_spacing = 1.35
        p.paragraph_format.space_after = Pt(5)
        p.paragraph_format.left_indent = Inches(0.35)
        p.paragraph_format.first_line_indent = Inches(-0.35)
        r = p.add_run(rf)
        set_run_font(r, size_pt=11.5, bold=False)

    # =========================================================================
    # APPENDIX A
    # =========================================================================
    doc.add_page_break()
    p_app = doc.add_paragraph()
    p_app.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_app.paragraph_format.space_after = Pt(12)
    r_app = p_app.add_run("APPENDIX A: REPOSITORY, SETUP & KEY SNIPPETS")
    set_run_font(r_app, size_pt=18, bold=True)

    add_heading(doc, "A.1 GitHub Repository & Project Artifacts", level=1)
    add_body(doc, "Complete source code, trained checkpoints, automated test suite, and project plans are hosted at:")
    add_bullet(doc, "GitHub Repository: ", "https://github.com/rjb2k61/Roadwatch---An-AI-powered-pothole-detection-system.git")
    add_bullet(doc, "Trained Weights: ", "models/classifier_mobilenetv2.pt (9.15 MB) and models/best.pt (6.47 MB)")

    add_heading(doc, "A.2 Installation and Local Execution Instructions", level=1)
    add_code_block(
        doc,
        """# Navigate into repository directory
cd roadwatch

# Install dependencies (Python 3.10+ / verified on Python 3.14)
python -m pip install -r requirements.txt

# Run automated pytest verification suite (16 tests)
python -m pytest tests/test_roadwatch.py -v

# Launch interactive 6-tab Streamlit Dashboard (http://localhost:8501)
python -m streamlit run app.py

# Launch FastAPI REST API + Evadus UI + Mock Gov Portal (/, /gov-portal, /docs)
python -m uvicorn api:app --port 8000""",
    )

    add_heading(doc, "A.3 Core Severity & Priority Scoring Snippet (`src/severity.py`)", level=1)
    add_code_block(
        doc,
        """def compute_priority_score(count: int, total_ratio: float, max_confidence: float,
                           high_thresh: float = 0.08) -> float:
    if count <= 0 or total_ratio <= 0.0:
        return 0.0
    saturation_ratio = max(high_thresh * 1.5, 0.01)
    area_component = min(1.0, total_ratio / saturation_ratio) * 55.0
    count_component = min(1.0, count / 5.0) * 25.0
    conf_component = max(0.0, min(1.0, max_confidence)) * 20.0
    return round(min(100.0, max(0.0, area_component + count_component + conf_component)), 1)""",
    )

    OUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUT_DOCX))
    print(f"Successfully generated Report Body DOCX: {OUT_DOCX} ({OUT_DOCX.stat().st_size:,} bytes)")


if __name__ == "__main__":
    build_report_body()
