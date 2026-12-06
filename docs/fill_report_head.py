"""
Populate the official VTU Mini Project Report Head ODT template
(`2._VTU_mini_project_report_head.odt`) using lxml DOM operations while preserving all
CMRIT/VTU formatting, logos, headers, footers, margins, and Roman page numbers.
"""

from copy import deepcopy
from pathlib import Path
import re
import zipfile
from lxml import etree

TEMPLATE_ODT = Path(
    r"C:\Users\Admin\.gemini\antigravity\brain\f39537e2-aa82-4ac4-a197-aa09790eafb1\.user_uploaded\media_1796370830356_932ce049.odt"
)
OUT_ODT = Path(__file__).resolve().parent / "RoadWatch_VTU_Report_Head.odt"

TEXT_NS = "urn:oasis:names:tc:opendocument:xmlns:text:1.0"
TABLE_NS = "urn:oasis:names:tc:opendocument:xmlns:table:1.0"
OFFICE_NS = "urn:oasis:names:tc:opendocument:xmlns:office:1.0"

ABSTRACT_TEXT = (
    "Road surface deterioration and undetected potholes pose a severe threat to commuter safety and municipal "
    "infrastructure, particularly for two-wheeler riders across urban corridors. Conventional road inspection relies "
    "on manual visual patrols or costly laser-equipped survey vans, which lack scalability and lead to delayed, "
    "unprioritized maintenance. This community project presents RoadWatch, a full-stack computer vision and civic "
    "grievance platform designed to turn ordinary road photographs and dashcam video frames into explainable inspection "
    "reports without specialized hardware. The proposed system implements a two-stage deep learning pipeline trained on "
    "a consolidated, deduplicated benchmark of 1,826 detection images (5,899 annotated potholes) and 1,047 classification "
    "images. Stage A employs a MobileNetV2 classifier with Grad-CAM visual explanations (98.74% test accuracy, 0.9995 "
    "ROC-AUC), while Stage B deploys an augmented YOLOv8n object detector (0.7544 test mAP@0.5, 0.7104 F1-score, "
    "18.85 ms average CPU latency). Stage C redacts faces and license plates, computes a normalized damaged-area "
    "severity ratio and 0-100 repair priority score, generates formatted PDF reports, and automatically uploads complaints "
    "to an integrated Open311-compatible Mock Government Portal (since live civic portals lack open public REST APIs), "
    "complete with Streamlit and FastAPI dashboards, SQLite ticket tracking, and interactive Folium GIS mapping."
)

TEAM = [
    ("Rijul Bhattacharjee", "1CR25AI095"),
    ("Shrijan Kumar Ojha", "1CR25AI113"),
    ("Ravi Vadoni", "1CR25AI094"),
]


def set_cell_text(cell, new_text: str):
    """Replace text inside the first paragraph/span of an ODT table cell while keeping style."""
    ps = cell.findall(f"{{{TEXT_NS}}}p")
    if not ps:
        p = etree.SubElement(cell, f"{{{TEXT_NS}}}p")
        p.text = new_text
        return
    p = ps[0]
    spans = p.findall(f"{{{TEXT_NS}}}span")
    if spans:
        style_attr = dict(spans[0].attrib)
        for child in list(p):
            p.remove(child)
        p.text = None
        sp = etree.SubElement(p, f"{{{TEXT_NS}}}span", attrib=style_attr)
        sp.text = new_text
    else:
        for child in list(p):
            p.remove(child)
        p.text = new_text
    for extra_p in ps[1:]:
        cell.remove(extra_p)


def rebuild_two_col_table(table, entries, skip_header=True):
    """Rebuild rows of a 2-column ODT table cloning formatting from a sample data row."""
    rows = table.findall(f"{{{TABLE_NS}}}table-row")
    if not rows:
        return
    template_row = deepcopy(rows[1] if (skip_header and len(rows) > 1) else rows[0])
    start_idx = 1 if skip_header else 0
    for r in rows[start_idx:]:
        table.remove(r)
    for col1, col2 in entries:
        new_row = deepcopy(template_row)
        cells = new_row.findall(f"{{{TABLE_NS}}}table-cell")
        if len(cells) >= 1:
            set_cell_text(cells[0], col1)
        if len(cells) >= 2:
            set_cell_text(cells[1], col2)
        table.append(new_row)


def build_report_head():
    with zipfile.ZipFile(TEMPLATE_ODT, "r") as zin:
        xml_bytes = zin.read("content.xml")

    root = etree.fromstring(xml_bytes)

    # 1. Remove ODF instruction comments (<office:annotation> & <office:annotation-end>) safely via DOM
    for tag in (f"{{{OFFICE_NS}}}annotation", f"{{{OFFICE_NS}}}annotation-end"):
        for ann in root.findall(f".//{tag}"):
            parent = ann.getparent()
            if parent is not None:
                # Preserve tail text if any!
                if ann.tail:
                    prev = ann.getprevious()
                    if prev is not None:
                        prev.tail = (prev.tail or "") + ann.tail
                    else:
                        parent.text = (parent.text or "") + ann.tail
                parent.remove(ann)

    # 2. Remove 4th Cover Student paragraph (keep 3 students)
    cover_student_paras = [
        p for p in root.findall(f".//{{{TEXT_NS}}}p")
        if "{{FULL NAME}}" in "".join(p.itertext()) and "{{USN}}" in "".join(p.itertext())
    ]
    for idx, p in enumerate(cover_student_paras):
        if idx < len(TEAM):
            name, usn = TEAM[idx]
            spans = p.findall(f"{{{TEXT_NS}}}span")
            attr = dict(spans[0].attrib) if spans else {}
            for c in list(p):
                p.remove(c)
            p.text = None
            sp = etree.SubElement(p, f"{{{TEXT_NS}}}span", attrib=attr)
            sp.text = f"{name} ({usn})"
        else:
            p.getparent().remove(p)

    # 3. Handle Certificate 4-student paragraph + Table1 designations
    for p in root.findall(f".//{{{TEXT_NS}}}p"):
        full = "".join(p.itertext())
        if "{{Student name 1}}" in full:
            # Replace placeholder runs inside spans directly
            for sp in p.findall(f".//{{{TEXT_NS}}}span"):
                t = sp.text or ""
                if "{{Student name 1}}" in t:
                    sp.text = "Rijul Bhattacharjee"
                elif "{{Student name 2}}" in t:
                    sp.text = "Shrijan Kumar Ojha"
                elif "{{Student name 3}}" in t:
                    sp.text = "Ravi Vadoni"
                elif "{{Student name 4}}" in t:
                    sp.text = ""
                elif t == ", {{USN}}, ":
                    # Match by preceding sibling text
                    prev = sp.getprevious()
                    pt = prev.text if prev is not None and prev.text else ""
                    if "Rijul" in pt:
                        sp.text = " (1CR25AI095), "
                    elif "Shrijan" in pt:
                        sp.text = " (1CR25AI113), and "
                elif t == ", {{USN}} ":
                    sp.text = " (1CR25AI094)"
                elif ", {{USN}},,bonafide" in t:
                    sp.text = t.replace(", {{USN}},,bonafide", ", bonafide")

    # 4. Handle Table1 (Certificate signatures), Table2 (Declaration), TOC/LOF/LOT/Abbr tables
    for tbl in root.iter(f"{{{TABLE_NS}}}table"):
        tname = tbl.attrib.get(f"{{{TABLE_NS}}}name")
        if tname == "Table1":
            cells = tbl.findall(f".//{{{TABLE_NS}}}table-cell")
            if len(cells) >= 2:
                for sp in cells[0].iter(f"{{{TEXT_NS}}}span"):
                    if sp.text and "{{Designation}}" in sp.text:
                        sp.text = sp.text.replace("{{Designation}}", "Assistant Professor")
                for sp in cells[1].iter(f"{{{TEXT_NS}}}span"):
                    if sp.text and "{{Designation}}" in sp.text:
                        sp.text = sp.text.replace("{{Designation}}", "Professor & Head")
        elif tname == "Table2":
            entries = [(f"{name} ({usn})", "__________________") for name, usn in TEAM]
            rebuild_two_col_table(tbl, entries, skip_header=False)
        elif tname == "Table3":
            toc_entries = [
                ("Certificate", "ii"),
                ("Declaration", "iii"),
                ("Abstract", "iv"),
                ("Acknowledgement", "v"),
                ("Table of Contents", "vi"),
                ("List of Figures", "viii"),
                ("List of Tables", "ix"),
                ("List of Abbreviations", "x"),
                ("Chapter 1: INTRODUCTION", "1"),
                ("  1.1 Relevance of the Project", "1"),
                ("  1.2 Problem Statement", "2"),
                ("  1.3 Objectives", "3"),
                ("  1.4 Scope of the Project", "3"),
                ("  1.5 Methodology", "4"),
                ("  1.6 Tools and Technologies", "4"),
                ("  1.7 Chapter-Wise Summary", "5"),
                ("Chapter 2: COMMUNITY INTERACTION AND PROBLEM ANALYSIS", "6"),
                ("  2.1 Community Profile", "6"),
                ("  2.2 Stakeholder Identification", "6"),
                ("  2.3 Stakeholder Interaction Process", "7"),
                ("  2.4 Survey Methodology", "7"),
                ("  2.5 Observations & Community Challenges", "8"),
                ("  2.6 Finalized Problem Statement", "8"),
                ("Chapter 3: LITERATURE REVIEW AND EXISTING SOLUTIONS", "9"),
                ("  3.1 Introduction", "9"),
                ("  3.2 Review of Existing Solutions", "9"),
                ("  3.3 Related Case Studies", "10"),
                ("  3.4 Comparison of Existing Approaches", "11"),
                ("  3.5 Identified Research Gap", "11"),
                ("  3.6 Proposed Approach", "12"),
                ("Chapter 4: PROJECT PLANNING AND FEASIBILITY ANALYSIS", "13"),
                ("  4.1 Project Plan and Timeline", "13"),
                ("  4.2 Team Roles and Responsibilities", "14"),
                ("  4.3 Work Breakdown Structure", "14"),
                ("  4.4 Feasibility Analysis", "15"),
                ("  4.5 Alternative Solutions & Final Selection", "16"),
                ("Chapter 5: SYSTEM DESIGN & ARCHITECTURE", "17"),
                ("  5.1 System Architecture", "17"),
                ("  5.2 Processing Flowchart & Equations", "18"),
                ("  5.3 System Requirements & Tech Stack", "19"),
                ("  5.4 Mock Government Portal & Automated Upload", "19"),
                ("  5.5 Expected Benefits to the Community", "20"),
                ("Chapter 6: IMPLEMENTATION", "21"),
                ("  6.1 Data Curation & Preprocessing Pipeline", "21"),
                ("  6.2 Stage A: MobileNetV2 Classifier & Grad-CAM", "22"),
                ("  6.3 Stage B: YOLOv8n Detector & OpenCV Fallback", "23"),
                ("  6.4 Stage C: Severity, SLA Engine & Web Platform", "24"),
                ("Chapter 7: TESTING", "26"),
                ("  7.1 Test Strategy & Cases", "26"),
                ("  7.2 Functional, Integration & System Testing", "27"),
                ("  7.3 Test Suite Verification Results", "28"),
                ("Chapter 8: RESULTS AND DISCUSSION", "29"),
                ("  8.1 Functional Results & UI Output", "29"),
                ("  8.2 Quantitative Model Performance", "30"),
                ("  8.3 Comparative Ablation & Error Analysis", "31"),
                ("  8.4 Discussion & Limitations", "32"),
                ("Chapter 9: CONCLUSION AND FUTURE WORK", "33"),
                ("  9.1 Contribution to the Community & Key Learnings", "33"),
                ("  9.2 Conclusion & Future Work", "34"),
                ("REFERENCES", "35"),
                ("APPENDIX A: Project Resources & Repository", "36"),
            ]
            rebuild_two_col_table(tbl, toc_entries, skip_header=True)
        elif tname == "Table4":
            lof_entries = [
                ("Fig. 1.1 Pothole-Related Road Accident Fatalities in India (MoRTH, 2020–2024)", "2"),
                ("Fig. 2.1 Community-to-Municipality Closed-Loop Pothole Triage Workflow", "7"),
                ("Fig. 5.1 RoadWatch Full-Stack System Architecture", "17"),
                ("Fig. 5.2 Two-Stage Inference and Municipal Severity Assignment Flowchart", "18"),
                ("Fig. 6.1 Consolidated Detection and Classification Dataset Split Distribution", "21"),
                ("Fig. 8.1 Live End-to-End Inference Output and Grad-CAM Explanation", "29"),
                ("Fig. 8.2 YOLOv8n Training and Validation Loss / mAP Curves (20 Epochs)", "30"),
                ("Fig. 8.3 YOLOv8n Precision–Recall Curve on Validation Split", "30"),
                ("Fig. 8.4 YOLOv8n Precision–Recall–F1 Trade-Off Across Confidence Thresholds", "31"),
                ("Fig. 8.5 Representative Test-Set Error Analysis Montage (TP / FP / FN)", "32"),
            ]
            rebuild_two_col_table(tbl, lof_entries, skip_header=True)
        elif tname == "Table5":
            lot_entries = [
                ("Table 1.1 Tools, Frameworks, and Libraries Used in RoadWatch", "4"),
                ("Table 3.1 Comparison of Existing Pothole Detection Approaches", "11"),
                ("Table 4.1 14-Week Project Plan and Milestone Schedule", "13"),
                ("Table 4.2 Team Roles and Responsibilities", "14"),
                ("Table 4.3 Multi-Criteria Selection of Final Architecture", "16"),
                ("Table 5.1 Municipal Maintenance SLA Tier Mapping", "19"),
                ("Table 6.1 Consolidated Kaggle Dataset Sources and Integrity Checks", "21"),
                ("Table 7.1 Representative Test Cases and Automated Verification Results", "27"),
                ("Table 8.1 Stage A MobileNetV2 Classifier Quantitative Evaluation (n=159)", "30"),
                ("Table 8.2 Stage B YOLOv8n Object Detector Ablation on Test Split (n=274)", "31"),
                ("Table 8.3 Confidence Threshold Sweep on Test Split (828 Ground-Truth Boxes)", "31"),
            ]
            rebuild_two_col_table(tbl, lot_entries, skip_header=True)
        elif tname == "Table6":
            abbr_entries = [
                ("AI", "Artificial Intelligence"),
                ("API", "Application Programming Interface"),
                ("BBMP", "Bruhat Bengaluru Mahanagara Palike"),
                ("CMRIT", "CMR Institute of Technology"),
                ("CNN", "Convolutional Neural Network"),
                ("CSV", "Comma-Separated Values"),
                ("EXIF", "Exchangeable Image File Format"),
                ("FN", "False Negative"),
                ("FP", "False Positive"),
                ("GIS", "Geographic Information System"),
                ("GPS", "Global Positioning System"),
                ("Grad-CAM", "Gradient-weighted Class Activation Mapping"),
                ("HoD", "Head of Department"),
                ("HTTP", "Hypertext Transfer Protocol"),
                ("IoU", "Intersection over Union"),
                ("JSON", "JavaScript Object Notation"),
                ("mAP", "Mean Average Precision"),
                ("ML", "Machine Learning"),
                ("MoRTH", "Ministry of Road Transport and Highways"),
                ("Open311", "Open Civic Issue Tracking Standard"),
                ("PDF", "Portable Document Format"),
                ("REST", "Representational State Transfer"),
                ("ROC-AUC", "Receiver Operating Characteristic Area Under Curve"),
                ("SLA", "Service-Level Agreement"),
                ("SQL", "Structured Query Language"),
                ("TP", "True Positive"),
                ("USN", "University Seat Number"),
                ("VOC", "Visual Object Classes"),
                ("VTU", "Visvesvaraya Technological University"),
                ("YOLO", "You Only Look Once"),
            ]
            rebuild_two_col_table(tbl, abbr_entries, skip_header=False)

    # 5. Clean global text-node replacements across all text nodes in XML DOM
    replacements = [
        ("{{TITLE}}", "ROADWATCH: POTHOLE DETECTION FROM ROAD IMAGES USING DEEP LEARNING"),
        ("{{Project Title}}", "RoadWatch: Pothole Detection from Road Images using Deep Learning"),
        ("{{title}}", "RoadWatch: Pothole Detection from Road Images using Deep Learning"),
        ("{{DEPARTMENT NAME}}", "ARTIFICIAL INTELLIGENCE AND MACHINE LEARNING"),
        ("{{Department}}", "Artificial Intelligence and Machine Learning"),
        ("{{department}}", "Artificial Intelligence and Machine Learning"),
        ("{{Academic Year}}", "2025-2026"),
        ("{{semester}}", "3rd"),
        ("{{Dr./Mr./Ms.Guide name}}", "Ms. Priya Trivedi"),
        ("{{Dr./Mr./Ms. HoD name}}", "Dr. Rajalakshmi B"),
        ("{{Salutation}} {{Faculty Name}}", "Ms. Priya Trivedi"),
        ("{{Salutation}}{{Full name of guide}}", "Ms. Priya Trivedi"),
        ("{{Salutation}} {{Full name of guide}}", "Ms. Priya Trivedi"),
        ("{{Salutation}} {{Principal}}", "Dr. Sanjay Jain"),
        ("{{Saluation}} {{HoD Name}", "Dr. Rajalakshmi B"),
        ("{{HoD Name}}", "Dr. Rajalakshmi B"),
        ("{{Full name of guide}}", "Priya Trivedi"),
        ("{{Principal}}", "Dr. Sanjay Jain"),
        ("{{Salutation}} ", ""),
        ("{{Saluation}} ", ""),
        ("{{Salutation}}", ""),
        ("{{Designation}} & Head", "Professor & Head"),
        ("{{Designation}}", "Assistant Professor"),
        ("Institute of technology", "Institute of Technology"),
        ("Visveswaraiah Technological University", "Visvesvaraya Technological University"),
        ("providing me a platform to pursue my studies and carry out my final year project", "providing us a platform to pursue our studies and carry out our community mini project."),
        ("I take this opportunity to express my sincere gratitude", "We take this opportunity to express our sincere gratitude"),
        ("I have a great pleasure in expressing my deep sense of gratitude", "We have great pleasure in expressing our deep sense of gratitude"),
        ("I would like to thank ", "We would like to thank "),
        ("Department of Artificial Intelligence and Machine Learning CMRIT", "Department of Artificial Intelligence and Machine Learning, CMRIT"),
        ("I consider it a privilege and honor to express my sincere gratitude to my guide", "We consider it a privilege and honor to express our sincere gratitude to our guide"),
        ("I also extend my thanks", "We also extend our thanks"),
        ("encouraged me.", "encouraged us."),
        ("Finally, I would like to thank my parents and friends for all their moral support they have given me", "Finally, we would like to thank our parents and friends for all the moral support they have given us"),
        (
            "Lorem ipsum dolor sit amet, consectetur adipiscing elit. Sed do eiusmod tempor incididunt ut labore et dolore magna aliqua. Ut enim ad minim veniam, quis nostrud exercitation ullamco laboris nisi ut aliquip ex ea commodo consequat. Duis aute irure dolor in reprehenderit in voluptate velit esse cillum dolore eu fugiat nulla pariatur. Excepteur sint occaecat cupidatat non proident, sunt in culpa qui.",
            ABSTRACT_TEXT,
        ),
        # Also remove the visible instruction bullet lists under Abstract/Ack/TOC/LOF/LOT/Abbr if any match heading instructions
        ("Abstract – Writing Guidelines", ""),
        ("Acknowledgement – General Guidelines", ""),
    ]

    for el in root.iter():
        if el.text:
            for old, new in replacements:
                if old in el.text:
                    el.text = el.text.replace(old, new)
        if el.tail:
            for old, new in replacements:
                if old in el.tail:
                    el.tail = el.tail.replace(old, new)

    # Also remove template instruction bullet paragraphs ("Length: 150–250 words", etc.) cleanly
    instruction_prefixes = (
        "Length: 150–250 words",
        "Briefly introduce",
        "State the problem",
        "Explain the proposed",
        "Mention the key",
        "Briefly describe",
        "State the key results",
        "Conclude with the",
        "Write as one coherent",
        "Begin by expressing gratitude",
        "Acknowledge the Principal",
        "Thank the Head of the Department",
        "Acknowledge the Project Guide",
        "Thank faculty members",
        "Optionally acknowledge",
        "Maintain a formal",
        "Use appropriate names",
        "Avoid excessive personal",
        "End with a brief expression",
        "Write in paragraph form",
        "Use consistent salutations",
        "Table of Contents – Guidelines",
        "Keep the hierarchy simple",
        "Avoid too many nested",
        "Prefer Chapter",
        "Generally, do not go",
        "Include only headings",
        "Preliminary pages",
        "Use lowercase Roman",
        "Roman page numbering",
        "The Cover Page should not",
        "Preliminary pages may include:",
        "Certificate",
        "Main report – Arabic",
        "Start the main report",
        "Page numbering should restart",
        "Use Arabic numerals",
        "Page numbers must be displayed",
        "Figure numbering should be",
        "Use only one level",
        "The first number represents",
        "Do not use deeper",
        "Number figures consecutively",
        "Each figure should have",
        "Every figure included",
        "The same numbering convention",
        "Table numbering should be",
        "Number tables consecutively",
        "Each table should have",
        "Every table included",
        "Include abbreviations used",
        "Arrange abbreviations",
        "Provide the full form",
        "Avoid including common",
        "Define an abbreviation",
        "Include technical, software",
        "(optional)",
    )
    for p in list(root.findall(f".//{{{TEXT_NS}}}p")):
        # Do NOT touch paragraphs inside tables!
        parent_tags = [a.tag for a in p.iterancestors()]
        if f"{{{TABLE_NS}}}table" in parent_tags:
            continue
        txt = "".join(p.itertext()).strip()
        if txt.startswith(instruction_prefixes) or txt in {"Declaration", "Abstract", "Acknowledgement", "Table of Contents", "List of Figures", "List of Tables", "List of Abbreviations, if required"}:
            # Check that it's a list-item instruction or inside a text:list
            if f"{{{TEXT_NS}}}list-item" in parent_tags or txt.startswith(("Abstract –", "Acknowledgement –", "Table of Contents –", "(optional)")):
                li = p.getparent()
                if li is not None and li.tag == f"{{{TEXT_NS}}}list-item":
                    lst = li.getparent()
                    lst.remove(li)
                elif p.getparent() is not None:
                    p.getparent().remove(p)

    # Prune empty <text:list> elements
    for lst in list(root.findall(f".//{{{TEXT_NS}}}list")):
        if len(lst) == 0 and lst.getparent() is not None:
            lst.getparent().remove(lst)

    out_bytes = etree.tostring(root, encoding="utf-8", xml_declaration=True)
    etree.fromstring(out_bytes)  # Validate

    leftover = re.findall(r"\{\{[^}]+\}\}", out_bytes.decode("utf-8"))
    if leftover:
        raise ValueError(f"Unreplaced placeholders remain: {leftover}")

    OUT_ODT.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(TEMPLATE_ODT, "r") as zin, zipfile.ZipFile(OUT_ODT, "w") as zout:
        if "mimetype" in zin.namelist():
            zout.writestr("mimetype", zin.read("mimetype"), compress_type=zipfile.ZIP_STORED)
        for item in zin.infolist():
            if item.filename == "mimetype":
                continue
            if item.filename == "content.xml":
                zout.writestr(item.filename, out_bytes, compress_type=zipfile.ZIP_DEFLATED)
            else:
                zout.writestr(item.filename, zin.read(item.filename), compress_type=item.compress_type)
    print(f"Successfully generated VTU Report Head ODT: {OUT_ODT} ({OUT_ODT.stat().st_size:,} bytes)")


if __name__ == "__main__":
    build_report_head()
