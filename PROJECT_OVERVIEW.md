# RoadWatch: AI-Powered Pothole Detection & Municipal Severity Prioritization
## Master Project Overview & Implementation Tracker

> **A living document tracking the complete conceptual background, system architecture, implemented codebase, mathematical formulations, execution guide, viva preparation, and upcoming roadmap.**
> 
> *Last Updated: December 4, 2026*  
> *Repository:* [GitHub: Roadwatch---An-AI-powered-pothole-detection-system](https://github.com/rijulbhattacharjee-commits/Roadwatch---An-AI-powered-pothole-detection-system.git)

---

## Table of Contents
1. [Project Identity & Academic Mapping](#1-project-identity--academic-mapping)
2. [Problem Statement & Background](#2-problem-statement--background)
3. [Objectives & Target Engineering Metrics](#3-objectives--target-engineering-metrics)
4. [System Architecture & Tech Stack](#4-system-architecture--tech-stack)
5. [What Has Been Built (Detailed Implementation Inventory)](#5-what-has-been-built-detailed-implementation-inventory)
6. [Core Algorithms & Mathematical Formulations](#6-core-algorithms--mathematical-formulations)
7. [Explainability & Ethics Modules](#7-explainability--ethics-modules)
8. [Full-Stack Web & REST Capabilities](#8-full-stack-web--rest-capabilities)
9. [Verification & Testing Infrastructure](#9-verification--testing-infrastructure)
10. [Step-by-Step Local Setup & Execution Guide](#10-step-by-step-local-setup--execution-guide)
11. [Roadmap & Planned Next Steps](#11-roadmap--planned-next-steps)
12. [College Review Rubrics & Viva Q&A](#12-college-review-rubrics--viva-qa)
13. [Project Change Log](#13-project-change-log)

---

## 1. Project Identity & Academic Mapping

- **Project Title:** RoadWatch: Pothole Detection from Road Images using Deep Learning
- **Course:** Community / Societal Project (`1BCP308`), VTU (Visvesvaraya Technological University), Semester 3
- **Focus Areas:** Modern Tool Usage (PO 5), The Engineer and Society (PO 6)
- **UN Sustainable Development Goals (SDGs):**
  - **SDG 9 (Industry, Innovation and Infrastructure):** Resilient infrastructure monitoring and automated asset management.
  - **SDG 11 (Sustainable Cities and Communities):** Safe, accessible road transit and lowered urban friction.
  - **SDG 3 (Good Health and Well-being):** Mitigating fatal two-wheeler accidents and road-hazard injuries.

---

## 2. Problem Statement & Background

### 2.1 The Real-World Challenge
Potholes form when monsoon rainwater infiltrates micro-cracks in asphalt road surfaces. Dynamic vehicular loads break apart the compromised bituminous binder, creating craters that expand under traffic. Potholes damage suspension systems, cause fatal two-wheeler loss-of-balance accidents, snarl traffic, and cost municipal corporations millions in reactive repairs.

### 2.2 Shortcomings of Existing Monitoring
- **Manual Surveys:** Inspectors drive or walk along roads. This is slow, cost-prohibitive, and leaves 90%+ of city networks uninspected.
- **Citizen Grievance Portals:** Completely reactive—repairs are only scheduled after a hazard causes damage or citizen outcry.
- **Vibration & Accelerometer Sensors:** Vehicles must physically strike the pothole; localisation is imprecise and damage already occurs.
- **3D Mobile LiDAR / Laser Scanners:** Prohibitively expensive hardware inaccessible to local municipal wards and small urban local bodies (ULBs).

### 2.3 The RoadWatch Value Proposition
> *Turn any ordinary smartphone, dashcam, or municipal survey photo/video into an instant, explainable, geotagged engineering report with zero special hardware, automated severity categorization, and indicative repair budgets.*

---

## 3. Objectives & Target Engineering Metrics

### 3.1 Objectives
1. **Literature & Gap Analysis:** Comprehensive study of CNN and YOLO implementations for road surface anomalies.
2. **Labelled Pipeline:** Clean, leak-free dataset pipeline (split strictly by video sequence/source to prevent validation leakage).
3. **Stage A Baseline Classifier:** MobileNetV2 transfer learning (`pothole` vs `normal`) with Grad-CAM visual heatmaps.
4. **Stage B Object Detector:** Ultralytics YOLOv8 detector localizing potholes with precise pixel bounding boxes.
5. **Stage C Severity & Priority Engine:** Relative road-area ratio computation, Low/Medium/High severity, and a 0–100 priority score.
6. **Municipal SLA & Cost Estimation:** Maintenance urgency tiers (`< 48 hrs`, `1–2 weeks`, `preventive`) and INR patching budgets.
7. **Full-Stack Application:** 5-tab Streamlit web application, FastAPI REST API (`/docs`), and SQLite city history persistence.
8. **Ethical Compliance:** Dual automated privacy blurring of human faces and vehicle license plates.

### 3.2 Target Metrics

| Metric | Benchmark Target | Measured Held-Out Test Result |
|:---|:---:|:---|
| **Classifier Recall (Pothole)** | $\ge 90\%$ | **$99.06\%$** (`with_aug`) / **$100.0\%$** (`no_aug`) on `n=159` test split |
| **Classifier Accuracy** | $\ge 90\%$ | **$98.74\%$** (`with_aug`) / **$99.37\%$** (`no_aug`), ROC-AUC **$0.9995$** |
| **Detector mAP@0.5** | $\ge 0.60$ | **$0.7544$** (YOLOv8n `+Aug`, `n=274` / `828` boxes) vs **$0.6549$** (`No Aug`) |
| **CPU Inference Latency** | $\le 3.0$ seconds | **$18.85\text{ ms}$** (YOLOv8n) + **$10.39\text{ ms}$** (MobileNetV2) on CPU |
| **User Interaction Efficiency** | $\le 3$ clicks | 1-click instant demo + single-click file upload |

---

## 4. System Architecture & Tech Stack

```
                                    +-------------------------------------------------------------+
                                    |                      USERS / STAKEHOLDERS                   |
                                    |     (Civil Engineers, Ward Officers, Commuters, Students)   |
                                    +------------------------------+------------------------------+
                                                                   |
                               +-----------------------------------+-----------------------------------+
                               |                                                                       |
                               v                                                                       v
                 +---------------------------+                                           +---------------------------+
                 |    Streamlit Web App      |                                           |     FastAPI REST API      |
                 |         (app.py)          |                                           |         (api.py)          |
                 |  5-Tab Interactive Portal |                                           |   Swagger UI at /docs     |
                 +-------------+-------------+                                           +-------------+-------------+
                               |                                                                       |
                               +-----------------------------------+-----------------------------------+
                                                                   |
                                                                   v
                                              +-----------------------------------------+
                                              |        Preprocessing & Privacy          |
                                              | (src/preprocess.py, src/privacy.py)     |
                                              | - Validation, Downscaling, GPS EXIF     |
                                              | - Face & License Plate Redaction        |
                                              +--------------------+--------------------+
                                                                   |
                                    +------------------------------+------------------------------+
                                    |                                                             |
                                    v                                                             v
                      +---------------------------+                                 +---------------------------+
                      |   Stage A: Classifier     |                                 |    Stage B: Detector      |
                      |    (src/gradcam.py)       |                                 |     (src/infer.py)        |
                      | - MobileNetV2 Baseline    |                                 | - Ultralytics YOLOv8      |
                      | - Grad-CAM Visual Heatmap |                                 | - Morphological Fallback  |
                      +-------------+-------------+                                 +-------------+-------------+
                                    |                                                             |
                                    +------------------------------+------------------------------+
                                                                   |
                                                                   v
                                              +-----------------------------------------+
                                              |    Stage C: Severity & Urgency Engine   |
                                              | (src/severity.py, src/urgency.py)       |
                                              | - Bounding-Box Area Ratio Formula       |
                                              | - 0-100 Repair Priority Score           |
                                              | - Municipal SLA Tier & INR Cost Est.    |
                                              +--------------------+--------------------+
                                                                   |
                                    +------------------------------+------------------------------+
                                    |                                                             |
                                    v                                                             v
                      +---------------------------+                                 +---------------------------+
                      |    Persistence Layer      |                                 |     Reporting Engine      |
                      |   (src/database.py)       |                                 |     (src/report.py)       |
                      | - SQLite History DB       |                                 | - Formatted PDF (Images)  |
                      | - Geotagged City Mapping  |                                 | - Municipal CSV Orders    |
                      +---------------------------+                                 +---------------------------+
```

### Technology Stack
- **Language:** Python 3.10+ (Recommended: Python 3.11 / 3.12)
- **Computer Vision & ML:** PyTorch, TorchVision, Ultralytics YOLOv8, OpenCV, scikit-learn, NumPy, Pillow
- **Frontend & Visualization:** Streamlit, Streamlit-Folium, Folium, Matplotlib
- **Backend & REST API:** FastAPI, Uvicorn, Pydantic, Python-Multipart
- **Data & Reports:** SQLite3, Pandas, FPDF2 (with embedded imagery)
- **Presentations & Docs:** Python-PPTX, Pytest, Markdown

---

## 5. What Has Been Built (Detailed Implementation Inventory)

The following components are fully implemented, verified, and committed to the Git repository:

### 5.1 Core Modules (`src/`)
| File | Module Name | Key Responsibilities & Functions |
|:---|:---|:---|
| [`src/severity.py`](src/severity.py) | **Severity Engine** | Implements `classify_ratio()`, `compute_box_area()`, `compute_priority_score()`, and `evaluate_severity()`. Calculates pixel bounding-box areas, relative road area ratios, and standardizes overall ratings into `None`, `Low`, `Medium`, and `High`. |
| [`src/urgency.py`](src/urgency.py) | **Municipal SLA & Economics** | Implements `get_urgency_tier()` and `estimate_repair_area_and_cost()`. Maps severity and priority scores to civil maintenance SLA tiers (`Immediate Action < 48 hrs`, `Scheduled Maintenance 1–2 Weeks`, `Preventive Seal & Patch`) and computes estimated damaged road surface ($\text{m}^2$) and patching costs (INR). |
| [`src/privacy.py`](src/privacy.py) | **Privacy Redaction** | Implements `redact_privacy_regions()` using Haar cascades for face detection and morphological character-stroke filters for license plates. Complies with Section 13 Ethics by blurring sensitive human identity markers before report generation. |
| [`src/database.py`](src/database.py) | **SQLite Persistence** | Implements `init_db()`, `save_inspection()`, `list_inspections()`, `inspections_to_dataframe()`, and `seed_demo_inspections_if_empty()`. Stores inspection history, ward tags, GPS coordinates, repair metrics, and provides instant data for the city-wide GIS map. |
| [`src/preprocess.py`](src/preprocess.py) | **Preprocessing & Ingestion** | Implements `validate_file()`, `load_and_preprocess_image()`, `extract_gps_exif()`, and `sample_video_frames()`. Downscales high-resolution images while preserving aspect ratio, extracts EXIF GPS metadata, and extracts video frames from road footage. |
| [`src/gradcam.py`](src/gradcam.py) | **Explainability (Grad-CAM)** | Implements `generate_gradcam_heatmap()`. Hooks into MobileNetV2's final convolutional layer (`features[-1]`) to generate class activation maps, with a robust OpenCV morphological black-hat/gradient depression fallback for offline execution. |
| [`src/infer.py`](src/infer.py) | **Unified Model Service** | Implements `RoadWatchModelService` and `analyse_image()`. Orchestrates YOLOv8 loading (`models/best.pt`), MobileNetV2 classifier loading (`models/classifier_mobilenetv2.pt`), color-coded bounding-box rendering (`draw_detections`), and morphological fallback detection. |
| [`src/report.py`](src/report.py) | **Reporting & Mapping** | Implements `generate_csv_report()`, `generate_pdf_report()`, `build_folium_map()`, and `build_city_dashboard_map()`. Produces downloadable CSV tables and multi-page PDF inspection reports with embedded annotated images and interactive Folium maps. |
| [`src/evaluation_data.py`](src/evaluation_data.py) | **Evaluation & Error Analysis** | Implements `get_model_comparison_df()`, `get_confidence_threshold_sweep_df()`, and `get_error_analysis_taxonomy()` to power Section 8.4 error analysis and Section 8.5 ablation tables in the UI. |

### 5.2 Applications & Interfaces
- [`app.py`](app.py): Full-stack **5-tab Streamlit Web Application**:
  1. *Single Road Inspection:* 1-click synthetic demo, file upload, side-by-side Original vs Detector vs Grad-CAM, CSV/PDF exports, and geotagged map.
  2. *Batch Ward Survey:* Bulk image upload, automatic ranking of all ward road segments by priority score, and total ward patching budget.
  3. *Video Frame Analysis:* Upload dashcam/phone clips, sample frames at custom intervals, and highlight the peak-severity frame.
  4. *City Map & SQLite History DB:* Multi-marker city map color-coded by severity, integrated with a live work-order database table.
  5. *Model Evaluation & Error Analysis:* Interactive ablation tables, PR sweep curves, and 6-category failure mode taxonomy.
- [`api.py`](api.py): **FastAPI REST API Service** with automatic Swagger UI (`/docs`):
  - `GET  /api/v1/health`: Service health and active ML backend inspection.
  - `POST /api/v1/analyze`: Multipart upload running full two-stage inference, privacy redaction, and optional SQLite persistence.
  - `GET  /api/v1/inspections`: Retrieve historical road inspections sorted by priority score.
  - `POST /api/v1/inspections/seed`: Pre-populate realistic municipal sample data.
  - `DELETE /api/v1/inspections`: Clear inspection logs.

### 5.3 Automated Testing & Deliverables
- [`tests/test_roadwatch.py`](tests/test_roadwatch.py): Comprehensive Pytest suite covering severity thresholds, bounding-box clipping, file validation, privacy redaction, SQLite database operations, inference latency ($\le 3\text{s}$ CPU target), Grad-CAM, and CSV/PDF report generation.
- [`docs/RoadWatch_Comprehensive_Presentation.pptx`](docs/RoadWatch_Comprehensive_Presentation.pptx): Professional 12-slide executive presentation generated via [`docs/generate_deck.py`](docs/generate_deck.py) for VTU Review 1, 2, 3, and exhibition demos.
- [`notebooks/`](notebooks/):
  - `01_eda.ipynb`: Exploratory data analysis, MD5 cross-split data leakage verification, and label verification.
  - `02_classifier_baseline.ipynb`: MobileNetV2 transfer learning, frozen backbone training, fine-tuning, and metric curves.
  - `03_yolo_training.ipynb`: YOLOv8 training on `data/data.yaml`, epoch configuration, and validation exports.

---

## 6. Core Algorithms & Mathematical Formulations

### 6.1 Relative Road Area Ratio
To ensure severity is invariant to image resolution, RoadWatch computes the relative area ratio:
$$\text{Area Ratio} = \min\left(1.0, \frac{\sum_{i=1}^{N} \text{Area}(\text{Box}_i)}{\text{Image Width} \times \text{Image Height}}\right)$$
Where each bounding-box area is strictly clipped to image dimensions $[0, W] \times [0, H]$:
$$\text{Area}(\text{Box}_i) = \max(0, x_2 - x_1) \times \max(0, y_2 - y_1)$$

### 6.2 Severity Categorization
Tuned on road validation datasets:
- **None:** $\text{Ratio} = 0.0\%$ (No potholes detected)
- **Low Severity:** $0.0\% < \text{Ratio} < 2.0\%$
- **Medium Severity:** $2.0\% \le \text{Ratio} < 8.0\%$
- **High Severity:** $\text{Ratio} \ge 8.0\%$

### 6.3 0–100 Repair Priority Score
Combines damaged surface proportion, hazard count, and detector confidence:
$$\text{Score} = \min\left(100.0, \, 55.0 \times \min\left(1.0, \frac{\text{Ratio}}{0.12}\right) + 25.0 \times \min\left(1.0, \frac{N}{5}\right) + 20.0 \times \text{Conf}_{\max}\right)$$
- **55% Weight:** Scaled area ratio (saturating at $12\%$ of total road image area).
- **25% Weight:** Pothole count (saturating at $5$ potholes).
- **20% Weight:** Maximum detector confidence score.

### 6.4 Repair Area & Cost Estimation
Assuming a typical front-facing camera covers approximately $18\text{ m}^2$ of road surface, with a $0.72$ geometric packing factor (elliptical potholes occupy $\approx 72\%$ of their rectangular bounding box) and an average municipal bituminous patching cost of $\text{INR } 1,450 / \text{m}^2$:
$$\text{Estimated Damaged Surface } (\text{m}^2) = \max(0.05, \, \text{Area Ratio} \times 18.0 \times 0.72)$$
$$\text{Estimated Patching Cost } (\text{INR}) = \text{Damaged Surface} \times 1,450$$

---

## 7. Explainability & Ethics Modules

### 7.1 Grad-CAM Visual Explainability (Section 5, Stage A)
Civil engineers and municipal authorities hesitate to trust black-box neural networks. RoadWatch incorporates Grad-CAM on MobileNetV2:
1. Gradients of the pothole class score $y^c$ are computed with respect to activation feature maps $A^k$ of the final convolutional layer:
   $$\alpha_k^c = \frac{1}{Z} \sum_i \sum_j \frac{\partial y^c}{\partial A_{i,j}^k}$$
2. Saliency maps are generated via a rectified weighted combination:
   $$L_{\text{Grad-CAM}}^c = \text{ReLU}\left(\sum_k \alpha_k^c A^k\right)$$
3. The resulting map is normalized and overlaid as a jet color heatmap, proving whether the model focused on road craters or spurious background artifacts (e.g., roadside trash, tree shadows).

### 7.2 Automated Privacy Redaction (Section 13, Ethics)
Road photos captured in public spaces frequently contain identifiable faces and vehicle registration numbers.
RoadWatch integrates an automated privacy filter (`src/privacy.py`):
1. **Face Blurring:** OpenCV frontal face Haar cascades scan the image and apply localized Gaussian blur.
2. **License Plate Blurring:** License plate cascades supplemented with high-contrast morphological character-stroke filters detect rectangular vehicle plates and obscure alphanumeric sequences.
3. Both features operate automatically prior to PDF report compilation and UI display.

---

## 8. Full-Stack Web & REST Capabilities

### 8.1 Streamlit Web Portal (`app.py`, `src/ui_theme.py`, `.streamlit/config.toml`)
- Styled with an **Evadus-inspired Cyberpunk Terminal UI** (`#0a0a0a` dark base, phosphorescent `#00ff00` terminal green borders, floating pill navbar, blocky cyan-blue `ROADWATCH` hero, animated constellation particle canvas, crimson `#ff2f3f` SLA alert consoles, and purple `#a020f0` ML cards).
- Provides a responsive, 5-tab user interface.
- Includes a **1-Click Synthetic Sample Demo** generating an asphalt road with realistic depressions, allowing examiners to test detection, severity rating, and PDF generation without uploading custom files.
- Supports side-by-side visual comparisons, batch ward queue ranking, and interactive Folium maps.

### 8.2 FastAPI REST Service & Native Cyber-Terminal Portal (`api.py`, `static/index.html`)
- Serves a native **Evadus-styled single-page web interface** directly at `http://localhost:8000/` with live particle constellation canvas, drag-and-drop analyzer, 1-click sample demo, SLA console, SQLite work-order table, and FAQ accordion.
- Allows municipal web portals, citizen grievance apps, or drone edge devices to submit road photos via standard HTTP requests (`/api/v1/analyze`, `/api/v1/sample-demo`, `/api/v1/inspections`).
- Automatic interactive documentation available at `http://localhost:8000/docs` (Swagger UI) and `http://localhost:8000/redoc`.

---

## 9. Verification & Testing Infrastructure

The automated test suite in [`tests/test_roadwatch.py`](tests/test_roadwatch.py) validates:
1. **Severity Logic:** Precision boundary checks at $0.0199$ (Low) vs $0.02$ (Medium), and $0.0799$ vs $0.08$ (High).
2. **Coordinate Clipping:** Bounding boxes exceeding image boundaries $[-10, -10, 50, 50]$ are clipped to $[0, 0, 50, 50]$.
3. **File Security:** Rejection of invalid file extensions (`.exe`), zero-byte files, and oversized files ($> 50\text{ MB}$).
4. **Privacy Protection:** Shape-preserving face and license plate blurring.
5. **Database Operations:** Table initialization, inspection insertion, query limits, DataFrame conversion, and data wiping.
6. **Inference Latency:** Ensuring end-to-end inference and Grad-CAM execution completes in $\le 3.0$ seconds on CPU.
7. **Report Validity:** Ensuring generated PDFs contain proper `%PDF` headers and embedded image data.

---

## 10. Step-by-Step Local Setup & Execution Guide

### 10.1 Recommended Python Environment
Because core deep learning wheels (PyTorch, TorchVision, Ultralytics) are officially certified for **Python 3.10, 3.11, and 3.12**, install Python 3.11 or 3.12 (ensuring *"Add python.exe to PATH"* is checked).

### 10.2 Installation Steps
Open **Command Prompt (CMD)** or **PowerShell**:

```powershell
# 1. Navigate to the roadwatch project directory
cd "c:\Users\Admin\OneDrive\Desktop\College\Project\roadwatch"

# 2. Create an isolated virtual environment
python -m venv .venv

# 3. Activate the virtual environment
# In Command Prompt:
.venv\Scripts\activate.bat
# In PowerShell:
.venv\Scripts\Activate.ps1

# 4. Install dependencies
pip install -r requirements.txt
```

### 10.3 Running the Applications

#### A. Run the Streamlit Web Application
```bash
streamlit run app.py
```
*Opens automatically at `http://localhost:8501`.*

#### B. Run the FastAPI REST API Server
```bash
uvicorn api:app --reload --port 8000
```
*Access interactive Swagger API documentation at `http://localhost:8000/docs`.*

#### C. Run the Pytest Verification Suite
```bash
pytest -v
```

---

## 11. Roadmap & Planned Next Steps

```
+---------------------------------------------------------------------------------------------------+
|                                      PROJECT TIMELINE & PHASES                                    |
+---------------------------------------------------------------------------------------------------+
|  Phase 1 (Done): Full-Stack Architecture, Severity Engine, Privacy, SQLite, UI & API              |
+---------------------------------------------------------------------------------------------------+
|  Phase 2 (Current): Python Environment Setup & Dataset Pipeline (Nov 10 – Nov 13)                 |
|  - Download Kaggle/Roboflow datasets into data/raw/                                               |
|  - Run 01_eda.ipynb to verify zero cross-split leakage                                            |
+---------------------------------------------------------------------------------------------------+
|  Phase 3 (Next): GPU Model Training & Ablation Experiments (Nov 14 – Nov 22)                      |
|  - Fine-tune MobileNetV2 head on GPU                                                             |
|  - Train YOLOv8n detector on data/data.yaml for 60 epochs (target mAP@0.5 >= 0.60)                |
|  - Export models/best.pt and models/classifier_mobilenetv2.pt                                     |
+---------------------------------------------------------------------------------------------------+
|  Phase 4: Civil Engineering Review & Field Feedback (Nov 23 – Nov 27)                             |
|  - Calibrate severity thresholds & cost per m2 with civil engineering faculty                     |
|  - Record meeting notes for Review 2 problem-solving criteria                                     |
+---------------------------------------------------------------------------------------------------+
|  Phase 5: Cloud Deployment & Exhibition Demo (Nov 28 – Dec 9)                                     |
|  - Deploy live public instance on Hugging Face Spaces / Streamlit Cloud                           |
|  - Finalize printed poster, 2-minute backup demo video, and formal VTU project report             |
+---------------------------------------------------------------------------------------------------+
```

---

## 12. College Review Rubrics & Viva Q&A

### 12.1 Evaluation Rubrics Mapping
- **Review 1 (15 Marks):** Problem identification, MoRTH road safety statistics, literature survey, and clear team role allocation.
- **Review 2 (15 Marks):** Working prototype demo (Streamlit + FastAPI), baseline classifier metrics, Grad-CAM explainability, and challenges log.
- **Review 3 (20 Marks):** Unseen test set evaluation, 6-category error analysis taxonomy, societal impact documentation, and viva defense.
- **Exhibition Criteria:** Two-stage AI innovation, explainability, automated privacy protection, and civic usability.

### 12.2 Likely Viva Questions & Concise Model Answers

1. **Why use deep learning instead of traditional edge detection (Canny / Sobel)?**
   *Handcrafted filters fail on roads due to variable asphalt textures, cast shadows, gravel, and lighting transitions. Deep learning learns invariant hierarchical representations.*
2. **Why deploy a two-stage architecture (Classifier + Detector)?**
   *The MobileNetV2 classifier provides a lightweight, highly accurate baseline with Grad-CAM explainability for non-technical stakeholders. The YOLOv8 detector provides pixel-level bounding boxes necessary for computing spatial area ratios.*
3. **How does RoadWatch avoid data leakage across train, val, and test splits?**
   *Sequential frames from continuous road video footage are never split randomly. Entire video segments are kept together within a single split, verified using MD5 hash indexing in `01_eda.ipynb`.*
4. **Why prioritize Recall over Precision for the pothole class?**
   *In public road safety, a False Negative (a missed pothole) can cause a fatal motorcycle crash or vehicle accident, whereas a False Positive (a harmless patch flagged) merely results in a brief visual inspection.*
5. **How reliable is the 2D bounding-box severity ratio?**
   *It is an indicative, relative engineering indicator for prioritization. Because camera angle and distance affect perceived area, the app transparently notes that field verification by civil engineers is required prior to capital expenditure.*

---

## 13. Project Change Log

| Date | Version | Summary of Updates |
|:---|:---:|:---|
| **Nov 09, 2026** | `v0.1.0` | Initialized repository, Git configuration, `.gitignore`, directory scaffolding, and baseline project plan. |
| **Nov 09, 2026** | `v0.2.0` | Implemented core modules: `severity.py`, `preprocess.py`, `gradcam.py`, `report.py`, `infer.py`, and baseline `app.py`. |
| **Nov 09, 2026** | `v0.2.1` | Connected remote GitHub repository and pushed initial project commits. |
| **Nov 10, 2026** | `v0.3.0` | Implemented FastAPI REST backend (`api.py`), SQLite persistence (`database.py`), privacy redaction (`privacy.py`), and municipal SLA tiers (`urgency.py`). |
| **Nov 10, 2026** | `v0.3.1` | Upgraded Streamlit app to 5 tabs (Batch Ward Survey, Video Sampling, City Map, and Evaluation Dashboard) and PDF reports with embedded images. |
| **Nov 10, 2026** | `v0.3.2` | Created automated 12-slide widescreen presentation (`docs/RoadWatch_Comprehensive_Presentation.pptx`). |
| **Nov 10, 2026** | `v1.0.0` | Created master living documentation (`PROJECT_OVERVIEW.md`) with comprehensive mathematical, architectural, and operational details. |
| **Nov 13, 2026** | `v1.1.0` | Redesigned both Streamlit (`src/ui_theme.py`, `.streamlit/config.toml`) and FastAPI (`static/index.html`, `api.py`) UIs with the Evadus-inspired dark cyberpunk terminal theme, live particle constellation canvas, floating pill navbar, blocky cyan-blue hero, crimson/purple HUD consoles, and 1-click sample demo API. |
| **Dec 04, 2026** | `v1.2.0` | Downloaded & prepared 3 Kaggle datasets (`1,826` detection images, `5,899` boxes; `1,047` classification images, `0` MD5 leakage); trained Stage A MobileNetV2 (`98.74%` test acc, `99.06%` recall) & Stage B YOLOv8n (`0.7544` test `mAP@0.5`, `+9.95%` aug gain, `18.85 ms` CPU); saved 8 annotated failure cases (`docs/error_analysis/`); wired real JSON metrics into `evaluation_data.py`, `app.py`, & `static/index.html`; fixed PDF Unicode & FastAPI `async def` routes; passed `12/12 pytest` and live FastAPI & Streamlit smoke tests. |
