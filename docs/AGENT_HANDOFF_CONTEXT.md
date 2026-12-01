# RoadWatch — Complete Agent Handoff Context

> **Purpose:** Give this file to any AI coding agent or developer so they immediately have full context on the project's goal, repository layout, implemented architecture, verified vs. unverified state, environment quirks, and next steps.  
> **Snapshot Date:** 1 December 2026

---

## 1. Project Identity & Goal

- **Name:** **RoadWatch** — Pothole Detection from Road Images using Deep Learning
- **Course:** VTU Semester 3 Community / Societal Project (`1BCP308`)
- **Goal:** A software-only full-stack web application that detects potholes in road images/videos, estimates relative severity (`Low` / `Medium` / `High`), computes a `0–100` repair priority score & municipal SLA tier, explains predictions with Grad-CAM, protects privacy (face/plate blurring), logs inspections to SQLite + Folium map, and exports downloadable CSV and PDF reports.
- **GitHub Remote:** `https://github.com/rijulbhattacharjee-commits/Roadwatch---An-AI-powered-pothole-detection-system.git`
- **Local Workspace:** `c:\Users\Admin\OneDrive\Desktop\College\Project`
- **Git Repository Root:** `c:\Users\Admin\OneDrive\Desktop\College\Project\roadwatch` (branch: `main`)

---

## 2. Git History & Repository Map

Recent commits on `main` inside `roadwatch/`:
- `143bcf4` `feat(ui): apply Evadus-inspired dark cyberpunk terminal theme to Streamlit and FastAPI web portal`
- `7c8979c` `docs: add comprehensive living PROJECT_OVERVIEW.md master document and update README`
- `b33552d` `docs: generate comprehensive 12-slide presentation for Review 1/2/3 and exhibition`
- `83f256e` `feat: add FastAPI backend, SQLite city history & map, batch ward inspector, privacy redaction, PDF image embedding, and evaluation dashboard`
- `a739a42` `feat: implement RoadWatch ML pipeline, severity engine, reports, Streamlit UI, notebooks, and tests`
- `a6d56f3` `chore: initial repository structure and project plan`

### File-by-File Architecture
```text
roadwatch/
├── .streamlit/config.toml         # Dark cyberpunk Streamlit base theme (#0a0a0a, #00ff00, monospace)
├── api.py                         # FastAPI backend + Swagger (/docs) + serves static/index.html at /
├── app.py                         # 5-tab Streamlit web application
├── requirements.txt               # torch, torchvision, ultralytics, opencv-python-headless, streamlit, fastapi, uvicorn, fpdf2, folium, etc.
├── README.md
├── PROJECT_OVERVIEW.md            # Master living documentation (mirrored at ../PROJECT_OVERVIEW.md)
├── data/
│   ├── data.yaml                  # Ultralytics YOLO config (path: data/processed, 0: pothole)
│   ├── roadwatch_history.db       # SQLite database (git-ignored)
│   ├── raw/                       # Empty (.gitkeep only) — datasets not downloaded yet
│   └── processed/                 # Empty (.gitkeep only) — train/val/test images & labels pending
├── docs/
│   ├── RoadWatch_Project_Plan.md  # Full VTU project specification + status tracking (mirrored at ../RoadWatch_Project_Plan.md)
│   ├── REMAINING_TODO.md          # Prioritized remaining work checklist (mirrored at ../REMAINING_TODO.md)
│   ├── AGENT_HANDOFF_CONTEXT.md   # This file (mirrored at ../AGENT_HANDOFF_CONTEXT.md)
│   ├── generate_deck.py           # python-pptx script generating the 12-slide deck
│   └── RoadWatch_Comprehensive_Presentation.pptx
├── models/                        # Empty (.gitkeep only) — trained weights not generated yet
│   # Expected future weights: models/best.pt (YOLOv8) & models/classifier_mobilenetv2.pt
├── notebooks/
│   ├── 01_eda.ipynb               # Dataset indexing, MD5 cross-split leakage check, box area stats
│   ├── 02_classifier_baseline.ipynb # MobileNetV2 2-step transfer learning skeleton
│   └── 03_yolo_training.ipynb     # Ultralytics YOLOv8n training & val skeleton
├── src/
│   ├── __init__.py
│   ├── preprocess.py              # validate_file, load_and_preprocess_image, extract_gps_exif, sample_video_frames
│   ├── infer.py                   # RoadWatchModelService, get_model_service, analyse_image, draw_detections, _heuristic_contour_detect
│   ├── gradcam.py                 # generate_gradcam_heatmap (MobileNetV2 features[-1] hook + OpenCV black-hat/Sobel fallback)
│   ├── severity.py                # LOW_THRESHOLD=0.02, HIGH_THRESHOLD=0.08, classify_ratio, compute_box_area, compute_priority_score, evaluate_severity
│   ├── urgency.py                 # get_urgency_tier (SLA <48h / 1-2w / monthly), estimate_repair_area_and_cost (INR)
│   ├── privacy.py                 # redact_privacy_regions (Haar face cascade + plate cascade & Sobel morphology)
│   ├── database.py                # SQLite CRUD (init_db, save_inspection, list_inspections, seed_demo_inspections_if_empty)
│   ├── report.py                  # detections_to_dataframe, generate_csv_report, generate_pdf_report (embeds images), build_folium_map, build_city_dashboard_map
│   ├── evaluation_data.py         # get_model_comparison_df, get_confidence_threshold_sweep_df, get_error_analysis_taxonomy
│   └── ui_theme.py                # Evadus-inspired CSS, live green constellation canvas, hero, and HUD SLA cards for Streamlit
├── static/
│   └── index.html                 # Native Evadus-styled single-page web UI talking to FastAPI endpoints
└── tests/
    └── test_roadwatch.py          # Pytest suite covering severity, urgency, privacy, SQLite, inference speed, Grad-CAM, CSV/PDF, eval data
```

---

## 3. UI / Visual Design Specification (Evadus-Inspired Theme)

The user explicitly requested the UI to match **`https://evadus.net/`**:
- **Theme:** Ultra-dark `#0a0a0a` background, subtle CRT scanlines, live HTML5 `<canvas>` green particle constellation network.
- **Colors:** Terminal Green (`#00ff00`, `rgba(0, 255, 0, 0.3)`), Cyan-to-Blue Hero (`#00f5ff` → `#5472ff`), Crimson Cyberware (`#ff2f3f` on `#100a0b` for High Severity SLA), Amber (`#ffbd2e` for Medium), Electric Violet (`#a020f0` / `#ce53ff` for Stage B AI cards).
- **Typography:** `'Courier New', Courier, monospace` for HUD/body/bracketed links (`[ INSPECT ]`), `Impact, 'Arial Black', sans-serif` for glitch section titles.
- **Dual UI Entrypoints:**
  - `app.py` (Streamlit, port `8501`): 5 tabs (`[ 01_ROAD_INSPECTOR ]`, `[ 02_BATCH_WARD_SURVEY ]`, `[ 03_VIDEO_FRAME_SCAN ]`, `[ 04_CITY_MAP_HISTORY ]`, `[ 05_MODEL_BENCHMARKS ]`).
  - `api.py` + `static/index.html` (FastAPI, port `8000`): `/` serves the native Evadus-style web portal; `/docs` serves Swagger UI; key endpoints are `GET /api/v1/health`, `POST /api/v1/analyze` (supports `include_images=true` for base64 outputs), `POST /api/v1/sample-demo`, `GET /api/v1/inspections`, `GET /api/v1/benchmarks`.

---

## 4. Honest Verification Status & Known Blockers

### What Is Verified
- All Python files pass `python -m py_compile`.
- `docs/generate_deck.py` ran and produced `docs/RoadWatch_Comprehensive_Presentation.pptx`.
- Both UIs and all `src/` modules are committed cleanly on `main`.

### What Is NOT Yet Verified / Known Environment Issues
1. **Python Version Blocker:** The local Windows machine currently only has **Python 3.14.7** (`C:\Python314\python.exe`). PyTorch, TorchVision, and Ultralytics do not have standard stable wheels for Python 3.14, and importing `pandas` in Python 3.14 previously failed with `ImportError: DLL load failed while importing properties: An Application Control policy has blocked this file` (Windows Defender / Smart App Control blocking `.pyd` DLLs in `AppData\Roaming\Python\Python314`).
   - **Fix:** Install **Python 3.11 or 3.12** (with PATH), add Windows Defender exclusions for `roadwatch/` and `.venv/`, and install `requirements.txt` inside `roadwatch\.venv`.
2. **PowerShell Script Restriction:** `pip` / `.ps1` activation may be blocked by PowerShell `ExecutionPolicy`. Workaround: run `python -m pip ...`, `python -m pytest`, `python -m streamlit run app.py`, or use **Command Prompt (`cmd.exe`)** / `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.
3. **Tests Not Run Yet:** `tests/test_roadwatch.py` has **not** been executed yet because `cv2`, `pytest`, `fpdf2`, `streamlit`, etc., are not installed in a working `.venv`.
4. **No Trained Weights Yet:** `models/best.pt` and `models/classifier_mobilenetv2.pt` do not exist yet. Until trained, `src/infer.py` uses `_heuristic_contour_detect()` and `src/gradcam.py` uses its OpenCV black-hat/Sobel fallback.
5. **Placeholder Benchmark Numbers:** `src/evaluation_data.py` contains reference/target evaluation numbers for UI demonstration. Replace them with real measured metrics after training on the prepared dataset.
6. **Git Push Check:** Local commit `143bcf4` (and any newer doc commits) should be pushed to `origin/main` once ready.

---

## 5. Immediate Next Steps for the Next Agent

1. Check if Python 3.11 or 3.12 is installed (`py --list`); if so, create `roadwatch\.venv`, install `requirements.txt`, and run `pytest -v`.
2. Help the user launch and visually verify `streamlit run app.py` and `uvicorn api:app --reload --port 8000`.
3. Guide or script dataset ingestion into `data/raw/` -> `data/processed/` (strictly split by source/video sequence, 70/15/15) and run `01_eda.ipynb`.
4. Complete training in `02_classifier_baseline.ipynb` and `03_yolo_training.ipynb` (or Google Colab/Kaggle GPU), place weights in `models/`, update `src/evaluation_data.py` with real metrics, and document 6–10 real failure-case images for Section 8.4.
5. Assist with Hugging Face Spaces / Streamlit Community Cloud deployment and VTU 1BCP308 final report & exhibition deliverables listed in `REMAINING_TODO.md`.
