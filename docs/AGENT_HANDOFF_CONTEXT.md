# RoadWatch — Complete Agent Handoff Context

> **Purpose:** Give this file to any AI coding agent or developer so they immediately have full context on the project's goal, repository layout, trained models, real measured metrics, verified tests/servers, environment quirks, and remaining P3/P4 tasks.  
> **Snapshot Date:** 4 December 2026

---

## 1. Project Identity & Goal

- **Name:** **RoadWatch** — Pothole Detection from Road Images using Deep Learning
- **Course:** VTU Semester 3 Community / Societal Project (`1BCP308`)
- **Goal:** A software-only full-stack web application that detects potholes in road images/videos, estimates relative severity (`Low` / `Medium` / `High`), computes a `0–100` repair priority score & municipal SLA tier, explains predictions with Grad-CAM, protects privacy (face/plate blurring), logs inspections to SQLite + Folium map, and exports downloadable CSV and PDF reports.
- **GitHub Remote:** `https://github.com/rijulbhattacharjee-commits/Roadwatch---An-AI-powered-pothole-detection-system.git`
- **Local Workspace:** `c:\Users\Admin\OneDrive\Desktop\College\Project`
- **Git Repository Root:** `c:\Users\Admin\OneDrive\Desktop\College\Project\roadwatch` (branch: `main`)

---

## 2. Dataset & Trained Model Summary (Real Measured Results)

### Kaggle Datasets (`scripts/download_kaggle_data.py` & `scripts/prepare_dataset.py`)
1. `andrewmvd/pothole-detection` (CC0: Public Domain, Pascal VOC XML)
2. `anggadwisunarto/potholes-detection-yolov8` (Open Kaggle Dataset, YOLOv8 TXT)
3. `atulyakumar98/pothole-detection-dataset` (Open Kaggle Dataset, `normal` / `potholes`)
*(Note: `chitholian/annotated-potholes-image-dataset` returned HTTP 403 and was excluded.)*

- **Detection Splits (`data/processed/`):** `1,826` images (`1,279` train / `273` val / `274` test, incl. `236` clean negative road backgrounds), `5,899` pothole boxes, resolutions `135x120` to `5760x3840`, **`0` cross-split MD5 duplicates**.
- **Classification Splits (`data/processed_cls/`):** `1,047` images (`732` train / `156` val / `159` test), **`0` cross-split MD5 duplicates**.

### Stage A — MobileNetV2 Classifier (`models/classifier_mobilenetv2.pt`, `9.15 MB`)
- **With Augmentation (Saved):** Test Accuracy `98.74%`, Precision `99.06%`, Recall `99.06%`, F1 `0.9906`, ROC-AUC `0.9995`, CPU Latency `10.39 ms/img`.
- **Without Augmentation (Ablation):** Test Accuracy `99.37%`, Precision `99.07%`, Recall `100.0%`, F1 `0.9953`, ROC-AUC `0.9996`, CPU Latency `10.24 ms/img`.

### Stage B — YOLOv8n Detector (`models/best.pt`, `6.47 MB`)
- **YOLOv8n (+ Augmentation, Saved):** Test `mAP@0.5 = 0.7544`, `mAP@0.5:0.95 = 0.4676`, Precision `0.7312`, Recall `0.6908`, F1 `0.7104`, CPU Latency `18.85 ms/img`.
- **YOLOv8n (No Augmentation Ablation):** Test `mAP@0.5 = 0.6549`, `mAP@0.5:0.95 = 0.3753`, Precision `0.7260`, Recall `0.6039`, F1 `0.6593` (`+9.95%` mAP@0.5 gain from augmentation).
- **YOLOv8s:** Skipped in local CPU training due to runtime budget (>15 min threshold).
- **Confidence Sweep (`0.15`..`0.75`):** Saved in `data/metrics_yolo.json` (`0.25 -> P=0.7474, R=0.7005, F1=0.7232`; `0.35 -> P=0.8096, R=0.6316, F1=0.7096`).
- **Error Analysis:** 8 annotated FP/FN test failure images saved in `docs/error_analysis/` and displayed in Streamlit Tab 5.

---

## 3. Repository Map

```text
roadwatch/
├── .streamlit/config.toml         # Dark cyberpunk Streamlit base theme (#0a0a0a, #00ff00, monospace)
├── api.py                         # Async FastAPI backend + Swagger (/docs) + serves static/index.html at /
├── app.py                         # 5-tab Streamlit web application
├── requirements.txt
├── README.md
├── PROJECT_OVERVIEW.md            # Master living documentation (mirrored at ../PROJECT_OVERVIEW.md)
├── data/
│   ├── data.yaml                  # Ultralytics YOLO config (path: data/processed, 0: pothole)
│   ├── dataset_summary.json       # Verified dataset split counts, resolution range & 0-leakage check
│   ├── metrics_classifier.json    # Real Stage A MobileNetV2 test/val metrics
│   ├── metrics_yolo.json          # Real Stage B YOLOv8n metrics, sweep & error analysis metadata
│   ├── roadwatch_history.db       # SQLite database (git-ignored)
│   ├── raw/                       # Downloaded Kaggle datasets (git-ignored)
│   ├── processed/                 # YOLO train/val/test images & labels (git-ignored)
│   └── processed_cls/             # Classification train/val/test images (git-ignored)
├── docs/
│   ├── RoadWatch_Project_Plan.md  # Full VTU project specification + status tracking (mirrored at ../)
│   ├── REMAINING_TODO.md          # Remaining P3/P4 checklist (mirrored at ../)
│   ├── AGENT_HANDOFF_CONTEXT.md   # This file (mirrored at ../)
│   ├── error_analysis/            # 8 real annotated FP/FN test failure images
│   ├── generate_deck.py           # python-pptx script generating the 12-slide deck
│   └── RoadWatch_Comprehensive_Presentation.pptx
├── models/
│   ├── best.pt                    # Trained Stage B YOLOv8n weights (git-ignored by models/*.pt)
│   ├── classifier_mobilenetv2.pt  # Trained Stage A MobileNetV2 weights (git-ignored by models/*.pt)
│   └── pretrained/                # Cached yolov8n.pt & yolov8s.pt (git-ignored)
├── notebooks/
│   ├── 01_eda.ipynb               # Kaggle dataset indexing & MD5 leakage check
│   ├── 02_classifier_baseline.ipynb # Stage A MobileNetV2 results & loader
│   └── 03_yolo_training.ipynb     # Stage B YOLOv8n results & loader
├── scripts/
│   ├── download_kaggle_data.py    # Downloads Kaggle datasets into data/raw/
│   ├── prepare_dataset.py         # Cleans, MD5/dHash deduplicates, converts XML->YOLO & splits 70/15/15
│   ├── train_classifier.py        # Trains MobileNetV2 (no_aug & with_aug) & writes metrics_classifier.json
│   └── train_yolo.py              # Trains YOLOv8n (aug & no_aug), threshold sweep & error analysis
├── src/
│   ├── preprocess.py, infer.py, gradcam.py, severity.py, urgency.py, privacy.py,
│   ├── database.py, report.py, evaluation_data.py, ui_theme.py
├── static/index.html              # Native Evadus-styled single-page web UI talking to FastAPI
└── tests/test_roadwatch.py        # 12 unit, ML, report & async FastAPI endpoint tests
```

---

## 4. Verification Status & Environment Notes

### Verified Passing
- **`python -m pytest roadwatch/tests/test_roadwatch.py -v`**: **12/12 PASSED** (6.14s outside sandbox; requires `BypassSandbox: true` for `asyncio` socketpair in `test_fastapi_endpoints`).
- **Live FastAPI Server (`uvicorn api:app --host 127.0.0.1 --port 8000`):** Verified `GET /api/v1/health` (`200`, `yolo_weights_loaded: True`, `classifier_weights_loaded: True`), `GET /` (`200`), and `POST /api/v1/sample-demo` (`200`, `potholes=3, severity=Medium`).
- **Live Streamlit Server (`streamlit run app.py --server.port 8501`):** Verified `GET /_stcore/health` (`200 ok`) and `GET /` (`200`).

### Important Environment Quirks (Windows + Python 3.14.7)
1. **Python 3.14 `anyio.to_thread` / Sandbox `socketpair()`:** Inside the terminal sandbox (`BypassSandbox: false`), `socket.socketpair()` hangs `asyncio` / `TestClient`. All route handlers in `api.py` were converted to `async def` + `HTMLResponse` (removing `FileResponse` & `anyio.to_thread` dependency), and `test_fastapi_endpoints` uses `httpx.AsyncClient(ASGITransport)` (`BypassSandbox: true` when running `pytest` or local servers on Windows).
2. **Ultralytics Config Path:** Set `$env:YOLO_CONFIG_DIR = "C:\Users\Admin\OneDrive\Desktop\College\Project\roadwatch\.ultralytics"` if `AppData\Roaming\Ultralytics` is not writable.
3. **OneDrive Folder Locks:** Never call `shutil.rmtree()` on OneDrive-tracked split root directories; delete files inside instead.
4. **Gitignored Weights:** `models/*.pt` is gitignored. Before deploying to Streamlit Cloud / Hugging Face Spaces, either explicitly force-add or un-ignore `models/best.pt` and `models/classifier_mobilenetv2.pt` (~15.6 MB combined) or pull them at startup.

---

## 5. Remaining Tasks (P3 & P4)

1. Push local commits to GitHub (`git -C roadwatch push origin main`).
2. Deploy public live demo on Hugging Face Spaces or Streamlit Community Cloud + record 2-minute backup demo video.
3. Complete VTU `1BCP308` academic items in `REMAINING_TODO.md`: team/guide details, 5–8 paper literature survey table, MoRTH citations, civil faculty threshold feedback notes, 5–10 classmate usability test, exhibition poster, and final 12-chapter report.
