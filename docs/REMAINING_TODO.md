# RoadWatch — Remaining To-Do List (What Is Left in the Plan)

> **Last Updated:** 4 December 2026  
> **Reference Plan:** [`RoadWatch_Project_Plan.md`](RoadWatch_Project_Plan.md)  
> **Current Status:** All critical engineering milestones (**P0 Verification, P1 Kaggle Dataset Pipeline, P2 Stage A & Stage B Model Training, Ablations, Real Metrics Integration, Error Analysis, and Live Server Smoke Tests**) are **DONE**. What remains is **cloud deployment (P3)**, **GitHub remote push**, and **VTU 1BCP308 academic/exhibition paperwork (P4)**.

---

## P0 — Immediate Environment, Verification & Git Sync

- [x] **Verify Python ML environment & packages:** Python 3.14.7 with `torch 2.15.0+cpu`, `torchvision 0.29.2`, `ultralytics 8.4.208`, `opencv-python-headless 5.0.0.93`, `pandas 3.1.1`, `scikit-learn 1.9.1`, `streamlit 1.67.0`, `fpdf2 2.9.0`, `folium 0.20.0`, `pytest 9.2.0`, `fastapi`, `uvicorn`. *(Note: optional Python 3.11/3.12 `.venv` is only needed if creating a clean portable env for deployment.)*
- [x] **Run the automated test suite (`pytest -v`):** Fixed PDF Unicode/en-dash, multi-scale morphological fallback, and FastAPI `async def` / `ASGITransport` issues; **12/12 tests passing** in `tests/test_roadwatch.py`.
- [x] **Smoke-test both frontends live:**
  - FastAPI + Evadus-styled web portal (`uvicorn api:app --host 127.0.0.1 --port 8000`): verified `/`, `/api/v1/health` (`yolo_weights_loaded: True`, `classifier_weights_loaded: True`), and `/api/v1/sample-demo` (`HTTP 200`).
  - Streamlit 5-tab app (`streamlit run app.py --server.port 8501`): verified `/_stcore/health` (`200 ok`) and root page.
- [ ] **Push latest local commits to GitHub:**
  ```cmd
  git -C roadwatch push origin main
  ```

---

## P1 — Dataset Collection & Preparation (Plan Section 6)

- [x] **Download 3 public Kaggle pothole datasets** via `scripts/download_kaggle_data.py`:
  - `andrewmvd/pothole-detection` (CC0 Public Domain)
  - `anggadwisunarto/potholes-detection-yolov8` (YOLOv8 TXT)
  - `atulyakumar98/pothole-detection-dataset` (normal/pothole classification)
- [x] **Record dataset licences, authors, and source URLs** in `data/dataset_summary.json` and Section 6.3 of `RoadWatch_Project_Plan.md`.
- [x] **Clean, deduplicate (MD5 + dHash), and convert annotations to YOLO format** via `scripts/prepare_dataset.py`.
- [x] **Split by source/dHash group (~70% train / 15% val / 15% test)** with **0 cross-split MD5 duplicates**:
  - Detection: `1,826` images (`1,279` train / `273` val / `274` test; `5,899` pothole boxes).
  - Classification: `1,047` images (`732` train / `156` val / `159` test).
- [x] **Apply training-set-only augmentation** inside `train_classifier.py` and `train_yolo.py`.
- [x] **Fill Section 6.3 Dataset Documentation Table** in `RoadWatch_Project_Plan.md` and update `notebooks/01_eda.ipynb`.

---

## P2 — ML Model Training, Tuning & Real Evaluation (Plan Sections 8 & 10)

- [x] **Train Stage A Baseline Classifier (`scripts/train_classifier.py`):**
  - Trained MobileNetV2 (frozen head + fine-tuned `features[-4:]`) and exported `models/classifier_mobilenetv2.pt` (`9.15 MB`).
  - Measured test metrics (`n=159`): **98.74% accuracy**, **99.06% recall**, **0.9906 F1**, **0.9995 ROC-AUC**, **10.39 ms** CPU latency (with augmentation); **99.37% accuracy**, **100% recall** without augmentation.
- [x] **Train Stage B YOLO Detector (`scripts/train_yolo.py`):**
  - Trained `yolov8n.pt` (`imgsz=416`, 20 epochs, `cache="ram"`) and exported `models/best.pt` (`6.47 MB`).
  - Measured test metrics (`n=274`, `828` boxes): **`mAP@0.5 = 0.7544`** (beats `>= 0.60` target), **`mAP@0.5:0.95 = 0.4676`**, Precision **`0.7312`**, Recall **`0.6908`**, F1 **`0.7104`**.
- [x] **Run required experiments (Section 8.5):**
  1. Classifier vs. detector comparison (complete).
  2. With vs. without augmentation ablation (complete: `+9.95%` mAP@0.5 gain on YOLOv8n).
  3. Confidence threshold sweep (`0.15–0.75`) on precision and recall (complete).
  - *(Note: optional `yolov8s` comparison was skipped in local CPU run due to >15 min CPU runtime budget; can optionally be run on Google Colab/Kaggle GPU later if desired.)*
- [x] **Wire real measured metrics into `src/evaluation_data.py`**, `app.py`, and `static/index.html`.
- [x] **Generate real Error Analysis images (Section 8.4):** Saved 8 annotated test FP/FN failure-case images in `docs/error_analysis/` and integrated gallery into Streamlit Tab 5.
- [x] **Verify CPU inference speed ($\le 3\text{ s}$):** Verified **18.85 ms** mean YOLO inference latency (`10.39 ms` MobileNetV2).

---

## P3 — Cloud Deployment & Demo Assets (Plan Sections 2.3, 7.2, 11, 15)

- [ ] **Deploy a free public demo** on **Hugging Face Spaces** or **Streamlit Community Cloud** (commit or host `models/best.pt` and `models/classifier_mobilenetv2.pt` — note `models/*.pt` is currently gitignored in `.gitignore`, so either un-ignore those two small weights `~15.6 MB` total or download them in deployment startup).
- [ ] **Run Usability Test (Section 11):** Have 5–10 classmates test the live app and answer a 3-question feedback form; verify new users get results within 3 clicks.
- [ ] **Record a 2-minute backup demo video** (for exhibition/viva fallback if Wi-Fi fails).

---

## P4 — VTU 1BCP308 Academic & Exhibition Deliverables (Plan Sections 2.1, 4, 9, 12, 15)

- [ ] **Fill project metadata placeholders** in `RoadWatch_Project_Plan.md`: Team name, Member 1–4 names, Guide name, Department, and individual contribution sheet.
- [ ] **Literature Survey (Section 4 & 18):** Read and summarize 5–8 CNN/YOLO pothole detection papers in a comparison table (paper, year, method, dataset, reported result, limitation).
- [ ] **Official MoRTH Citations (Section 2.1):** Add verified pothole-related road accident/casualty statistics from the Ministry of Road Transport and Highways ("Road Accidents in India", citing exact year and page) plus 1–2 recent news reports.
- [ ] **Lightweight Stakeholder Interaction (Section 12):** Discuss severity thresholds (`<2%`, `2–8%`, `>8%`) and PDF report format with your guide or a civil engineering faculty member; save meeting notes as an annexure.
- [ ] **Write Final 12-Chapter VTU Project Report** (outline in Section 15 of `RoadWatch_Project_Plan.md`) including screenshots, challenges log, and individual contribution record.
- [ ] **Prepare Exhibition Materials (Dec 4–17):**
  - 1-page user manual.
  - Exhibition poster.
  - Add live app screenshots & confusion matrix / PR curve plots from `runs/detect/roadwatch_yolov8n_aug/` into your final exhibition slide deck if needed (`docs/RoadWatch_Comprehensive_Presentation.pptx` is already updated with real metrics).
