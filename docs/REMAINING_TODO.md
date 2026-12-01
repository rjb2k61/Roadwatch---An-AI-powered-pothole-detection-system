# RoadWatch — Remaining To-Do List (What Is Left in the Plan)

> **Last Updated:** 1 December 2026  
> **Reference Plan:** [`RoadWatch_Project_Plan.md`](RoadWatch_Project_Plan.md)  
> **Codebase Status:** Full-stack application (`app.py`, `api.py`, `static/index.html`, `src/*`), notebooks, tests, and presentation are implemented. What remains is **environment setup & verification, dataset collection, model training, real evaluation, deployment, and VTU academic documentation**.

---

## P0 — Immediate Environment, Verification & Git Sync (Do First)

- [ ] **Install Python 3.11 or 3.12** (currently the machine only has Python 3.14, which lacks stable PyTorch / Ultralytics wheels and triggered a Windows Defender `pandas` DLL block in user `AppData`).
  - Check **"Add python.exe to PATH"** during installation.
  - Add Windows Defender folder exclusions for `roadwatch/` and `.venv/`.
- [ ] **Create `.venv` and install dependencies:**
  ```cmd
  cd "c:\Users\Admin\OneDrive\Desktop\College\Project\roadwatch"
  py -3.11 -m venv .venv
  .venv\Scripts\activate
  pip install -r requirements.txt
  ```
- [ ] **Run the automated test suite (`pytest -v`)** on `tests/test_roadwatch.py` and fix any environment-specific issues.
- [ ] **Smoke-test both frontends live:**
  - Streamlit 5-tab app: `python -m streamlit run app.py` (`http://localhost:8501`)
  - FastAPI + Evadus-styled web portal: `python -m uvicorn api:app --reload --port 8000` (`http://localhost:8000/` and `/docs`)
  - Verify 1-click sample demo, file upload, Grad-CAM rendering, CSV/PDF download, and SQLite persistence.
- [ ] **Push latest local commits to GitHub:**
  ```cmd
  git -C roadwatch push origin main
  ```

---

## P1 — Dataset Collection & Preparation (Plan Section 6)

Currently `data/raw/` and `data/processed/{images,labels}/{train,val,test}/` contain only `.gitkeep` placeholders.

- [ ] **Download 2–3 free public pothole datasets** from Kaggle and Roboflow Universe (plus normal/clean road images for the `no pothole` class).
- [ ] **Record dataset licences, authors, and source URLs** (for Section 6.3 and Section 18 References).
- [ ] **Clean & convert annotations to YOLO format** (`class_id x_center y_center width height`, normalized `0–1`, class `0: pothole` matching `data/data.yaml`).
- [ ] **Split by source/video sequence (~70% train / 15% val / 15% test)** — never split video frames randomly to avoid data leakage.
- [ ] **Apply training-set-only augmentation** (horizontal flip, brightness/contrast jitter, slight rotation, blur, random crop).
- [ ] **Run `notebooks/01_eda.ipynb`** to verify zero cross-split MD5 duplicates and fill out **Section 6.3 Dataset Documentation Table** (image counts, pothole instance counts, resolution range, licences).

---

## P2 — ML Model Training, Tuning & Real Evaluation (Plan Sections 8 & 10)

Currently `models/` has no `.pt` weights; `src/infer.py` and `src/gradcam.py` run using their OpenCV morphological fallbacks. Also, `src/evaluation_data.py` currently holds reference/target numbers rather than measured run metrics.

- [ ] **Train Stage A Baseline Classifier (`notebooks/02_classifier_baseline.ipynb`):**
  - Transfer learning with pretrained MobileNetV2 (`224x224`, 2 classes).
  - Step 1: freeze backbone, train head 5–10 epochs. Step 2: unfreeze last blocks, fine-tune at `lr=1e-4` with Adam + early stopping.
  - Export weights to `models/classifier_mobilenetv2.pt`.
  - Record real Accuracy, Precision, Recall (target $\ge 90\%$), F1, Confusion Matrix, and ROC-AUC on held-out test set.
- [ ] **Train Stage B YOLO Detector (`notebooks/03_yolo_training.ipynb`):**
  - Train `yolov8n.pt` (and `yolov8s.pt` for comparison) on `data/data.yaml` (`imgsz=640`, 50–100 epochs, Colab/Kaggle GPU).
  - Export best weights to `models/best.pt`.
  - Record real Precision, Recall, `mAP@0.5` (target $\ge 0.60$), `mAP@0.5:0.95`, and PR curve on held-out test set.
- [ ] **Run the 4 required experiments (Section 8.5):**
  1. Classifier vs. detector comparison.
  2. With vs. without data augmentation.
  3. `yolov8n` vs. `yolov8s`.
  4. Confidence threshold sweep (`0.15–0.75`) on precision and recall.
- [ ] **Update `src/evaluation_data.py`** with the actual measured metrics from your runs.
- [ ] **Perform real Error Analysis (Section 8.4):** Collect 6–10 actual false-positive / false-negative test images (shadows, wet roads, manhole covers, patched tarmac, blur, small distant potholes) with explanations.
- [ ] **Verify CPU inference speed** ($\le 3$ seconds per image) with `models/best.pt` loaded.

---

## P3 — Cloud Deployment & Demo Assets (Plan Sections 2.3, 7.2, 11, 15)

- [ ] **Deploy a free public demo** on **Hugging Face Spaces** or **Streamlit Community Cloud** (commit `models/best.pt` and `models/classifier_mobilenetv2.pt` or host weights via HF Hub if >100 MB).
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
  - Refresh `docs/RoadWatch_Comprehensive_Presentation.pptx` (via `docs/generate_deck.py`) with real trained-model metrics, confusion matrix, PR curves, and live demo screenshots.
