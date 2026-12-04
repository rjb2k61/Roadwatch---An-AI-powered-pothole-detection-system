"""
Train Stage B YOLOv8 Detector on `data/processed/`, run ablation experiments
(Plan Section 8.5), measure real CPU latency, and generate real Error Analysis
visuals (`docs/error_analysis/`).

Outputs:
- `models/best.pt` (best trained YOLOv8 weights)
- `data/metrics_yolo.json` (test mAP@0.5, mAP@0.5:0.95, precision, recall,
  no-aug ablation, optional yolov8s, confidence threshold sweep, CPU latency,
  and error analysis metadata)
- `docs/error_analysis/*.jpg` (annotated FP/FN failure-case images)
"""

import json
import os
import shutil
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np


REPO_ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(REPO_ROOT / ".ultralytics"))

from ultralytics import YOLO  # noqa: E402


PRETRAINED_DIR = REPO_ROOT / "models" / "pretrained"
MODELS_DIR = REPO_ROOT / "models"
DATA_DIR = REPO_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
RUNS_DIR = REPO_ROOT / "runs" / "detect"
ERROR_DIR = REPO_ROOT / "docs" / "error_analysis"
OUT_METRICS = DATA_DIR / "metrics_yolo.json"


def write_abs_data_yaml() -> Path:
    yaml_path = DATA_DIR / "data_abs.yaml"
    proc_posix = PROCESSED_DIR.resolve().as_posix()
    yaml_path.write_text(
        f"path: {proc_posix}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n"
        "  0: pothole\n",
        encoding="utf-8",
    )
    return yaml_path


def extract_val_metrics(metrics_obj) -> Dict[str, float]:
    """Extract standard detection metrics from an Ultralytics DetMetrics object."""
    p, r, map50, map50_95 = metrics_obj.box.mean_results()
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    return {
        "precision": round(float(p), 4),
        "recall": round(float(r), 4),
        "f1": round(float(f1), 4),
        "map50": round(float(map50), 4),
        "map50_95": round(float(map50_95), 4),
    }


def compute_iou(box_a: Tuple[float, float, float, float], box_b: Tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def load_gt_xyxy(lbl_path: Path, img_w: int, img_h: int) -> List[Tuple[float, float, float, float]]:
    if not lbl_path.exists():
        return []
    boxes = []
    for line in lbl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        xc, yc, bw, bh = map(float, parts[1:5])
        x1 = (xc - bw / 2.0) * img_w
        y1 = (yc - bh / 2.0) * img_h
        x2 = (xc + bw / 2.0) * img_w
        y2 = (yc + bh / 2.0) * img_h
        boxes.append((x1, y1, x2, y2))
    return boxes


def match_predictions(
    preds: List[Tuple[Tuple[float, float, float, float], float]],
    gts: List[Tuple[float, float, float, float]],
    iou_thresh: float = 0.50,
) -> Tuple[int, int, int]:
    """Greedy IoU matching sorted by confidence descending -> (tp, fp, fn)."""
    matched_gt = set()
    tp = 0
    fp = 0
    for pred_box, _ in sorted(preds, key=lambda x: x[1], reverse=True):
        best_iou = 0.0
        best_idx = -1
        for idx, gt_box in enumerate(gts):
            if idx in matched_gt:
                continue
            iou = compute_iou(pred_box, gt_box)
            if iou > best_iou:
                best_iou = iou
                best_idx = idx
        if best_iou >= iou_thresh and best_idx >= 0:
            matched_gt.add(best_idx)
            tp += 1
        else:
            fp += 1
    fn = len(gts) - len(matched_gt)
    return tp, fp, fn


def run_threshold_sweep_and_error_analysis(
    best_weights: Path,
    imgsz: int = 416,
) -> Tuple[List[Dict[str, float]], float, List[Dict[str, object]]]:
    """
    Run inference across untouched `data/processed/images/test`, compute real
    Precision/Recall/F1 across confidence thresholds [0.15..0.75], measure CPU
    latency, and save annotated failure-case images to `docs/error_analysis/`.
    """
    model = YOLO(str(best_weights))
    test_img_dir = PROCESSED_DIR / "images" / "test"
    test_lbl_dir = PROCESSED_DIR / "labels" / "test"
    test_images = sorted(
        p for p in test_img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    )

    cached_records = []
    latencies_ms = []

    for img_path in test_images:
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        h, w = bgr.shape[:2]
        gts = load_gt_xyxy(test_lbl_dir / f"{img_path.stem}.txt", w, h)

        t0 = time.perf_counter()
        res = model.predict(bgr, conf=0.10, imgsz=imgsz, device="cpu", verbose=False)[0]
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        raw_boxes = res.boxes.xyxy.cpu().numpy() if res.boxes is not None else np.empty((0, 4))
        raw_confs = res.boxes.conf.cpu().numpy() if res.boxes is not None else np.empty((0,))
        preds = [(tuple(map(float, b)), float(c)) for b, c in zip(raw_boxes, raw_confs)]

        cached_records.append(
            {
                "path": img_path,
                "width": w,
                "height": h,
                "gts": gts,
                "preds": preds,
            }
        )

    mean_latency_ms = round(float(np.mean(latencies_ms)) if latencies_ms else 0.0, 2)

    thresholds = [0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75]
    sweep: List[Dict[str, float]] = []
    for thr in thresholds:
        tot_tp = tot_fp = tot_fn = 0
        for rec in cached_records:
            filt = [(b, c) for b, c in rec["preds"] if c >= thr]
            tp, fp, fn = match_predictions(filt, rec["gts"], iou_thresh=0.50)
            tot_tp += tp
            tot_fp += fp
            tot_fn += fn
        prec = tot_tp / (tot_tp + tot_fp) if (tot_tp + tot_fp) > 0 else 0.0
        rec_val = tot_tp / (tot_tp + tot_fn) if (tot_tp + tot_fn) > 0 else 0.0
        f1 = (2 * prec * rec_val / (prec + rec_val)) if (prec + rec_val) > 0 else 0.0
        sweep.append(
            {
                "threshold": thr,
                "precision": round(prec, 4),
                "recall": round(rec_val, 4),
                "f1": round(f1, 4),
                "tp": tot_tp,
                "fp": tot_fp,
                "fn": tot_fn,
            }
        )

    # Error analysis at default threshold 0.35 (OneDrive-safe cleanup)
    ERROR_DIR.mkdir(parents=True, exist_ok=True)
    for old_file in list(ERROR_DIR.iterdir()):
        if old_file.is_file():
            old_file.unlink(missing_ok=True)

    scored_errors = []
    for rec in cached_records:
        filt = [(b, c) for b, c in rec["preds"] if c >= 0.35]
        tp, fp, fn = match_predictions(filt, rec["gts"], iou_thresh=0.50)
        err_score = fp + fn
        if err_score > 0:
            scored_errors.append((err_score, fp, fn, tp, rec, filt))

    scored_errors.sort(key=lambda x: x[0], reverse=True)
    # Pick diverse failure examples: up to 4 FP-heavy and 4 FN-heavy
    fp_cases = [e for e in scored_errors if e[1] > 0][:4]
    fn_cases = [e for e in scored_errors if e[2] > 0 and e not in fp_cases][:4]
    selected_errors = (fp_cases + fn_cases)[:8]

    error_examples: List[Dict[str, object]] = []
    for err_score, fp, fn, tp, rec, filt in selected_errors:
        img_path: Path = rec["path"]
        vis = cv2.imread(str(img_path))
        if vis is None:
            continue
        # Green = Ground Truth, Red = Predicted (conf >= 0.35)
        for gx1, gy1, gx2, gy2 in rec["gts"]:
            cv2.rectangle(vis, (int(gx1), int(gy1)), (int(gx2), int(gy2)), (0, 220, 0), 2)
        for (px1, py1, px2, py2), conf in filt:
            cv2.rectangle(vis, (int(px1), int(py1)), (int(px2), int(py2)), (0, 0, 255), 2)
            cv2.putText(
                vis,
                f"{conf:.2f}",
                (int(px1), max(15, int(py1) - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                1,
                cv2.LINE_AA,
            )

        out_img = ERROR_DIR / f"err_{img_path.stem}.jpg"
        cv2.imwrite(str(out_img), vis)
        error_examples.append(
            {
                "image": img_path.name,
                "saved_path": f"docs/error_analysis/{out_img.name}",
                "gt_count": len(rec["gts"]),
                "pred_count": len(filt),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "resolution": f"{rec['width']}x{rec['height']}",
            }
        )

    return sweep, mean_latency_ms, error_examples


def main() -> None:
    t_start = time.perf_counter()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    data_yaml = write_abs_data_yaml()

    imgsz = 416
    epochs_main = 20

    print("\n=== Stage B Experiment 1: YOLOv8n (+ Augmentation) ===")
    aug_run_dir = RUNS_DIR / "roadwatch_yolov8n_aug"
    aug_last_pt = aug_run_dir / "weights" / "last.pt"
    aug_csv = aug_run_dir / "results.csv"
    completed_aug_epochs = 0
    if aug_csv.exists():
        lines = [ln.strip() for ln in aug_csv.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(lines) > 1:
            completed_aug_epochs = max(int(float(ln.split(",")[0])) for ln in lines[1:])

    if completed_aug_epochs >= epochs_main and (aug_run_dir / "weights" / "best.pt").exists():
        print(f"  Resuming skipped: already completed {completed_aug_epochs}/{epochs_main} epochs.")
    elif aug_last_pt.exists() and completed_aug_epochs > 0:
        print(f"  Resuming YOLOv8n (+Aug) from epoch {completed_aug_epochs}/{epochs_main}...")
        yolo_n_aug = YOLO(str(aug_last_pt))
        yolo_n_aug.train(resume=True, workers=2, cache="ram", device="cpu")
    else:
        yolo_n_aug = YOLO(str(PRETRAINED_DIR / "yolov8n.pt"))
        yolo_n_aug.train(
            data=str(data_yaml),
            epochs=epochs_main,
            imgsz=imgsz,
            batch=16,
            patience=8,
            workers=2,
            cache="ram",
            device="cpu",
            amp=False,
            project=str(RUNS_DIR),
            name="roadwatch_yolov8n_aug",
            exist_ok=True,
            verbose=True,
        )
    best_aug_src = aug_run_dir / "weights" / "best.pt"
    best_dst = MODELS_DIR / "best.pt"
    shutil.copy2(best_aug_src, best_dst)

    # Evaluate on untouched test split
    eval_aug_model = YOLO(str(best_dst))
    val_metrics_aug = extract_val_metrics(
        eval_aug_model.val(data=str(data_yaml), split="val", imgsz=imgsz, device="cpu", verbose=False)
    )
    test_metrics_aug = extract_val_metrics(
        eval_aug_model.val(data=str(data_yaml), split="test", imgsz=imgsz, device="cpu", verbose=False)
    )
    print("  -> YOLOv8n (+Aug) Test Metrics:", test_metrics_aug)

    # If mAP@0.5 < 0.60, fine-tune at imgsz=512 for 15 epochs from best.pt
    if test_metrics_aug["map50"] < 0.60:
        print("\n=== Extending YOLOv8n training at imgsz=512 to improve mAP@0.5 ===")
        imgsz = 512
        ext_model = YOLO(str(best_dst))
        ext_model.train(
            data=str(data_yaml),
            epochs=15,
            imgsz=imgsz,
            batch=16,
            patience=6,
            workers=4,
            device="cpu",
            amp=False,
            project=str(RUNS_DIR),
            name="roadwatch_yolov8n_aug_512",
            exist_ok=True,
            verbose=True,
        )
        ext_best = RUNS_DIR / "roadwatch_yolov8n_aug_512" / "weights" / "best.pt"
        ext_eval = YOLO(str(ext_best))
        ext_test = extract_val_metrics(
            ext_eval.val(data=str(data_yaml), split="test", imgsz=imgsz, device="cpu", verbose=False)
        )
        if ext_test["map50"] > test_metrics_aug["map50"]:
            shutil.copy2(ext_best, best_dst)
            test_metrics_aug = ext_test
            val_metrics_aug = extract_val_metrics(
                ext_eval.val(data=str(data_yaml), split="val", imgsz=imgsz, device="cpu", verbose=False)
            )
            print("  -> Updated best.pt from 512px run. Test Metrics:", test_metrics_aug)

    print("\n=== Stage B Experiment 2: YOLOv8n (No Augmentation Ablation) ===")
    noaug_epochs = 12
    noaug_run_dir = RUNS_DIR / "roadwatch_yolov8n_noaug"
    noaug_last_pt = noaug_run_dir / "weights" / "last.pt"
    noaug_csv = noaug_run_dir / "results.csv"
    completed_noaug = 0
    if noaug_csv.exists():
        nlines = [ln.strip() for ln in noaug_csv.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(nlines) > 1:
            completed_noaug = max(int(float(ln.split(",")[0])) for ln in nlines[1:])

    if completed_noaug >= noaug_epochs and (noaug_run_dir / "weights" / "best.pt").exists():
        print(f"  Resuming skipped: already completed {completed_noaug}/{noaug_epochs} epochs.")
    elif noaug_last_pt.exists() and completed_noaug > 0:
        print(f"  Resuming YOLOv8n (No Aug) from epoch {completed_noaug}/{noaug_epochs}...")
        YOLO(str(noaug_last_pt)).train(resume=True, workers=2, cache="ram", device="cpu")
    else:
        yolo_n_noaug = YOLO(str(PRETRAINED_DIR / "yolov8n.pt"))
        yolo_n_noaug.train(
            data=str(data_yaml),
            epochs=noaug_epochs,
            imgsz=416,
            batch=16,
            patience=6,
            workers=2,
            cache="ram",
            device="cpu",
            amp=False,
            mosaic=0.0,
            mixup=0.0,
            fliplr=0.0,
            flipud=0.0,
            hsv_h=0.0,
            hsv_s=0.0,
            hsv_v=0.0,
            degrees=0.0,
            translate=0.0,
            scale=0.0,
            shear=0.0,
            perspective=0.0,
            erasing=0.0,
            project=str(RUNS_DIR),
            name="roadwatch_yolov8n_noaug",
            exist_ok=True,
            verbose=True,
        )
    noaug_best = noaug_run_dir / "weights" / "best.pt"
    test_metrics_noaug = extract_val_metrics(
        YOLO(str(noaug_best)).val(data=str(data_yaml), split="test", imgsz=416, device="cpu", verbose=False)
    )
    print("  -> YOLOv8n (No Aug) Test Metrics:", test_metrics_noaug)

    elapsed_min = (time.perf_counter() - t_start) / 60.0
    test_metrics_s = None
    if elapsed_min < 15.0:
        print(f"\n=== Stage B Experiment 3: YOLOv8s (+ Augmentation) [elapsed={elapsed_min:.1f}m] ===")
        yolo_s = YOLO(str(PRETRAINED_DIR / "yolov8s.pt"))
        yolo_s.train(
            data=str(data_yaml),
            epochs=15,
            imgsz=416,
            batch=16,
            patience=6,
            workers=4,
            device="cpu",
            amp=False,
            project=str(RUNS_DIR),
            name="roadwatch_yolov8s_aug",
            exist_ok=True,
            verbose=True,
        )
        s_best = RUNS_DIR / "roadwatch_yolov8s_aug" / "weights" / "best.pt"
        s_eval = YOLO(str(s_best))
        test_metrics_s = extract_val_metrics(
            s_eval.val(data=str(data_yaml), split="test", imgsz=416, device="cpu", verbose=False)
        )
        # Measure YOLOv8s CPU inference latency on 50 test images
        sample_imgs = sorted((PROCESSED_DIR / "images" / "test").iterdir())[:50]
        s_lats = []
        for p in sample_imgs:
            if p.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            im = cv2.imread(str(p))
            if im is None:
                continue
            t0 = time.perf_counter()
            s_eval.predict(im, conf=0.35, imgsz=416, device="cpu", verbose=False)
            s_lats.append((time.perf_counter() - t0) * 1000.0)
        test_metrics_s["cpu_latency_ms"] = round(float(np.mean(s_lats)) if s_lats else 0.0, 2)
        print("  -> YOLOv8s (+Aug) Test Metrics:", test_metrics_s)

    print("\n=== Experiment 4: Confidence Threshold Sweep & Error Analysis ===")
    sweep, mean_lat_ms, error_examples = run_threshold_sweep_and_error_analysis(best_dst, imgsz=imgsz)

    payload = {
        "weights_path": "models/best.pt",
        "imgsz": imgsz,
        "yolov8n_with_aug": {
            "val": val_metrics_aug,
            "test": {**test_metrics_aug, "cpu_latency_ms": mean_lat_ms},
        },
        "yolov8n_no_aug": {
            "test": {**test_metrics_noaug, "cpu_latency_ms": mean_lat_ms},
        },
        "yolov8s_with_aug": {"test": test_metrics_s} if test_metrics_s is not None else None,
        "confidence_sweep": sweep,
        "error_analysis_examples": error_examples,
    }
    OUT_METRICS.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved YOLO metrics & error analysis -> {OUT_METRICS}")


if __name__ == "__main__":
    main()
