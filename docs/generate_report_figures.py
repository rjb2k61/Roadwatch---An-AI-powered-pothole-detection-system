"""
Generate high-resolution, publication-grade figures for the RoadWatch VTU Mini Project Report
and CMRIT Final Presentation directly from real metrics JSON files, real trained weights,
and real test split outputs (zero fabricated numbers or synthetic metrics).
"""

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib_cache"))
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".ultralytics"))
sys.path.insert(0, str(ROOT))

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import numpy as np
from PIL import Image

from src.infer import get_model_service

OUT_DIR = ROOT / "docs" / "report_figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def fig_1_1_morth_fatalities():
    years = ["2020", "2021", "2022", "2023", "2024"]
    deaths = [1555, 1481, 1856, 2161, 2385]

    fig, ax = plt.subplots(figsize=(7.6, 4.0), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#f8fafc")

    bars = ax.bar(years, deaths, width=0.52, color=["#3b82f6", "#60a5fa", "#f59e0b", "#ef4444", "#b91c1c"], edgecolor="#1e293b", linewidth=0.8)
    ax.plot(years, deaths, color="#0f172a", marker="o", linewidth=1.8, markersize=6, label="Trend (+53.4% from 2020 to 2024)")

    for bar, val in zip(bars, deaths):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 55, f"{val:,}", ha="center", va="bottom", fontsize=10, fontweight="bold", color="#0f172a")

    ax.set_ylim(0, 2750)
    ax.set_ylabel("Fatalities Reported", fontsize=10.5, fontweight="bold", color="#1e293b")
    ax.set_xlabel("Calendar Year", fontsize=10.5, fontweight="bold", color="#1e293b")
    ax.set_title("Pothole-Related Road Accident Fatalities in India (MoRTH, 2020–2024)", fontsize=11.5, fontweight="bold", color="#0f172a", pad=12)
    ax.grid(axis="y", linestyle="--", alpha=0.45, color="#94a3b8")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=9.5)

    ax.text(0.99, 0.03, "Source: Ministry of Road Transport & Highways (MoRTH), Parliament Data (5-yr Total: 9,438 deaths)",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7.8, color="#475569", style="italic")

    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig1_1_morth_fatalities.png", dpi=300)
    plt.close(fig)


def fig_2_1_community_workflow():
    fig, ax = plt.subplots(figsize=(8.6, 3.8), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.2)
    ax.axis("off")

    boxes = [
        (0.3, 1.35, 2.0, 1.5, "#eff6ff", "#2563eb", "1. Commuters &\nTwo-Wheeler Riders", "Capture road hazard\nphoto on smartphone\n(No special hardware)"),
        (2.75, 1.35, 2.1, 1.5, "#f5f3ff", "#7c3aed", "2. RoadWatch AI\nTriage Engine", "Privacy blur + MobileNetV2\n+ YOLOv8n localization +\nGrad-CAM explanation"),
        (5.3, 1.35, 2.1, 1.5, "#fffbeb", "#d97706", "3. Automated PDF &\nPortal Upload", "Generates fpdf2 PDF &\nuploads via HTTP/Open311\nto Mock Gov Portal"),
        (7.8, 1.35, 1.9, 1.5, "#ecfdf5", "#059669", "4. Municipal Officer\nDesk (/gov-portal)", "Issues Ticket BBMP-RW-,\nreviews PDF & assigns\nPWD/BBMP repair crew"),
    ]
    for x, y, w, h, fc, ec, title, desc in boxes:
        rect = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.14", facecolor=fc, edgecolor=ec, linewidth=1.8)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.36, title, ha="center", va="center", fontsize=9.2, fontweight="bold", color="#0f172a")
        ax.text(x + w / 2, y + 0.48, desc, ha="center", va="center", fontsize=8.0, color="#334155")

    for x_start, x_end in [(2.38, 2.68), (4.93, 5.23), (7.48, 7.73)]:
        ax.annotate("", xy=(x_end, 2.1), xytext=(x_start, 2.1),
                    arrowprops=dict(arrowstyle="->,head_width=0.3,head_length=0.3", lw=2.0, color="#1e293b"))

    ax.text(5.0, 3.65, "Community-to-Municipality Closed-Loop Pothole Triage Workflow", ha="center", va="center", fontsize=11.5, fontweight="bold", color="#0f172a")
    ax.annotate("Public Transparency & Faster Commute Safety", xy=(1.3, 1.25), xytext=(8.75, 1.25),
                arrowprops=dict(arrowstyle="->", lw=1.4, linestyle="--", color="#059669", connectionstyle="arc3,rad=-0.22"),
                ha="center", va="top", fontsize=8.5, fontweight="bold", color="#047857")

    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig2_1_community_workflow.png", dpi=300)
    plt.close(fig)


def fig_5_1_system_architecture():
    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.6)
    ax.axis("off")

    ax.text(5.0, 5.28, "RoadWatch Full-Stack System Architecture", ha="center", va="center", fontsize=13, fontweight="bold", color="#0f172a")

    def draw_box(x, y, w, h, fc, ec, title, body, title_size=9.2, body_size=7.8):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12", facecolor=fc, edgecolor=ec, linewidth=1.6)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 0.28, title, ha="center", va="center", fontsize=title_size, fontweight="bold", color="#0f172a")
        ax.text(x + w / 2, y + (h - 0.42) / 2, body, ha="center", va="center", fontsize=body_size, color="#334155")

    # Layer 1: Clients / Input
    draw_box(0.3, 3.75, 2.0, 1.15, "#eff6ff", "#2563eb", "Input & Metadata", "Image (JPG/PNG/WEBP)\nor Video (MP4/AVI)\n+ EXIF GPS Coordinates")
    draw_box(2.7, 3.75, 2.2, 1.15, "#f0fdf4", "#16a34a", "Stage 0: Preprocessing", "src/preprocess.py\nSize/Format Check\nHaar Privacy Redaction\n(Faces & Plates)")
    draw_box(5.3, 3.75, 2.1, 1.15, "#f5f3ff", "#7c3aed", "Stage A: Classifier Gate", "MobileNetV2 (PyTorch)\npothole vs. normal\n+ Grad-CAM Heatmap\n(src/gradcam.py)")
    draw_box(7.8, 3.75, 1.9, 1.15, "#fef2f2", "#dc2626", "Stage B: Detector", "YOLOv8n (best.pt)\nBounding Boxes + Conf\n(OpenCV Morphological\nFallback if Offline)")

    # Layer 2: Decision & Scoring
    draw_box(2.7, 1.95, 4.7, 1.15, "#fffbeb", "#d97706", "Stage C: Severity, Priority & Municipal SLA Engine",
             "src/severity.py & src/urgency.py | Ratio = Sum(Box Area) / Image Area\n"
             "Low (<2%) / Medium (2-8%) / High (>8%) | Priority Score (0-100)\n"
             "SLA Tier (<48h / 1-2 Wks / Preventive) + Area (m2) & INR Cost Estimate")

    # Layer 3: Presentation & Persistence
    draw_box(0.3, 0.25, 2.8, 1.15, "#f8fafc", "#334155", "Web & Mock Gov Portals", "6-Tab Streamlit App (app.py)\nFastAPI Evadus UI (/)\n& Mock Gov Portal (/gov-portal)")
    draw_box(3.6, 0.25, 2.8, 1.15, "#f8fafc", "#334155", "SQLite Persistence", "src/database.py\ninspections & gov_tickets\nBBMP-RW Ticket Statuses")
    draw_box(6.9, 0.25, 2.8, 1.15, "#f8fafc", "#334155", "Outputs & Gov Upload", "src/report.py & gov_portal.py\nAuto PDF Upload (Open311)\nCSV & Folium City GPS Map")

    # Arrows Layer 1
    for x1, x2 in [(2.36, 2.64), (4.96, 5.24), (7.46, 7.74)]:
        ax.annotate("", xy=(x2, 4.32), xytext=(x1, 4.32), arrowprops=dict(arrowstyle="->", lw=1.8, color="#1e293b"))
    # Layer 1 -> Layer 2
    ax.annotate("", xy=(5.6, 3.16), xytext=(8.75, 3.69), arrowprops=dict(arrowstyle="->", lw=1.8, color="#1e293b"))
    ax.annotate("", xy=(4.6, 3.16), xytext=(6.35, 3.69), arrowprops=dict(arrowstyle="->", lw=1.4, linestyle="--", color="#7c3aed"))
    # Layer 2 -> Layer 3
    for tx in [1.7, 5.0, 8.3]:
        ax.annotate("", xy=(tx, 1.46), xytext=(5.0, 1.89), arrowprops=dict(arrowstyle="->", lw=1.6, color="#1e293b"))

    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig5_1_system_architecture.png", dpi=300)
    plt.close(fig)


def fig_5_2_pipeline_flowchart():
    fig, ax = plt.subplots(figsize=(9.0, 4.2), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.5)
    ax.axis("off")
    ax.text(5.0, 4.2, "Two-Stage Inference & Municipal Severity Assignment Flowchart", ha="center", va="center", fontsize=11.8, fontweight="bold", color="#0f172a")

    nodes = [
        (0.25, 2.2, 1.5, 1.05, "#e0f2fe", "#0284c7", "Upload Image\n& Privacy Blur"),
        (2.15, 2.2, 1.65, 1.05, "#ede9fe", "#7c3aed", "Stage A Gate:\nMobileNetV2\n+ Grad-CAM"),
        (4.25, 2.2, 1.65, 1.05, "#fee2e2", "#dc2626", "Stage B:\nYOLOv8n Boxes\n(conf >= thresh)"),
        (6.35, 2.2, 1.65, 1.05, "#fef3c7", "#d97706", "Compute Area\nRatio & Priority\nScore (0–100)"),
    ]
    for x, y, w, h, fc, ec, lbl in nodes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.1", facecolor=fc, edgecolor=ec, lw=1.6))
        ax.text(x + w / 2, y + h / 2, lbl, ha="center", va="center", fontsize=8.8, fontweight="bold", color="#0f172a")

    for x1, x2 in [(1.8, 2.1), (3.85, 4.2), (5.95, 6.3)]:
        ax.annotate("", xy=(x2, 2.72), xytext=(x1, 2.72), arrowprops=dict(arrowstyle="->", lw=1.7, color="#1e293b"))

    # Severity Branches
    branches = [
        (8.35, 3.15, 1.45, 0.72, "#dcfce7", "#16a34a", "Ratio < 2%\nLOW -> Routine"),
        (8.35, 2.15, 1.45, 0.72, "#fef9c3", "#ca8a04", "2% <= Ratio <= 8%\nMEDIUM -> 1-2 Wk"),
        (8.35, 1.15, 1.45, 0.72, "#fee2e2", "#dc2626", "Ratio > 8%\nHIGH -> < 48 hrs"),
    ]
    for x, y, w, h, fc, ec, lbl in branches:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.08", facecolor=fc, edgecolor=ec, lw=1.5))
        ax.text(x + w / 2, y + h / 2, lbl, ha="center", va="center", fontsize=8.2, fontweight="bold", color="#0f172a")
        ax.annotate("", xy=(x - 0.04, y + h / 2), xytext=(8.04, 2.72), arrowprops=dict(arrowstyle="->", lw=1.4, color=ec))

    # Zero-detection path
    ax.add_patch(FancyBboxPatch((4.25, 0.45), 3.75, 0.68, boxstyle="round,pad=0.04,rounding_size=0.08", facecolor="#f1f5f9", edgecolor="#64748b", lw=1.4))
    ax.text(6.125, 0.79, "If 0 boxes detected & Stage A = normal -> None (Score 0, Routine)", ha="center", va="center", fontsize=8.3, color="#334155", fontweight="bold")
    ax.annotate("", xy=(5.07, 1.17), xytext=(5.07, 2.15), arrowprops=dict(arrowstyle="->", lw=1.3, linestyle="--", color="#64748b"))

    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig5_2_pipeline_flowchart.png", dpi=300)
    plt.close(fig)


def fig_6_1_dataset_distribution():
    with open(ROOT / "data" / "dataset_summary.json", "r", encoding="utf-8") as f:
        ds = json.load(f)

    splits = ["Train (70%)", "Validation (15%)", "Test (15%)"]
    det_pos = [ds["detection_splits"][k]["positive_images"] for k in ("train", "val", "test")]
    det_neg = [ds["detection_splits"][k]["negative_background_images"] for k in ("train", "val", "test")]
    det_boxes = [ds["detection_splits"][k]["pothole_instances"] for k in ("train", "val", "test")]
    cls_norm = [ds["classification_splits"][k]["normal"] for k in ("train", "val", "test")]
    cls_pot = [ds["classification_splits"][k]["pothole"] for k in ("train", "val", "test")]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.9), dpi=300)
    fig.patch.set_facecolor("white")

    x = np.arange(len(splits))
    b1 = ax1.bar(x, det_pos, width=0.5, label="Positive Images", color="#2563eb")
    b2 = ax1.bar(x, det_neg, width=0.5, bottom=det_pos, label="Negative Backgrounds", color="#94a3b8")
    for i in range(len(x)):
        tot = det_pos[i] + det_neg[i]
        ax1.text(x[i], tot + 30, f"{tot}\n({det_boxes[i]:,} boxes)", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#0f172a")
    ax1.set_xticks(x)
    ax1.set_xticklabels(splits, fontsize=9)
    ax1.set_ylim(0, 1620)
    ax1.set_ylabel("Image Count", fontsize=9.5, fontweight="bold")
    ax1.set_title(f"Stage B Detection Dataset (n={ds['total_detection_images']:,})", fontsize=10.5, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", fontsize=8.5)

    ax2.bar(x - 0.18, cls_pot, width=0.35, label="Pothole Class", color="#dc2626")
    ax2.bar(x + 0.18, cls_norm, width=0.35, label="Normal Class", color="#16a34a")
    for i in range(len(x)):
        ax2.text(x[i] - 0.18, cls_pot[i] + 10, str(cls_pot[i]), ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax2.text(x[i] + 0.18, cls_norm[i] + 10, str(cls_norm[i]), ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(splits, fontsize=9)
    ax2.set_ylim(0, 580)
    ax2.set_ylabel("Image Count", fontsize=9.5, fontweight="bold")
    ax2.set_title(f"Stage A Classification Dataset (n={ds['total_classification_images']:,})", fontsize=10.5, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", fontsize=8.5)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig6_1_dataset_distribution.png", dpi=300)
    plt.close(fig)


def fig_8_1_live_inference_demo():
    svc = get_model_service()
    test_img_path = ROOT / "data" / "processed" / "images" / "test" / "andrewmvd_test_00005.png"
    if not test_img_path.exists():
        candidates = sorted((ROOT / "data" / "processed" / "images" / "test").glob("*.png"))
        test_img_path = candidates[0]
    bgr = cv2.imread(str(test_img_path))
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    res = svc.predict(rgb, conf_threshold=0.35)
    summ = res.severity_summary

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.2), dpi=300)
    fig.patch.set_facecolor("white")

    axes[0].imshow(res.annotated_rgb)
    axes[0].set_title(
        f"Stage B YOLOv8n Detections: {summ.pothole_count} | {summ.overall_severity} ({summ.total_area_ratio*100:.2f}%)",
        fontsize=9.6, fontweight="bold"
    )
    axes[0].axis("off")

    gcam = res.gradcam_overlay_rgb if res.gradcam_overlay_rgb is not None else res.annotated_rgb
    axes[1].imshow(gcam)
    axes[1].set_title(
        f"Stage A Grad-CAM (Prob: {res.classifier_pothole_prob*100:.1f}% | Priority: {summ.priority_score}/100)",
        fontsize=9.6, fontweight="bold"
    )
    axes[1].axis("off")

    fig.suptitle(
        f"Live End-to-End Inference Output ({test_img_path.name}) | {res.backend_used} | {res.inference_time_ms:.1f} ms",
        fontsize=10.2, fontweight="bold", y=0.98
    )
    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig8_1_live_inference_demo.png", dpi=300)
    plt.close(fig)


def fig_8_4_confidence_sweep():
    with open(ROOT / "data" / "metrics_yolo.json", "r", encoding="utf-8") as f:
        my = json.load(f)
    sweep = my["confidence_sweep"]
    confs = [row["threshold"] for row in sweep]
    prec = [row["precision"] for row in sweep]
    rec = [row["recall"] for row in sweep]
    f1 = [row["f1"] for row in sweep]

    fig, ax = plt.subplots(figsize=(7.6, 4.0), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#f8fafc")

    ax.plot(confs, prec, marker="o", lw=2.0, color="#2563eb", label="Precision")
    ax.plot(confs, rec, marker="s", lw=2.0, color="#dc2626", label="Recall")
    ax.plot(confs, f1, marker="^", lw=2.2, color="#059669", label="F1-Score")
    ax.axvline(0.35, color="#d97706", linestyle="--", lw=1.6, label="Default Operating Point (0.35)")

    ax.set_xlabel("Detector Confidence Threshold", fontsize=10, fontweight="bold")
    ax.set_ylabel("Metric Score (Test Split, n=274)", fontsize=10, fontweight="bold")
    ax.set_title("YOLOv8n Precision–Recall–F1 Trade-Off Across Confidence Thresholds", fontsize=11, fontweight="bold")
    ax.set_ylim(0.2, 1.03)
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower left", fontsize=8.8, frameon=True, facecolor="white")

    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig8_4_confidence_sweep.png", dpi=300)
    plt.close(fig)


def fig_8_5_error_analysis_montage():
    with open(ROOT / "data" / "metrics_yolo.json", "r", encoding="utf-8") as f:
        my = json.load(f)
    examples = my["error_analysis_examples"][:4]

    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.2), dpi=300)
    fig.patch.set_facecolor("white")
    for ax, ex in zip(axes.flat, examples):
        p = ROOT / ex["saved_path"]
        img = Image.open(p).convert("RGB")
        ax.imshow(img)
        ax.set_title(f"{ex['image']} | GT={ex['gt_count']} TP={ex['tp']} FP={ex['fp']} FN={ex['fn']}", fontsize=8.8, fontweight="bold")
        ax.axis("off")

    fig.suptitle("Representative Test-Set Error Analysis Samples (Green=GT, Red=Prediction)", fontsize=11, fontweight="bold", y=0.98)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig8_5_error_analysis_montage.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    fig_1_1_morth_fatalities()
    fig_2_1_community_workflow()
    fig_5_1_system_architecture()
    fig_5_2_pipeline_flowchart()
    fig_6_1_dataset_distribution()
    fig_8_1_live_inference_demo()
    fig_8_4_confidence_sweep()
    fig_8_5_error_analysis_montage()
    print("Generated all figures in:", OUT_DIR)
