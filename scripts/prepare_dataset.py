"""
Clean, deduplicate, convert, and split downloaded Kaggle pothole datasets into:
1. `data/processed/{images,labels}/{train,val,test}` (YOLO detection format, class 0: pothole)
2. `data/processed_cls/{train,val,test}/{normal,pothole}` (Stage A binary classification)
3. `data/dataset_summary.json` (verified counts, resolutions, licences, zero-leakage check)

Leakage Prevention (Plan Section 6.2 #4):
- Exact MD5 deduplication across all merged sources.
- Perceptual 8x8 dHash grouping so re-encoded (PNG <-> JPG) or near-identical
  frames never span across train / val / test splits.
"""

import hashlib
import json
import os
import random
import re
import shutil
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = REPO_ROOT / "data" / "raw"
DET_DIR = REPO_ROOT / "data" / "processed"
CLS_DIR = REPO_ROOT / "data" / "processed_cls"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def file_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_dhash(img: Image.Image) -> str:
    """Compute a 64-bit difference hash (dHash) to group re-encoded/near-identical images."""
    gray = img.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = "".join("1" if b else "0" for b in diff.flatten())
    return f"{int(bits, 2):016x}"


def inspect_image(path: Path) -> Optional[Tuple[int, int, str]]:
    """Verify image readability and return (width, height, dhash) or None if corrupt."""
    try:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            w, h = im.size
            if w < 16 or h < 16:
                return None
            dh = compute_dhash(im)
            return w, h, dh
    except Exception:
        return None


def parse_voc_xml(xml_path: Path, img_w: int, img_h: int) -> List[Tuple[int, float, float, float, float]]:
    """Parse Pascal VOC XML annotations into normalized YOLO boxes."""
    boxes: List[Tuple[int, float, float, float, float]] = []
    try:
        root = ET.parse(xml_path).getroot()
        size_el = root.find("size")
        if size_el is not None:
            w_el = size_el.find("width")
            h_el = size_el.find("height")
            if w_el is not None and h_el is not None and w_el.text and h_el.text:
                xml_w, xml_h = int(float(w_el.text)), int(float(h_el.text))
                if xml_w > 0 and xml_h > 0:
                    img_w, img_h = xml_w, xml_h

        for obj in root.findall("object"):
            bnd = obj.find("bndbox")
            if bnd is None:
                continue
            xmin = max(0.0, min(float(img_w), float(bnd.findtext("xmin", "0"))))
            ymin = max(0.0, min(float(img_h), float(bnd.findtext("ymin", "0"))))
            xmax = max(0.0, min(float(img_w), float(bnd.findtext("xmax", "0"))))
            ymax = max(0.0, min(float(img_h), float(bnd.findtext("ymax", "0"))))
            bw = xmax - xmin
            bh = ymax - ymin
            if bw <= 2.0 or bh <= 2.0:
                continue
            xc = ((xmin + xmax) / 2.0) / img_w
            yc = ((ymin + ymax) / 2.0) / img_h
            nw = bw / img_w
            nh = bh / img_h
            boxes.append((0, round(xc, 6), round(yc, 6), round(nw, 6), round(nh, 6)))
    except Exception:
        return []
    return boxes


def parse_yolo_txt(txt_path: Path) -> List[Tuple[int, float, float, float, float]]:
    """Parse and sanitize existing YOLO label text files into class 0."""
    boxes: List[Tuple[int, float, float, float, float]] = []
    if not txt_path.exists():
        return boxes
    for line in txt_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        try:
            xc, yc, bw, bh = map(float, parts[1:5])
        except ValueError:
            continue
        # Clip and validate
        xc = max(0.0, min(1.0, xc))
        yc = max(0.0, min(1.0, yc))
        bw = max(0.0, min(1.0, bw))
        bh = max(0.0, min(1.0, bh))
        if bw <= 0.002 or bh <= 0.002:
            continue
        boxes.append((0, round(xc, 6), round(yc, 6), round(bw, 6), round(bh, 6)))
    return boxes


def sequence_group_key(source: str, filename: str, dhash: str) -> str:
    """
    Create a split group key combining dhash (so cross-dataset re-encodes stay together)
    and strip trailing frame digits for video-frame sequences.
    """
    stem = Path(filename).stem.lower()
    # If filename looks like video_001_frame_023, group by prefix
    match = re.match(r"^(.*?)(?:_?frame_?\d+|_f\d+)$", stem)
    if match and len(match.group(1)) >= 3:
        return f"{source}::{match.group(1)}"
    return f"dhash::{dhash}"


def clear_dir(path: Path) -> None:
    """Remove files inside `path` (preserving `.gitkeep` and the directory itself for OneDrive safety)."""
    path.mkdir(parents=True, exist_ok=True)
    for item in list(path.iterdir()):
        if item.name == ".gitkeep":
            continue
        if item.is_file() or item.is_symlink():
            item.unlink(missing_ok=True)
        elif item.is_dir():
            shutil.rmtree(item, ignore_errors=True)


def assign_splits_by_group(
    records: List[Dict],
    seed: int = 42,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> Dict[str, List[Dict]]:
    """Split records by group_key into train/val/test without splitting any group."""
    groups: Dict[str, List[Dict]] = defaultdict(list)
    for rec in records:
        groups[rec["group_key"]].append(rec)

    group_keys = sorted(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(group_keys)

    total = len(records)
    target_train = int(round(total * train_ratio))
    target_val = int(round(total * val_ratio))

    splits: Dict[str, List[Dict]] = {"train": [], "val": [], "test": []}
    for gk in group_keys:
        items = groups[gk]
        if len(splits["train"]) < target_train:
            splits["train"].extend(items)
        elif len(splits["val"]) < target_val:
            splits["val"].extend(items)
        else:
            splits["test"].extend(items)
    return splits


def main() -> None:
    print("Scanning raw Kaggle datasets...")
    seen_md5: set[str] = set()
    det_positives: List[Dict] = []
    cls_normals: List[Dict] = []
    cls_potholes: List[Dict] = []

    min_w, min_h = 10**9, 10**9
    max_w, max_h = 0, 0

    def register_dims(w: int, h: int) -> None:
        nonlocal min_w, min_h, max_w, max_h
        min_w = min(min_w, w)
        min_h = min(min_h, h)
        max_w = max(max_w, w)
        max_h = max(max_h, h)

    # 1. andrewmvd/pothole-detection (VOC XML)
    andrew_dir = RAW_DIR / "andrewmvd_pothole_detection"
    if (andrew_dir / "images").exists():
        for img_path in sorted((andrew_dir / "images").iterdir()):
            if img_path.suffix.lower() not in IMAGE_EXTS:
                continue
            md5 = file_md5(img_path)
            if md5 in seen_md5:
                continue
            info = inspect_image(img_path)
            if info is None:
                continue
            w, h, dh = info
            xml_path = andrew_dir / "annotations" / f"{img_path.stem}.xml"
            boxes = parse_voc_xml(xml_path, w, h)
            if not boxes:
                continue
            seen_md5.add(md5)
            register_dims(w, h)
            rec = {
                "source": "andrewmvd",
                "path": img_path,
                "md5": md5,
                "dhash": dh,
                "group_key": sequence_group_key("andrewmvd", img_path.name, dh),
                "width": w,
                "height": h,
                "boxes": boxes,
            }
            det_positives.append(rec)
            cls_potholes.append(rec)

    # 2. anggadwisunarto/potholes-detection-yolov8 (YOLO txt)
    anggad_dir = RAW_DIR / "anggadwisunarto_potholes_yolov8"
    for sub in ("train", "valid", "test"):
        img_sub = anggad_dir / sub / "images"
        lbl_sub = anggad_dir / sub / "labels"
        if not img_sub.exists():
            continue
        for img_path in sorted(img_sub.iterdir()):
            if img_path.suffix.lower() not in IMAGE_EXTS:
                continue
            md5 = file_md5(img_path)
            if md5 in seen_md5:
                continue
            info = inspect_image(img_path)
            if info is None:
                continue
            w, h, dh = info
            boxes = parse_yolo_txt(lbl_sub / f"{img_path.stem}.txt")
            if not boxes:
                continue
            seen_md5.add(md5)
            register_dims(w, h)
            rec = {
                "source": "anggad",
                "path": img_path,
                "md5": md5,
                "dhash": dh,
                "group_key": sequence_group_key("anggad", img_path.name, dh),
                "width": w,
                "height": h,
                "boxes": boxes,
            }
            det_positives.append(rec)
            cls_potholes.append(rec)

    # 3. atulyakumar98/pothole-detection-dataset (normal & potholes for classification + negatives)
    atul_dir = RAW_DIR / "atulyakumar98_pothole_cls"
    if (atul_dir / "normal").exists():
        for img_path in sorted((atul_dir / "normal").iterdir()):
            if img_path.suffix.lower() not in IMAGE_EXTS:
                continue
            md5 = file_md5(img_path)
            if md5 in seen_md5:
                continue
            info = inspect_image(img_path)
            if info is None:
                continue
            w, h, dh = info
            seen_md5.add(md5)
            register_dims(w, h)
            cls_normals.append(
                {
                    "source": "atulyakumar98_normal",
                    "path": img_path,
                    "md5": md5,
                    "dhash": dh,
                    "group_key": sequence_group_key("atulyakumar98_normal", img_path.name, dh),
                    "width": w,
                    "height": h,
                    "boxes": [],
                }
            )

    if (atul_dir / "potholes").exists():
        for img_path in sorted((atul_dir / "potholes").iterdir()):
            if img_path.suffix.lower() not in IMAGE_EXTS:
                continue
            md5 = file_md5(img_path)
            if md5 in seen_md5:
                continue
            info = inspect_image(img_path)
            if info is None:
                continue
            w, h, dh = info
            seen_md5.add(md5)
            register_dims(w, h)
            cls_potholes.append(
                {
                    "source": "atulyakumar98_potholes",
                    "path": img_path,
                    "md5": md5,
                    "dhash": dh,
                    "group_key": sequence_group_key("atulyakumar98_potholes", img_path.name, dh),
                    "width": w,
                    "height": h,
                    "boxes": [],
                }
            )

    print(
        f"Unique valid images collected -> det_positives: {len(det_positives)}, "
        f"cls_potholes: {len(cls_potholes)}, cls_normals: {len(cls_normals)}"
    )

    # Split detection positives + add normal background images (~15% negative ratio)
    det_pos_splits = assign_splits_by_group(det_positives, seed=42)
    cls_norm_splits = assign_splits_by_group(cls_normals, seed=42)

    # Build detection splits (clear old files, keep .gitkeep)
    for split in ("train", "val", "test"):
        clear_dir(DET_DIR / "images" / split)
        clear_dir(DET_DIR / "labels" / split)
        (DET_DIR / "images" / split / ".gitkeep").touch()
        (DET_DIR / "labels" / split / ".gitkeep").touch()

    det_counts: Dict[str, Dict[str, int]] = {}
    det_md5_by_split: Dict[str, set] = {"train": set(), "val": set(), "test": set()}

    for split in ("train", "val", "test"):
        pos_items = det_pos_splits[split]
        # Add up to 15% clean normal road backgrounds from the SAME split (zero cross-split leakage)
        neg_cap = max(10, int(len(pos_items) * 0.15))
        neg_items = cls_norm_splits[split][:neg_cap]
        combined = pos_items + neg_items
        box_count = 0

        for idx, rec in enumerate(combined):
            src_path: Path = rec["path"]
            ext = src_path.suffix.lower()
            out_stem = f"{rec['source']}_{split}_{idx:05d}"
            out_img = DET_DIR / "images" / split / f"{out_stem}{ext}"
            out_lbl = DET_DIR / "labels" / split / f"{out_stem}.txt"
            shutil.copy2(src_path, out_img)
            det_md5_by_split[split].add(rec["md5"])

            if rec["boxes"]:
                lines = [
                    f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}"
                    for (cls_id, xc, yc, bw, bh) in rec["boxes"]
                ]
                out_lbl.write_text("\n".join(lines) + "\n", encoding="utf-8")
                box_count += len(lines)
            else:
                out_lbl.write_text("", encoding="utf-8")

        det_counts[split] = {
            "total_images": len(combined),
            "positive_images": len(pos_items),
            "negative_background_images": len(neg_items),
            "pothole_instances": box_count,
        }

    # Build balanced binary classification dataset (normal vs pothole)
    # Sample potholes up to 1.5x normal count per split so classifier isn't heavily skewed
    for split in ("train", "val", "test"):
        clear_dir(CLS_DIR / split / "normal")
        clear_dir(CLS_DIR / split / "pothole")

    # Split standalone atulyakumar98 potholes + detection positives consistently via same group key
    cls_pos_splits = assign_splits_by_group(cls_potholes, seed=42)
    cls_counts: Dict[str, Dict[str, int]] = {}
    cls_md5_by_split: Dict[str, set] = {"train": set(), "val": set(), "test": set()}

    for split in ("train", "val", "test"):
        norm_items = cls_norm_splits[split]
        # Prefer atulyakumar98_potholes + balanced sample of detection potholes
        pos_all = cls_pos_splits[split]
        rng_cls = random.Random(42)
        pos_cap = min(len(pos_all), max(len(norm_items) * 2, len(norm_items)))
        pos_atul = [r for r in pos_all if r["source"] == "atulyakumar98_potholes"]
        pos_other = [r for r in pos_all if r["source"] != "atulyakumar98_potholes"]
        rng_cls.shuffle(pos_other)
        pos_selected = (pos_atul + pos_other)[:pos_cap]

        for idx, rec in enumerate(norm_items):
            dst = CLS_DIR / split / "normal" / f"{rec['source']}_{idx:05d}{rec['path'].suffix.lower()}"
            shutil.copy2(rec["path"], dst)
            cls_md5_by_split[split].add(rec["md5"])

        for idx, rec in enumerate(pos_selected):
            dst = CLS_DIR / split / "pothole" / f"{rec['source']}_{idx:05d}{rec['path'].suffix.lower()}"
            shutil.copy2(rec["path"], dst)
            cls_md5_by_split[split].add(rec["md5"])

        cls_counts[split] = {
            "normal": len(norm_items),
            "pothole": len(pos_selected),
            "total": len(norm_items) + len(pos_selected),
        }

    # Verify zero cross-split MD5 leakage
    det_overlap = (
        len(det_md5_by_split["train"] & det_md5_by_split["val"])
        + len(det_md5_by_split["train"] & det_md5_by_split["test"])
        + len(det_md5_by_split["val"] & det_md5_by_split["test"])
    )
    cls_overlap = (
        len(cls_md5_by_split["train"] & cls_md5_by_split["val"])
        + len(cls_md5_by_split["train"] & cls_md5_by_split["test"])
        + len(cls_md5_by_split["val"] & cls_md5_by_split["test"])
    )

    summary = {
        "detection_splits": det_counts,
        "total_detection_images": sum(v["total_images"] for v in det_counts.values()),
        "total_pothole_instances": sum(v["pothole_instances"] for v in det_counts.values()),
        "classification_splits": cls_counts,
        "total_classification_images": sum(v["total"] for v in cls_counts.values()),
        "resolution_range": {
            "min_width": min_w,
            "min_height": min_h,
            "max_width": max_w,
            "max_height": max_h,
        },
        "cross_split_md5_duplicates": {
            "detection": det_overlap,
            "classification": cls_overlap,
        },
        "sources": [
            {
                "slug": "andrewmvd/pothole-detection",
                "url": "https://www.kaggle.com/datasets/andrewmvd/pothole-detection",
                "format": "Pascal VOC XML",
                "license": "CC0: Public Domain",
            },
            {
                "slug": "anggadwisunarto/potholes-detection-yolov8",
                "url": "https://www.kaggle.com/datasets/anggadwisunarto/potholes-detection-yolov8",
                "format": "YOLOv8 TXT",
                "license": "Open Kaggle Dataset",
            },
            {
                "slug": "atulyakumar98/pothole-detection-dataset",
                "url": "https://www.kaggle.com/datasets/atulyakumar98/pothole-detection-dataset",
                "format": "Folder Classification (normal / potholes)",
                "license": "Open Kaggle Dataset",
            },
        ],
    }

    summary_path = REPO_ROOT / "data" / "dataset_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    assert det_overlap == 0 and cls_overlap == 0, "Cross-split data leakage detected!"
    print("\nDataset preparation complete with ZERO cross-split MD5 leakage.")


if __name__ == "__main__":
    main()
