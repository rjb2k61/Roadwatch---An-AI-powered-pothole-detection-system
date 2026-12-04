"""
Download public pothole detection and classification datasets from Kaggle into `data/raw/`.

Targets:
1. andrewmvd/pothole-detection (detection: images + Pascal VOC XML)
2. chitholian/annotated-potholes-image-dataset (detection: images + Pascal VOC XML)
3. anggadwisunarto/potholes-detection-yolov8 (detection: YOLOv8 images + txt labels)
4. atulyakumar98/pothole-detection-dataset (classification: normal + potholes)
"""

import json
import shutil
import zipfile
from pathlib import Path
from typing import Dict, List

import requests


REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = REPO_ROOT / "data" / "raw"

DATASETS: List[Dict[str, str]] = [
    {
        "slug": "andrewmvd/pothole-detection",
        "dir_name": "andrewmvd_pothole_detection",
        "role": "detection",
        "url": "https://www.kaggle.com/datasets/andrewmvd/pothole-detection",
        "license": "CC0: Public Domain (Kaggle)",
    },
    {
        "slug": "chitholian/annotated-potholes-image-dataset",
        "dir_name": "chitholian_annotated_potholes",
        "role": "detection",
        "url": "https://www.kaggle.com/datasets/chitholian/annotated-potholes-image-dataset",
        "license": "CC0 / Open Kaggle Dataset",
    },
    {
        "slug": "anggadwisunarto/potholes-detection-yolov8",
        "dir_name": "anggadwisunarto_potholes_yolov8",
        "role": "detection",
        "url": "https://www.kaggle.com/datasets/anggadwisunarto/potholes-detection-yolov8",
        "license": "Open Kaggle Dataset",
    },
    {
        "slug": "atulyakumar98/pothole-detection-dataset",
        "dir_name": "atulyakumar98_pothole_cls",
        "role": "classification",
        "url": "https://www.kaggle.com/datasets/atulyakumar98/pothole-detection-dataset",
        "license": "Open Kaggle Dataset",
    },
]


def download_via_api(slug: str, zip_path: Path) -> bool:
    """Stream dataset ZIP from Kaggle public API endpoint."""
    url = f"https://www.kaggle.com/api/v1/datasets/download/{slug}"
    headers = {"User-Agent": "RoadWatch-DatasetDownloader/1.0"}
    resp = requests.get(url, headers=headers, stream=True, timeout=120, allow_redirects=True)
    print(f"  HTTP {resp.status_code} | Content-Type: {resp.headers.get('Content-Type')}")
    if resp.status_code != 200:
        return False

    tmp_path = zip_path.with_suffix(".zip.part")
    total_bytes = 0
    with open(tmp_path, "wb") as f:
        for chunk in resp.iter_content(chunk_size=1024 * 256):
            if chunk:
                f.write(chunk)
                total_bytes += len(chunk)

    if total_bytes < 100_000 or not zipfile.is_zipfile(tmp_path):
        print(f"  Invalid or tiny ZIP ({total_bytes} bytes).")
        tmp_path.unlink(missing_ok=True)
        return False

    shutil.move(str(tmp_path), str(zip_path))
    print(f"  Downloaded {total_bytes / (1024 * 1024):.2f} MB -> {zip_path.name}")
    return True


def download_via_kagglehub(slug: str, extract_dir: Path) -> bool:
    """Fallback downloader using kagglehub if available."""
    try:
        import kagglehub  # type: ignore
    except ImportError:
        return False

    try:
        cache_path = Path(kagglehub.dataset_download(slug))
        if cache_path.exists():
            if extract_dir.exists():
                shutil.rmtree(extract_dir)
            shutil.copytree(cache_path, extract_dir)
            return True
    except Exception as exc:
        print(f"  kagglehub fallback failed: {exc}")
    return False


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    manifest: List[Dict[str, object]] = []

    for ds in DATASETS:
        slug = ds["slug"]
        dir_name = ds["dir_name"]
        extract_dir = RAW_DIR / dir_name
        zip_path = RAW_DIR / f"{dir_name}.zip"
        print(f"\n[Dataset] {slug} -> {extract_dir}")

        if extract_dir.exists() and any(extract_dir.rglob("*.jpg")) or any(extract_dir.rglob("*.png")):
            file_count = sum(1 for p in extract_dir.rglob("*") if p.is_file())
            print(f"  Already extracted ({file_count} files). Skipping download.")
            manifest.append({**ds, "status": "already_present", "file_count": file_count})
            continue

        ok = False
        try:
            ok = download_via_api(slug, zip_path)
            if ok:
                extract_dir.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(zip_path, "r") as zf:
                    zf.extractall(extract_dir)
                zip_path.unlink(missing_ok=True)
        except Exception as exc:
            print(f"  Direct API download error: {exc}")
            ok = False

        if not ok:
            ok = download_via_kagglehub(slug, extract_dir)

        if ok:
            file_count = sum(1 for p in extract_dir.rglob("*") if p.is_file())
            print(f"  Extracted {file_count} files.")
            manifest.append({**ds, "status": "downloaded", "file_count": file_count})
        else:
            print(f"  FAILED to download {slug}.")
            manifest.append({**ds, "status": "failed", "file_count": 0})

    manifest_path = RAW_DIR / "download_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nSaved manifest -> {manifest_path}")


if __name__ == "__main__":
    main()
