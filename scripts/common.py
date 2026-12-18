"""Fungsi & konstanta bersama untuk semua script."""
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".ultralytics"))
CONFIG_PATH = ROOT / "config" / "settings.yaml"

DATA_DIR = ROOT / "data"
SOURCES_DIR = DATA_DIR / "sources"
DATASETS_DIR = DATA_DIR / "datasets"
RUNS_DIR = ROOT / "runs"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}


def load_settings() -> dict:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def dataset_yaml(name: str) -> Path:
    """Path data.yaml untuk dataset hasil build (mis. 'final', 'final_noprimer')."""
    return DATASETS_DIR / name / "data.yaml"


def parse_angle(stem: str, angles: list[str]) -> str:
    """Ambil sudut kamera dari nama file: <kelas>_<sudut>_<orang>_<nomor>..."""
    parts = stem.lower().split("_")
    if len(parts) > 1 and parts[1] in angles:
        return parts[1]
    return "tidak_diketahui"
