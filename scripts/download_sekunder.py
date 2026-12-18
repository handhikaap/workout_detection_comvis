"""
Download 3 dataset sekunder Roboflow langsung ke data/sources/sekunder/ (sekali saja).

Cara pakai:
  python scripts/download_sekunder.py
  (Nanti akan diminta menempel Private API Key Roboflow kamu.)
"""
import argparse
import os

from common import SOURCES_DIR

DATASETS = [
    {"workspace": "sss-fjvsv", "project": "push-fsmik", "version": 1},
    {"workspace": "zuochen-ye", "project": "squat-tinp4", "version": 1},
    {"workspace": "xiaoyu-liu", "project": "squat-2", "version": 1},
]


def main():
    ap = argparse.ArgumentParser(description="Download dataset sekunder dari Roboflow")
    ap.add_argument("--api-key", default=os.environ.get("ROBOFLOW_API_KEY", ""))
    args = ap.parse_args()

    api_key = args.api_key.strip() or input("Tempel Private API Key Roboflow kamu lalu tekan Enter: ").strip()
    if not api_key:
        raise SystemExit("[X] API Key tidak boleh kosong.")

    from roboflow import Roboflow

    rf = Roboflow(api_key=api_key)
    target = SOURCES_DIR / "sekunder"
    target.mkdir(parents=True, exist_ok=True)

    for item in DATASETS:
        dest = target / f"{item['project']}_v{item['version']}"
        if (dest / "data.yaml").exists():
            print(f"[Lewati - sudah ada] {dest.name}")
            continue
        print(f"[Download] {item['workspace']}/{item['project']} v{item['version']} -> {dest}")
        proj = rf.workspace(item["workspace"]).project(item["project"])
        ver = proj.version(int(item["version"]))
        try:
            ver.download("yolov11", location=str(dest), overwrite=True)
        except Exception:
            ver.download("yolov8", location=str(dest), overwrite=True)

    print("\n[OK] Semua dataset sekunder sudah tersimpan di:", target)


if __name__ == "__main__":
    main()
