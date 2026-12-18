"""
Training YOLO11 untuk semua skenario eksperimen.

Skenario:
  s1_yolo11n           : YOLO11n, dataset lengkap
  s1_yolo11s           : YOLO11s, dataset lengkap
  s2_epoch50           : base model, 50 epoch  (tanpa early stopping)
  s2_epoch100          : base model, 100 epoch (tanpa early stopping)
  s3_tanpa_primer      : base model, dataset TANPA data primer
  s4_tanpa_augmentasi  : base model, augmentasi dimatikan

Contoh:
  python scripts/train.py --list
  python scripts/train.py --scenario s1_yolo11n
  python scripts/train.py --all
  python scripts/train.py --scenario s1_yolo11n --resume
"""
import argparse
import json
import shutil
from datetime import datetime

from common import MODELS_DIR, RUNS_DIR, dataset_yaml, load_settings

NO_AUG = dict(hsv_h=0.0, hsv_s=0.0, hsv_v=0.0, degrees=0.0, translate=0.0, scale=0.0,
              shear=0.0, perspective=0.0, flipud=0.0, fliplr=0.0, mosaic=0.0,
              mixup=0.0, copy_paste=0.0, close_mosaic=0)


def get_scenarios(cfg: dict) -> dict:
    t = cfg["train"]
    base = t["base_model"]
    return {
        "s1_yolo11n": dict(desc="Skenario 1 - YOLO11n", model="yolo11n.pt", data="final"),
        "s1_yolo11s": dict(desc="Skenario 1 - YOLO11s", model="yolo11s.pt", data="final"),
        "s2_epoch50": dict(desc="Skenario 2 - 50 epoch", model=base, data="final",
                           epochs=50, patience=0),
        "s2_epoch100": dict(desc="Skenario 2 - 100 epoch", model=base, data="final",
                            epochs=100, patience=0),
        "s3_tanpa_primer": dict(desc="Skenario 3 - tanpa data primer", model=base,
                                data="final_noprimer"),
        "s4_tanpa_augmentasi": dict(desc="Skenario 4 - tanpa augmentasi", model=base,
                                    data="final", aug=NO_AUG),
    }


def train_one(key: str, sc: dict, cfg: dict, resume: bool = False):
    import torch
    from ultralytics import YOLO

    t = cfg["train"]
    data = dataset_yaml(sc["data"])
    if not data.exists():
        raise SystemExit(f"[X] {data} belum ada. Jalankan scripts/build_dataset.py dulu.")

    run_dir = RUNS_DIR / "train" / key
    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"\n{'=' * 60}\n{sc['desc']}  ({key})  device={device}\n{'=' * 60}")

    if resume and (run_dir / "weights" / "last.pt").exists():
        YOLO(str(run_dir / "weights" / "last.pt")).train(resume=True)
    else:
        params = dict(
            data=str(data), epochs=sc.get("epochs", t["epochs"]), imgsz=t["imgsz"],
            batch=t["batch"], workers=t["workers"], patience=sc.get("patience", t["patience"]),
            seed=cfg.get("seed", 42), deterministic=True, device=device,
            project=str(RUNS_DIR / "train"), name=key, exist_ok=True, plots=True,
            **sc.get("aug", {}),
        )
        YOLO(sc["model"]).train(**params)

    # Simpan metadata skenario (dipakai website) + salin model terbaik
    meta = {k: v for k, v in sc.items() if k != "aug"}
    meta.update(key=key, augmentasi=("aug" not in sc), trained_at=datetime.now().isoformat())
    (run_dir / "scenario.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    best = run_dir / "weights" / "best.pt"
    if best.exists():
        MODELS_DIR.mkdir(exist_ok=True)
        shutil.copy2(best, MODELS_DIR / f"{key}.pt")
        print(f"[OK] Model terbaik disalin ke models/{key}.pt")


def main():
    cfg = load_settings()
    scenarios = get_scenarios(cfg)

    ap = argparse.ArgumentParser(description="Training YOLO11 per skenario")
    ap.add_argument("--scenario", choices=list(scenarios), nargs="+")
    ap.add_argument("--all", action="store_true", help="jalankan semua skenario")
    ap.add_argument("--list", action="store_true", help="tampilkan daftar skenario")
    ap.add_argument("--resume", action="store_true", help="lanjutkan training yang terputus")
    args = ap.parse_args()

    if args.list or not (args.all or args.scenario):
        for k, v in scenarios.items():
            print(f"  {k:<22} {v['desc']}  (model={v['model']}, data={v['data']})")
        return

    for key in (list(scenarios) if args.all else args.scenario):
        train_one(key, scenarios[key], cfg, args.resume)


if __name__ == "__main__":
    main()
