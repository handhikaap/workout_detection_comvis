"""
Training YOLO11 untuk semua skenario eksperimen.

Skenario:
  s1_yolo11n           : YOLO11n, dataset lengkap
  s1_yolo11s           : YOLO11s, dataset lengkap
  s2_epoch50           : base model, 50 epoch  (tanpa early stopping)
  s2_epoch100          : base model, 100 epoch (tanpa early stopping)
  s3_tanpa_primer      : base model, dataset TANPA data primer
  s4_tanpa_augmentasi  : base model, augmentasi dimatikan
  exp_underfitting     : YOLO11n dari nol, 5 epoch (kurang belajar)
  exp_overfitting      : YOLO11s, data train kecil (120), tanpa augmentasi (menghafal)

Contoh:
  python scripts/train.py --list
  python scripts/train.py --scenario exp_underfitting exp_overfitting
  python scripts/train.py --all
  python scripts/train.py --scenario s1_yolo11n --resume
"""
import argparse
import json
import random
import shutil
from datetime import datetime

import yaml

from common import DATASETS_DIR, IMG_EXTS, MODELS_DIR, RUNS_DIR, dataset_yaml, load_settings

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
        "exp_underfitting": dict(
            desc="Eksperimen Underfitting (5 epoch, dari nol)",
            model="yolo11n.yaml", data="final", epochs=5, patience=0,
            extra=dict(pretrained=False),
        ),
        "exp_overfitting": dict(
            desc="Eksperimen Overfitting (120 train, tanpa augmentasi)",
            model="yolo11s.pt", data="final_small", epochs=80, patience=0,
            aug=NO_AUG, extra=dict(weight_decay=0.0, dropout=0.0, batch=4),
        ),
    }


def ensure_small_dataset(cfg: dict, per_class: int = 60):
    """Buat subset train kecil (60 pushup + 60 squat) dengan val & test tetap dari 'final'."""
    src_dir = DATASETS_DIR / "final"
    dst_dir = DATASETS_DIR / "final_small"
    if not (src_dir / "data.yaml").exists():
        raise SystemExit("[X] Dataset 'final' belum ada. Jalankan scripts/build_dataset.py dulu.")
    if (dst_dir / "data.yaml").exists():
        return

    rng = random.Random(cfg.get("seed", 42))
    by_cls: dict[int, list] = {0: [], 1: []}
    img_dir = src_dir / "images" / "train"
    lbl_dir = src_dir / "labels" / "train"

    for img in sorted(img_dir.iterdir()):
        if img.suffix.lower() not in IMG_EXTS:
            continue
        lbl = lbl_dir / f"{img.stem}.txt"
        if not lbl.exists():
            continue
        lines = [l.strip() for l in lbl.read_text(encoding="utf-8").splitlines() if l.strip()]
        if not lines:
            continue
        cid = int(lines[0].split()[0])
        if cid in by_cls:
            by_cls[cid].append((img, lbl))

    chosen = []
    for cid, items in by_cls.items():
        rng.shuffle(items)
        chosen.extend(items[:per_class])

    (dst_dir / "images" / "train").mkdir(parents=True, exist_ok=True)
    (dst_dir / "labels" / "train").mkdir(parents=True, exist_ok=True)
    for img, lbl in chosen:
        shutil.copy2(img, dst_dir / "images" / "train" / img.name)
        shutil.copy2(lbl, dst_dir / "labels" / "train" / lbl.name)

    with open(dst_dir / "data.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump({
            "path": dst_dir.as_posix(),
            "train": "images/train",
            "val": (src_dir / "images" / "val").as_posix(),
            "test": (src_dir / "images" / "test").as_posix(),
            "names": {i: c for i, c in enumerate(cfg["classes"])},
        }, f, sort_keys=False, allow_unicode=True)
    print(f"[OK] Subset 'final_small' dibuat: {len(chosen)} gambar train (val & test tetap sama).")


def train_one(key: str, sc: dict, cfg: dict, resume: bool = False):
    import torch
    from ultralytics import YOLO

    t = cfg["train"]
    if sc["data"] == "final_small":
        ensure_small_dataset(cfg)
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
        params.update(sc.get("extra", {}))
        YOLO(sc["model"]).train(**params)

    # Simpan metadata skenario (dipakai website) + salin model terbaik
    meta = {k: v for k, v in sc.items() if k not in ("aug", "extra")}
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
