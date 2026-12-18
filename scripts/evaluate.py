"""
Evaluasi semua model hasil training pada TEST SET (dataset 'final').
Semua skenario diuji pada test set yang sama agar perbandingannya adil.

Output (dipakai website):
  results/eval/<skenario>/            -> confusion matrix, PR curve, F1 curve (gambar)
  results/eval/summary.json / .csv    -> ringkasan metrik semua skenario

Contoh:
  python scripts/evaluate.py
  python scripts/evaluate.py --scenario s1_yolo11n --no-cpu
"""
import argparse
import csv
import json
import time

from common import IMG_EXTS, RESULTS_DIR, RUNS_DIR, dataset_yaml, load_settings


def benchmark_fps(model, images, device, imgsz, n=50):
    images = images[:n]
    if not images:
        return None
    model.predict(str(images[0]), device=device, imgsz=imgsz, verbose=False)  # warm-up
    t0 = time.perf_counter()
    for im in images:
        model.predict(str(im), device=device, imgsz=imgsz, verbose=False)
    return round(len(images) / (time.perf_counter() - t0), 2)


def f1(p, r):
    return 2 * p * r / (p + r) if (p + r) else 0.0


def main():
    import torch
    from ultralytics import YOLO

    ap = argparse.ArgumentParser(description="Evaluasi model pada test set")
    ap.add_argument("--scenario", nargs="+", help="default: semua skenario yang sudah ditraining")
    ap.add_argument("--data", default="final", help="dataset untuk evaluasi")
    ap.add_argument("--no-cpu", action="store_true", help="lewati pengukuran FPS di CPU")
    args = ap.parse_args()

    cfg = load_settings()
    imgsz = cfg["train"]["imgsz"]
    data = dataset_yaml(args.data)
    if not data.exists():
        raise SystemExit(f"[X] {data} belum ada. Jalankan build_dataset.py dulu.")
    test_imgs = sorted(p for p in (data.parent / "images" / "test").iterdir()
                       if p.suffix.lower() in IMG_EXTS)

    runs = sorted(p for p in (RUNS_DIR / "train").glob("*") if (p / "weights" / "best.pt").exists())
    if args.scenario:
        runs = [r for r in runs if r.name in args.scenario]
    if not runs:
        raise SystemExit("[X] Belum ada model hasil training di runs/train/.")

    gpu = 0 if torch.cuda.is_available() else None
    summary = []
    for run in runs:
        print(f"\n=== Evaluasi {run.name} ===")
        model = YOLO(str(run / "weights" / "best.pt"))
        m = model.val(data=str(data), split="test", imgsz=imgsz, batch=cfg["train"]["batch"],
                      device=gpu if gpu is not None else "cpu", plots=True,
                      project=str(RESULTS_DIR / "eval"), name=run.name, exist_ok=True)

        names = m.names
        per_class = {}
        for i, c in enumerate(m.box.ap_class_index):
            p, r = float(m.box.p[i]), float(m.box.r[i])
            per_class[names[int(c)]] = dict(precision=p, recall=r, f1=f1(p, r),
                                            map50=float(m.box.ap50[i]), map50_95=float(m.box.ap[i]))

        p, r = float(m.box.mp), float(m.box.mr)
        row = dict(
            scenario=run.name, precision=p, recall=r, f1=f1(p, r),
            map50=float(m.box.map50), map50_95=float(m.box.map),
            inference_ms=round(m.speed["inference"], 2),
            fps_gpu=benchmark_fps(model, test_imgs, gpu, imgsz) if gpu is not None else None,
            fps_cpu=None if args.no_cpu else benchmark_fps(model, test_imgs, "cpu", imgsz, n=20),
        )
        cm = getattr(m, "confusion_matrix", None)
        summary.append(dict(**row, per_class=per_class,
                            confusion_matrix=cm.matrix.tolist() if cm is not None else None,
                            confusion_labels=list(names.values()) + ["background"]))
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})

    out = RESULTS_DIR / "eval"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as f:
        cols = [k for k in summary[0] if k not in ("per_class", "confusion_matrix", "confusion_labels")]
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(summary)

    best = max(summary, key=lambda s: s["map50_95"])
    print(f"\n[OK] Hasil disimpan di {out}")
    print(f"Model terbaik (mAP@0.5:0.95): {best['scenario']} = {best['map50_95']:.4f}")


if __name__ == "__main__":
    main()
