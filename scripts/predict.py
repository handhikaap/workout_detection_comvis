"""
Uji cepat model pada gambar / video / webcam (sebelum website jadi).

Contoh:
  python scripts/predict.py --source 0                         (webcam)
  python scripts/predict.py --source data/raw_videos/pengujian/tes1.mp4
  python scripts/predict.py --model models/s1_yolo11s.pt --source gambar.jpg
"""
import argparse

from common import MODELS_DIR, RUNS_DIR


def main():
    ap = argparse.ArgumentParser(description="Prediksi push-up / squat")
    ap.add_argument("--model", default=str(MODELS_DIR / "s1_yolo11n.pt"))
    ap.add_argument("--source", default="0", help="path gambar/video, atau 0 untuk webcam")
    ap.add_argument("--conf", type=float, default=0.5)
    args = ap.parse_args()

    import torch
    from ultralytics import YOLO

    source = int(args.source) if args.source.isdigit() else args.source
    YOLO(args.model).predict(source=source, conf=args.conf, show=True, save=True,
                             device=0 if torch.cuda.is_available() else "cpu",
                             project=str(RUNS_DIR / "predict"), name="hasil", exist_ok=True)


if __name__ == "__main__":
    main()
