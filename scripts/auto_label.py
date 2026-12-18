"""
Auto-labeling video push-up & squat menjadi dataset format YOLO siap pakai.

Cara kerja:
  1. Baca video dari folder data/raw_videos/primer/pushup/ dan .../squat/
  2. Ekstrak frame secara berkala (lewati frame yang hampir sama)
  3. Deteksi orang memakai YOLO11 pretrained (kelas 'person') -> ambil bounding box
  4. Beri label kelas sesuai nama foldernya ('pushup' = 0, 'squat' = 1)
  5. Simpan ke data/sources/primer/auto_labeled/ (format YOLO + data.yaml)
     dan simpan gambar berkotak di folder preview/ supaya gampang dicek manual.

Contoh pemakaian:
  python scripts/auto_label.py
  python scripts/auto_label.py --fps 3 --conf 0.5
  python scripts/auto_label.py --input data/raw_videos/primer --output data/sources/primer/auto_labeled
"""
import argparse
from pathlib import Path

import cv2
import yaml

from common import DATA_DIR, SOURCES_DIR, VIDEO_EXTS, load_settings


def detect_class(video: Path, classes: list[str]) -> str | None:
    """Tentukan kelas dari nama folder induk atau awalan nama file."""
    for part in reversed(video.parts[:-1]):
        if part.lower() in classes:
            return part.lower()
    prefix = video.stem.lower().split("_")[0]
    return prefix if prefix in classes else None


def main():
    ap = argparse.ArgumentParser(description="Ekstrak & auto-label video menjadi dataset YOLO")
    ap.add_argument("--input", default=str(DATA_DIR / "raw_videos" / "primer"),
                    help="folder berisi subfolder pushup/ dan squat/")
    ap.add_argument("--output", default=str(SOURCES_DIR / "primer" / "auto_labeled"),
                    help="folder output dataset YOLO (siap dibaca build_dataset.py)")
    ap.add_argument("--model", default="yolo11n.pt",
                    help="model YOLO pretrained untuk mendeteksi orang (kelas 0 = person)")
    ap.add_argument("--fps", type=float, default=3.0, help="frame per detik yang diambil")
    ap.add_argument("--diff", type=float, default=5.0,
                    help="ambang beda piksel (0-255); lewati frame yang terlalu mirip")
    ap.add_argument("--conf", type=float, default=0.45, help="minimum confidence deteksi orang")
    ap.add_argument("--all-people", action="store_true",
                    help="labeli semua orang di frame (default: hanya 1 orang terbesar)")
    ap.add_argument("--no-preview", action="store_true",
                    help="jangan simpan gambar preview berkotak")
    args = ap.parse_args()

    import torch
    from ultralytics import YOLO

    cfg = load_settings()
    classes = cfg["classes"]
    cls_index = {c: i for i, c in enumerate(classes)}

    src = Path(args.input)
    out = Path(args.output)
    img_dir = out / "train" / "images"
    lbl_dir = out / "train" / "labels"
    prv_dir = out / "preview"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    if not args.no_preview:
        prv_dir.mkdir(parents=True, exist_ok=True)

    videos = sorted(p for p in src.rglob("*") if p.suffix.lower() in VIDEO_EXTS)
    if not videos:
        print(f"Tidak ada video di {src}")
        print("Taruh video ke data/raw_videos/primer/pushup/ dan data/raw_videos/primer/squat/")
        return

    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(args.model)
    print(f"Memakai model {args.model} di device={device} untuk {len(videos)} video...\n")

    total_saved = total_skipped = 0
    for v in videos:
        kelas = detect_class(v, classes)
        if kelas is None:
            print(f"  [!] Lewati {v.name}: tidak jelas kelasnya (taruh di folder pushup/ atau squat/)")
            continue
        cid = cls_index[kelas]

        cap = cv2.VideoCapture(str(v))
        if not cap.isOpened():
            print(f"  [!] Gagal membuka {v.name}")
            continue

        video_fps = cap.get(cv2.CAP_PROP_FPS) or 30
        step = max(1, round(video_fps / args.fps))
        idx = saved = skipped = 0
        prev = None

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % step == 0:
                small = cv2.cvtColor(cv2.resize(frame, (64, 64)), cv2.COLOR_BGR2GRAY)
                if prev is None or cv2.absdiff(prev, small).mean() >= args.diff:
                    prev = small
                    h, w = frame.shape[:2]
                    res = model.predict(frame, classes=[0], conf=args.conf,
                                        device=device, verbose=False)[0]
                    boxes = res.boxes
                    if boxes is None or len(boxes) == 0:
                        skipped += 1
                    else:
                        xyxy = boxes.xyxy.cpu().numpy()
                        if not args.all_people:
                            # Ambil 1 orang dengan area kotak terbesar
                            areas = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
                            xyxy = xyxy[[int(areas.argmax())]]

                        lines = []
                        vis = frame.copy() if not args.no_preview else None
                        for x1, y1, x2, y2 in xyxy:
                            cx = ((x1 + x2) / 2) / w
                            cy = ((y1 + y2) / 2) / h
                            bw = (x2 - x1) / w
                            bh = (y2 - y1) / h
                            lines.append(f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
                            if vis is not None:
                                cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 220, 0), 2)
                                cv2.putText(vis, kelas, (int(x1), max(20, int(y1) - 8)),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 0), 2)

                        stem = f"{v.stem}_f{idx:06d}"
                        cv2.imwrite(str(img_dir / f"{stem}.jpg"), frame)
                        (lbl_dir / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
                        if vis is not None:
                            cv2.imwrite(str(prv_dir / f"{stem}.jpg"), vis)
                        saved += 1
            idx += 1

        cap.release()
        total_saved += saved
        total_skipped += skipped
        print(f"  [{kelas:<6}] {v.name:<40} -> {saved} berlabel ({skipped} tanpa orang)")

    with open(out / "data.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump({
            "path": out.as_posix(),
            "train": "train/images",
            "names": {i: c for i, c in enumerate(classes)},
        }, f, sort_keys=False, allow_unicode=True)

    print(f"\n[OK] Selesai: {total_saved} gambar berlabel disimpan di {out}")
    if not args.no_preview:
        print(f"     Cek hasil kotak deteksi di: {prv_dir}")
        print("     Jika ada gambar yang kotaknya salah, hapus pasangan .jpg & .txt-nya sebelum build_dataset.")


if __name__ == "__main__":
    main()
