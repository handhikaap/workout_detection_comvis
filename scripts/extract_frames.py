"""
Ekstrak frame dari video dataset primer.

Konvensi nama video (WAJIB, dipakai untuk statistik per sudut):
    <kelas>_<sudut>_<orang>_<nomor>.mp4
    contoh: pushup_samping_orang1_01.mp4, squat_atas_orang2_03.mp4
    sudut: samping | depan | diagonal | atas

Contoh pemakaian:
    python scripts/extract_frames.py
    python scripts/extract_frames.py --fps 3 --diff 6
"""
import argparse
from pathlib import Path

import cv2

from common import DATA_DIR, VIDEO_EXTS, load_settings, parse_angle


def extract(video: Path, out_dir: Path, target_fps: float, diff_thr: float) -> int:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        print(f"  [!] Gagal membuka {video.name}")
        return 0

    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30
    step = max(1, round(video_fps / target_fps))
    out_dir.mkdir(parents=True, exist_ok=True)

    idx = saved = 0
    prev = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            small = cv2.cvtColor(cv2.resize(frame, (64, 64)), cv2.COLOR_BGR2GRAY)
            # Lewati frame yang hampir sama dengan frame terakhir yang disimpan
            if prev is None or cv2.absdiff(prev, small).mean() >= diff_thr:
                cv2.imwrite(str(out_dir / f"{video.stem}_f{idx:06d}.jpg"), frame)
                saved += 1
                prev = small
        idx += 1
    cap.release()
    return saved


def main():
    ap = argparse.ArgumentParser(description="Ekstrak frame dari video primer")
    ap.add_argument("--input", default=str(DATA_DIR / "raw_videos" / "primer"))
    ap.add_argument("--output", default=str(DATA_DIR / "frames" / "primer"))
    ap.add_argument("--fps", type=float, default=3, help="frame per detik yang diambil")
    ap.add_argument("--diff", type=float, default=5,
                    help="ambang beda piksel (0-255); makin besar = makin sedikit frame mirip")
    args = ap.parse_args()

    settings = load_settings()
    angles, classes = settings["angles"], settings["classes"]
    src, dst = Path(args.input), Path(args.output)

    videos = sorted(p for p in src.rglob("*") if p.suffix.lower() in VIDEO_EXTS)
    if not videos:
        print(f"Tidak ada video di {src}")
        return

    total = 0
    for v in videos:
        kelas = v.stem.lower().split("_")[0]
        angle = parse_angle(v.stem, angles)
        if kelas not in classes or angle == "tidak_diketahui":
            print(f"  [!] Nama file tidak sesuai konvensi: {v.name} "
                  f"(harus <kelas>_<sudut>_<orang>_<nomor>)")
        n = extract(v, dst / v.relative_to(src).parent, args.fps, args.diff)
        total += n
        print(f"  {v.name:<45} -> {n} frame")

    print(f"\nSelesai: {total} frame dari {len(videos)} video disimpan di {dst}")
    print("Langkah berikutnya: upload frame ke Roboflow untuk anotasi.")


if __name__ == "__main__":
    main()
