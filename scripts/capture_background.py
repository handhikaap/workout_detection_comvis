"""
Rekam otomatis gambar BACKGROUND (sampel negatif tanpa label) dari webcam.
Gunanya: mengajari YOLO11 bahwa orang duduk/berdiri/jalan biasa BUKAN push-up atau squat.

Cara pakai:
  python scripts/capture_background.py
  python scripts/capture_background.py --target 150

Tips saat merekam:
  - Duduk menghadap kamera, menoleh kiri/kanan, berdiri, angkat tangan,
    atau keluar dari frame (ruangan kosong) supaya variasi background beragam.
  - Tekan tombol 'Q' di jendela kamera untuk berhenti lebih awal.
"""
import argparse
import time

import cv2

from common import SOURCES_DIR


def main():
    ap = argparse.ArgumentParser(description="Ambil gambar background otomatis dari webcam")
    ap.add_argument("--target", type=int, default=150, help="jumlah gambar yang diambil")
    ap.add_argument("--interval", type=float, default=0.25, help="jeda antar foto (detik)")
    ap.add_argument("--camera", type=int, default=0, help="index webcam (default 0)")
    args = ap.parse_args()

    out_dir = SOURCES_DIR / "background"
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = len(list(out_dir.glob("bg_cam_*.jpg")))

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit("[X] Gagal membuka webcam. Pastikan webcam tidak sedang dipakai aplikasi lain.")

    print(f"Webcam aktif! Akan mengambil {args.target} gambar background ke {out_dir}")
    print("Bergerak santai saja (duduk, berdiri, menoleh, ruangan kosong). Tekan 'Q' untuk berhenti.\n")

    saved = 0
    last_t = 0.0
    while saved < args.target:
        ok, frame = cap.read()
        if not ok:
            break

        now = time.perf_counter()
        if now - last_t >= args.interval:
            fname = out_dir / f"bg_cam_{existing + saved + 1:04d}.jpg"
            cv2.imwrite(str(fname), frame)
            saved += 1
            last_t = now

        vis = frame.copy()
        cv2.putText(vis, f"Background: {saved}/{args.target}  (Tekan Q untuk selesai)",
                    (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 220, 120), 2, cv2.LINE_AA)
        cv2.imshow("Ambil Gambar Background", vis)
        if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"[OK] Selesai! {saved} gambar background tersimpan di {out_dir}")


if __name__ == "__main__":
    main()
