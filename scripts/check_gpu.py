"""Cek apakah GPU (CUDA) siap dipakai untuk training."""
import platform
import sys


def main():
    print(f"Python      : {sys.version.split()[0]} ({platform.system()})")
    try:
        import torch
    except ImportError:
        print("[X] PyTorch belum terinstall. Lihat README langkah 3.")
        return

    print(f"PyTorch     : {torch.__version__}")
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print(f"CUDA        : {torch.version.cuda}")
        print(f"GPU         : {p.name} ({p.total_memory / 1024**3:.1f} GB VRAM)")
        x = torch.rand(1000, 1000, device="cuda")
        _ = x @ x
        print("[OK] GPU siap dipakai untuk training!")
    else:
        print("[X] CUDA TIDAK terdeteksi. Kemungkinan PyTorch versi CPU yang terinstall.")
        print("    Install ulang PyTorch versi CUDA (README langkah 3).")

    try:
        import ultralytics
        print(f"Ultralytics : {ultralytics.__version__}")
    except ImportError:
        print("[X] Ultralytics belum terinstall: pip install -r requirements.txt")


if __name__ == "__main__":
    main()
