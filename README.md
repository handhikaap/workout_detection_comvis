# 🏋️ WorkoutVision AI — Deteksi Gerakan Push-Up & Squat (YOLO11)

Project tugas akhir Computer Vision untuk mendeteksi gerakan workout **Push-Up** dan **Squat** dari berbagai sudut kamera menggunakan **Convolutional Neural Network (YOLO11)**, dilengkapi **Website Landing Page interaktif** untuk demo real-time, analisis grafik training (deteksi *Good Fit / Overfitting / Underfitting*), dan evaluasi model.

---

## 📋 Daftar Isi
1. [Yang Sudah Dikerjakan (Status Saat Ini)](#-yang-sudah-dikerjakan-status-saat-ini)
2. [Cara Langsung Menjalankan Website (TANPA Training Ulang)](#-cara-langsung-menjalankan-website-tanpa-training-ulang)
3. [Link & Daftar Dataset yang Digunakan](#-link--daftar-dataset-yang-digunakan)
4. [Panduan Jika Ingin Menambah Data & Training Ulang](#-panduan-jika-ingin-menambah-data--training-ulang)
5. [Tugas yang Belum Dikerjakan (Lanjutan Tim)](#-tugas-yang-belum-dikerjakan-lanjutan-tim)
6. [Struktur Folder Project](#-struktur-folder-project)

---

## ✅ Yang Sudah Dikerjakan (Status Saat Ini)

- **Arsitektur & Pipeline Training:** Setup penuh YOLO11 (Ultralytics) untuk 2 kelas (`pushup`, `squat`), mendukung 4 skenario eksperimen (`s1_yolo11n`, `s1_yolo11s`, `s2_epoch50`, `s2_epoch100`, `s3_tanpa_primer`, `s4_tanpa_augmentasi`).
- **Pengumpulan & Penyeimbangan Dataset (`final` = 1.356 gambar):**
  - 3 dataset sekunder Roboflow (total **1.028 gambar** setelah *random undersampling* push-up menjadi 550 agar seimbang dengan squat).
  - **178 gambar** tambahan dari video workout yang dilabeli otomatis (`scripts/auto_label.py`).
  - **150 gambar background** (sampel negatif tanpa label dari `scripts/capture_background.py`) untuk mengurangi *False Positive* saat duduk/berdiri biasa.
  - Split otomatis **70% train / 20% val / 10% test** + penghapusan duplikat antar split (*anti data leakage*).

| Split | Total Gambar | Background (`bg`) | `pushup` | `squat` |
|---|---:|---:|---:|---:|
| **Train** | 1.002 | 105 | 435 | 462 |
| **Validation** | 236 | 30 | 110 | 96 |
| **Test** | 118 | 15 | 56 | 48 |

- **Training & Evaluasi Model Pertama (`s1_yolo11n` — RTX 3050 Ti):**
  - Model final sudah tersimpan di `models/s1_yolo11n.pt` (±5,3 MB).
  - Hasil evaluasi pada **Test Set (118 gambar)**:

| Skenario | Precision | Recall | F1-Score | mAP@0.5 | mAP@0.5:0.95 | Inferensi | FPS GPU | FPS CPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`s1_yolo11n`** | **99,16%** | **99,01%** | **99,09%** | **99,00%** | **94,93%** | 14,06 ms | 25,83 | 13,12 |

- **Website Landing Page (`app/server.py`):**
  - Demo interaktif: **Upload Gambar**, **Upload Video** (batch GPU + progress bar), dan **Webcam Real-Time** (dengan *box smoothing*).
  - **Analisis Training & Deteksi Overfitting otomatis** (grafik Train vs Validation Loss + Akurasi per Epoch, status *Good Fit / Overfitting / Underfitting*, penanda Best Epoch).
  - **Evaluasi Model** (metrik per kelas, Confusion Matrix interaktif, galeri kurva PR/F1, tabel perbandingan skenario) & **Ringkasan Dataset**.
- **Script Pendukung:** `download_sekunder.py`, `auto_label.py`, `capture_background.py`, `build_dataset.py`, `train.py`, `evaluate.py`, `check_gpu.py`, dan notebook Google Colab (`notebooks/colab_training.ipynb`).

---

## 🚀 Cara Langsung Menjalankan Website (TANPA Training Ulang)

Bobot model terbaik (`models/s1_yolo11n.pt`), data evaluasi (`results/`), dan riwayat grafik training (`runs/train/s1_yolo11n/results.csv`) **sudah ikut tersedia di repository ini**. Jadi teman kelompok bisa langsung menjalankan website tanpa perlu men-download dataset atau training ulang!

### Prasyarat
- **Python 3.10 – 3.13**
- Browser modern (**Chrome** atau **Edge** — disarankan untuk fitur Webcam)

### Langkah 1 — Clone Repository
```powershell
git clone <URL_REPO_GITHUB_KAMU>
cd workout-detection
```

### Langkah 2 — Buat Virtual Environment & Install Library
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
# Jika Windows menolak aktivasi script, jalankan sekali:
# Set-ExecutionPolicy -Scope CurrentUser RemoteSigned

python -m pip install --upgrade pip
```

Pilih salah satu perintah install PyTorch sesuai laptop kamu:
- **Jika punya GPU NVIDIA (disarankan, lebih cepat):**
  ```powershell
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
  ```
- **Jika TIDAK punya GPU NVIDIA (mode CPU tetap bisa jalan):**
  ```powershell
  pip install torch torchvision
  ```

Lalu install library project:
```powershell
pip install -r requirements.txt
```

### Langkah 3 — Jalankan Website!
```powershell
python app/server.py
```
Tunggu sampai muncul tulisan:
```text
WorkoutAI Landing Page siap!
Buka   : http://127.0.0.1:8000
```
Buka **http://127.0.0.1:8000** di Chrome/Edge. *(Server otomatis memilih port bebas mulai dari 8000 jika port sedang dipakai.)*

---

## 📦 Link & Daftar Dataset yang Digunakan

Folder `data/` sengaja **tidak di-push ke GitHub** karena ukurannya besar (±389 MB). Jika ingin training ulang atau menambah data, berikut sumber datasetnya:

### 1. Dataset Sekunder (Roboflow Universe — Lisensi CC BY 4.0)

| Kelas Target | Nama Dataset | Link Roboflow Universe | Versi | Kelas Asli | Jumlah Asli |
|---|---|---|---|---|---:|
| `pushup` | Push Computer Vision Dataset (`sss-fjvsv/push-fsmik`) | https://universe.roboflow.com/sss-fjvsv/push-fsmik | `v1` *(tanpa augmentasi)* | `push-down`, `push-up` | 3.044 *(dibatasi 550)* |
| `squat` | Squat Computer Vision Dataset (`zuochen-ye/squat-tinp4`) | https://universe.roboflow.com/zuochen-ye/squat-tinp4 | `v1` | `Squat-phase` | 273 |
| `squat` | squat-2 Computer Vision Dataset (`xiaoyu-liu/squat-2`) | https://universe.roboflow.com/xiaoyu-liu/squat-2 | `v1` | `prepare`, `right` | 207 |

**Cara download otomatis ke laptop (cukup 1 perintah):**
1. Buat akun gratis di https://app.roboflow.com → menu **Settings → API Keys** → salin **Private API Key**.
2. Jalankan:
   ```powershell
   python scripts/download_sekunder.py
   ```
   Tempel Private API Key kamu saat diminta. Ketiga dataset otomatis tersimpan di `data/sources/sekunder/`.

> ⚠️ Semua penyamaan nama kelas (`push-down` → `pushup`, `Squat-phase`/`prepare`/`right` → `squat`) dan pembatasan 550 gambar per dataset sudah diatur otomatis di `config/settings.yaml`.

### 2. Dataset Primer & Background
- **Dataset Primer (Rekaman Kelompok):** disimpan di Google Drive tim *(tambahkan link Google Drive tim di sini jika sudah di-upload)*.
- **Gambar Background (Sampel Negatif):** bisa direkam sendiri selama 40 detik lewat `python scripts/capture_background.py` → otomatis tersimpan di `data/sources/background/`.

---

## 🛠️ Panduan Jika Ingin Menambah Data & Training Ulang

### Opsi A — Training Lokal di Laptop (GPU NVIDIA)
1. **Cek GPU siap:**
   ```powershell
   python scripts/check_gpu.py
   ```
2. **(Opsional) Tambah gambar background dari webcam:**
   ```powershell
   python scripts/capture_background.py --target 150
   ```
3. **(Opsional) Auto-label video baru (data primer):**
   Taruh video pendek (10–20 detik) ke `data/raw_videos/primer/pushup/` dan `.../squat/` dengan format nama `<kelas>_<sudut>_<orang>_<nomor>.mp4` (contoh: `pushup_samping_orang1_01.mp4`), lalu jalankan:
   ```powershell
   python scripts/auto_label.py --fps 3
   ```
   Cek sekilas hasil kotak di `data/sources/primer/auto_labeled/preview/` dan hapus frame yang salah (jika ada).
4. **Build dataset gabungan:**
   ```powershell
   python scripts/build_dataset.py              # -> data/datasets/final
   python scripts/build_dataset.py --no-primer  # -> data/datasets/final_noprimer (Skenario 3)
   ```
5. **Training model per skenario:**
   ```powershell
   python scripts/train.py --list                 # lihat daftar skenario
   python scripts/train.py --scenario s1_yolo11n  # training 1 skenario
   python scripts/train.py --all                  # training semua skenario (cocok dijalankan malam hari)
   ```
   *(Jika muncul `CUDA out of memory`, kecilkan `batch` di `config/settings.yaml` dari `8` ke `4`.)*
6. **Evaluasi semua model di Test Set (otomatis memperbarui website):**
   ```powershell
   python scripts/evaluate.py
   ```

### Opsi B — Training di Google Colab (Jika Tidak Punya GPU / Wi-Fi Pelan)
1. Buka https://colab.research.google.com → **Upload** file `notebooks/colab_training.ipynb`.
2. Pilih **Runtime → Change runtime type → T4 GPU**.
3. Jalankan sel Langkah 1 sampai Langkah 9 secara berurutan.
4. Ekstrak file `hasil_training_colab.zip` langsung ke folder root `workout-detection/`.

---

## 📌 Tugas yang Belum Dikerjakan (Lanjutan Tim)

Ringkasan pekerjaan lanjutan agar tugas akhir siap sidang (checklist lengkap lihat di **[docs/TODO_TIM.md](docs/TODO_TIM.md)**):

1. **Validasi & Pengujian Real-Time Webcam** *(Prioritas Tinggi)*
   - Merekam video **data primer** anggota kelompok di ruangan nyata dari 4 sudut (`samping`, `depan`, `diagonal`, `atas`) lalu melatih ulang agar deteksi webcam stabil di ruangan asli dan bebas *False Positive*.
   - Melakukan pengujian real-time pada berbagai kondisi (jarak, pencahayaan terang/redup, sudut kamera, aktivitas duduk/berdiri biasa) dan mencatat hasilnya ke tabel pengujian BAB 4.
2. **Menjalankan Skenario Eksperimen Pembanding (Permintaan Dosen)**
   - Melatih `s1_yolo11s`, `s2_epoch50`, `s2_epoch100`, `s3_tanpa_primer`, dan `s4_tanpa_augmentasi` lalu menjalankan `python scripts/evaluate.py`.
3. **Menambahkan Fitur Perbandingan Visual di Website**
   - Grafik batang perbandingan antar skenario (akurasi vs FPS), grafik overlay loss 2 skenario, dan demo *side-by-side* (adu 2 model pada 1 gambar).
4. **Pengujian Black-Box & Penulisan Laporan (BAB 1–5)** + Video demo cadangan untuk sidang.

---

## 📁 Struktur Folder Project

```text
workout-detection/
├── app/
│   ├── server.py               # Backend Flask + API YOLO11 (Gambar, Video, Webcam)
│   ├── templates/index.html    # Landing Page utama
│   └── static/                 # style.css & app.js (grafik SVG offline & webcam overlay)
├── config/settings.yaml        # Daftar kelas, mapping kelas, split, parameter training
├── data/                       # (di-ignore Git) raw_videos/, sources/, datasets/
├── docs/
│   └── TODO_TIM.md             # Checklist tugas lanjutan tim & panduan validasi real-time
├── models/
│   └── s1_yolo11n.pt           # Bobot model terbaik (siap pakai tanpa training ulang)
├── notebooks/
│   └── colab_training.ipynb    # Notebook training di Google Colab / Kaggle
├── results/                    # Output evaluasi (summary.json, kurva PR/F1, statistik dataset)
├── runs/train/                 # Log training (results.csv, scenario.json untuk grafik website)
├── scripts/
│   ├── check_gpu.py            # Cek CUDA & GPU
│   ├── download_sekunder.py    # Download otomatis 3 dataset sekunder Roboflow
│   ├── capture_background.py   # Rekam otomatis gambar background dari webcam
│   ├── extract_frames.py       # Ekstrak frame dari video mentah
│   ├── auto_label.py           # Auto-labeling video -> format YOLO + preview
│   ├── build_dataset.py        # Gabung primer + sekunder + background -> dataset final
│   ├── train.py                # Training YOLO11 semua skenario
│   ├── evaluate.py             # Evaluasi test set & benchmark FPS GPU/CPU
│   └── predict.py              # Uji cepat CLI webcam/video/gambar
├── .gitignore
├── requirements.txt
└── README.md
```
