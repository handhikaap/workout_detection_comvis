# 📋 Checklist Tugas Lanjutan Tim — WorkoutVision AI (YOLO11)

Dokumen ini berisi daftar pekerjaan yang **belum selesai** dan panduan langkah demi langkah untuk anggota tim yang melanjutkan project.

---

## 1. Validasi & Penguatan Deteksi Real-Time Webcam ⭐ *(Prioritas 1)*

Saat ini model `s1_yolo11n.pt` sudah sangat akurat di test set (`mAP@0.5 = 99,0%`), tetapi pada pengujian **webcam real-time** di ruangan asli masih perlu diperkuat karena:
- Data primer rekaman langsung di ruangan/webcam asli masih sedikit.
- Pengujian di berbagai jarak, pencahayaan, dan 4 sudut kamera belum dicatat secara sistematis.

### Yang harus dilakukan:
- [ ] **Rekam video primer** bersama anggota kelompok (minimal 2–3 orang berbeda, pakaian & ruangan berbeda) dengan durasi **10–20 detik per video**:
  - Push-up: sudut `samping`, `depan`, `diagonal`, `atas`
  - Squat: sudut `samping`, `depan`, `diagonal`, `atas`
  - **Konvensi nama file wajib** (dipakai untuk statistik per sudut di website & BAB 4):
    ```text
    <kelas>_<sudut>_<orang>_<nomor>.mp4
    contoh:
      pushup_samping_orang1_01.mp4
      pushup_atas_orang2_01.mp4
      squat_depan_orang1_01.mp4
      squat_diagonal_orang2_01.mp4
    ```
  - Simpan di `data/raw_videos/primer/pushup/` dan `data/raw_videos/primer/squat/`.
- [ ] **Jalankan auto-labeling** & cek hasilnya di folder `preview/`:
  ```powershell
  python scripts/auto_label.py --fps 3
  ```
  *(Hapus frame yang kotaknya meleset atau frame orang baru bersiap sebelum mulai gerakan.)*
- [ ] **Tambah variasi gambar background** dari ruangan/webcam anggota tim lain:
  ```powershell
  python scripts/capture_background.py --target 100
  ```
- [ ] **Build ulang dataset** (`final` & `final_noprimer`):
  ```powershell
  python scripts/build_dataset.py
  python scripts/build_dataset.py --no-primer
  ```
- [ ] **Lakukan Validasi Real-Time Webcam** dan catat hasilnya ke tabel pengujian BAB 4:

| Skenario Uji Real-Time | Kondisi | Target | Hasil (Diisi Tim) |
|---|---|---|---|
| Push-Up sudut samping | Jarak 2–3m, cahaya terang | Terdeteksi `pushup` stabil | [ ] |
| Push-Up sudut depan | Jarak 2–3m, cahaya terang | Terdeteksi `pushup` stabil | [ ] |
| Push-Up sudut diagonal | Jarak 2–3m, cahaya terang | Terdeteksi `pushup` stabil | [ ] |
| Push-Up sudut atas | Kamera dari atas, cahaya terang | Terdeteksi `pushup` stabil | [ ] |
| Squat sudut samping / depan / diagonal / atas | Jarak 2–3m, seluruh badan terlihat | Terdeteksi `squat` stabil | [ ] |
| Uji *False Positive* (Duduk / Berdiri / Jalan) | Depan webcam, tidak workout | Tidak ada kotak deteksi | [ ] |
| Uji Pencahayaan Redup | Lampu kamar redup | Catat penurunan confidence | [ ] |
| Uji Kecepatan Real-Time | Webcam 640px di RTX 3050 Ti vs CPU | Catat rata-rata FPS | [ ] |

---

## 2. Training Skenario Pembanding (Permintaan Dosen & BAB 4) ⭐ *(Prioritas 2)*

Saat ini baru `s1_yolo11n` yang selesai ditraining. Jalankan skenario pembanding lainnya agar perbandingan antar metode lengkap:

```powershell
# Jalankan satu per satu (atau pakai --all untuk dijalankan sekaligus saat malam hari)
python scripts/train.py --scenario s1_yolo11n s1_yolo11s
python scripts/train.py --scenario s2_epoch50 s2_epoch100
python scripts/train.py --scenario s3_tanpa_primer s4_tanpa_augmentasi

# Evaluasi semua skenario sekaligus di test set yang sama:
python scripts/evaluate.py
```

| Skenario | Tujuan Perbandingan di BAB 4 | Status |
|---|---|---|
| `s1_yolo11n` | Baseline YOLO11 Nano | ✅ Selesai *(perlu ulang setelah data primer lengkap)* |
| `s1_yolo11s` | Perbandingan ukuran model: **Nano vs Small** | ⬜ Belum |
| `s2_epoch50` vs `s2_epoch100` | Pengaruh **jumlah epoch** (50 vs 100) | ⬜ Belum |
| `s3_tanpa_primer` vs `s1_yolo11n` | Kontribusi **dataset primer** buatan tim | ⬜ Belum |
| `s4_tanpa_augmentasi` vs `s1_yolo11n` | Pengaruh **augmentasi** terhadap overfitting | ⬜ Belum |

---

## 3. Penambahan Fitur Perbandingan di Website (`app/`)

Sesuai masukan dosen agar website menampilkan perbandingan visual secara jelas:
- [ ] **Grafik Batang Perbandingan Skenario** (mAP@0.5, mAP@0.5:0.95, Precision, Recall, FPS GPU/CPU) + badge *Model Terbaik*.
- [ ] **Grafik Overlay Training (Skenario A vs Skenario B)** dalam 1 grafik agar perbedaan *Good Fit* vs *Overfitting* terlihat langsung.
- [ ] **Demo Adu 2 Model (*Side-by-Side*)** pada 1 gambar yang sama (misal `Tanpa Primer` vs `Dengan Primer`) lengkap dengan confidence & waktu inferensi.

---

## 4. Pengujian Aplikasi & Penulisan Laporan (BAB 1–5)

- [ ] **Pengujian Black-Box** seluruh fitur website (Upload Gambar, Upload Video, Webcam, Slider Confidence, Pilihan Model, Grafik Training, Evaluasi, Lightbox Kurva).
- [ ] **Ambil screenshot** grafik loss, confusion matrix, PR/F1 curve, dan demo deteksi dari website untuk BAB 4.
- [ ] **Siapkan video demo cadangan** (rekam layar saat deteksi berjalan mulus) untuk jaga-jaga saat sidang.
- [ ] **Penulisan BAB 1 – BAB 5** & slide presentasi.

---

## 5. Pengembangan Versi 2 (Opsional / Saran di BAB 5)

Jika semua tugas di atas sudah selesai sebelum deadline, fitur tambahan yang bisa ditambahkan (atau ditulis di **Saran BAB 5**):
- Penghitung jumlah repetisi otomatis memakai **YOLO11-pose** (berdasarkan sudut siku untuk push-up & sudut lutut untuk squat — tanpa perlu anotasi ulang).
- Timer durasi latihan, tempo per repetisi, riwayat sesi latihan (CSV/SQLite), dan estimasi kalori sederhana.
