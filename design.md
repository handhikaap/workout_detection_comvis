# Design System & UI Specification — WorkoutVision AI (GOLDERS Editorial)

## 1. Brand & Aesthetic Direction
**WorkoutVision AI — GOLDERS Editorial** memadukan energi visual **editorial sports magazine** (terinspirasi dari GOLDERS) dengan presisi **Computer Vision / YOLO11**. Berbeda dari dashboard AI bergaya gelap pada umumnya, desain ini menggunakan mode terang (**Light Editorial**) yang lapang, kontras tinggi, hangat, dan energik.

- **Prinsip Utama**:
  - **Electric Court Blue (`#0077F5`)** sebagai warna identitas hero, aksi utama, status aktif, dan kurva model terbaik.
  - **Editorial White (`#FFFFFF`) & Soft Cloud (`#F8FAFC`)** secara bergantian antar-section untuk ritme visual yang bersih.
  - **Kontras Tipografi**: Headline besar *athletic uppercase* (`Inter ExtraBold`) di Hero, judul section *editorial serif* (`Playfair Display Bold`), isi ringkas (`Inter`), dan angka/telemetri presisi (`JetBrains Mono`).
  - **Geometri Ramah & Modern**: Sudut kartu membulat (`16px–24px`), tombol/tab berbentuk kapsul penuh (`999px`), dan tombol ikon melingkar (`26px–48px`).
  - **Tanpa Dekorasi Berlebihan**: Tanpa eyebrow/kapsul bertitik di atas judul section, tanpa emoji, dan tanpa warna grafik pelangi.

---

## 2. Design Tokens

### 2.1 Color Palette (CSS Custom Properties)
```css
:root {
  /* Brand & Accent */
  --color-blue-primary: #0077F5;      /* Hero bg, active pills, primary CTA, best model */
  --color-blue-hover: #0062CC;        /* Primary button hover */
  --color-blue-soft: #EFF6FF;         /* Highlighted cards, active table row, soft pills */
  --color-blue-border: #93C5FD;       /* Dashed dropzone & highlighted card border */
  --color-blue-light: #60A5FA;        /* Secondary chart series */

  /* Surfaces */
  --color-bg-white: #FFFFFF;          /* Primary canvas & cards */
  --color-bg-subtle: #F8FAFC;         /* Alternating sections, chart plots, control rails */
  --color-bg-cloud: #F3F5F8;          /* Inactive pill tabs, dropdown fills, progress tracks */
  --color-watermark: #F0F2F5;         /* Oversized footer watermark text */

  /* Text & Ink */
  --color-ink-primary: #111827;       /* Headings, active text, dark buttons/bars */
  --color-ink-body: #4B5563;          /* Paragraphs, inactive nav/pills */
  --color-ink-muted: #6B7280;         /* Subtitles, table headers, secondary metadata */
  --color-ink-subtle: #9CA3AF;        /* Axis labels, copyright, zero-value cells */
  --color-ink-on-blue: #FFFFFF;       /* Text over #0077F5 surfaces */

  /* Borders */
  --color-border-default: #E5E7EB;    /* Card & section borders */
  --color-border-strong: #D1D5DB;     /* Form inputs & selects */
  --color-border-light: #F3F4F6;      /* Hairline table/card internal dividers */

  /* Semantic Status (Charts & Matrix) */
  --color-success: #10B981;           /* Precision curve accent */
  --color-error: #EF4444;             /* Underfitting curve & confusion matrix errors */
  --color-error-soft: #FEF2F2;        /* Confusion matrix false-positive/negative cell bg */
}
```

### 2.2 Typography
Import Google Fonts:
```html
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&family=JetBrains+Mono:wght@500;600;700&family=Source+Serif+4:wght@600;700&display=swap" rel="stylesheet">
```

| Role | Font Family | Size | Weight | Line Height | Tracking |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Hero Display** | `Inter` | `80px` (mobile `44px`) | `800` | `0.96` | `-2.4px` |
| **Editorial H2** | `Source Serif 4` / `Georgia` | `38px–40px` | `700` | `1.20` | `-0.4px` |
| **Banner / Stat Value** | `Source Serif 4` / `Georgia` | `28px–32px` | `700` | `1.15` | `0` |
| **Card Title** | `Inter` | `16px` | `700` | `1.40` | `0` |
| **Body Primary** | `Inter` | `15px` | `400` | `1.70` | `0` |
| **Body / UI Compact** | `Inter` | `13px–14px` | `500–600` | `1.55` | `0` |
| **Telemetry / Tabular** | `JetBrains Mono` | `11px–13px` | `500–700` | `1.40` | `0–0.8px` |
| **Footer Watermark** | `Inter` | `136px` | `900` | `1.00` | `+4px` |

### 2.3 Radius, Spacing & Elevation
- **Container Max Width**: `1440px` (centered), desktop horizontal padding `72px` (`24px` mobile).
- **Section Vertical Padding**: `80px` (`72px–88px` untuk section utama).
- **Border Radius**:
  - Workbench container: `24px`
  - Standard cards & photo frames: `20px`
  - KPI cards & inner dropzone: `18px`
  - Chart plots & confusion matrix grid: `14px`
  - Progress bars: `3px–4px`
  - Buttons, tabs, dropdowns, badges: `999px` (full pill)
  - Circular icon buttons: `50%` (`26px`, `38px`, `48px`)
- **Elevation**:
  - Mayoritas elemen flat dengan `1px solid #E5E7EB`.
  - Khusus floating telemetry bar di Hero: `box-shadow: 0 12px 32px rgba(0, 60, 143, 0.18)`.

---

## 3. Page Architecture & Section Blueprint

### Section 00 · Top Navigation (Overlay pada Hero)
- **Layout**: Horizontal `space-between`, padding `28px 72px`, transparan di atas latar `#0077F5`.
- **Kiri**: Lingkaran putih `28px` berisi huruf `W` (`#0077F5`, bold) + wordmark `WORKOUTVISION AI` (`15px`, `800`, uppercase, `#FFFFFF`).
- **Kanan**: Link navigasi (`Demo Deteksi`, `Analisis Training`, `Evaluasi Model`, `Dataset`) dengan gap `34px` + tombol pill putih `Coba Sekarang` (`#FFFFFF` bg, `#111827` text).

### Section 01 · Electric Blue Full-Bleed Hero
- **Container**: Tinggi `780px`, background `#0077F5` dengan foto atlet push-up full-bleed di sisi kanan ber-overlay bounding box & skeletal keypoints tipis berwarna putih.
- **Konten Kiri**:
  - Headline: `VISION AI` / `FOR EVERY` / `WORKOUT` (`80px`, putih).
  - Tagline: *"Deteksi gerakan Push-Up & Squat dari berbagai sudut kamera secara real-time menggunakan arsitektur YOLO11."* (`16px`, putih `94%`).
  - Dual Pill CTA:
    - Primary: `Mulai Deteksi Gerakan` (`#FFFFFF` bg, `#111827` text).
    - Secondary: `Lihat Grafik Training` (`rgba(255,255,255,0.14)` bg, `1px solid rgba(255,255,255,0.4)` border, `#FFFFFF` text).
- **Bottom Floating Telemetry Pill Bar**:
  - Kartu putih membulat `20px` (`width: calc(100% - 144px)`), shadow biru halus, berisi 4 metrik dipisahkan garis vertikal `1px #E5E7EB`:
    1. `99.0%` (`#0077F5`) — `mAP@0.5 (s1_yolo11n)`
    2. `99.2%` — `Precision Test Set`
    3. `99.0%` — `Recall Deteksi`
    4. `21.47 FPS` — `Kecepatan GPU · 8.5 ms`

### Section 02 · Editorial Capabilities & Story (`#FFFFFF`)
- **Top 2-Column Split** (`gap: 64px`):
  - **Kiri**: Judul editorial serif dua warna:
    - Baris 1 (`#111827`): *"WorkoutVision AI — Pengenalan Gerakan Push-Up & Squat,"*
    - Baris 2 (`#0077F5`): *"Real-Time, Ringan, dan Bebas Sudut Kamera."*
    - Paragraf ringkas ukuran model (`±5,5 MB`), kecepatan GPU (`21.47 FPS`), dan deteksi multi-sudut.
    - 3 Pill Keunggulan (`#EFF6FF` bg, `#0077F5` text): `01 · Real-Time ±5,5 MB`, `02 · Bebas Sudut Kamera`, `03 · Transparan & Terukur`.
  - **Kanan**: Foto atlet squat dengan overlay bounding box (`560 × 350px`, radius `22px`).
- **Bottom 2-Column Wide Action Strip** (`height: 230px`, `gap: 24px`, radius `20px`):
  - Kiri: Foto push-up lapangan biru + pill gelap transparan kiri bawah `/ 01  PUSH-UP · 98.5% mAP@0.5`.
  - Kanan: Foto squat + pill `/ 02  SQUAT · 99.5% mAP@0.5`.

### Section 03 · 01 Demo Interaktif (`#F8FAFC`)
- **Header Terpusat**: `Uji Deteksi Gerakan Secara Langsung` (`Playfair Display 40px`) + subcopy.
- **Mode Switcher (4 Pill Tabs)**:
  - `Upload Gambar` (aktif: `#0077F5` bg, putih), `Upload Video`, `Webcam Real-Time`, `Bandingkan 2 Model` (non-aktif: `#FFFFFF` bg, border `#E5E7EB`).
- **Workbench Card** (`radius: 24px`, `min-height: 300px`, border `1px #E5E7EB`):
  - **Control Rail Kiri (`380px`, `#F8FAFC`)**: Pill dropdown `MODEL INFERENSI` (`s1_yolo11n (99.0%)`), slider `CONFIDENCE THRESHOLD` (`50%`, track `#E5E7EB`, fill `#0077F5`), dan daftar runtime specs (`Kelas Aktif: pushup, squat`, `GPU Device: RTX 3050 Ti · 8.5 ms`, `Bobot Model: ±5.5 MB`).
  - **Dropzone Kanan (`#FFFFFF`)**: Area dashed `1.5px #93C5FD` (`radius: 18px`), ikon lingkaran `#0077F5` `48px` dengan tanda `+`, teks instruksi upload JPG/PNG/WEBP, dan tombol pill biru `Pilih File Gambar`.
- **3-Column Staggered Multi-Angle Gallery** (pola selang-seling khas GOLDERS):
  - Kolom 1: Foto di atas (`300px`, `radius: 20px`) + `01 Squat · Sudut Samping (90°)` (`CONF 0.998 · 8.2 ms`).
  - Kolom 2 (**terbalik/staggered**): Teks `02 Squat · Sudut Diagonal (45°)` (`CONF 0.995 · 8.6 ms`) di atas + foto di bawah.
  - Kolom 3: Foto di atas + `03 Push-Up · Sudut Atas / Depan` (`CONF 0.985 · 8.4 ms`).

### Section 04 · 02 Analisis Training (`#FFFFFF`)
- **Split Header**: Kiri `Grafik Loss & Deteksi Overfitting` + subcopy; Kanan pill dropdown `Skenario: s1_yolo11n`.
- **3 Kartu Skenario (`radius: 20px`, `gap: 20px`)**:
  - `exp_underfitting` (Train `8.39`, Val `10.17`, mAP50-95 `25.8%`, `Gap +1.78 · 5 epoch`).
  - `s1_yolo11n` (**aktif**: `#EFF6FF` bg, border `1.5px #0077F5` — Train `1.30`, Val `1.27`, mAP50-95 `95.8%`, `Gap -0.03 · 100 epoch`).
  - `exp_overfitting` (Train `0.86`, Val `2.49`, mAP50-95 `79.5%`, `Gap +1.62 · 80 epoch`).
- **Good Fit Diagnosis Banner**: Kartu solid `#0077F5` (`radius: 20px`, teks putih) berisi penjelasan stabilitas loss + 3 angka besar di kanan (`99 / 100`, `1.304`, `1.270`).
- **2×2 Grid Grafik Kurva (`radius: 20px`)**:
  1. `Train Loss vs Validation Loss` (dilengkapi pill toggle `Total | Box | Cls | DFL`, kurva `#0077F5` solid vs `#111827` dashed).
  2. `Perkembangan Akurasi per Epoch` (`mAP@0.5` `#0077F5`, `mAP50-95` `#111827`, `Precision` `#10B981`).
  3. `Overlay Validation Loss (Semua Skenario)` (`s1_yolo11n` `#0077F5`, `exp_overfitting` `#9CA3AF`, `exp_underfitting` `#EF4444`).
  4. `Overlay mAP@0.5:0.95 (Semua Skenario)` (palet konsisten dengan grafik overlay di atas).

### Section 05 · 03 Evaluasi Model (`#F8FAFC`)
- **6 Kartu KPI Test Set** (`radius: 18px`, `#FFFFFF`): `Precision 99.2%` (`#0077F5`), `Recall 99.0%`, `F1-Score 99.1%`, `mAP@0.5 99.0%` (`#0077F5`), `mAP@0.5:0.95 94.9%`, `Inferensi 8.5 ms`.
- **Split 2 Kolom (`min-height: 364px`)**:
  - **Kiri (`Akurasi per Kelas Gerakan`)**: Progress bar membulat `6px` — `PUSHUP` (`F1 98.3%`, bar `#0077F5`) dan `SQUAT` (`F1 99.9%`, bar `#111827`).
  - **Kanan (`Confusion Matrix`)**: Grid 3×3 (`radius: 14px`) — diagonal benar (`55`, `48`) berlatar `#0077F5` teks putih; kesalahan (`5`, `4`, `1`) berlatar `#FEF2F2` teks `#EF4444`; nol (`0`) berlatar `#FFFFFF` teks `#9CA3AF`.
- **Galeri 4 Artefak Evaluasi Asli (`radius: 20px`)**: `Precision-Recall Curve`, `F1-Confidence Curve`, `Confusion Matrix (Norm)`, dan `Sampel Prediksi Test Set` — masing-masing dengan tombol panah bulat `#0077F5` (`26px`) untuk modal zoom/lightbox.
- **Grafik Batang Perbandingan Skenario**: Grouped bar chart (`radius-top: 6px`) membandingkan `Precision` (`#0077F5`), `Recall` (`#111827`), `mAP@0.5` (`#60A5FA`), `mAP@0.5:0.95` (`#CBD5E1`) untuk `s1_yolo11n`, `exp_overfitting`, dan `exp_underfitting`.
- **Tabel Perbandingan Skenario (`radius: 20px`)**: Header `#F8FAFC`, baris terbaik `s1_yolo11n [TERBAIK]` berlatar `#EFF6FF` dengan nama skenario `#0077F5` bold, angka menggunakan `JetBrains Mono` (`tabular-nums`).

### Section 06 · 04 Ringkasan Dataset (`#FFFFFF`)
- **Split Header**: Judul `Komposisi Dataset Push-Up & Squat` + pill dropdown `Model: s1_yolo11n (1,356)`.
- **Split 2 Kolom**:
  - **Kiri (`Distribusi Split Dataset`)**: Horizontal bar chart `7px` membulat untuk `TRAIN` (`435 / 462`), `VAL` (`110 / 96`), dan `TEST` (`56 / 48`) dengan warna Push-Up `#0077F5` dan Squat `#111827`.
  - **Kanan (Grid 2×2 Kartu Statistik, `radius: 20px`)**:
    - `1,356` Total Gambar (highlight `#EFF6FF`, border `#93C5FD`, angka `#0077F5`)
    - `74 / 17 / 9` Rasio Split (`Train 1,002 · Val 236 · Test 118`)
    - `601` Kelas Push-Up (`49.8%`)
    - `606` Kelas Squat (`50.2%`)

### Section 07 · GOLDERS Signature Watermark Footer (`#FFFFFF`)
- **Top 4 Columns**: Brand `WORKOUTVISION AI`, `Navigasi`, `Teknologi` (`YOLO11n · PyTorch`, `OpenCV · Flask`, `Real-Time Inference`), `Hardware` (`GPU NVIDIA RTX 3050 Ti · 21.47 FPS · 8.5 ms`).
- **Legal & Stack Bar**: Border atas `#F3F4F6`, teks proyek di kiri, stack `YOLO11 · OpenCV · PyTorch · Flask` di kanan.
- **Watermark Banner (`height: 220px`)**: Teks raksasa `WORKOUTVISION` (`136px`, `900`, `#F0F2F5`) di belakang, dengan 5 pill mengambang sejajar di tengah (`Push-Up`, `YOLO11n` aktif `#0077F5`, `Squat`, `OpenCV`, `PyTorch`).

---

## 4. Interaction & Responsive Rules
- **Hover States**:
  - Pill buttons `#0077F5` → `#0062CC` dengan `transform: translateY(-1px)`.
  - Kartu skenario & artefak evaluasi → `border-color: #93C5FD` dan transisi halus `180ms ease`.
- **Responsive Breakpoints**:
  - `>= 1280px`: Layout penuh sesuai spesifikasi 1440px.
  - `768px–1279px` (Tablet): Padding horizontal `32px`, Hero telemetry bar menjadi grid `2×2`, galeri 4 artefak menjadi `2×2`, split section bertumpuk vertikal.
  - `< 768px` (Mobile): Padding horizontal `20px`, Hero headline `44px`, semua grid multi-kolom menjadi 1 kolom, tabel perbandingan diberi `overflow-x: auto`, watermark footer diskalakan dengan `clamp(48px, 11vw, 136px)`.
