"""
Web Landing Page — Deteksi Gerakan Workout Push-Up & Squat (YOLO11)
Jalankan: python app/server.py
Buka di browser: http://127.0.0.1:5000
"""
import base64
import csv
import json
import os
import threading
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".ultralytics"))

import cv2
import numpy as np
import torch
from flask import Flask, jsonify, render_template, request, send_from_directory
from ultralytics import YOLO

MODELS_DIR = ROOT / "models"
RUNS_DIR = ROOT / "runs" / "train"
RESULTS_DIR = ROOT / "results"
EVAL_DIR = RESULTS_DIR / "eval"
OUTPUT_DIR = ROOT / "app" / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(
    __name__,
    template_folder=str(ROOT / "app" / "templates"),
    static_folder=str(ROOT / "app" / "static"),
)
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024  # 200 MB

DEVICE = 0 if torch.cuda.is_available() else "cpu"
_RAW_DEV = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
DEVICE_NAME = _RAW_DEV.replace("NVIDIA GeForce ", "").replace(" Laptop GPU", "").strip()
_MODEL_CACHE: dict[str, YOLO] = {}
_VIDEO_JOBS: dict[str, dict] = {}

CLASS_COLORS = {
    "pushup": (16, 185, 129),   # Emerald (BGR: 129, 185, 16 -> converted below)
    "squat": (56, 189, 248),    # Sky Cyan
}


def get_bgr(label: str) -> tuple[int, int, int]:
    rgb = CLASS_COLORS.get(label.lower(), (168, 85, 247))
    return (rgb[2], rgb[1], rgb[0])


def list_models() -> list[str]:
    if not MODELS_DIR.exists():
        return []
    return sorted(p.stem for p in MODELS_DIR.glob("*.pt"))


def load_model(name: str | None = None) -> tuple[str, YOLO]:
    models = list_models()
    if not models:
        raise FileNotFoundError("Belum ada file model (.pt) di folder models/.")
    selected = name if name in models else models[0]
    if selected not in _MODEL_CACHE:
        _MODEL_CACHE[selected] = YOLO(str(MODELS_DIR / f"{selected}.pt"))
    return selected, _MODEL_CACHE[selected]


def draw_detections(frame: np.ndarray, res) -> tuple[np.ndarray, list[dict]]:
    img = frame.copy()
    detections = []
    if res.boxes is None or len(res.boxes) == 0:
        return img, detections

    names = res.names
    for box in res.boxes:
        x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].cpu().numpy()]
        conf = float(box.conf[0].cpu().numpy())
        cls_id = int(box.cls[0].cpu().numpy())
        label = str(names.get(cls_id, cls_id))
        color = get_bgr(label)

        cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
        text = f"{label.upper()}  {conf * 100:.1f}%"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
        ty1 = max(0, y1 - th - 14)
        cv2.rectangle(img, (x1, ty1), (x1 + tw + 16, ty1 + th + 12), color, -1)
        cv2.putText(img, text, (x1 + 8, ty1 + th + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (10, 15, 25), 2, cv2.LINE_AA)

        detections.append({
            "label": label,
            "confidence": round(conf, 4),
            "bbox": [x1, y1, x2, y2],
        })
    return img, detections


def analyze_fit(rows: list[dict]) -> dict:
    """Deteksi otomatis status training: Good Fit / Overfitting / Underfitting."""
    if not rows:
        return {"status": "unknown", "title": "Belum Ada Data", "detail": ""}

    best_idx = max(range(len(rows)), key=lambda i: rows[i]["map50_95"])
    best_epoch = rows[best_idx]["epoch"]
    best_map50 = rows[best_idx]["map50"]
    best_map95 = rows[best_idx]["map50_95"]

    n = len(rows)
    tail = max(3, min(10, n // 5))
    early = rows[:tail]
    late = rows[-tail:]

    tr_early = sum(r["train_total"] for r in early) / len(early)
    tr_late = sum(r["train_total"] for r in late) / len(late)
    va_early = sum(r["val_total"] for r in early) / len(early)
    va_late = sum(r["val_total"] for r in late) / len(late)

    min_va_idx = min(range(n), key=lambda i: rows[i]["val_total"])
    min_va = rows[min_va_idx]["val_total"]
    val_rebound = (va_late - min_va) / max(min_va, 1e-6)
    gap_ratio = (va_late - tr_late) / max(tr_late, 1e-6)

    if best_map50 < 0.65 and tr_late > 2.2:
        status = "underfitting"
        title = "Underfitting (Kurang Belajar)"
        detail = (
            f"Train loss ({tr_late:.2f}) dan validation loss ({va_late:.2f}) sama-sama masih tinggi "
            f"dengan mAP@0.5 terbaik hanya {best_map50 * 100:.1f}%. Model belum cukup menangkap pola gerakan."
        )
    elif (
        (val_rebound > 0.25 and min_va_idx < n - tail)
        or (gap_ratio > 0.50 and (va_late - tr_late) > 0.60)
    ):
        status = "overfitting"
        title = "Overfitting (Terlalu Menghafal)"
        ratio = va_late / max(tr_late, 1e-6)
        detail = (
            f"Train loss turun sangat rendah ({tr_late:.2f}), tetapi validation loss jauh lebih tinggi "
            f"({va_late:.2f}, {ratio:.1f}× lipat dari train loss). Model terlalu menghafal data latih "
            f"sehingga kemampuan generalisasi di data baru menurun (mAP@0.5:0.95 = {best_map95 * 100:.1f}%)."
        )
    else:
        status = "good_fit"
        title = "Good Fit (Training Optimal)"
        detail = (
            f"Train loss ({tr_early:.2f} -> {tr_late:.2f}) dan validation loss "
            f"({va_early:.2f} -> {va_late:.2f}) sama-sama turun stabil dan rapat tanpa lonjakan overfitting. "
            f"Performa terbaik tercapai di epoch {best_epoch} dengan mAP@0.5 = {best_map50 * 100:.1f}% "
            f"dan mAP@0.5:0.95 = {best_map95 * 100:.1f}%."
        )

    return {
        "status": status,
        "title": title,
        "detail": detail,
        "best_epoch": best_epoch,
        "best_map50": round(best_map50, 4),
        "best_map50_95": round(best_map95, 4),
        "final_train_loss": round(tr_late, 4),
        "final_val_loss": round(va_late, 4),
        "total_epochs": n,
    }


def read_training_csv(scenario: str) -> dict | None:
    csv_path = RUNS_DIR / scenario / "results.csv"
    if not csv_path.exists():
        return None

    rows = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            clean = {k.strip(): v.strip() for k, v in r.items() if k}
            tb = float(clean.get("train/box_loss", 0))
            tc = float(clean.get("train/cls_loss", 0))
            td = float(clean.get("train/dfl_loss", 0))
            vb = float(clean.get("val/box_loss", 0))
            vc = float(clean.get("val/cls_loss", 0))
            vd = float(clean.get("val/dfl_loss", 0))
            rows.append({
                "epoch": int(float(clean.get("epoch", 0))),
                "train_box": round(tb, 4),
                "train_cls": round(tc, 4),
                "train_dfl": round(td, 4),
                "train_total": round(tb + tc + td, 4),
                "val_box": round(vb, 4),
                "val_cls": round(vc, 4),
                "val_dfl": round(vd, 4),
                "val_total": round(vb + vc + vd, 4),
                "precision": round(float(clean.get("metrics/precision(B)", 0)), 4),
                "recall": round(float(clean.get("metrics/recall(B)", 0)), 4),
                "map50": round(float(clean.get("metrics/mAP50(B)", 0)), 4),
                "map50_95": round(float(clean.get("metrics/mAP50-95(B)", 0)), 4),
            })

    meta_path = RUNS_DIR / scenario / "scenario.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {"key": scenario, "desc": scenario}
    return {"scenario": scenario, "meta": meta, "analysis": analyze_fit(rows), "epochs": rows}


# ------------------------------------------------------------------ Routes
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/overview")
def api_overview():
    summary_path = EVAL_DIR / "summary.json"
    eval_summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else []

    stats_path = RESULTS_DIR / "dataset_stats_final.json"
    dataset_stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else None

    dataset_stats_map = {}
    if dataset_stats:
        dataset_stats_map["final"] = dataset_stats
        np_path = RESULTS_DIR / "dataset_stats_final_noprimer.json"
        if np_path.exists():
            dataset_stats_map["final_noprimer"] = json.loads(np_path.read_text(encoding="utf-8"))
        # Stats untuk subset 'final_small' (120 train: 60 pushup + 60 squat, val & test tetap dari 'final')
        dataset_stats_map["final_small"] = {
            "name": "final_small",
            "classes": dataset_stats.get("classes", ["pushup", "squat"]),
            "per_split": {
                "train": {"images": 120, "background": 0, "pushup": 60, "squat": 60},
                "val": dataset_stats["per_split"]["val"],
                "test": dataset_stats["per_split"]["test"],
            },
            "per_source": {"subset_train": {"images": 120, "pushup": 60, "squat": 60}},
            "per_angle": {},
        }

    train_scenarios = sorted(
        p.name for p in RUNS_DIR.glob("*") if (p / "results.csv").exists()
    ) if RUNS_DIR.exists() else []

    eval_plots = {}
    for sc in train_scenarios:
        sc_dir = EVAL_DIR / sc
        if sc_dir.exists():
            plots = []
            for fname, label in [
                ("BoxPR_curve.png", "Precision-Recall Curve"),
                ("BoxF1_curve.png", "F1-Confidence Curve"),
                ("confusion_matrix_normalized.png", "Confusion Matrix (Normalized)"),
                ("val_batch0_pred.jpg", "Sampel Prediksi Test Set"),
            ]:
                if (sc_dir / fname).exists():
                    plots.append({"file": f"{sc}/{fname}", "label": label})
            eval_plots[sc] = plots

    return jsonify({
        "device": DEVICE_NAME,
        "cuda": torch.cuda.is_available(),
        "models": list_models(),
        "train_scenarios": train_scenarios,
        "eval_summary": eval_summary,
        "eval_plots": eval_plots,
        "dataset_stats": dataset_stats,
        "dataset_stats_map": dataset_stats_map,
    })


@app.route("/api/training/all")
def api_training_all():
    """Kembalikan ringkasan analisis & kurva semua skenario untuk tampilan perbandingan."""
    if not RUNS_DIR.exists():
        return jsonify([])
    items = []
    for p in sorted(RUNS_DIR.glob("*")):
        if (p / "results.csv").exists():
            d = read_training_csv(p.name)
            if d:
                items.append(d)
    return jsonify(items)


@app.route("/api/training/<scenario>")
def api_training(scenario: str):
    data = read_training_csv(scenario)
    if data is None:
        return jsonify({"error": f"Data training '{scenario}' tidak ditemukan."}), 404
    return jsonify(data)


@app.route("/api/predict/compare", methods=["POST"])
def api_predict_compare():
    """Uji 1 gambar dengan 2 model berbeda secara berdampingan (Model A vs Model B)."""
    if "file" not in request.files:
        return jsonify({"error": "File gambar belum dipilih."}), 400
    raw = request.files["file"].read()
    arr = np.frombuffer(raw, np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify({"error": "File bukan gambar yang valid."}), 400

    conf = float(request.form.get("conf", 0.5))
    model_a = request.form.get("model_a")
    model_b = request.form.get("model_b")

    def run_single(mname):
        sel, mdl = load_model(mname)
        t0 = time.perf_counter()
        res = mdl.predict(frame, conf=conf, device=DEVICE, verbose=False)[0]
        ms = (time.perf_counter() - t0) * 1000
        ann, dets = draw_detections(frame, res)
        ok, buf = cv2.imencode(".jpg", ann, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        b64 = base64.b64encode(buf.tobytes()).decode("ascii") if ok else ""
        return {
            "model": sel,
            "inference_ms": round(ms, 1),
            "detections": dets,
            "image_base64": f"data:image/jpeg;base64,{b64}",
        }

    return jsonify({"left": run_single(model_a), "right": run_single(model_b)})


@app.route("/api/predict/image", methods=["POST"])
def api_predict_image():
    if "file" not in request.files:
        return jsonify({"error": "File gambar belum dipilih."}), 400
    raw = request.files["file"].read()
    arr = np.frombuffer(raw, np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify({"error": "File bukan gambar yang valid."}), 400

    conf = float(request.form.get("conf", 0.5))
    model_name = request.form.get("model")
    selected, model = load_model(model_name)

    t0 = time.perf_counter()
    res = model.predict(frame, conf=conf, device=DEVICE, verbose=False)[0]
    ms = (time.perf_counter() - t0) * 1000
    annotated, detections = draw_detections(frame, res)

    ok, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok:
        return jsonify({"error": "Gagal mengkodekan gambar hasil."}), 500
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")

    return jsonify({
        "model": selected,
        "inference_ms": round(ms, 1),
        "detections": detections,
        "image_base64": f"data:image/jpeg;base64,{b64}",
    })


@app.route("/api/predict/frame", methods=["POST"])
def api_predict_frame():
    """Endpoint ringan untuk Webcam Real-Time: kirim JPEG raw -> balikkan bbox JSON."""
    raw = request.data
    if not raw:
        return jsonify({"error": "Frame kosong."}), 400
    arr = np.frombuffer(raw, np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify({"error": "Frame tidak valid."}), 400

    conf = float(request.args.get("conf", 0.5))
    model_name = request.args.get("model")
    selected, model = load_model(model_name)

    h, w = frame.shape[:2]
    t0 = time.perf_counter()
    res = model.predict(frame, conf=conf, device=DEVICE, verbose=False)[0]
    ms = (time.perf_counter() - t0) * 1000

    detections = []
    if res.boxes is not None and len(res.boxes) > 0:
        names = res.names
        for box in res.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().tolist()
            detections.append({
                "label": str(names.get(int(box.cls[0]), "")),
                "confidence": round(float(box.conf[0]), 4),
                "bbox_norm": [x1 / w, y1 / h, x2 / w, y2 / h],
            })

    return jsonify({
        "model": selected,
        "inference_ms": round(ms, 1),
        "detections": detections,
    })


def _process_video_job(job_id: str, in_path: Path, out_path: Path, out_name: str, model_name: str | None, conf: float):
    job = _VIDEO_JOBS[job_id]
    try:
        selected, model = load_model(model_name)
        cap = cv2.VideoCapture(str(in_path))
        if not cap.isOpened():
            job.update(status="error", error="Gagal membuka file video.")
            return

        src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_src = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        w0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h0 = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # Kecilkan resolusi jika > 960px agar encoding 4x lebih cepat tapi tetap tajam
        scale = min(1.0, 960.0 / max(w0, 1))
        w = int(round(w0 * scale)) // 2 * 2
        h = int(round(h0 * scale)) // 2 * 2

        # Jika video > 30 FPS (mis. 60 FPS), proses tiap 2 frame (output ~25-30 FPS, 2x lebih cepat)
        stride = max(1, int(round(src_fps / 24.0))) if src_fps > 30 else 1
        out_fps = src_fps / stride
        est_total = max(1, total_src // stride) if total_src > 0 else 0
        job["total_frames"] = est_total

        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"avc1"), out_fps, (w, h))
        if not writer.isOpened():
            writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (w, h))

        processed = 0
        src_idx = 0
        class_frames = {"pushup": 0, "squat": 0}
        batch_frames: list[np.ndarray] = []
        batch_size = 8 if torch.cuda.is_available() else 4
        use_half = torch.cuda.is_available()
        t_start = time.perf_counter()

        def flush_batch():
            nonlocal processed
            if not batch_frames:
                return
            results = model.predict(batch_frames, conf=conf, device=DEVICE, half=use_half, verbose=False)
            for frm, res in zip(batch_frames, results):
                annotated, dets = draw_detections(frm, res)
                for lbl in {d["label"].lower() for d in dets}:
                    if lbl in class_frames:
                        class_frames[lbl] += 1
                writer.write(annotated)
                processed += 1
            batch_frames.clear()
            elapsed = max(time.perf_counter() - t_start, 1e-6)
            job["processed"] = processed
            job["avg_fps"] = round(processed / elapsed, 1)
            if est_total > 0:
                job["progress"] = min(99, int(processed * 100 / est_total))

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if src_idx % stride == 0:
                if scale < 1.0:
                    frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
                batch_frames.append(frame)
                if len(batch_frames) >= batch_size:
                    flush_batch()
            src_idx += 1

        flush_batch()
        cap.release()
        writer.release()

        elapsed = max(time.perf_counter() - t_start, 1e-6)
        job.update(
            status="done",
            progress=100,
            model=selected,
            frames=processed,
            avg_fps=round(processed / elapsed, 1),
            class_frames=class_frames,
            video_url=f"/outputs/{out_name}",
            filename=out_name,
        )
    except Exception as exc:
        job.update(status="error", error=str(exc))
    finally:
        in_path.unlink(missing_ok=True)


@app.route("/api/predict/video", methods=["POST"])
def api_predict_video():
    if "file" not in request.files:
        return jsonify({"error": "File video belum dipilih."}), 400

    conf = float(request.form.get("conf", 0.5))
    model_name = request.form.get("model")

    uid = uuid.uuid4().hex[:8]
    in_path = OUTPUT_DIR / f"in_{uid}.mp4"
    out_name = f"hasil_{model_name or 'yolo11'}_{uid}.mp4"
    out_path = OUTPUT_DIR / out_name
    request.files["file"].save(str(in_path))

    _VIDEO_JOBS[uid] = {
        "status": "processing",
        "progress": 0,
        "processed": 0,
        "total_frames": 0,
        "avg_fps": 0.0,
    }
    th = threading.Thread(
        target=_process_video_job,
        args=(uid, in_path, out_path, out_name, model_name, conf),
        daemon=True,
    )
    th.start()
    return jsonify({"job_id": uid})


@app.route("/api/video-status/<job_id>")
def api_video_status(job_id: str):
    job = _VIDEO_JOBS.get(job_id)
    if not job:
        return jsonify({"error": "Job tidak ditemukan."}), 404
    return jsonify(job)


@app.route("/eval-assets/<path:filename>")
def eval_assets(filename: str):
    return send_from_directory(str(EVAL_DIR), filename)


@app.route("/outputs/<path:filename>")
def serve_output(filename: str):
    return send_from_directory(str(OUTPUT_DIR), filename)


def pick_free_port(candidates=(8000, 8080, 8888, 3000, 5050, 0)) -> int:
    import socket
    env_port = os.environ.get("PORT")
    if env_port and env_port.isdigit():
        return int(env_port)
    for port in candidates:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return s.getsockname()[1]
            except OSError:
                continue
    return 8000


if __name__ == "__main__":
    port = pick_free_port()
    print(f"\n  WorkoutAI Landing Page siap!")
    print(f"  Device : {DEVICE_NAME} (CUDA={torch.cuda.is_available()})")
    print(f"  Models : {list_models()}")
    print(f"  Buka   : http://127.0.0.1:{port}\n")
    app.run(host="127.0.0.1", port=port, debug=False, threaded=True)
