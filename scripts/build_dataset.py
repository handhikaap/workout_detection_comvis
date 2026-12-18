"""
Gabungkan dataset PRIMER + SEKUNDER (+ background) menjadi satu dataset YOLO.

Aturan:
  - Data PRIMER (rekaman sendiri)  -> SELURUHNYA masuk TRAIN
  - Data SEKUNDER (Roboflow/Kaggle) -> dibagi train/val/test sesuai config/settings.yaml
  - Background (gambar tanpa push-up/squat) -> dibagi train/val/test (tanpa label)
  - Nama kelas sekunder dipetakan ke 'pushup'/'squat' lewat class_mapping
  - Gambar duplikat (identik) antar split dihapus dari train (cegah data leakage)

Struktur input:
  data/sources/primer/<export_roboflow>/data.yaml (+ train/valid/test/images,labels)
  data/sources/sekunder/<nama_dataset>/data.yaml  (bisa lebih dari satu dataset)
  data/sources/background/*.jpg                   (opsional)

Contoh:
  python scripts/build_dataset.py                 -> data/datasets/final
  python scripts/build_dataset.py --no-primer     -> data/datasets/final_noprimer (skenario 3)
"""
import argparse
import csv
import hashlib
import json
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from common import (DATASETS_DIR, IMG_EXTS, RESULTS_DIR, SOURCES_DIR,
                    load_settings, parse_angle)

SPLIT_ALIASES = {"train": "train", "valid": "val", "val": "val", "test": "test"}
SPLITS = ["train", "val", "test"]


# ---------------------------------------------------------------- baca dataset
def read_names(yaml_path: Path) -> dict[int, str]:
    with open(yaml_path, "r", encoding="utf-8") as f:
        names = yaml.safe_load(f).get("names", [])
    if isinstance(names, dict):
        return {int(k): str(v) for k, v in names.items()}
    return {i: str(n) for i, n in enumerate(names)}


def collect_pairs(ds_dir: Path):
    """Cari semua (gambar, label, split_asli) dalam export format YOLO."""
    pairs = []
    for img in sorted(ds_dir.rglob("*")):
        if img.suffix.lower() not in IMG_EXTS:
            continue
        parts = list(img.relative_to(ds_dir).parts)
        if "images" not in parts:
            continue
        i = len(parts) - 1 - parts[::-1].index("images")
        lbl = ds_dir.joinpath(*parts[:i], "labels", *parts[i + 1:]).with_suffix(".txt")
        split = next((SPLIT_ALIASES[p.lower()] for p in parts if p.lower() in SPLIT_ALIASES), None)
        pairs.append((img, lbl, split))
    return pairs


def remap_labels(lbl: Path, names: dict, mapping: dict, cls_index: dict):
    """Ubah label ke kelas target. Polygon (segmentasi) dikonversi ke bbox."""
    if not lbl.exists():
        return [], 0
    out, dropped = [], 0
    for line in lbl.read_text(encoding="utf-8").splitlines():
        v = line.split()
        if len(v) < 5:
            continue
        name = names.get(int(float(v[0])), "").strip().lower()
        target = mapping.get(name)
        if target is None:
            dropped += 1
            continue
        c = [float(x) for x in v[1:]]
        if len(c) == 4:
            x, y, w, h = c
        else:  # polygon -> bounding box
            xs, ys = c[0::2], c[1::2]
            x, y = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
            w, h = max(xs) - min(xs), max(ys) - min(ys)
        out.append(f"{cls_index[target]} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")
    return out, dropped


def find_datasets(base: Path):
    return sorted({p.parent for p in base.rglob("data.yaml")}) if base.exists() else []


def safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_\-]", "_", s)


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Build dataset gabungan primer + sekunder")
    ap.add_argument("--name", default=None, help="nama folder output (default: final / final_noprimer)")
    ap.add_argument("--no-primer", action="store_true", help="tanpa data primer (skenario 3)")
    ap.add_argument("--keep-source-split", action="store_true",
                    help="pakai split asli dari Roboflow/Kaggle, bukan split ulang")
    ap.add_argument("--keep-dropped", action="store_true",
                    help="gambar yang semua labelnya terbuang tetap dipakai sebagai background")
    args = ap.parse_args()

    cfg = load_settings()
    classes = cfg["classes"]
    cls_index = {c: i for i, c in enumerate(classes)}
    mapping = {k.strip().lower(): v for k, v in cfg["class_mapping"].items()}
    ratios = cfg["split"]
    rng = random.Random(cfg.get("seed", 42))
    name = args.name or ("final_noprimer" if args.no_primer else "final")
    out_dir = DATASETS_DIR / name

    records = []  # dict(img, lines, source, dataset, split, angle)
    unknown_names = Counter()

    def ratio_split(items):
        items = sorted(items, key=lambda r: str(r["img"]))
        rng.shuffle(items)
        n = len(items)
        n_tr, n_va = round(n * ratios["train"]), round(n * ratios["val"])
        for k, r in enumerate(items):
            r["split"] = "train" if k < n_tr else "val" if k < n_tr + n_va else "test"
        return items

    def load_yolo_dataset(ds_dir: Path, source: str):
        names = read_names(ds_dir / "data.yaml")
        for n in names.values():
            if n.strip().lower() not in mapping:
                unknown_names[f"{ds_dir.name}: {n}"] += 1
        items, skipped = [], 0
        for img, lbl, split in collect_pairs(ds_dir):
            lines, dropped = remap_labels(lbl, names, mapping, cls_index)
            if not lines and dropped and not args.keep_dropped:
                skipped += 1
                continue
            items.append(dict(img=img, lines=lines, source=source, dataset=ds_dir.name,
                              orig_split=split, angle=parse_angle(img.stem, cfg["angles"])
                              if source == "primer" else "-"))
        print(f"  [{source}] {ds_dir.name}: {len(items)} gambar"
              + (f" ({skipped} dilewati karena kelasnya tidak dipakai)" if skipped else ""))
        return items

    print("Membaca sumber data...")
    # PRIMER -> train semua
    if not args.no_primer:
        for ds in find_datasets(SOURCES_DIR / "primer"):
            for r in load_yolo_dataset(ds, "primer"):
                r["split"] = "train"
                records.append(r)

    # SEKUNDER -> split (dengan batas max_per_dataset agar seimbang)
    max_per_ds = cfg.get("max_per_dataset")
    for ds in find_datasets(SOURCES_DIR / "sekunder"):
        items = load_yolo_dataset(ds, "sekunder")
        if max_per_ds and len(items) > max_per_ds:
            rng.shuffle(items)
            items = items[:max_per_ds]
            print(f"  [Seimbangkan] {ds.name} dibatasi menjadi {max_per_ds} gambar")
        if args.keep_source_split:
            for r in items:
                r["split"] = r["orig_split"] or "train"
            records += items
        else:
            records += ratio_split(items)

    # BACKGROUND -> split
    bg_dir = SOURCES_DIR / "background"
    if bg_dir.exists():
        bg = [dict(img=p, lines=[], source="background", dataset="background",
                   orig_split=None, angle="-")
              for p in bg_dir.rglob("*") if p.suffix.lower() in IMG_EXTS]
        if bg:
            print(f"  [background] {len(bg)} gambar")
            records += ratio_split(bg)

    if unknown_names:
        print("\n[!] Nama kelas berikut TIDAK ada di class_mapping (labelnya dibuang):")
        for k in unknown_names:
            print(f"     - {k}")
        print("    Tambahkan ke config/settings.yaml kalau ternyata itu push-up/squat.\n")

    if not records:
        print("Tidak ada data. Isi dulu folder data/sources/ (lihat README).")
        return

    # ----------------------------------------------- hapus duplikat (leakage)
    priority = {"test": 0, "val": 1, "train": 2}
    seen, kept, removed = {}, [], Counter()
    for r in sorted(records, key=lambda r: priority[r["split"]]):
        h = md5(r["img"])
        if h in seen:
            removed[f"{r['split']} (duplikat dari {seen[h]})"] += 1
            continue
        seen[h] = r["split"]
        kept.append(r)
    records = kept
    if removed:
        print("[i] Duplikat dihapus:", dict(removed))

    # ------------------------------------------------------------ tulis output
    if out_dir.exists():
        shutil.rmtree(out_dir)
    for s in SPLITS:
        (out_dir / "images" / s).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / s).mkdir(parents=True, exist_ok=True)

    used = set()
    manifest = []
    for r in records:
        prefix = {"primer": "primer", "background": "bg"}.get(r["source"], f"sek-{safe(r['dataset'])}")
        base = f"{prefix}__{safe(r['img'].stem)}"
        fname, k = base, 1
        while fname in used:
            fname, k = f"{base}_{k}", k + 1
        used.add(fname)

        shutil.copy2(r["img"], out_dir / "images" / r["split"] / f"{fname}{r['img'].suffix.lower()}")
        (out_dir / "labels" / r["split"] / f"{fname}.txt").write_text(
            "\n".join(r["lines"]) + ("\n" if r["lines"] else ""), encoding="utf-8")

        counts = Counter(int(l.split()[0]) for l in r["lines"])
        manifest.append(dict(file=fname, split=r["split"], source=r["source"],
                             dataset=r["dataset"], angle=r["angle"],
                             **{f"n_{c}": counts.get(i, 0) for i, c in enumerate(classes)}))

    with open(out_dir / "data.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump({"path": out_dir.as_posix(), "train": "images/train",
                        "val": "images/val", "test": "images/test",
                        "names": {i: c for i, c in enumerate(classes)}},
                       f, sort_keys=False, allow_unicode=True)

    with open(out_dir / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest[0].keys()))
        w.writeheader()
        w.writerows(manifest)

    # ------------------------------------------------------------- statistik
    stats = {"name": name, "classes": classes, "per_split": {}, "per_source": {}, "per_angle": {}}
    for s in SPLITS:
        rows = [m for m in manifest if m["split"] == s]
        stats["per_split"][s] = {
            "images": len(rows),
            "background": sum(1 for m in rows if all(m[f"n_{c}"] == 0 for c in classes)),
            **{c: sum(m[f"n_{c}"] for m in rows) for c in classes},
        }
    for key, field in (("per_source", "source"), ("per_angle", "angle")):
        groups = defaultdict(list)
        for m in manifest:
            if field == "angle" and m["source"] != "primer":
                continue
            groups[m[field]].append(m)
        stats[key] = {g: {"images": len(rows), **{c: sum(m[f"n_{c}"] for m in rows) for c in classes}}
                      for g, rows in groups.items()}

    RESULTS_DIR.mkdir(exist_ok=True)
    with open(RESULTS_DIR / f"dataset_stats_{name}.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print(f"\nDataset '{name}' selesai -> {out_dir}")
    print(f"{'split':<8}{'gambar':>8}{'bg':>6}" + "".join(f"{c:>9}" for c in classes))
    for s, v in stats["per_split"].items():
        print(f"{s:<8}{v['images']:>8}{v['background']:>6}" + "".join(f"{v[c]:>9}" for c in classes))
    if stats["per_angle"]:
        print("\nData primer per sudut:", {a: v["images"] for a, v in stats["per_angle"].items()})
    for s in ("val", "test"):
        if stats["per_split"][s]["images"] == 0:
            print(f"[!] Split '{s}' kosong! Tambahkan dataset sekunder.")


if __name__ == "__main__":
    main()
