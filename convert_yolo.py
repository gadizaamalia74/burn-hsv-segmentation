"""Mengelompokkan dataset format YOLO (imgN.jpg + imgN.txt) ke folder per derajat.

Langkah 1 - periksa isi label dulu (tidak ada file yang disalin):
    python convert_yolo.py --inspect

Langkah 2a - salin gambar utuh (mode lama):
    python convert_yolo.py --map "0:derajat1,1:derajat2,2:derajat3"

Langkah 2b - POTONG area luka sesuai kotak label (disarankan):
    python convert_yolo.py --crop --map "0:derajat1,1:derajat2,2:derajat3"
    -> hasil ke data/train_crop. Tiap kotak menjadi satu gambar sendiri,
       sehingga gambar dengan derajat campuran tidak perlu dilewati.

Mode salin utuh: gambar dengan >1 derajat ditangani lewat --mixed (skip | max).
"""
import argparse
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

EXT = {".jpg", ".jpeg", ".png"}


def read_boxes(txt_path):
    """Daftar (id_kelas, xc, yc, w, h) ternormalisasi. Mendukung format kotak dan poligon."""
    boxes = []
    for line in txt_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            cid = int(float(parts[0]))
            vals = [float(v) for v in parts[1:]]
        except ValueError:
            continue
        if len(vals) == 4:                       # x_center y_center w h
            boxes.append((cid, *vals))
        elif len(vals) >= 6 and len(vals) % 2 == 0:   # poligon: x1 y1 x2 y2 ...
            xs, ys = vals[0::2], vals[1::2]
            x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
            boxes.append((cid, (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0))
    return boxes


def read_image(path):
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)


def write_image(path, img):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if ok:
        buf.tofile(str(path))
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default=None, help="default: data/train (atau data/train_crop jika --crop)")
    ap.add_argument("--map", default="0:derajat1,1:derajat2,2:derajat3",
                    help='pemetaan id kelas -> nama folder, mis. "0:derajat1,1:derajat2,2:derajat3"')
    ap.add_argument("--mixed", choices=["skip", "max"], default="skip")
    ap.add_argument("--crop", action="store_true", help="potong gambar sesuai kotak label")
    ap.add_argument("--pad", type=float, default=0.10, help="margin di sekitar kotak (rasio), default 0.10")
    ap.add_argument("--min-size", type=int, default=32, help="sisi minimum hasil potongan (piksel)")
    ap.add_argument("--inspect", action="store_true", help="hanya tampilkan ringkasan label")
    a = ap.parse_args()

    raw = Path(a.raw)
    out = Path(a.out or ("data/train_crop" if a.crop else "data/train"))
    images = sorted(f for f in raw.iterdir() if f.suffix.lower() in EXT)
    if not images:
        raise SystemExit(f"Tidak ada gambar di {raw}")

    id_count = Counter()      # berapa kali tiap id muncul (jumlah kotak)
    per_image = {}            # gambar -> daftar kotak
    no_label = 0
    for img in images:
        txt = img.with_suffix(".txt")
        boxes = read_boxes(txt) if txt.exists() else []
        if not boxes:
            no_label += 1
            continue
        id_count.update(b[0] for b in boxes)
        per_image[img] = boxes

    multi = sum(1 for bs in per_image.values() if len({b[0] for b in bs}) > 1)
    print(f"Gambar: {len(images)} | berlabel: {len(per_image)} | tanpa label/kosong: {no_label}")
    print(f"Jumlah kotak per id kelas: {dict(sorted(id_count.items()))}")
    print(f"Gambar dengan >1 id kelas berbeda: {multi}")

    if a.inspect:
        print("\nContoh isi label (5 pertama):")
        for img in list(per_image)[:5]:
            print(f"  {img.name}: {img.with_suffix('.txt').read_text().strip().splitlines()[:2]}")
        print("\nCek arti angka kelas: lihat file classes.txt / data.yaml / halaman dataset di Kaggle,")
        print("atau buka beberapa gambar dan cocokkan dengan angka di file .txt-nya.")
        return

    mapping = {}
    for pair in a.map.split(","):
        k, v = pair.split(":")
        mapping[int(k)] = v.strip()
    unknown = sorted(set(id_count) - set(mapping))
    if unknown:
        print(f"PERINGATAN: id kelas {unknown} tidak ada di --map; kotak/gambar tersebut dilewati.")

    for name in mapping.values():
        (out / name).mkdir(parents=True, exist_ok=True)

    copied = Counter()

    if a.crop:
        too_small = skipped_unknown = unreadable = 0
        for img_path, boxes in per_image.items():
            img = read_image(img_path)
            if img is None:
                unreadable += 1
                continue
            H, W = img.shape[:2]
            for i, (cid, xc, yc, w, h) in enumerate(boxes):
                if cid not in mapping:
                    skipped_unknown += 1
                    continue
                bw, bh = w * W, h * H
                x1 = int(xc * W - bw / 2 - a.pad * bw)
                x2 = int(xc * W + bw / 2 + a.pad * bw)
                y1 = int(yc * H - bh / 2 - a.pad * bh)
                y2 = int(yc * H + bh / 2 + a.pad * bh)
                x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, W), min(y2, H)
                if (x2 - x1) < a.min_size or (y2 - y1) < a.min_size:
                    too_small += 1
                    continue
                # nama: <foto_asal>__<nomor kotak>.jpg (train_model memakai bagian sebelum "__" sebagai grup)
                dest = out / mapping[cid] / f"{img_path.stem}__{i}.jpg"
                if write_image(dest, img[y1:y2, x1:x2]):
                    copied[mapping[cid]] += 1
        print("\nHasil pemotongan (1 kotak = 1 gambar):")
        for name in mapping.values():
            print(f"  {name}: {copied[name]} gambar")
        print(f"Dilewati: terlalu kecil {too_small} | id tak dikenal {skipped_unknown} | gambar rusak {unreadable}")
    else:
        skipped_mixed = skipped_unknown = 0
        for img, boxes in per_image.items():
            ids = {b[0] for b in boxes}
            if ids - set(mapping):
                skipped_unknown += 1
                continue
            if len(ids) > 1:
                if a.mixed == "skip":
                    skipped_mixed += 1
                    continue
                chosen = max(ids)   # id terbesar = derajat tertinggi (jika urutan 0,1,2 = derajat 1,2,3)
            else:
                chosen = next(iter(ids))
            shutil.copy2(img, out / mapping[chosen] / img.name)
            copied[mapping[chosen]] += 1
        print("\nHasil penyalinan:")
        for name in mapping.values():
            print(f"  {name}: {copied[name]} gambar")
        print(f"Dilewati (campuran derajat): {skipped_mixed} | dilewati (id tak dikenal): {skipped_unknown}")

    print(f"Tersimpan di: {out}")


if __name__ == "__main__":
    main()