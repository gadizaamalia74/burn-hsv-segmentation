"""Melatih model perkiraan derajat luka bakar.

Struktur dataset yang diharapkan (nama folder = nama kelas):

    data/train_crop/        (atau data/train)
        derajat1/  *.jpg
        derajat2/  *.jpg
        derajat3/  *.jpg

Jalankan:
    python train_model.py --data data/train_crop

Pembagian data latih/uji dilakukan per FOTO ASAL (bagian nama file sebelum "__"),
sehingga potongan dari foto yang sama tidak terpisah ke data latih dan data uji.
"""
import argparse
from pathlib import Path

import cv2
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score

import burnlib as bl

EXT = {".jpg", ".jpeg", ".png"}


def read_image(path):
    # np.fromfile aman untuk path Windows yang mengandung spasi/karakter khusus
    data = np.fromfile(str(path), np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/train_crop")
    ap.add_argument("--out", default="models/burn_model.joblib")
    args = ap.parse_args()

    root = Path(args.data)
    classes = sorted(d.name for d in root.iterdir() if d.is_dir())
    if len(classes) < 2:
        raise SystemExit(f"Butuh minimal 2 subfolder kelas di {root}, ditemukan: {classes}")

    X, y, groups, skipped, crop_mode = [], [], [], 0, False
    for ci, cname in enumerate(classes):
        files = [f for f in sorted((root / cname).iterdir()) if f.suffix.lower() in EXT]
        ok = 0
        for f in files:
            img = read_image(f)
            if img is None:
                skipped += 1
                continue
            if "__" in f.stem:
                crop_mode = True
            img, hsv = bl.preprocess(img)
            skin, mask, _ = bl.segment(hsv, bl.DEFAULT_PARAMS)
            feat = bl.extract_features(img, hsv, skin, mask)
            X.append(feat)
            y.append(ci)
            groups.append(f.stem.split("__")[0])   # foto asal
            ok += 1
        print(f"{cname}: {ok}/{len(files)} gambar dipakai")

    X, y, groups = np.array(X), np.array(y), np.array(groups)
    print(f"\nTotal dipakai: {len(y)} | foto asal unik: {len(set(groups))} | dilewati (rusak): {skipped}")
    print(f"Mode potongan area luka: {'ya' if crop_mode else 'tidak (gambar utuh)'}")

    per_class_groups = [len(set(groups[y == c])) for c in range(len(classes))]
    n_splits = min(5, min(per_class_groups))
    if n_splits < 2:
        raise SystemExit(f"Tiap kelas butuh minimal 2 foto asal. Jumlah per kelas: {per_class_groups}")

    # Satu lipatan dipakai sebagai data uji (~20%), pembagian per foto asal
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
    tr, te = next(iter(sgkf.split(X, y, groups)))
    X_tr, X_te, y_tr, y_te, g_tr = X[tr], X[te], y[tr], y[te], groups[tr]

    clf = RandomForestClassifier(
        n_estimators=300, class_weight="balanced", random_state=42, n_jobs=-1)

    n_cv = max(2, min(5, min(len(set(g_tr[y_tr == c])) for c in range(len(classes)))))
    cv_split = StratifiedGroupKFold(n_splits=n_cv, shuffle=True, random_state=42)
    cv = cross_val_score(clf, X_tr, y_tr, groups=g_tr, cv=cv_split)
    print(f"Cross-validation (data latih, per foto asal): {cv.mean():.3f} +/- {cv.std():.3f}")

    clf.fit(X_tr, y_tr)
    pred = clf.predict(X_te)
    acc = float((pred == y_te).mean())
    print(f"\nData latih: {len(y_tr)} | data uji: {len(y_te)}")
    print(f"Akurasi pada data uji: {acc:.3f}\n")
    print(classification_report(y_te, pred, target_names=classes, zero_division=0))
    print("Confusion matrix (baris = asli, kolom = prediksi):")
    print(confusion_matrix(y_te, pred))

    print("\nFitur paling berpengaruh:")
    order = np.argsort(clf.feature_importances_)[::-1][:5]
    for i in order:
        print(f"  {bl.FEATURE_NAMES[i]}: {clf.feature_importances_[i]:.3f}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "model": clf,
        "classes": classes,
        "features": bl.FEATURE_NAMES,
        "params": bl.DEFAULT_PARAMS,
        "crop_mode": crop_mode,
        "metrics": {"accuracy": acc, "n_train": int(len(y_tr)), "n_test": int(len(y_te))},
    }, out)
    print(f"\nModel disimpan ke {out}")


if __name__ == "__main__":
    main()