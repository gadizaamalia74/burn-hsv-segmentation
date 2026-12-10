import re
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st

import burnlib as bl

MODEL_PATH = Path(__file__).parent / "models" / "burn_model.joblib"

st.set_page_config(page_title="Analisis Luka Bakar", layout="wide")
st.title("Segmentasi, Luas, dan Panduan Penanganan Luka Bakar")
st.warning(
    "Alat bantu belajar/penelitian, BUKAN alat diagnosis. "
    "Untuk tindakan lebih lanjut, hubungi tenaga medis atau layanan darurat (112/119)."
)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None


def degree_of(name):
    m = re.search(r"[123]", str(name))
    return int(m.group()) if m else None


bundle = load_model()

# ---------------- Sidebar ----------------
d = bl.DEFAULT_PARAMS
st.sidebar.header("Parameter segmentasi (tampilan)")
p = {
    "h_red_hi": st.sidebar.slider("Hue merah (bawah, 0-H)", 0, 30, d["h_red_hi"]),
    "h_red_lo": st.sidebar.slider("Hue merah (atas, H-179)", 150, 179, d["h_red_lo"]),
    "s_min": st.sidebar.slider("Saturation minimum", 0, 255, d["s_min"]),
    "v_min": st.sidebar.slider("Value minimum", 0, 255, d["v_min"]),
    "use_dark": st.sidebar.checkbox("Sertakan area gelap/gosong", d["use_dark"]),
    "v_dark": st.sidebar.slider("Batas Value area gelap", 0, 120, d["v_dark"]),
    "use_skin": st.sidebar.checkbox("Batasi ke area kulit", d["use_skin"]),
    "k_size": st.sidebar.slider("Kernel morfologi", 1, 25, d["k_size"], step=2),
    "min_area": st.sidebar.slider("Area minimum (px)", 0, 5000, d["min_area"]),
}
st.sidebar.header("Skala (opsional)")
use_ref = st.sidebar.checkbox("Ada objek referensi biru", False)
ref_cm = st.sidebar.number_input("Sisi referensi (cm)", 0.5, 20.0, 2.0, step=0.5)

# ---------------- Upload & segmentasi ----------------
file = st.file_uploader("Upload foto luka bakar", type=["jpg", "jpeg", "png"])
if file is None:
    st.info("Upload gambar dulu untuk mulai.")
    st.stop()

img = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)
if img is None:
    st.error("Gambar tidak dapat dibaca.")
    st.stop()

img, hsv = bl.preprocess(img)
skin, mask, cnts = bl.segment(hsv, p)

overlay = img.copy()
cv2.drawContours(overlay, cnts, -1, (0, 255, 0), 2)

burn_px = cv2.countNonZero(mask)
skin_px = cv2.countNonZero(skin)

c1, c2, c3 = st.columns(3)
c1.image(img, caption="Asli", channels="BGR")
c2.image(mask, caption="Mask luka")
c3.image(overlay, caption="Hasil (kontur hijau)", channels="BGR")

m1, m2, m3 = st.columns(3)
m1.metric("Luas luka (px)", f"{burn_px:,}")
m2.metric("% dari area kulit", f"{burn_px / max(skin_px, 1) * 100:.2f}%")
if use_ref:
    ref_px = bl.reference_area_px(hsv)
    if ref_px:
        m3.metric("Luas luka (cm²)", f"{burn_px / (ref_px / ref_cm ** 2):.2f}")
    else:
        m3.metric("Luas luka (cm²)", "-")
        st.warning("Objek referensi biru tidak terdeteksi.")

# ---------------- Machine learning: perkiraan derajat ----------------
st.divider()
st.subheader("Perkiraan derajat luka (machine learning)")
predicted = None

if bundle is None:
    st.info("Model belum ada. Jalankan `python train_model.py --data data/train` terlebih dahulu.")
else:
    # Pakai parameter segmentasi yang SAMA dengan saat training
    ml_img, ml_hsv, cropped = img, hsv, False
    if bundle.get("crop_mode") and cnts:
        # Model dilatih pada potongan area luka, jadi foto juga dipotong ke area luka
        x, y, w, h = cv2.boundingRect(np.vstack(cnts))
        pad = int(0.1 * max(w, h))
        y1, y2 = max(y - pad, 0), min(y + h + pad, img.shape[0])
        x1, x2 = max(x - pad, 0), min(x + w + pad, img.shape[1])
        if (x2 - x1) >= 32 and (y2 - y1) >= 32:
            ml_img, ml_hsv = bl.preprocess(img[y1:y2, x1:x2])
            cropped = True
    skin_m, mask_m, _ = bl.segment(ml_hsv, bundle["params"])
    feat = bl.extract_features(ml_img, ml_hsv, skin_m, mask_m)
    if bundle.get("crop_mode"):
        st.caption("Prediksi dihitung dari area luka yang terdeteksi." if cropped else
                   "Area luka tidak terdeteksi otomatis, prediksi memakai seluruh foto "
                   "(model dilatih pada potongan area luka, jadi hasilnya kurang andal).")
    if feat is None:
        st.warning("Area luka yang terdeteksi terlalu kecil untuk diprediksi.")
    else:
        proba = bundle["model"].predict_proba([feat])[0]
        classes = bundle["classes"]
        best = int(np.argmax(proba))
        conf = float(proba[best])

        if conf >= 0.5:
            predicted = degree_of(classes[best])
            st.success(f"Perkiraan: **{classes[best]}** (peluang {conf * 100:.0f}%)")
        else:
            st.warning("Model hanya sebagai alat perkiraan. Untuk mendapatkan penanganan yang lebih baik "
                       "periksakan ke tenaga kesehatan.")
        st.bar_chart(pd.DataFrame({"peluang": proba}, index=classes))
        acc = bundle["metrics"]["accuracy"]
        st.caption(f"Akurasi model pada data uji: {acc * 100:.1f}%. "
                   "Derajat luka sebenarnya ditentukan dari kedalaman jaringan oleh tenaga medis, "
                   "bukan hanya dari warna di foto.")

# ---------------- Panduan penanganan (teks baku, bukan keluaran model) ----------------
st.divider()
st.subheader("Panduan pertolongan pertama")

st.markdown("**Cek tanda bahaya** (centang bila ada):")
flags = st.multiselect("Tanda bahaya", bl.RED_FLAGS, label_visibility="collapsed")
if flags or predicted == 3:
    st.error("**Segera cari bantuan medis / hubungi 112 atau 119 / ke IGD.** "
             "Lanjutkan pertolongan pertama sambil menunggu bantuan.")

st.markdown("**Langkah umum untuk semua luka bakar:**")
for i, step in enumerate(bl.GUIDE_UMUM, 1):
    st.markdown(f"{i}. {step}")

st.markdown("**Panduan menurut derajat:**")
for k, g in bl.GUIDE_DERAJAT.items():
    with st.expander(g["judul"], expanded=(predicted == k or predicted is None)):
        st.markdown(f"*Ciri:* {g['ciri']}")
        for s in g["langkah"]:
            st.markdown(f"- {s}")
        (st.error if g["darurat"] else st.info)(g["periksa"])

st.caption("Panduan ini ringkasan umum. Rujuk Kemenkes RI, PMI, atau WHO untuk pedoman resmi.")