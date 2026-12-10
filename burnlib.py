"""Fungsi bersama: segmentasi HSV, ekstraksi fitur, dan teks panduan penanganan."""
import cv2
import numpy as np

# Parameter yang dipakai saat training DAN saat prediksi (disimpan ke file model)
DEFAULT_PARAMS = {
    "h_red_hi": 10,    # hue merah ujung bawah (0..h_red_hi)
    "h_red_lo": 165,   # hue merah ujung atas (h_red_lo..179)
    "s_min": 90,
    "v_min": 50,
    "use_dark": False,  # ikutkan area gelap/gosong
    "v_dark": 60,
    "use_skin": True,   # batasi ke area kulit
    "k_size": 7,
    "min_area": 200,
}


def preprocess(img_bgr, width=800):
    """Resize + blur, lalu ubah ke HSV. Mengembalikan (gambar_resize, hsv)."""
    h, w = img_bgr.shape[:2]
    img = cv2.resize(img_bgr, (width, int(width * h / w)))
    blur = cv2.GaussianBlur(img, (5, 5), 0)
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
    return img, hsv


def segment(hsv, p):
    """Mengembalikan (mask_kulit, mask_luka_final, daftar_kontur)."""
    shape = hsv.shape[:2]

    # Mask kulit: hue 0-25 DAN 170-179 (merah kulit bisa ada di ujung hue atas)
    if p["use_skin"]:
        skin = cv2.inRange(hsv, np.array([0, 20, 70]), np.array([25, 255, 255]))
        skin |= cv2.inRange(hsv, np.array([170, 20, 70]), np.array([179, 255, 255]))
    else:
        skin = np.full(shape, 255, np.uint8)

    # Mask merah (dua rentang karena hue melingkar)
    red = cv2.inRange(hsv, np.array([0, p["s_min"], p["v_min"]]),
                      np.array([p["h_red_hi"], 255, 255]))
    red |= cv2.inRange(hsv, np.array([p["h_red_lo"], p["s_min"], p["v_min"]]),
                       np.array([179, 255, 255]))
    mask = cv2.bitwise_and(red, skin)

    # Area gelap/gosong: hanya yang berada di dekat kulit (bukan background gelap)
    if p["use_dark"]:
        dark = cv2.inRange(hsv, np.array([0, 0, 0]), np.array([179, 255, p["v_dark"]]))
        near_skin = cv2.dilate(skin, np.ones((25, 25), np.uint8))
        mask |= cv2.bitwise_and(dark, near_skin)

    # Morfologi
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (p["k_size"], p["k_size"]))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)

    # Kontur + buang yang kecil
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = [c for c in cnts if cv2.contourArea(c) > p["min_area"]]
    final = np.zeros(shape, np.uint8)
    cv2.drawContours(final, cnts, -1, 255, cv2.FILLED)
    return skin, final, cnts


def reference_area_px(hsv):
    """Luas objek referensi biru (piksel), atau None jika tidak terdeteksi."""
    ref = cv2.inRange(hsv, np.array([100, 120, 50]), np.array([130, 255, 255]))
    cnts, _ = cv2.findContours(ref, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    return cv2.contourArea(max(cnts, key=cv2.contourArea))


FEATURE_NAMES = [
    "rasio_luka_terhadap_kulit", "hue_mean", "hue_std",
    "sat_mean", "sat_std", "val_mean", "val_std",
    "frac_pucat_putih", "frac_gelap", "frac_merah_pekat",
    "tekstur_gray_std", "kepadatan_tepi",
    "selisih_sat_vs_kulit_sehat", "selisih_val_vs_kulit_sehat",
    "global_frac_merah_pekat", "global_frac_pucat_putih", "global_frac_gelap",
    "segmentasi_merah_gagal",
]


def extract_features(img_bgr, hsv, skin, mask):
    """Fitur numerik untuk klasifikasi derajat. Selalu mengembalikan vektor fitur.

    Luka derajat 3 sering putih/cokelat/hitam, bukan merah, sehingga segmentasi
    merah bisa gagal. Bila area merah terlalu kecil (<50 px), fitur wilayah dihitung
    dari seluruh gambar dan fitur 'segmentasi_merah_gagal' diset 1. Tiga fitur
    'global_*' selalu dihitung dari seluruh gambar.
    """
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    total = H.size

    # Fitur global (tidak bergantung pada hasil segmentasi)
    red_g = (((H <= 10) | (H >= 165)) & (S > 170) & (V > 50)).sum() / total
    pale_g = ((S < 60) & (V > 150)).sum() / total
    dark_g = (V < 70).sum() / total

    m = mask > 0
    failed = int(m.sum()) < 50
    if failed:
        m = np.ones_like(mask, dtype=bool)

    skin_px = max(int((skin > 0).sum()), 1)

    # Hue digeser 90 supaya merah (sekitar 0/179) tidak terpecah saat dirata-rata
    h = (H[m].astype(np.float32) + 90) % 180
    s = S[m].astype(np.float32)
    v = V[m].astype(np.float32)

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    g = gray[m].astype(np.float32)
    edges = cv2.Canny(gray, 80, 160)

    healthy = (skin > 0) & ~m
    if healthy.sum() > 50:
        s_h, v_h = float(S[healthy].mean()), float(V[healthy].mean())
    else:
        s_h, v_h = float(s.mean()), float(v.mean())

    ratio = 0.0 if failed else float(m.sum()) / skin_px
    feats = [
        ratio, h.mean(), h.std(),
        s.mean(), s.std(), v.mean(), v.std(),
        float(((s < 60) & (v > 150)).mean()),
        float((v < 70).mean()),
        float((s > 170).mean()),
        g.std(), float((edges[m] > 0).mean()),
        s.mean() - s_h, v.mean() - v_h,
        red_g, pale_g, dark_g,
        float(failed),
    ]
    return np.array(feats, dtype=np.float32)


# ---------------------------------------------------------------------------
# Teks panduan pertolongan pertama (statis, bukan hasil model).
# Cocokkan dengan sumber resmi sebelum dipakai di laporan: Kemenkes RI, PMI,
# WHO, atau American Burn Association. Cantumkan sumbernya di daftar pustaka.
# ---------------------------------------------------------------------------
GUIDE_UMUM = [
    "Jauhkan korban dari sumber panas. Untuk luka listrik, pastikan aliran listrik "
    "sudah dimatikan sebelum menyentuh korban. Untuk bahan kimia, bilas dengan air "
    "mengalir dalam jumlah banyak.",
    "Dinginkan area luka dengan air mengalir bersuhu biasa (bukan air es) selama "
    "sekitar 20 menit.",
    "Lepas cincin, gelang, jam, atau pakaian di sekitar luka sebelum bengkak. "
    "Jangan tarik kain yang menempel pada kulit.",
    "Tutup longgar dengan kain bersih non-lengket atau plastik pembungkus makanan "
    "(cling film) yang bersih.",
    "Jangan oleskan es, mentega, minyak, pasta gigi, kecap, atau telur. "
    "Jangan memecahkan lepuh.",
]

GUIDE_DERAJAT = {
    1: {
        "judul": "Derajat 1 (permukaan)",
        "ciri": "Kulit merah, nyeri, kering, tanpa lepuh.",
        "langkah": [
            "Lakukan langkah umum di atas, terutama pendinginan dengan air mengalir.",
            "Setelah dingin, boleh pakai pelembap atau gel lidah buaya yang bersih.",
            "Nyeri dapat dikurangi dengan obat pereda nyeri bebas sesuai aturan pakai.",
            "Pantau beberapa hari. Luka ringan biasanya membaik sendiri.",
        ],
        "periksa": "Periksakan ke tenaga kesehatan bila luka luas, berada di area berisiko "
                   "(wajah, tangan, kaki, sendi, kelamin), makin nyeri, atau muncul tanda infeksi.",
        "darurat": False,
    },
    2: {
        "judul": "Derajat 2 (sebagian lapisan kulit)",
        "ciri": "Ada lepuh, kulit lembap/basah, merah belang, biasanya sangat nyeri.",
        "langkah": [
            "Lakukan langkah umum di atas (dinginkan, lalu tutup longgar).",
            "Jangan memecahkan lepuh karena melindungi dari infeksi.",
            "Ganti penutup luka sesuai anjuran tenaga kesehatan; jaga tetap bersih dan kering.",
        ],
        "periksa": "Sebaiknya diperiksa tenaga kesehatan. Segera periksa bila luka lebih besar "
                   "dari telapak tangan penderita, di wajah/tangan/kaki/sendi/kelamin, "
                   "atau korban anak kecil dan lansia.",
        "darurat": False,
    },
    3: {
        "judul": "Derajat 3 (seluruh lapisan kulit)",
        "ciri": "Kulit tampak putih, cokelat, atau hitam; kering dan kasar seperti kulit; "
                "kadang tidak terasa nyeri karena saraf rusak.",
        "langkah": [
            "Ini keadaan DARURAT: hubungi 112 atau 119, atau segera bawa ke IGD.",
            "Jangan merendam lama luka yang luas di air dingin (risiko kedinginan).",
            "Tutup dengan kain bersih dan kering. Jangan lepas kain yang menempel.",
            "Bila memungkinkan, tinggikan bagian tubuh yang terbakar dan pantau napas serta kesadaran.",
        ],
        "periksa": "Semua luka derajat 3 memerlukan penanganan medis.",
        "darurat": True,
    },
}

RED_FLAGS = [
    "Luka di wajah, leher, tangan, kaki, sendi, atau area kelamin",
    "Luka melingkari lengan, tungkai, atau badan",
    "Luka lebih besar dari telapak tangan penderita",
    "Korban bayi/anak kecil atau lansia",
    "Sesak napas, suara serak, atau jelaga di sekitar hidung/mulut (mungkin terhirup asap)",
    "Penyebab listrik atau bahan kimia",
    "Penderita punya penyakit kronis (mis. diabetes) atau daya tahan tubuh rendah",
    "Luka tampak putih/hitam/kering seperti kulit, atau tidak terasa nyeri",
    "Tanda infeksi (nanah, bau, kemerahan meluas, demam)",
]