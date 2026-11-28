"""Prediksi warna memakai model SVM asli (models/svm_color_model.joblib).

Alur sama dengan saat training:
    piksel RGB -> K-Means 3 cluster (urut dari yang terbesar) -> 9 fitur
    -> MinMaxScaler -> SVM -> nama warna
"""
from pathlib import Path

import joblib
import numpy as np

from utils.feature_extraction import extract_dominant_colors
from utils.info import muat_metadata, terjemah_kelas

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "svm_color_model.joblib"

N_CLUSTER = 3
# K-Means dijalankan tiap frame kamera, jadi piksel dibatasi supaya cepat.
# Set ke None bila ingin 100% sama dengan training (lebih lambat).
MAX_PIKSEL = 8000

_cache = {}


def _muat_model():
    """Muat model sekali saja. Return (model, scaler atau None)."""
    if "model" in _cache:
        return _cache["model"], _cache["scaler"]

    obj = joblib.load(MODEL_PATH)
    model, scaler = None, None

    if isinstance(obj, dict):
        kandidat = list(obj.values())
    elif isinstance(obj, (tuple, list)):
        kandidat = list(obj)
    else:
        kandidat = [obj]

    for x in kandidat:
        if hasattr(x, "predict"):
            model = x
        elif hasattr(x, "transform"):
            scaler = x

    if model is None:
        raise RuntimeError(
            "File svm_color_model.joblib tidak berisi model dengan fungsi predict(). "
            f"Isi file: {type(obj).__name__}"
        )

    # Pipeline sudah memuat scaler di dalamnya
    if scaler is None and not hasattr(model, "steps"):
        raise RuntimeError(
            "Scaler (MinMaxScaler) tidak ditemukan. Model dilatih dengan fitur ter-scale, "
            "jadi scaler harus ikut disimpan: simpan Pipeline(scaler, svm) atau "
            "joblib.dump({'model': svm, 'scaler': scaler}, ...) lalu jalankan ulang."
        )

    _cache["model"], _cache["scaler"] = model, scaler
    return model, scaler


def _nama_label(label, kelas_meta):
    """Label dari model -> nama Indonesia. Mendukung label teks maupun angka."""
    if isinstance(label, (int, np.integer)):
        return kelas_meta[int(label)] if 0 <= int(label) < len(kelas_meta) else str(label)
    return terjemah_kelas(label)


def _confidence(model, X, idx):
    """Prob. SVM bila ada (probability=True); jika tidak, skor dari decision_function."""
    try:
        proba = model.predict_proba(X)[0]
        return float(np.max(proba))
    except Exception:
        pass
    try:
        skor = np.atleast_1d(model.decision_function(X)[0]).astype(float)
        if skor.size == 1:  # biner
            return float(1 / (1 + np.exp(-abs(skor[0]))))
        e = np.exp(skor - skor.max())
        return float(e.max() / e.sum())
    except Exception:
        return 0.0


def predict_color(image_rgb: np.ndarray) -> dict:
    """Input: piksel RGB bentuk (H, W, 3) atau (N, 1, 3).
    Output: {"label", "rgb" (warna dominan), "confidence"}."""
    model, scaler = _muat_model()

    px = np.asarray(image_rgb, dtype=np.uint8).reshape(-1, 3)
    if MAX_PIKSEL and len(px) > MAX_PIKSEL:
        idx = np.random.RandomState(0).choice(len(px), MAX_PIKSEL, replace=False)
        px = px[idx]

    fitur = extract_dominant_colors(px, k=N_CLUSTER)

    # Gambar yang warnanya hampir seragam bisa menghasilkan < 3 cluster:
    # lengkapi dengan warna dominan pertama supaya tetap 9 fitur.
    warna = np.asarray(fitur).reshape(-1, 3)
    if len(warna) < N_CLUSTER:
        tambahan = np.repeat(warna[:1], N_CLUSTER - len(warna), axis=0)
        warna = np.vstack([warna, tambahan])
    fitur = warna.flatten().astype(float)

    X = fitur.reshape(1, -1)
    if scaler is not None:
        X = scaler.transform(X)

    pred = model.predict(X)[0]
    kelas_meta = (muat_metadata() or {}).get("kelas", [])

    return {
        "label": _nama_label(pred, kelas_meta),
        "rgb": tuple(int(v) for v in np.clip(warna[0], 0, 255)),
        "confidence": _confidence(model, X, pred),
    }