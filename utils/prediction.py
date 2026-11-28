"""Prediksi warna memakai model SVM terkalibrasi (models/svm_color_model.joblib).

Alur identik dengan pipeline training (train_pipeline.py):
    piksel objek RGB (dari GrabCut / ROI kamera)
    -> extract_color_features (74 fitur RGB + HSV siklik + CIE LAB + bobot + statistik + histogram)
    -> Pipeline(StandardScaler -> SVC RBF terkalibrasi)
    -> label warna Indonesia, RGB dominan, dan probabilitas keyakinan
"""
from pathlib import Path

import joblib
import numpy as np

from utils.feature_extraction import (
    DEFAULT_MAX_PIXELS,
    extract_color_features,
    extract_dominant_colors,
)
from utils.info import muat_metadata, terjemah_kelas

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "svm_color_model.joblib"

N_CLUSTER = 3
MAX_PIKSEL = DEFAULT_MAX_PIXELS

_cache = {}


def reset_cache():
    """Hapus cache model (berguna saat reload model setelah training ulang)."""
    _cache.clear()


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

    # Pipeline atau CalibratedClassifierCV(Pipeline) sudah memuat scaler di dalamnya
    has_internal_pipeline = hasattr(model, "steps") or hasattr(
        model, "calibrated_classifiers_"
    )
    if scaler is None and not has_internal_pipeline:
        raise RuntimeError(
            "Scaler tidak ditemukan. Model dilatih dengan fitur ter-scale, "
            "jadi scaler harus ikut disimpan dalam Pipeline."
        )

    _cache["model"], _cache["scaler"] = model, scaler
    return model, scaler


def _nama_label(label, kelas_meta):
    """Label dari model -> nama Indonesia. Mendukung label teks maupun angka."""
    if isinstance(label, (int, np.integer)):
        return kelas_meta[int(label)] if 0 <= int(label) < len(kelas_meta) else str(label)
    return terjemah_kelas(label)


def _confidence(model, X):
    """Probabilitas terkalibrasi SVM (probability=True); fallback defensif jika tidak ada."""
    try:
        proba = model.predict_proba(X)[0]
        return float(np.max(proba))
    except Exception:
        pass
    try:
        skor = np.atleast_1d(model.decision_function(X)[0]).astype(float)
        if skor.size == 1:
            return float(1 / (1 + np.exp(-abs(skor[0]))))
        e = np.exp(skor - skor.max())
        return float(e.max() / e.sum())
    except Exception:
        return 0.0


def predict_color(image_rgb: np.ndarray) -> dict:
    """Input: piksel objek RGB bentuk (H, W, 3) atau (N, 1, 3).
    Output: {"label", "rgb" (warna dominan objek), "confidence"}."""
    model, scaler = _muat_model()
    expected_dim = getattr(model, "n_features_in_", None)

    if expected_dim == 9:
        # Kompatibilitas mundur apabila model lama 9 fitur masih dimuat
        fitur = extract_dominant_colors(image_rgb, k=N_CLUSTER).astype(float)
        warna = fitur.reshape(-1, 3)
        dom_rgb = tuple(int(v) for v in np.clip(warna[0], 0, 255))
    else:
        fitur, dom_rgb = extract_color_features(
            image_rgb, k=N_CLUSTER, max_pixels=MAX_PIKSEL
        )

    X = fitur.reshape(1, -1)
    if scaler is not None:
        X = scaler.transform(X)

    pred = model.predict(X)[0]
    kelas_meta = (muat_metadata() or {}).get("kelas", [])

    return {
        "label": _nama_label(pred, kelas_meta),
        "rgb": dom_rgb,
        "confidence": _confidence(model, X),
    }
