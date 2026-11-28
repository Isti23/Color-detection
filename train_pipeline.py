"""Pipeline ekstraksi fitur & pelatihan ulang model SVM Color Detection (Tahap 2).

Alur end-to-end 100% identik dengan aplikasi (app.py) dan bebas data leakage:
    load_image_rgb_safe (utils/preprocessing.py)
    -> area_objek_otomatis / GrabCut ROI (utils/roi.py)
    -> extract_color_features 74 fitur RGB+HSV+LAB+bobot+statistik+histogram (utils/feature_extraction.py)
    -> Out-of-Fold Confident Learning (filter noise label ekstrem HANYA pada train)
    -> Augmentasi pencahayaan gamma ringan (dim=1.12, bright=0.90) HANYA pada train bersih
    -> CalibratedClassifierCV(Pipeline(StandardScaler -> SVC RBF), method='temperature',
       cv=StratifiedGroupKFold(5), ensemble=False)

Jalankan:
    python train_pipeline.py
    python train_pipeline.py --reuse-base-features   # gunakan X_*.npy tersimpan bila sudah diekstraksi
"""
import argparse
import json
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from utils.feature_extraction import DEFAULT_MAX_PIXELS, FEATURE_DIM, extract_color_features
from utils.preprocessing import adjust_gamma_rgb, load_image_rgb_safe
from utils.roi import area_objek_otomatis, kotak_tengah

ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "dataset"
EDA_DIR = ROOT / "hasil_EDA"
PREP_DIR = ROOT / "hasil_preprocessing"
MODEL_DIR = ROOT / "models"

BEST_SVM_PARAMS = {
    "kernel": "rbf",
    "C": 10,
    "gamma": 0.005,
    "class_weight": "balanced",
    "random_state": 42,
}

# Augmentasi gamma ringan yang mempertahankan makna label warna (HANYA pada data latih)
AUG_GAMMA_DIM = 1.12
AUG_GAMMA_BRIGHT = 0.90

# Ambang konservatif Out-of-Fold Confident Learning untuk menyaring label noise ekstrem di train
NOISE_P_GIVEN_MAX = 0.05
NOISE_P_PRED_MIN = 0.80


def _worker_train(args):
    cls, fn, need_orig = args
    img_rgb = load_image_rgb_safe(DATASET_DIR / cls / fn)
    px_fg, _ = area_objek_otomatis(img_rgb)
    px_flat = px_fg.reshape(-1, 3)
    f_orig = extract_color_features(px_flat, k=3, max_pixels=DEFAULT_MAX_PIXELS)[0] if need_orig else None
    f_dim = extract_color_features(adjust_gamma_rgb(px_flat, AUG_GAMMA_DIM), k=3, max_pixels=DEFAULT_MAX_PIXELS)[0]
    f_bri = extract_color_features(adjust_gamma_rgb(px_flat, AUG_GAMMA_BRIGHT), k=3, max_pixels=DEFAULT_MAX_PIXELS)[0]
    return f_orig, f_dim, f_bri


def _worker_eval_split(args):
    cls, fn, need_orig = args
    img_rgb = load_image_rgb_safe(DATASET_DIR / cls / fn)
    px_fg, _ = area_objek_otomatis(img_rgb)
    px_flat = px_fg.reshape(-1, 3)
    f_gc = extract_color_features(px_flat, k=3, max_pixels=DEFAULT_MAX_PIXELS)[0] if need_orig else None
    f_dim = extract_color_features(adjust_gamma_rgb(px_flat, 1.25), k=3, max_pixels=DEFAULT_MAX_PIXELS)[0]
    f_bri = extract_color_features(adjust_gamma_rgb(px_flat, 0.82), k=3, max_pixels=DEFAULT_MAX_PIXELS)[0]
    h, w = img_rgb.shape[:2]
    x1, y1, x2, y2 = kotak_tengah(w, h)
    crop = cv2.resize(img_rgb[y1:y2, x1:x2], (160, 120))
    f_cam = extract_color_features(crop, k=3, max_pixels=DEFAULT_MAX_PIXELS)[0]
    return f_gc, f_cam, f_dim, f_bri


def make_base_svm_pipeline():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(**BEST_SVM_PARAMS)),
    ])


def eval_metrics(y_true, y_pred, y_proba=None, classes=None):
    out = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_macro": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "f1_weighted": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "brown_precision": round(float(precision_score(y_true == "brown", y_pred == "brown", zero_division=0)), 4),
        "brown_recall": round(float(recall_score(y_true == "brown", y_pred == "brown", zero_division=0)), 4),
        "brown_f1": round(float(f1_score(y_true == "brown", y_pred == "brown", zero_division=0)), 4),
    }
    if y_proba is not None and classes is not None:
        out["log_loss"] = round(float(log_loss(y_true, y_proba, labels=classes)), 4)
    return out


def main():
    parser = argparse.ArgumentParser(description="Training pipeline Color Detection SVM (Tahap 2)")
    parser.add_argument(
        "--reuse-base-features",
        action="store_true",
        help="Gunakan kembali hasil_preprocessing/X_*.npy yang sudah ada (harus berdimensi 74).",
    )
    args_cli = parser.parse_args()

    t0 = time.time()
    print("=== TAHAP 1: MEMUAT DAFTAR SPLIT CSV (hasil_EDA/) ===")
    df_train = pd.read_csv(EDA_DIR / "train_files.csv")
    df_val = pd.read_csv(EDA_DIR / "validation_files.csv")
    df_test = pd.read_csv(EDA_DIR / "test_files.csv")
    y_train = df_train["label"].to_numpy(dtype=str)
    y_val = df_val["label"].to_numpy(dtype=str)
    y_test = df_test["label"].to_numpy(dtype=str)
    classes = sorted(np.unique(y_train))
    print(f"Train={len(df_train)}, Val={len(df_val)}, Test={len(df_test)}")

    reuse_ok = (
        args_cli.reuse_base_features
        and (PREP_DIR / "X_train.npy").exists()
        and np.load(PREP_DIR / "X_train.npy").shape == (len(df_train), FEATURE_DIM)
    )

    print("\n=== TAHAP 2: EKSTRAKSI FITUR FOREGROUND & AUGMENTASI PENCAHAYAAN (TRAIN ONLY) ===")
    n_workers = min(8, os.cpu_count() or 4)
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        tr_res = list(
            ex.map(
                _worker_train,
                [(r["label"], r["filename"], not reuse_ok) for _, r in df_train.iterrows()],
                chunksize=24,
            )
        )
        va_res = list(
            ex.map(
                _worker_eval_split,
                [(r["label"], r["filename"], not reuse_ok) for _, r in df_val.iterrows()],
                chunksize=16,
            )
        )
        te_res = list(
            ex.map(
                _worker_eval_split,
                [(r["label"], r["filename"], not reuse_ok) for _, r in df_test.iterrows()],
                chunksize=16,
            )
        )

    if reuse_ok:
        X_train = np.load(PREP_DIR / "X_train.npy")
        X_val = np.load(PREP_DIR / "X_val.npy")
        X_test = np.load(PREP_DIR / "X_test.npy")
    else:
        X_train = np.vstack([r[0] for r in tr_res]).astype(np.float64)
        X_val = np.vstack([r[0] for r in va_res]).astype(np.float64)
        X_test = np.vstack([r[0] for r in te_res]).astype(np.float64)
        PREP_DIR.mkdir(exist_ok=True)
        np.save(PREP_DIR / "X_train.npy", X_train)
        np.save(PREP_DIR / "X_val.npy", X_val)
        np.save(PREP_DIR / "X_test.npy", X_test)
        np.save(PREP_DIR / "y_train.npy", y_train)
        np.save(PREP_DIR / "y_val.npy", y_val)
        np.save(PREP_DIR / "y_test.npy", y_test)

    X_train_dim = np.vstack([r[1] for r in tr_res]).astype(np.float64)
    X_train_bri = np.vstack([r[2] for r in tr_res]).astype(np.float64)
    X_val_cam, X_val_dim, X_val_bri = (
        np.vstack([r[1] for r in va_res]),
        np.vstack([r[2] for r in va_res]),
        np.vstack([r[3] for r in va_res]),
    )
    X_test_cam, X_test_dim, X_test_bri = (
        np.vstack([r[1] for r in te_res]),
        np.vstack([r[2] for r in te_res]),
        np.vstack([r[3] for r in te_res]),
    )
    print(f"Ekstraksi selesai dalam {time.time() - t0:.1f} detik.")

    print("\n=== TAHAP 3: OUT-OF-FOLD CONFIDENT LEARNING (FILTER NOISE EKSTREM DI TRAIN SAJA) ===")
    cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_cal = CalibratedClassifierCV(
        estimator=make_base_svm_pipeline(),
        method="sigmoid",
        cv=cv5,
        ensemble=False,
    )
    oof_proba = cross_val_predict(oof_cal, X_train, y_train, cv=cv5, method="predict_proba", n_jobs=1)
    c2i = {c: i for i, c in enumerate(classes)}
    p_given = oof_proba[np.arange(len(y_train)), [c2i[y] for y in y_train]]
    p_max = oof_proba.max(axis=1)
    oof_pred = np.array(classes)[oof_proba.argmax(axis=1)]

    noise_mask = (oof_pred != y_train) & (p_given < NOISE_P_GIVEN_MAX) & (p_max > NOISE_P_PRED_MIN)
    keep_mask = ~noise_mask
    dropped_records = []
    for idx in np.where(noise_mask)[0]:
        rec = {
            "filename": str(df_train.iloc[idx]["filename"]),
            "given_label": str(y_train[idx]),
            "oof_pred": str(oof_pred[idx]),
            "p_given": round(float(p_given[idx]), 4),
            "p_oof": round(float(p_max[idx]), 4),
        }
        dropped_records.append(rec)
    print(f"Sampel noise ekstrem disaring dari TRAIN: {len(dropped_records)}/{len(y_train)} ({len(dropped_records)/len(y_train)*100:.2f}%)")
    for rec in dropped_records:
        print(f"  - {rec['given_label']:7s}/{rec['filename']} -> OOF={rec['oof_pred']} (p_lbl={rec['p_given']}, p_oof={rec['p_oof']})")

    print("\n=== TAHAP 4: PELATIHAN & KALIBRASI BEBAS KEBOCORAN (StratifiedGroupKFold + Temperature) ===")
    orig_ids = np.arange(len(y_train))
    X_fit = np.vstack([X_train[keep_mask], X_train_dim[keep_mask], X_train_bri[keep_mask]])
    y_fit = np.concatenate([y_train[keep_mask], y_train[keep_mask], y_train[keep_mask]])
    groups_fit = np.concatenate([orig_ids[keep_mask], orig_ids[keep_mask], orig_ids[keep_mask]])

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    group_splits = list(sgkf.split(X_fit, y_fit, groups_fit))

    # Evaluasi 5-Fold Group CV pada data latih bersih (mengevaluasi hanya salinan asli tiap fold agar adil)
    cv_f1_orig = []
    for tr_idx, va_idx in group_splits:
        # Evaluasi hanya pada salinan asli (index < keep_mask.sum()) di fold validasi
        va_orig = va_idx[va_idx < int(keep_mask.sum())]
        m_fold = make_base_svm_pipeline()
        m_fold.fit(X_fit[tr_idx], y_fit[tr_idx])
        p_fold = m_fold.predict(X_fit[va_orig])
        cv_f1_orig.append(f1_score(y_fit[va_orig], p_fold, average="macro"))
    cv_f1_orig = np.array(cv_f1_orig)
    print(f"5-Fold Leak-Free Group CV Macro F1 (pada sampel asli): {cv_f1_orig.mean():.4f} +/- {cv_f1_orig.std():.4f}")

    # Kalibrasi akhir dengan Temperature Scaling (bebas FutureWarning sklearn 1.9+)
    final_model = CalibratedClassifierCV(
        estimator=make_base_svm_pipeline(),
        method="temperature",
        cv=group_splits,
        ensemble=False,
    )
    final_model.fit(X_fit, y_fit)
    svm_step = final_model.calibrated_classifiers_[0].estimator.named_steps["svm"]
    n_sv = int(sum(svm_step.n_support_))
    print(f"Training & kalibrasi selesai. N_fit={len(y_fit)}, Support Vectors={n_sv} ({n_sv/len(y_fit)*100:.1f}%).")

    MODEL_DIR.mkdir(exist_ok=True)
    model_path = MODEL_DIR / "svm_color_model.joblib"
    joblib.dump(final_model, model_path)
    print(f"Model disimpan ke {model_path} (scikit-learn {sklearn.__version__}).")

    print("\n=== TAHAP 5: EVALUASI LENGKAP (VAL & TEST - UPLOAD, KAMERA, REDUP, TERANG) ===")
    def _eval(X_s, y_s):
        p = final_model.predict(X_s)
        pr = final_model.predict_proba(X_s)
        return p, eval_metrics(y_s, p, pr, classes)

    p_tr, m_tr = _eval(X_train[keep_mask], y_train[keep_mask])
    p_va_gc, m_va_gc = _eval(X_val, y_val)
    p_va_cam, m_va_cam = _eval(X_val_cam, y_val)
    _, m_va_dim = _eval(X_val_dim, y_val)
    _, m_va_bri = _eval(X_val_bri, y_val)

    p_te_gc, m_te_gc = _eval(X_test, y_test)
    p_te_cam, m_te_cam = _eval(X_test_cam, y_test)
    _, m_te_dim = _eval(X_test_dim, y_test)
    _, m_te_bri = _eval(X_test_bri, y_test)

    print("TRAIN Clean (GrabCut) :", m_tr)
    print("VAL Upload  (GrabCut) :", m_va_gc)
    print("VAL Kamera  (40% crop):", m_va_cam)
    print("VAL Redup   (g=1.25)  :", m_va_dim)
    print("VAL Terang  (g=0.82)  :", m_va_bri)
    print("TEST Upload (GrabCut) :", m_te_gc)
    print("TEST Kamera (40% crop):", m_te_cam)
    print("TEST Redup  (g=1.25)  :", m_te_dim)
    print("TEST Terang (g=0.82)  :", m_te_bri)

    print("\nClassification Report - TEST SET (Upload / GrabCut):")
    print(classification_report(y_test, p_te_gc, digits=4, zero_division=0))

    cm_test = confusion_matrix(y_test, p_te_gc, labels=classes)
    print("Confusion Matrix - TEST SET (Upload / GrabCut):")
    print(pd.DataFrame(cm_test, index=[f"T_{c}" for c in classes], columns=[f"P_{c}" for c in classes]).to_string())

    print("\nDistribusi Prediksi 61 Sampel Uji BROWN:")
    print("  Upload (GrabCut):", dict(Counter(p_te_gc[y_test == "brown"])))
    print("  Kamera (40% crop):", dict(Counter(p_te_cam[y_test == "brown"])))

    per_class_f1_test = {
        c: round(float(f1_score(y_test == c, p_te_gc == c, zero_division=0)), 4)
        for c in classes
    }

    metadata = {
        "model_name": "SVM Color Classifier",
        "model_type": "Support Vector Machine (Calibrated RBF)",
        "model_file": "svm_color_model.joblib",
        "sklearn_version": sklearn.__version__,
        "versi_pipeline": "GrabCut + LAB/HSV/RGB (74 fitur) + Lighting Aug",
        "urutan_kanal": "RGB+HSV+LAB",
        "roi_method": "GrabCut foreground (area_objek_otomatis) / kotak_tengah",
        "classes": classes,
        "feature_extraction": {
            "method": "K-Means LAB + Multi-Space Stats & Hue Histogram",
            "n_clusters": 3,
            "features_per_image": FEATURE_DIM,
            "color_space": "RGB+HSV+LAB",
            "channel_order": ["R", "G", "B", "H(sin/cos)", "S", "V", "L", "a", "b"],
            "max_pixels": DEFAULT_MAX_PIXELS,
        },
        "training_refinements": {
            "oof_noise_filter": {
                "p_given_max": NOISE_P_GIVEN_MAX,
                "p_pred_min": NOISE_P_PRED_MIN,
                "dropped_train_samples": len(dropped_records),
                "dropped_details": dropped_records,
            },
            "lighting_augmentation_train_only": {
                "gamma_dim": AUG_GAMMA_DIM,
                "gamma_bright": AUG_GAMMA_BRIGHT,
                "total_fit_samples": int(len(y_fit)),
            },
            "calibration": "CalibratedClassifierCV(method='temperature', cv=StratifiedGroupKFold(5), ensemble=False)",
        },
        "scaler": "StandardScaler",
        "best_parameters": BEST_SVM_PARAMS,
        "cross_validation": {
            "strategy": "StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)",
            "f1_macro_mean": round(float(cv_f1_orig.mean()), 4),
            "f1_macro_std": round(float(cv_f1_orig.std()), 4),
        },
        "evaluation": m_te_gc,
        "evaluation_camera_test": m_te_cam,
        "evaluation_dim_test": m_te_dim,
        "evaluation_bright_test": m_te_bri,
        "evaluation_validation": m_va_gc,
        "per_class_f1_test": per_class_f1_test,
    }

    meta_path = MODEL_DIR / "metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)
    print(f"\nMetadata disimpan ke {meta_path}.")


if __name__ == "__main__":
    main()
