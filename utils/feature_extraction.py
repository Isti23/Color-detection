"""Ekstraksi fitur warna dari piksel objek (foreground/ROI) dalam format RGB.

Digunakan secara identik oleh pipeline training (train_pipeline.py) dan
inference aplikasi (utils/prediction.py) agar tidak terjadi training-serving skew.
"""
from typing import Tuple

import cv2
import numpy as np
from sklearn.cluster import KMeans

FEATURE_DIM = 74
DEFAULT_MAX_PIXELS = 4000
RANDOM_STATE = 42


def _subsample_pixels(pixels_rgb: np.ndarray, max_pixels: int = DEFAULT_MAX_PIXELS) -> np.ndarray:
    """Ratakankan piksel menjadi (N, 3) uint8 dan subsample secara deterministik."""
    px = np.asarray(pixels_rgb, dtype=np.uint8).reshape(-1, 3)
    if max_pixels and len(px) > max_pixels:
        idx = np.random.RandomState(RANDOM_STATE).choice(len(px), max_pixels, replace=False)
        px = px[idx]
    return px


def extract_dominant_colors(image_rgb: np.ndarray, k: int = 3) -> np.ndarray:
    """Ekstraksi k warna dominan RGB dengan K-Means, urut dari cluster terbesar.

    Dipertahankan untuk kompatibilitas mundur dan visualisasi warna dominan.
    Aman untuk gambar berwarna seragam (jumlah warna unik < k).
    """
    pixels = _subsample_pixels(image_rgb, max_pixels=DEFAULT_MAX_PIXELS)
    if len(pixels) == 0:
        return np.zeros(k * 3, dtype=int)

    unique_px = np.unique(pixels, axis=0)
    k_eff = min(k, len(unique_px))
    if k_eff == 1:
        sorted_colors = np.tile(unique_px[0], (k, 1))
    else:
        kmeans = KMeans(n_clusters=k_eff, n_init=5, random_state=RANDOM_STATE)
        kmeans.fit(pixels)
        colors = kmeans.cluster_centers_
        _, counts = np.unique(kmeans.labels_, return_counts=True)
        dominant_indices = np.argsort(-counts)
        sorted_colors = colors[dominant_indices]
        if k_eff < k:
            pad = np.repeat(sorted_colors[:1], k - k_eff, axis=0)
            sorted_colors = np.vstack([sorted_colors, pad])

    sorted_colors = np.clip(np.round(sorted_colors), 0, 255).astype(int)
    return sorted_colors.flatten()


def extract_color_features(
    pixels_rgb: np.ndarray,
    k: int = 3,
    max_pixels: int = DEFAULT_MAX_PIXELS,
) -> Tuple[np.ndarray, Tuple[int, int, int]]:
    """Ekstraksi 74 fitur warna multi-ruang (RGB + HSV siklik + CIE LAB + bobot + statistik + histogram).

    Input:
        pixels_rgb: array piksel objek (foreground/ROI) berbentuk (H, W, 3) atau (N, 1, 3) atau (N, 3) RGB uint8.
    Return:
        (features_74: np.ndarray float64 berbentuk (74,), dominant_rgb: tuple(R, G, B) int)
    """
    px = _subsample_pixels(pixels_rgb, max_pixels=max_pixels)
    if len(px) == 0:
        return np.zeros(FEATURE_DIM, dtype=np.float64), (0, 0, 0)

    px_img = px.reshape(-1, 1, 3)
    hsv = cv2.cvtColor(px_img, cv2.COLOR_RGB2HSV).reshape(-1, 3).astype(np.float64)
    lab = cv2.cvtColor(px_img, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float64)
    rgb_f = px.astype(np.float64) / 255.0

    # Normalisasi HSV (Hue dikodekan secara polar/siklik dikali S agar bebas noise pada warna akromatik)
    h_rad = hsv[:, 0] * (2.0 * np.pi / 180.0)
    s_n = hsv[:, 1] / 255.0
    v_n = hsv[:, 2] / 255.0
    s_cos = s_n * np.cos(h_rad)
    s_sin = s_n * np.sin(h_rad)

    # Normalisasi CIE LAB
    l_n = lab[:, 0] / 255.0
    a_n = (lab[:, 1] - 128.0) / 128.0
    b_n = (lab[:, 2] - 128.0) / 128.0
    lab_n = np.column_stack([l_n, a_n, b_n])

    # 1. K-Means (k=3) pada ruang persepsi CIE LAB
    unique_lab = np.unique(lab, axis=0)
    k_eff = min(k, len(unique_lab))
    if k_eff == 1:
        labels = np.zeros(len(px), dtype=int)
        order = np.array([0])
        weights = np.zeros(k, dtype=np.float64)
        weights[0] = 1.0
    else:
        km = KMeans(n_clusters=k_eff, n_init=3, random_state=RANDOM_STATE)
        labels = km.fit_predict(lab)
        uniq_l, counts = np.unique(labels, return_counts=True)
        sort_idx = np.argsort(-counts)
        order = uniq_l[sort_idx]
        weights = np.zeros(k, dtype=np.float64)
        weights[:k_eff] = counts[sort_idx] / float(len(px))

    c_rgb = np.zeros((k, 3), dtype=np.float64)
    c_lab = np.zeros((k, 3), dtype=np.float64)
    c_hsv = np.zeros((k, 4), dtype=np.float64)  # [S*cos(H), S*sin(H), S, V]

    for slot in range(k):
        cid = order[slot] if slot < k_eff else order[0]
        m = labels == cid
        c_rgb[slot] = rgb_f[m].mean(axis=0)
        c_lab[slot] = lab_n[m].mean(axis=0)
        rgb_u8 = np.clip(np.round(c_rgb[slot] * 255.0), 0, 255).astype(np.uint8).reshape(1, 1, 3)
        chsv = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2HSV).reshape(3).astype(np.float64)
        ch_rad = chsv[0] * (2.0 * np.pi / 180.0)
        cs_n = chsv[1] / 255.0
        cv_n = chsv[2] / 255.0
        c_hsv[slot] = [cs_n * np.cos(ch_rad), cs_n * np.sin(ch_rad), cs_n, cv_n]

    # 2. Statistik distribusi global piksel objek
    rgb_mean = rgb_f.mean(axis=0)        # 3
    rgb_std = rgb_f.std(axis=0)          # 3
    lab_mean = lab_n.mean(axis=0)        # 3
    lab_med = np.median(lab_n, axis=0)   # 3
    lab_std = lab_n.std(axis=0)          # 3
    sv_mean = np.array([s_n.mean(), v_n.mean()])              # 2
    sv_med = np.array([np.median(s_n), np.median(v_n)])       # 2
    sv_std = np.array([s_n.std(), v_n.std()])                 # 2
    chroma_vec = np.array([s_cos.mean(), s_sin.mean()])       # 2

    # Proporsi piksel kromatik, gelap, terang, akromatik putih/hitam (6)
    ratios = np.array([
        np.mean(hsv[:, 1] > 30),
        np.mean(hsv[:, 1] > 80),
        np.mean(hsv[:, 2] < 70),
        np.mean(hsv[:, 2] > 200),
        np.mean((hsv[:, 1] < 25) & (hsv[:, 2] > 200)),
        np.mean((hsv[:, 1] < 25) & (hsv[:, 2] < 70)),
    ], dtype=np.float64)

    # 3. Histogram Hue 12-bin (30 derajat/bin) berbobot Saturation (12)
    h_hist, _ = np.histogram(hsv[:, 0], bins=12, range=(0.0, 180.0), weights=s_n)
    h_hist = h_hist / (float(len(px)) + 1e-8)

    features = np.concatenate([
        weights,             # 3
        c_rgb.flatten(),     # 9
        c_lab.flatten(),     # 9
        c_hsv.flatten(),     # 12
        rgb_mean, rgb_std,   # 6
        lab_mean, lab_med, lab_std,  # 9
        sv_mean, sv_med, sv_std,     # 6
        chroma_vec,          # 2
        ratios,              # 6
        h_hist,              # 12
    ]).astype(np.float64)

    dom_rgb = tuple(int(v) for v in np.clip(np.round(c_rgb[0] * 255.0), 0, 255))
    return features, dom_rgb
