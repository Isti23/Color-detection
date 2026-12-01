"""Utilitas Region of Interest (ROI) untuk isolasi objek sebelum inferensi CNN.

- kotak_tengah: menentukan area analisis di tengah layar untuk mode kamera real-time.
- area_objek_otomatis: memisahkan objek dari latar belakang (GrabCut) untuk mode unggah
  foto, lalu menghasilkan citra objek berlatar putih persegi yang konsisten dengan
  distribusi data latih CNN serta mask kontur untuk visualisasi di aplikasi.
"""
import cv2
import numpy as np


def kotak_tengah(w: int, h: int, frac: float = 0.4):
    """Koordinat kotak di tengah gambar (x1, y1, x2, y2)."""
    bw, bh = int(w * frac), int(h * frac)
    x1, y1 = (w - bw) // 2, (h - bh) // 2
    return x1, y1, x1 + bw, y1 + bh


def _is_clean_white_background(img_rgb: np.ndarray) -> bool:
    """Deteksi cepat apakah gambar sudah memiliki latar belakang putih bersih (seperti katalog)."""
    h, w = img_rgb.shape[:2]
    b = max(2, min(h, w) // 20)
    border = np.concatenate(
        [
            img_rgb[:b, :, :].reshape(-1, 3),
            img_rgb[-b:, :, :].reshape(-1, 3),
            img_rgb[:, :b, :].reshape(-1, 3),
            img_rgb[:, -b:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    white_ratio = float(np.mean(np.all(border >= 235, axis=1)))
    return white_ratio >= 0.80


def _pad_to_square_white(img_rgb: np.ndarray, pad_ratio: float = 0.10) -> np.ndarray:
    """Tempelkan citra di tengah kanvas persegi putih agar rasio aspek objek terjaga."""
    h, w = img_rgb.shape[:2]
    side = int(round(max(h, w) * (1.0 + 2.0 * pad_ratio)))
    side = max(side, max(h, w))
    canvas = np.full((side, side, 3), 255, dtype=np.uint8)
    y0 = (side - h) // 2
    x0 = (side - w) // 2
    canvas[y0 : y0 + h, x0 : x0 + w] = img_rgb
    return canvas


def area_objek_otomatis(img_rgb: np.ndarray):
    """Pisahkan objek dari latar belakang dengan GrabCut untuk input CNN.

    Return:
        objek_rgb: citra RGB 2D (S, S, 3) berisi objek terisolasi di atas latar putih
                   persegi, siap diteruskan ke model CNN.
        mask_full: mask boolean (H, W) seukuran gambar asli untuk visualisasi kontur
                   serta perhitungan warna RGB representatif.
    """
    h, w = img_rgb.shape[:2]
    skala = 320.0 / max(h, w)
    if skala < 1.0:
        kecil = cv2.resize(img_rgb, (max(1, int(w * skala)), max(1, int(h * skala))))
    else:
        kecil = img_rgb.copy()
    hk, wk = kecil.shape[:2]

    mask = np.zeros((hk, wk), np.uint8)
    rect = (int(wk * 0.1), int(hk * 0.1), max(1, int(wk * 0.8)), max(1, int(hk * 0.8)))
    fg = None
    try:
        bgd = np.zeros((1, 65), np.float64)
        fgd = np.zeros((1, 65), np.float64)
        cv2.grabCut(
            cv2.cvtColor(kecil, cv2.COLOR_RGB2BGR),
            mask,
            rect,
            bgd,
            fgd,
            4,
            cv2.GC_INIT_WITH_RECT,
        )
        fg = (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)
    except cv2.error:
        fg = None

    # Fallback ke area tengah apabila hasil segmentasi tidak proporsional
    if fg is None or fg.mean() < 0.05 or fg.mean() > 0.95:
        fg = np.zeros((hk, wk), bool)
        x1, y1, x2, y2 = kotak_tengah(wk, hk)
        fg[y1:y2, x1:x2] = True

    mask_full = cv2.resize(
        fg.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST
    ).astype(bool)

    # Jika gambar sudah berlatar putih bersih, pertahankan citra utuh (pad persegi putih)
    # agar objek berwarna putih/terang tidak terpotong oleh segmentasi latar.
    if _is_clean_white_background(img_rgb):
        objek_rgb = img_rgb if h == w else _pad_to_square_white(img_rgb, pad_ratio=0.04)
        return objek_rgb, mask_full

    # Kompositkan foreground ke latar putih bersih & crop ketat di sekitar objek
    masked = np.full_like(img_rgb, 255, dtype=np.uint8)
    masked[mask_full] = img_rgb[mask_full]
    ys, xs = np.where(mask_full)
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    cropped = masked[y1:y2, x1:x2]
    objek_rgb = _pad_to_square_white(cropped, pad_ratio=0.10)
    return objek_rgb, mask_full
