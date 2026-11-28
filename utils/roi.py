import cv2
import numpy as np


def kotak_tengah(w, h, frac=0.4):
    """Koordinat kotak di tengah gambar (x1, y1, x2, y2)."""
    bw, bh = int(w * frac), int(h * frac)
    x1, y1 = (w - bw) // 2, (h - bh) // 2
    return x1, y1, x1 + bw, y1 + bh


def area_objek_otomatis(img_rgb):
    """
    Pisahkan objek dari background (GrabCut, asumsi objek di sekitar tengah).
    Return: (piksel objek bentuk (N,1,3) RGB, mask bool seukuran gambar)
    """
    h, w = img_rgb.shape[:2]
    skala = 320 / max(h, w)
    if skala < 1:
        kecil = cv2.resize(img_rgb, (max(1, int(w * skala)), max(1, int(h * skala))))
    else:
        kecil = img_rgb.copy()
    hk, wk = kecil.shape[:2]

    mask = np.zeros((hk, wk), np.uint8)
    rect = (int(wk * 0.1), int(hk * 0.1), int(wk * 0.8), int(hk * 0.8))
    fg = None
    try:
        bgd = np.zeros((1, 65), np.float64)
        fgd = np.zeros((1, 65), np.float64)
        cv2.grabCut(cv2.cvtColor(kecil, cv2.COLOR_RGB2BGR), mask, rect,
                    bgd, fgd, 4, cv2.GC_INIT_WITH_RECT)
        fg = (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)
    except cv2.error:
        fg = None

    # fallback ke area tengah kalau hasil segmentasi tidak masuk akal
    if fg is None or fg.mean() < 0.05 or fg.mean() > 0.95:
        fg = np.zeros((hk, wk), bool)
        x1, y1, x2, y2 = kotak_tengah(wk, hk)
        fg[y1:y2, x1:x2] = True

    mask_full = cv2.resize(fg.astype(np.uint8), (w, h),
                           interpolation=cv2.INTER_NEAREST).astype(bool)
    piksel = img_rgb[mask_full].reshape(-1, 1, 3)
    return piksel, mask_full