"""Utilitas pembacaan dan preprocessing citra untuk pipeline Deep Learning CNN.

Digunakan bersama oleh notebook, pipeline training (train_pipeline.py),
dan aplikasi inference Streamlit (app.py) agar tidak terjadi training-serving skew.

Fitur utama:
- Pembacaan gambar RGB aman (menangani kanal alpha / PNG mode P transparan dengan
  komposit latar putih agar tidak muncul artefak warna tersembunyi).
- Resize & normalisasi tensor standar ImageNet untuk input CNN Transfer Learning.
- Penyesuaian gamma ringan untuk pengujian ketahanan pencahayaan (redup/terang).
- Ekstraksi warna RGB representatif objek untuk tampilan swatch & kode HEX di UI.
"""
from pathlib import Path
from typing import Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image

IMG_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_image_rgb_safe(
    source: Union[str, Path, object],
    target_size: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    """Membaca gambar (dari path atau file-like object) menjadi array RGB uint8.

    - Jika gambar memiliki kanal transparansi (RGBA, LA, atau PNG mode P dengan
      transparency), transparansi dikompositkan di atas latar putih (255, 255, 255).
    - Jika target_size=(width, height) diberikan, gambar diubah ukurannya.
    """
    with Image.open(source) as im:
        has_alpha = im.mode in ("RGBA", "LA") or (
            im.mode == "P" and "transparency" in im.info
        )
        if has_alpha:
            rgba = im.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            rgb_img = Image.alpha_composite(bg, rgba).convert("RGB")
        else:
            rgb_img = im.convert("RGB")
        img_rgb = np.array(rgb_img, dtype=np.uint8)

    if target_size is not None:
        img_rgb = cv2.resize(img_rgb, target_size, interpolation=cv2.INTER_AREA)

    return img_rgb


def load_pil_rgb_safe(source: Union[str, Path, object]) -> Image.Image:
    """Membaca gambar menjadi PIL.Image RGB aman (komposit transparansi ke latar putih)."""
    return Image.fromarray(load_image_rgb_safe(source), mode="RGB")


def adjust_gamma_rgb(pixels_rgb: np.ndarray, gamma: float) -> np.ndarray:
    """Penyesuaian kecerahan perseptual (gamma LUT) pada array piksel RGB uint8.

    gamma > 1.0 meredupkan midtone (simulasi cahaya redup),
    gamma < 1.0 mencerahkan midtone (simulasi cahaya lebih terang).
    """
    px = np.asarray(pixels_rgb, dtype=np.uint8)
    lut = np.clip(
        np.round(((np.arange(256, dtype=np.float64) / 255.0) ** gamma) * 255.0),
        0,
        255,
    ).astype(np.uint8)
    return lut[px]


def prepare_cnn_input(
    img_rgb: np.ndarray,
    img_size: int = IMG_SIZE,
    mean: Tuple[float, float, float] = IMAGENET_MEAN,
    std: Tuple[float, float, float] = IMAGENET_STD,
) -> np.ndarray:
    """Konversi citra RGB uint8 (H, W, 3) menjadi array NCHW float32 ternormalisasi ImageNet.

    Identik dengan torchvision.transforms: Resize((img_size, img_size)) -> ToTensor -> Normalize.
    """
    arr = np.asarray(img_rgb, dtype=np.uint8)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    resized = cv2.resize(arr, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
    x = resized.astype(np.float32) / 255.0
    mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
    x = (x - mean_arr) / std_arr
    x = np.transpose(x, (2, 0, 1))  # HWC -> CHW
    return np.expand_dims(x, axis=0)  # (1, 3, H, W)


def extract_representative_rgb(
    img_rgb: np.ndarray,
    mask: Optional[np.ndarray] = None,
) -> Tuple[int, int, int]:
    """Menghitung warna RGB representatif objek untuk tampilan swatch & kode HEX di UI.

    Mengambil piksel objek (berdasarkan mask foreground atau area tengah 50% jika tanpa mask),
    membuang outlier kilau/bayangan ekstrem (persentil luminansi 15%-85%), lalu mengambil median.
    """
    arr = np.asarray(img_rgb, dtype=np.uint8)
    if mask is not None and mask.shape[:2] == arr.shape[:2] and np.any(mask):
        px = arr[mask].reshape(-1, 3)
    else:
        h, w = arr.shape[:2]
        if h >= 4 and w >= 4:
            y1, y2 = h // 4, max(h // 4 + 1, (3 * h) // 4)
            x1, x2 = w // 4, max(w // 4 + 1, (3 * w) // 4)
            px = arr[y1:y2, x1:x2].reshape(-1, 3)
        else:
            px = arr.reshape(-1, 3)

    if len(px) == 0:
        return (0, 0, 0)

    # Filter outlier bayangan terlalu gelap & pantulan terlalu terang jika cukup piksel
    if len(px) >= 40:
        lum = 0.299 * px[:, 0] + 0.587 * px[:, 1] + 0.114 * px[:, 2]
        lo, hi = np.percentile(lum, [15, 85])
        trimmed = px[(lum >= lo) & (lum <= hi)]
        if len(trimmed) >= 10:
            px = trimmed

    med = np.median(px, axis=0)
    return tuple(int(v) for v in np.clip(np.round(med), 0, 255))


def load_and_preprocess_image(
    image_path: Union[str, Path],
    target_size: Optional[Tuple[int, int]] = (IMG_SIZE, IMG_SIZE),
) -> np.ndarray:
    """Alias kompatibilitas untuk memuat gambar dari path dan opsional resize ke RGB."""
    return load_image_rgb_safe(image_path, target_size=target_size)
