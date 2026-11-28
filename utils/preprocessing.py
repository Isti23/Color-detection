"""Utilitas pembacaan dan preprocessing gambar yang digunakan bersama
oleh pipeline training maupun aplikasi inference (app.py).

Menangani gambar berkanal alpha / PNG palette transparan secara aman
dengan mengompositkan transparansi ke latar putih agar tidak muncul
artefak warna latar tersembunyi (seperti hijau [71, 112, 76] pada PNG mode P),
serta menyediakan utilitas gamma adjustment ringan untuk augmentasi pencahayaan.
"""
from pathlib import Path
from typing import Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image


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
        img_rgb = cv2.resize(img_rgb, target_size)

    return img_rgb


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


def load_and_preprocess_image(
    image_path: Union[str, Path],
    target_size: Optional[Tuple[int, int]] = (224, 224),
) -> np.ndarray:
    """Alias kompatibilitas untuk memuat gambar dari path dan opsional resize ke RGB."""
    return load_image_rgb_safe(image_path, target_size=target_size)
