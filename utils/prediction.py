"""Prediksi warna menggunakan model Deep Learning CNN Transfer Learning (PyTorch).

Alur identik dengan pipeline training (train_pipeline.py & notebook 03):
    citra RGB objek (hasil segmentasi GrabCut / ROI kotak kamera)
    -> prepare_cnn_input (resize 224x224 + normalisasi ImageNet)
    -> forward pass PyTorch CNN (eval mode, torch.no_grad)
    -> softmax probabilitas 11 kelas warna
    -> label warna Indonesia, warna RGB representatif untuk swatch, dan tingkat keyakinan
"""
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from utils.cnn_model import get_device, load_checkpoint
from utils.info import terjemah_kelas
from utils.preprocessing import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMG_SIZE,
    extract_representative_rgb,
    prepare_cnn_input,
)

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "cnn_color_model.pth"

_cache = {}


def reset_cache():
    """Hapus cache model (berguna saat reload model setelah training ulang)."""
    _cache.clear()


def _muat_model():
    """Muat checkpoint CNN sekali saja ke memori."""
    if "model" in _cache:
        return _cache["model"], _cache["ckpt"], _cache["device"]

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model CNN tidak ditemukan di {MODEL_PATH}. "
            "Jalankan train_pipeline.py atau notebook 03_Modeling_Evaluation.ipynb terlebih dahulu."
        )

    device = get_device()
    model, ckpt = load_checkpoint(MODEL_PATH, device=device)
    _cache["model"] = model
    _cache["ckpt"] = ckpt
    _cache["device"] = device
    return model, ckpt, device


def predict_color(
    image_rgb: np.ndarray,
    mask: Optional[np.ndarray] = None,
    orig_rgb: Optional[np.ndarray] = None,
) -> dict:
    """Prediksi warna benda dari citra RGB 2D (H, W, 3).

    Parameter:
        image_rgb : citra RGB 2D (H, W, 3) yang akan dimasukkan ke model CNN.
        mask      : mask boolean opsional untuk menghitung warna RGB swatch representatif
                    pada gambar asli (orig_rgb).
        orig_rgb  : citra asli opsional pasangannya mask.

    Return:
        dict: {"label": str, "rgb": (R, G, B), "confidence": float, "top3": list}
    """
    model, ckpt, device = _muat_model()
    classes = ckpt["classes"]
    img_size = int(ckpt.get("img_size", IMG_SIZE))
    mean = tuple(ckpt.get("mean", IMAGENET_MEAN))
    std = tuple(ckpt.get("std", IMAGENET_STD))

    x_np = prepare_cnn_input(image_rgb, img_size=img_size, mean=mean, std=std)
    x_tensor = torch.from_numpy(x_np).to(device)

    with torch.no_grad():
        logits = model(x_tensor)
        probs = F.softmax(logits, dim=1)[0].detach().cpu().numpy()

    top_idx = int(np.argmax(probs))
    pred_class = classes[top_idx]
    confidence = float(probs[top_idx])

    top3_idx = np.argsort(-probs)[:3]
    top3 = [
        {"label": terjemah_kelas(classes[int(i)]), "confidence": float(probs[int(i)])}
        for i in top3_idx
    ]

    swatch_src = orig_rgb if orig_rgb is not None else image_rgb
    dom_rgb = extract_representative_rgb(swatch_src, mask=mask)

    return {
        "label": terjemah_kelas(pred_class),
        "rgb": dom_rgb,
        "confidence": confidence,
        "top3": top3,
    }
