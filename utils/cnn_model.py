"""Definisi arsitektur CNN Transfer Learning (PyTorch) & utilitas checkpoint.

Mendukung tiga backbone ringan dan akurat yang umum digunakan pada computer vision:
- mobilenet_v2   (MobileNetV2)
- resnet18       (ResNet-18)
- efficientnet_b0 (EfficientNet-B0)

Semua fungsi dipakai bersama oleh notebook (02 & 03), train_pipeline.py, dan utils/prediction.py.
"""
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
from torchvision import models, transforms

from utils.preprocessing import IMAGENET_MEAN, IMAGENET_STD, IMG_SIZE

SUPPORTED_ARCHS = ("mobilenet_v2", "resnet18", "efficientnet_b0")

ARCH_DISPLAY_NAMES = {
    "mobilenet_v2": "MobileNetV2",
    "resnet18": "ResNet-18",
    "efficientnet_b0": "EfficientNet-B0",
}


def get_device() -> torch.device:
    """Pilih akselerator terbaik yang tersedia: CUDA -> Apple Silicon MPS -> CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_transforms(img_size: int = IMG_SIZE):
    """Transformasi preprocessing dan augmentasi ramah-warna (color-preserving).

    Catatan domain warna:
    - Augmentasi geometris (RandomResizedCrop, HorizontalFlip, Rotation dengan latar putih)
      meningkatkan ketahanan terhadap posisi, ukuran, dan zoom kamera.
    - Brightness & contrast dijaga ringan (0.12), sementara hue=0 dan saturation=0
      agar label warna asli (mis. merah vs oranye vs pink) tidak berubah makna.
    """
    train_transform = transforms.Compose(
        [
            transforms.RandomResizedCrop(
                img_size, scale=(0.60, 1.0), ratio=(0.85, 1.18)
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15, fill=255),
            transforms.ColorJitter(
                brightness=0.12, contrast=0.12, saturation=0.0, hue=0.0
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

    eval_transform = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return train_transform, eval_transform


def build_cnn_model(
    arch: str,
    num_classes: int = 11,
    pretrained: bool = True,
    dropout: float = 0.25,
) -> nn.Module:
    """Bangun model CNN Transfer Learning dengan classification head khusus 11 kelas warna."""
    arch = arch.lower().strip()
    if arch == "mobilenet_v2":
        weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v2(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
        return model

    if arch == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
        return model

    if arch == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
        return model

    raise ValueError(
        f"Arsitektur '{arch}' tidak didukung. Pilihan: {SUPPORTED_ARCHS}"
    )


def get_head_and_backbone_params(model: nn.Module, arch: str):
    """Pisahkan parameter classification head dan backbone untuk differential LR / freezing."""
    arch = arch.lower().strip()
    head_module = model.fc if arch == "resnet18" else model.classifier
    head_ids = {id(p) for p in head_module.parameters()}
    head_params = [p for p in model.parameters() if id(p) in head_ids]
    backbone_params = [p for p in model.parameters() if id(p) not in head_ids]
    return backbone_params, head_params


def set_backbone_trainable(model: nn.Module, arch: str, trainable: bool) -> None:
    """Bekukan (freeze) atau buka kembali (unfreeze) bobot backbone CNN."""
    backbone_params, head_params = get_head_and_backbone_params(model, arch)
    for p in backbone_params:
        p.requires_grad = trainable
    for p in head_params:
        p.requires_grad = True


def unfreeze_top_blocks(model: nn.Module, arch: str) -> None:
    """Buka blok konvolusi atas (top semantic blocks) + classifier head untuk fine-tuning efisien.

    Blok awal dipertahankan (fitur warna & tepi universal ImageNet), sementara blok
    menengah-atas di-fine-tune agar adaptif terhadap 11 kelas warna sekaligus hemat memori GPU.
    """
    set_backbone_trainable(model, arch, trainable=False)
    arch = arch.lower().strip()
    if arch == "mobilenet_v2":
        for block in model.features[7:]:
            for p in block.parameters():
                p.requires_grad = True
    elif arch == "resnet18":
        for module in (model.layer2, model.layer3, model.layer4):
            for p in module.parameters():
                p.requires_grad = True
    elif arch == "efficientnet_b0":
        for block in model.features[4:]:
            for p in block.parameters():
                p.requires_grad = True
    else:
        set_backbone_trainable(model, arch, trainable=True)


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """Return (total_params, trainable_params)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def save_checkpoint(
    path: Union[str, Path],
    model: nn.Module,
    arch: str,
    classes: List[str],
    img_size: int = IMG_SIZE,
    dropout: float = 0.25,
    extra: Optional[Dict] = None,
) -> Path:
    """Simpan bobot model CNN beserta konfigurasi arsitektur & daftar kelas secara lengkap."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "architecture": arch,
        "display_name": ARCH_DISPLAY_NAMES.get(arch, arch),
        "num_classes": len(classes),
        "classes": list(classes),
        "img_size": int(img_size),
        "dropout": float(dropout),
        "mean": list(IMAGENET_MEAN),
        "std": list(IMAGENET_STD),
        "model_state_dict": {
            k: v.detach().cpu() for k, v in model.state_dict().items()
        },
    }
    if extra:
        payload["extra"] = extra
    torch.save(payload, path)
    return path


def load_checkpoint(
    path: Union[str, Path],
    device: Optional[torch.device] = None,
) -> Tuple[nn.Module, Dict]:
    """Muat checkpoint CNN PyTorch ke mode eval() tanpa perlu mengunduh bobot internet."""
    device = device or get_device()
    ckpt = torch.load(Path(path), map_location=device, weights_only=False)
    arch = ckpt["architecture"]
    classes = ckpt["classes"]
    dropout = float(ckpt.get("dropout", 0.25))

    model = build_cnn_model(
        arch=arch,
        num_classes=len(classes),
        pretrained=False,
        dropout=dropout,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model, ckpt
