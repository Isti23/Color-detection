"""Pipeline pelatihan & evaluasi Deep Learning CNN Transfer Learning (PyTorch).

Alur end-to-end 100% konsisten dengan notebook (01, 02, 03) dan aplikasi Streamlit (app.py):
    load_pil_rgb_safe (utils/preprocessing.py)
    -> Color-preserving Data Augmentation (train only) + ImageNet Normalization (224x224)
    -> Perbandingan 3 arsitektur Transfer Learning CNN:
       1. MobileNetV2
       2. ResNet-18
       3. EfficientNet-B0
    -> Pelatihan 2-tahap per arsitektur:
       - Tahap 1: Warm-up classification head (backbone dibekukan)
       - Tahap 2: Fine-tuning seluruh jaringan (differential LR + CosineAnnealingLR + Early Stopping)
    -> Pemilihan arsitektur terbaik berdasarkan Validation Macro F1-Score
    -> Evaluasi komprehensif pada Test Set (Standar, Simulasi Kamera, Cahaya Redup, Cahaya Terang)
    -> Penyimpanan checkpoint (models/cnn_color_model.pth) & metadata (models/metadata.json)

Jalankan:
    python train_pipeline.py
    python train_pipeline.py --archs mobilenet_v2 resnet18 efficientnet_b0
"""
import argparse
import copy
import gc
import json
import random
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader, Dataset

from utils.cnn_model import (
    ARCH_DISPLAY_NAMES,
    SUPPORTED_ARCHS,
    build_cnn_model,
    count_parameters,
    get_device,
    get_head_and_backbone_params,
    get_transforms,
    save_checkpoint,
    set_backbone_trainable,
    unfreeze_top_blocks,
)
from utils.preprocessing import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMG_SIZE,
    adjust_gamma_rgb,
    load_image_rgb_safe,
)
from utils.roi import kotak_tengah

ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "dataset"
EDA_DIR = ROOT / "hasil_EDA"
PREP_DIR = ROOT / "hasil_preprocessing"
MODEL_DIR = ROOT / "models"


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ColorImageDataset(Dataset):
    """PyTorch Dataset untuk klasifikasi 11 kelas warna dengan safe RGB loading."""

    def __init__(
        self,
        df: pd.DataFrame,
        dataset_dir: Path,
        class_to_idx: Dict[str, int],
        transform=None,
        mode: str = "standard",
        gamma: float = 1.0,
    ):
        self.df = df.reset_index(drop=True)
        self.dataset_dir = Path(dataset_dir)
        self.class_to_idx = class_to_idx
        self.transform = transform
        self.mode = mode
        self.gamma = gamma

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img_path = self.dataset_dir / row["label"] / row["filename"]
        img_rgb = load_image_rgb_safe(img_path)

        if self.mode == "camera":
            h, w = img_rgb.shape[:2]
            x1, y1, x2, y2 = kotak_tengah(w, h)
            img_rgb = img_rgb[y1:y2, x1:x2]
        elif self.mode == "gamma":
            img_rgb = adjust_gamma_rgb(img_rgb, self.gamma)

        pil_img = Image.fromarray(img_rgb, mode="RGB")
        if self.transform is not None:
            x = self.transform(pil_img)
        else:
            x = pil_img
        y = self.class_to_idx[row["label"]]
        return x, y


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion: nn.Module,
    classes: List[str],
) -> Tuple[Dict, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluasi model pada DataLoader, mengembalikan metrik lengkap, y_true, y_pred, y_proba."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_targets = []
    all_probs = []

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        loss = criterion(logits, y)
        probs = F.softmax(logits, dim=1)

        bs = y.size(0)
        total_loss += loss.item() * bs
        total_samples += bs
        all_targets.append(y.cpu().numpy())
        all_probs.append(probs.cpu().numpy())

    y_true_idx = np.concatenate(all_targets)
    y_proba = np.vstack(all_probs)
    y_pred_idx = np.argmax(y_proba, axis=1)

    y_true = np.array([classes[i] for i in y_true_idx])
    y_pred = np.array([classes[i] for i in y_pred_idx])

    metrics = {
        "loss": round(float(total_loss / max(1, total_samples)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_macro": round(
            float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4
        ),
        "recall_macro": round(
            float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4
        ),
        "f1_macro": round(
            float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4
        ),
        "f1_weighted": round(
            float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4
        ),
        "log_loss": round(float(log_loss(y_true, y_proba, labels=classes)), 4),
    }
    return metrics, y_true, y_pred, y_proba


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        optimizer.step()

        bs = y.size(0)
        running_loss += loss.item() * bs
        correct += int((logits.argmax(dim=1) == y).sum().item())
        total += bs

    return running_loss / max(1, total), correct / max(1, total)


def train_transfer_cnn(
    arch: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    classes: List[str],
    device: torch.device,
    warmup_epochs: int = 3,
    finetune_epochs: int = 10,
    patience: int = 4,
    dropout: float = 0.25,
    label_smoothing: float = 0.05,
) -> Tuple[nn.Module, Dict]:
    """Latih satu arsitektur CNN dengan Transfer Learning 2-tahap (Warm-up + Fine-Tuning)."""
    t0 = time.time()
    disp = ARCH_DISPLAY_NAMES.get(arch, arch)
    print(f"\n{'=' * 68}")
    print(f"MELATIH ARSITEKTUR CNN: {disp} ({arch}) | Device: {device}")
    print(f"{'=' * 68}")

    model = build_cnn_model(
        arch=arch, num_classes=len(classes), pretrained=True, dropout=dropout
    ).to(device)
    total_params, _ = count_parameters(model)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    history = {
        "epoch": [],
        "stage": [],
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "val_f1_macro": [],
    }

    best_val_f1 = -1.0
    best_val_metrics = None
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0

    # --- TAHAP 1: Feature Extraction / Head Warm-up (Backbone Frozen) ---
    set_backbone_trainable(model, arch, trainable=False)
    _, head_params = get_head_and_backbone_params(model, arch)
    opt_warm = torch.optim.AdamW(head_params, lr=1e-3, weight_decay=1e-4)

    for ep in range(1, warmup_epochs + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, opt_warm, criterion, device)
        val_m, _, _, _ = evaluate_loader(model, val_loader, device, criterion, classes)
        history["epoch"].append(ep)
        history["stage"].append("warmup")
        history["train_loss"].append(round(tr_loss, 4))
        history["train_acc"].append(round(tr_acc, 4))
        history["val_loss"].append(val_m["loss"])
        history["val_acc"].append(val_m["accuracy"])
        history["val_f1_macro"].append(val_m["f1_macro"])
        print(
            f"  [Warmup   {ep:02d}/{warmup_epochs:02d}] "
            f"train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} | "
            f"val_loss={val_m['loss']:.4f} val_acc={val_m['accuracy']:.4f} "
            f"val_f1={val_m['f1_macro']:.4f}"
        )
        if val_m["f1_macro"] > best_val_f1:
            best_val_f1 = val_m["f1_macro"]
            best_val_metrics = val_m
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = ep

    # --- TAHAP 2: Selective Top-Block Fine-Tuning + Differential LR + CosineAnnealingLR ---
    unfreeze_top_blocks(model, arch)
    backbone_params, head_params = get_head_and_backbone_params(model, arch)
    trainable_backbone = [p for p in backbone_params if p.requires_grad]
    opt_ft = torch.optim.AdamW(
        [
            {"params": trainable_backbone, "lr": 2.0e-4, "weight_decay": 1e-4},
            {"params": head_params, "lr": 6.0e-4, "weight_decay": 1e-4},
        ]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_ft, T_max=finetune_epochs, eta_min=1e-6
    )

    no_improve = 0
    for ft_ep in range(1, finetune_epochs + 1):
        ep = warmup_epochs + ft_ep
        tr_loss, tr_acc = train_one_epoch(model, train_loader, opt_ft, criterion, device)
        scheduler.step()
        val_m, _, _, _ = evaluate_loader(model, val_loader, device, criterion, classes)

        history["epoch"].append(ep)
        history["stage"].append("finetune")
        history["train_loss"].append(round(tr_loss, 4))
        history["train_acc"].append(round(tr_acc, 4))
        history["val_loss"].append(val_m["loss"])
        history["val_acc"].append(val_m["accuracy"])
        history["val_f1_macro"].append(val_m["f1_macro"])

        marker = ""
        if val_m["f1_macro"] > best_val_f1 + 1e-4:
            best_val_f1 = val_m["f1_macro"]
            best_val_metrics = val_m
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = ep
            no_improve = 0
            marker = " *best*"
        else:
            no_improve += 1

        print(
            f"  [FineTune {ft_ep:02d}/{finetune_epochs:02d}] "
            f"train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} | "
            f"val_loss={val_m['loss']:.4f} val_acc={val_m['accuracy']:.4f} "
            f"val_f1={val_m['f1_macro']:.4f}{marker}"
        )

        if no_improve >= patience:
            print(f"  Early stopping di epoch {ep} (tidak membaik selama {patience} epoch).")
            break

    model.load_state_dict(best_state)
    model.to("cpu")
    del opt_warm, opt_ft, scheduler, best_state
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()

    elapsed = round(time.time() - t0, 1)
    print(
        f"--> Selesai {disp}: Best Epoch={best_epoch}, "
        f"Val Acc={best_val_metrics['accuracy']:.4f}, "
        f"Val Macro F1={best_val_metrics['f1_macro']:.4f}, "
        f"Waktu={elapsed:.1f}s"
    )

    summary = {
        "architecture": arch,
        "display_name": disp,
        "total_parameters": int(total_params),
        "best_epoch": int(best_epoch),
        "epochs_ran": int(len(history["epoch"])),
        "training_seconds": elapsed,
        "val_metrics": best_val_metrics,
        "history": history,
    }
    return model, summary


def benchmark_latency_ms(model: nn.Module, device: torch.device, img_size: int = IMG_SIZE) -> float:
    """Ukur rata-rata waktu inferensi per gambar (ms) pada perangkat aktif."""
    model.eval()
    dummy = torch.randn(1, 3, img_size, img_size, device=device)
    with torch.no_grad():
        for _ in range(5):
            _ = model(dummy)
        if device.type == "mps":
            torch.mps.synchronize()
        elif device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        n_runs = 30
        for _ in range(n_runs):
            _ = model(dummy)
        if device.type == "mps":
            torch.mps.synchronize()
        elif device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / n_runs
    return round(float(elapsed_ms), 2)


def main():
    parser = argparse.ArgumentParser(
        description="Training pipeline Deep Learning CNN Transfer Learning (Color Detection)"
    )
    parser.add_argument(
        "--archs",
        nargs="+",
        default=list(SUPPORTED_ARCHS),
        choices=list(SUPPORTED_ARCHS),
        help="Daftar arsitektur CNN Transfer Learning yang akan dibandingkan.",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--warmup-epochs", type=int, default=2)
    parser.add_argument("--finetune-epochs", type=int, default=7)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true", help="Gunakan cache arsitektur yang sudah selesai.")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = get_device()
    print(f"=== PIPELINE DEEP LEARNING CNN (PyTorch {torch.__version__} | Device: {device}) ===")

    df_train = pd.read_csv(EDA_DIR / "train_files.csv")
    df_val = pd.read_csv(EDA_DIR / "validation_files.csv")
    df_test = pd.read_csv(EDA_DIR / "test_files.csv")

    classes = sorted(df_train["label"].unique().tolist())
    class_to_idx = {c: i for i, c in enumerate(classes)}
    print(f"Split Dataset: Train={len(df_train)}, Val={len(df_val)}, Test={len(df_test)}, Kelas={len(classes)}")

    train_tf, eval_tf = get_transforms(IMG_SIZE)
    train_ds = ColorImageDataset(df_train, DATASET_DIR, class_to_idx, transform=train_tf)
    val_ds = ColorImageDataset(df_val, DATASET_DIR, class_to_idx, transform=eval_tf)
    test_ds = ColorImageDataset(df_test, DATASET_DIR, class_to_idx, transform=eval_tf)
    test_cam_ds = ColorImageDataset(df_test, DATASET_DIR, class_to_idx, transform=eval_tf, mode="camera")
    test_dim_ds = ColorImageDataset(df_test, DATASET_DIR, class_to_idx, transform=eval_tf, mode="gamma", gamma=1.25)
    test_bri_ds = ColorImageDataset(df_test, DATASET_DIR, class_to_idx, transform=eval_tf, mode="gamma", gamma=0.82)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_cam_loader = DataLoader(test_cam_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_dim_loader = DataLoader(test_dim_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_bri_loader = DataLoader(test_bri_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    cache_dir = PREP_DIR / "arch_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    all_summaries = []

    for arch in args.archs:
        ckpt_arch_path = cache_dir / f"{arch}.pth"
        sum_arch_path = cache_dir / f"{arch}_summary.json"
        if args.resume and ckpt_arch_path.exists() and sum_arch_path.exists():
            print(f"[RESUME] Memuat hasil tersimpan untuk {ARCH_DISPLAY_NAMES[arch]} ({arch})")
            with open(sum_arch_path, encoding="utf-8") as f:
                summary = json.load(f)
            all_summaries.append(summary)
            continue

        seed_everything(args.seed)
        model, summary = train_transfer_cnn(
            arch=arch,
            train_loader=train_loader,
            val_loader=val_loader,
            classes=classes,
            device=device,
            warmup_epochs=args.warmup_epochs,
            finetune_epochs=args.finetune_epochs,
            patience=args.patience,
            dropout=args.dropout,
        )
        save_checkpoint(
            path=ckpt_arch_path,
            model=model,
            arch=arch,
            classes=classes,
            img_size=IMG_SIZE,
            dropout=args.dropout,
            extra={"val_metrics": summary["val_metrics"]},
        )
        with open(sum_arch_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        del model
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()
        all_summaries.append(summary)

    # Pilih model terbaik berdasarkan Validation Macro F1-Score
    all_summaries_sorted = sorted(
        all_summaries,
        key=lambda s: (s["val_metrics"]["f1_macro"], s["val_metrics"]["accuracy"]),
        reverse=True,
    )
    best_summary = all_summaries_sorted[0]
    best_arch = best_summary["architecture"]
    from utils.cnn_model import load_checkpoint
    best_model, _ = load_checkpoint(cache_dir / f"{best_arch}.pth", device=device)

    print("\n=== PERBANDINGAN ARSITEKTUR CNN (VALIDATION SET) ===")
    comp_rows = []
    for s in all_summaries_sorted:
        vm = s["val_metrics"]
        comp_rows.append(
            {
                "Arsitektur": s["display_name"],
                "Parameter": s["total_parameters"],
                "Best Epoch": s["best_epoch"],
                "Val Accuracy": vm["accuracy"],
                "Val Precision": vm["precision_macro"],
                "Val Recall": vm["recall_macro"],
                "Val Macro F1": vm["f1_macro"],
                "Waktu (s)": s["training_seconds"],
            }
        )
    print(pd.DataFrame(comp_rows).to_string(index=False))
    print(f"\nModel Terbaik Terpilih: {best_summary['display_name']} ({best_arch})")

    # Evaluasi akhir pada Test Set (hanya pada model terbaik!)
    criterion = nn.CrossEntropyLoss()
    m_test, y_test_true, y_test_pred, y_test_proba = evaluate_loader(
        best_model, test_loader, device, criterion, classes
    )
    m_test_cam, _, _, _ = evaluate_loader(best_model, test_cam_loader, device, criterion, classes)
    m_test_dim, _, _, _ = evaluate_loader(best_model, test_dim_loader, device, criterion, classes)
    m_test_bri, _, _, _ = evaluate_loader(best_model, test_bri_loader, device, criterion, classes)

    latency_ms = benchmark_latency_ms(best_model, device, IMG_SIZE)

    print("\n=== EVALUASI AKHIR MODEL TERBAIK PADA TEST SET ===")
    print("TEST Standar (224x224) :", m_test)
    print("TEST Kamera (40% crop) :", m_test_cam)
    print("TEST Redup  (g=1.25)   :", m_test_dim)
    print("TEST Terang (g=0.82)   :", m_test_bri)
    print(f"Rata-rata Latensi Inferensi ({device}): {latency_ms:.2f} ms/gambar")

    print("\nClassification Report - TEST SET:")
    print(classification_report(y_test_true, y_test_pred, digits=4, zero_division=0))

    cm_test = confusion_matrix(y_test_true, y_test_pred, labels=classes)
    per_class_f1_test = {
        c: round(float(f1_score(y_test_true == c, y_test_pred == c, zero_division=0)), 4)
        for c in classes
    }

    # Simpan checkpoint model CNN terbaik
    MODEL_DIR.mkdir(exist_ok=True)
    model_path = MODEL_DIR / "cnn_color_model.pth"
    save_checkpoint(
        path=model_path,
        model=best_model,
        arch=best_arch,
        classes=classes,
        img_size=IMG_SIZE,
        dropout=args.dropout,
        extra={
            "val_metrics": best_summary["val_metrics"],
            "test_metrics": m_test,
        },
    )
    model_size_mb = round(model_path.stat().st_size / (1024 * 1024), 2)
    print(f"\nCheckpoint model CNN disimpan ke: {model_path} ({model_size_mb:.2f} MB)")

    # Simpan riwayat pelatihan & artefak evaluasi untuk analisis notebook
    PREP_DIR.mkdir(exist_ok=True)
    history_payload = {
        "device": str(device),
        "torch_version": torch.__version__,
        "seed": args.seed,
        "best_architecture": best_arch,
        "architectures_compared": all_summaries_sorted,
        "test_evaluation": {
            "standard": m_test,
            "camera_crop": m_test_cam,
            "dim_lighting": m_test_dim,
            "bright_lighting": m_test_bri,
            "per_class_f1": per_class_f1_test,
            "confusion_matrix": cm_test.tolist(),
            "classes": classes,
        },
    }
    with open(PREP_DIR / "cnn_training_results.json", "w", encoding="utf-8") as f:
        json.dump(history_payload, f, indent=2)

    # Simpan metadata.json untuk aplikasi Streamlit
    metadata = {
        "model_name": f"CNN Color Classifier ({best_summary['display_name']})",
        "model_type": "Deep Learning Convolutional Neural Network (Transfer Learning)",
        "framework": f"PyTorch {torch.__version__}",
        "architecture": best_arch,
        "architecture_display": best_summary["display_name"],
        "algoritma": f"CNN ({best_summary['display_name']})",
        "training_strategy": "Transfer Learning 2-Tahap (Warm-up + Fine-Tuning)",
        "versi_pipeline": "Transfer Learning CNN (2-Tahap Fine-Tuning)",
        "urutan_kanal": f"{IMG_SIZE}×{IMG_SIZE} RGB",
        "model_file": "cnn_color_model.pth",
        "model_size_mb": model_size_mb,
        "total_parameters": best_summary["total_parameters"],
        "roi_method": "GrabCut foreground (upload) / kotak_tengah 40% (kamera)",
        "classes": classes,
        "input_spec": {
            "image_size": IMG_SIZE,
            "channels": 3,
            "color_space": "RGB",
            "normalization_mean": list(IMAGENET_MEAN),
            "normalization_std": list(IMAGENET_STD),
        },
        "augmentation": {
            "train_only": True,
            "operations": [
                "RandomResizedCrop(224, scale=(0.60, 1.0))",
                "RandomHorizontalFlip(p=0.5)",
                "RandomRotation(15, fill=255)",
                "ColorJitter(brightness=0.12, contrast=0.12, saturation=0, hue=0)",
            ],
            "note": "Hue dan saturation tidak diubah agar makna label warna tetap terjaga.",
        },
        "hyperparameters": {
            "batch_size": args.batch_size,
            "warmup_epochs": args.warmup_epochs,
            "finetune_epochs": args.finetune_epochs,
            "best_epoch": best_summary["best_epoch"],
            "optimizer": "AdamW",
            "lr_warmup_head": 1e-3,
            "lr_finetune_backbone": 2.0e-4,
            "lr_finetune_head": 6.0e-4,
            "finetune_scope": "Selective Top-Block Fine-Tuning",
            "scheduler": "CosineAnnealingLR",
            "loss": "CrossEntropyLoss(label_smoothing=0.05)",
            "dropout": args.dropout,
            "seed": args.seed,
        },
        "comparison_validation": [
            {
                "architecture": s["architecture"],
                "display_name": s["display_name"],
                "total_parameters": s["total_parameters"],
                "best_epoch": s["best_epoch"],
                "accuracy": s["val_metrics"]["accuracy"],
                "precision_macro": s["val_metrics"]["precision_macro"],
                "recall_macro": s["val_metrics"]["recall_macro"],
                "f1_macro": s["val_metrics"]["f1_macro"],
                "training_seconds": s["training_seconds"],
            }
            for s in all_summaries_sorted
        ],
        "inference_latency_ms": latency_ms,
        "evaluation": m_test,
        "evaluation_validation": best_summary["val_metrics"],
        "evaluation_camera_test": m_test_cam,
        "evaluation_dim_test": m_test_dim,
        "evaluation_bright_test": m_test_bri,
        "per_class_f1_test": per_class_f1_test,
    }

    meta_path = MODEL_DIR / "metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)
    print(f"Metadata CNN disimpan ke: {meta_path}")


if __name__ == "__main__":
    main()
