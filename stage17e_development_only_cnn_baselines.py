# -*- coding: utf-8 -*-
"""
DuoFusion-BUS
Stage 17E - Development-only CNN Baselines

Amaç:
- Stage 17D deney planına uygun olarak CNN baseline modellerini SADECE development üzerinde çalıştırır.
- Development: BUSI + BUS-BRA + BrEaST
- Locked external: UDIAT
- Bu script UDIAT manifestini OKUMAZ, UDIAT metriği HESAPLAMAZ.
- Model / hiperparametre / threshold seçimi sadece development validation ile yapılır.
- Development test yalnızca report-only olarak hesaplanır.

Modeller:
- ResNet50 ImageNet full fine-tuning
- EfficientNet-B0 ImageNet full fine-tuning
- ConvNeXt-Tiny ImageNet full fine-tuning

Input views:
- whole_224
- roi_224

Seeds:
- 0, 1, 2, 3, 4

Resume:
- Elektrik kesilirse model/view/seed bazında kaldığı yerden devam eder.
- Tamamlanan run tekrar çalıştırılmaz.

Çalıştırma:
C:\\Users\\Alper\\anaconda3\\envs\\gleamdr\\python.exe ".\\deneyler\\stage17e_development_only_cnn_baselines.py"
"""

from pathlib import Path
import os
from datetime import datetime
import json
import math
import random
import time
import traceback
import warnings

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

import torchvision.transforms as T
import torchvision.models as tv_models

from PIL import Image, ImageOps

from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    balanced_accuracy_score,
    recall_score,
    precision_score,
    f1_score,
    matthews_corrcoef,
    confusion_matrix,
    brier_score_loss,
    log_loss,
)

warnings.filterwarnings("ignore")


# ============================================================
# 1. PATH / AYARLAR
# ============================================================

# Set the DUOFUSION_PROJECT_ROOT environment variable to run the pipeline on another machine.
PROJECT_ROOT = Path(os.environ.get("DUOFUSION_PROJECT_ROOT", r"C:\Users\Alper\Desktop\Alper\Makaleler\ultrasonMeme"))
EXPERIMENTS_ROOT = PROJECT_ROOT / "deneyler"

STAGE17D_ROOT = EXPERIMENTS_ROOT / "stage17d_experiment_plan_lock_outputs"
LATEST_STAGE17D_TXT = EXPERIMENTS_ROOT / "LATEST_STAGE17D_EXPERIMENT_PLAN_LOCK.txt"

OUT_ROOT = EXPERIMENTS_ROOT / "stage17e_development_only_cnn_baselines_outputs"
LATEST_STAGE17E_TXT = EXPERIMENTS_ROOT / "LATEST_STAGE17E_DEVELOPMENT_ONLY_CNN_BASELINES.txt"

# Elektrik kesintisi için False:
# Eski run varsa devam eder.
START_NEW_RUN = False

DEVICE_REQUIRED = "cuda"

SEED_LIST = [0, 1, 2, 3, 4]

INPUT_VIEWS = [
    {
        "view_name": "whole_224",
        "path_col": "whole_224_path",
    },
    {
        "view_name": "roi_224",
        "path_col": "roi_224_path",
    },
]

CNN_CONFIGS = [
    {
        "config_name": "ResNet50_ImageNet",
        "model_name": "resnet50",
        "lr": 3e-4,
        "weight_decay": 1e-4,
        "label_smoothing": 0.03,
        "epochs": 40,
        "patience": 8,
        "batch_size": 32,
    },
    {
        "config_name": "EfficientNetB0_ImageNet",
        "model_name": "efficientnet_b0",
        "lr": 3e-4,
        "weight_decay": 1e-4,
        "label_smoothing": 0.03,
        "epochs": 40,
        "patience": 8,
        "batch_size": 40,
    },
    {
        "config_name": "ConvNeXtTiny_ImageNet",
        "model_name": "convnext_tiny",
        "lr": 3e-4,
        "weight_decay": 1e-4,
        "label_smoothing": 0.03,
        "epochs": 40,
        "patience": 8,
        "batch_size": 24,
    },
]

NUM_CLASSES = 2
IMAGE_SIZE = 224
NUM_WORKERS = 6
PIN_MEMORY = True
PERSISTENT_WORKERS = True
PREFETCH_FACTOR = 2

USE_AMP = True
USE_TF32 = True
USE_CHANNELS_LAST = True
TRY_TORCH_COMPILE = False

USE_WEIGHTED_SAMPLER = True
GRAD_CLIP_NORM = 1.0

MIN_SENSITIVITY_GUARD = 0.75

VAL_SELECTION_SCORE_WEIGHTS = {
    "auc": 0.40,
    "balanced_accuracy": 0.30,
    "f1": 0.20,
    "mcc": 0.10,
}

SAVE_PREDICTIONS = True


# ============================================================
# 2. GENEL FONKSİYONLAR
# ============================================================

def header(text):
    print("\n" + "=" * 110)
    print(text)
    print("=" * 110, flush=True)


def ensure_dirs(*dirs):
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)


def now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def write_json(path: Path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def read_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def init_run_dir():
    ensure_dirs(OUT_ROOT)

    if (not START_NEW_RUN) and LATEST_STAGE17E_TXT.exists():
        old = Path(LATEST_STAGE17E_TXT.read_text(encoding="utf-8").strip())
        if old.exists():
            print(f"[RESUME] Mevcut Stage 17E run kullanılacak: {old}")
            return old

    run_dir = OUT_ROOT / ("run_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    ensure_dirs(run_dir)

    LATEST_STAGE17E_TXT.write_text(str(run_dir), encoding="utf-8")

    print(f"[NEW RUN] Stage 17E run oluşturuldu: {run_dir}")

    return run_dir


def find_latest_stage17d_run():
    if LATEST_STAGE17D_TXT.exists():
        p = Path(LATEST_STAGE17D_TXT.read_text(encoding="utf-8").strip())
        if p.exists() and (p / "STAGE17D_EXPERIMENT_PLAN_LOCK.json").exists():
            return p

    runs = sorted([p for p in STAGE17D_ROOT.glob("run_*") if p.is_dir()])

    for r in reversed(runs):
        if (r / "STAGE17D_EXPERIMENT_PLAN_LOCK.json").exists():
            return r

    raise FileNotFoundError("Stage 17D plan lock bulunamadı.")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Reproducibility için:
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def setup_torch():
    if DEVICE_REQUIRED == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA bulunamadı. Bu script GPU ile çalışacak şekilde ayarlandı.")

    if USE_TF32 and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Device: {device}")

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"CUDA capability: {torch.cuda.get_device_capability(0)}")
        print(f"PyTorch: {torch.__version__}")

    return device


def human_time(seconds):
    seconds = int(seconds)
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60

    if h > 0:
        return f"{h}h {m}m {s}s"
    if m > 0:
        return f"{m}m {s}s"
    return f"{s}s"


def safe_float(x):
    try:
        if x is None:
            return None
        if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
            return None
        return float(x)
    except Exception:
        return None


# ============================================================
# 3. PLAN OKUMA / PROTOKOL KONTROL
# ============================================================

def load_stage17d_plan():
    stage17d_run = find_latest_stage17d_run()
    plan_path = stage17d_run / "STAGE17D_EXPERIMENT_PLAN_LOCK.json"

    plan = read_json(plan_path)

    core_rule = plan.get("core_rule", "")

    if "UDIAT is locked" not in core_rule:
        raise RuntimeError("Stage17D core rule UDIAT kilidini içermiyor. Devam edilmedi.")

    protocol = plan.get("protocol", {})

    if protocol.get("locked_external_dataset") != ["UDIAT"]:
        raise RuntimeError("Stage17D protokolünde locked external UDIAT değil.")

    if protocol.get("external_used_for_model_selection") is not False:
        raise RuntimeError("Stage17D protokol ihlali: external_used_for_model_selection false değil.")

    dev_roi_manifest = protocol.get("development_roi_manifest", "")

    if not dev_roi_manifest:
        dev_roi_manifest = plan.get("verified_inputs", {}).get("development_roi_manifest", "")

    if not dev_roi_manifest:
        raise RuntimeError("Development ROI manifest path bulunamadı.")

    dev_roi_manifest = Path(dev_roi_manifest)

    if not dev_roi_manifest.exists():
        raise FileNotFoundError(f"Development ROI manifest bulunamadı: {dev_roi_manifest}")

    return stage17d_run, plan, dev_roi_manifest


# ============================================================
# 4. DATASET / TRANSFORMS
# ============================================================

class BreastUSDataset(Dataset):
    def __init__(self, df, path_col, transform=None):
        self.df = df.reset_index(drop=True).copy()
        self.path_col = path_col
        self.transform = transform

        if path_col not in self.df.columns:
            raise KeyError(f"Manifest içinde {path_col} kolonu yok.")

        if "binary_label" not in self.df.columns:
            raise KeyError("Manifest içinde binary_label kolonu yok.")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        r = self.df.iloc[idx]

        path = Path(str(r[self.path_col]))

        if not path.exists():
            raise FileNotFoundError(f"Görüntü bulunamadı: {path}")

        img = Image.open(path)
        img = ImageOps.exif_transpose(img)
        img = img.convert("RGB")

        if self.transform is not None:
            img = self.transform(img)

        y = int(r["binary_label"])

        return img, y, idx


def get_transforms(train=True):
    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std = [0.229, 0.224, 0.225]

    if train:
        return T.Compose([
            T.RandomHorizontalFlip(p=0.5),
            T.RandomRotation(degrees=8),
            T.RandomAffine(
                degrees=0,
                translate=(0.03, 0.03),
                scale=(0.95, 1.05),
                shear=0,
            ),
            T.ColorJitter(
                brightness=0.08,
                contrast=0.12,
                saturation=0.02,
                hue=0.0,
            ),
            T.ToTensor(),
            T.Normalize(mean=imagenet_mean, std=imagenet_std),
        ])

    return T.Compose([
        T.ToTensor(),
        T.Normalize(mean=imagenet_mean, std=imagenet_std),
    ])


def make_weighted_sampler(train_df):
    labels = train_df["binary_label"].astype(int).values
    counts = np.bincount(labels, minlength=2).astype(np.float64)

    weights_per_class = 1.0 / np.maximum(counts, 1.0)
    sample_weights = weights_per_class[labels]

    sampler = WeightedRandomSampler(
        weights=torch.DoubleTensor(sample_weights),
        num_samples=len(sample_weights),
        replacement=True,
    )

    return sampler


def make_dataloaders(df, path_col, batch_size):
    train_df = df[df["split"] == "train"].copy().reset_index(drop=True)
    val_df = df[df["split"] == "val"].copy().reset_index(drop=True)
    test_df = df[df["split"] == "test"].copy().reset_index(drop=True)

    if len(train_df) == 0 or len(val_df) == 0 or len(test_df) == 0:
        raise RuntimeError("Train/val/test splitlerinden biri boş.")

    train_ds = BreastUSDataset(train_df, path_col=path_col, transform=get_transforms(train=True))
    val_ds = BreastUSDataset(val_df, path_col=path_col, transform=get_transforms(train=False))
    test_ds = BreastUSDataset(test_df, path_col=path_col, transform=get_transforms(train=False))

    if USE_WEIGHTED_SAMPLER:
        train_sampler = make_weighted_sampler(train_df)
        shuffle = False
    else:
        train_sampler = None
        shuffle = True

    loader_kwargs = dict(
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
        persistent_workers=PERSISTENT_WORKERS if NUM_WORKERS > 0 else False,
    )

    if NUM_WORKERS > 0:
        loader_kwargs["prefetch_factor"] = PREFETCH_FACTOR

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=train_sampler,
        drop_last=False,
        **loader_kwargs,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size * 2,
        shuffle=False,
        drop_last=False,
        **loader_kwargs,
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size * 2,
        shuffle=False,
        drop_last=False,
        **loader_kwargs,
    )

    return train_loader, val_loader, test_loader, train_df, val_df, test_df


# ============================================================
# 5. MODEL
# ============================================================

def build_model(model_name, pretrained=True):
    """
    ImageNet-pretrained CNN baseline.
    Eğer ağırlık indirme/cached weight sorunu olursa açık hata verir.
    """

    if model_name == "resnet50":
        weights = tv_models.ResNet50_Weights.DEFAULT if pretrained else None
        model = tv_models.resnet50(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, NUM_CLASSES)
        return model

    if model_name == "efficientnet_b0":
        weights = tv_models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = tv_models.efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, NUM_CLASSES)
        return model

    if model_name == "convnext_tiny":
        weights = tv_models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        model = tv_models.convnext_tiny(weights=weights)
        in_features = model.classifier[2].in_features
        model.classifier[2] = nn.Linear(in_features, NUM_CLASSES)
        return model

    raise ValueError(f"Bilinmeyen model_name: {model_name}")


def make_class_weights(train_df, device):
    labels = train_df["binary_label"].astype(int).values
    counts = np.bincount(labels, minlength=2).astype(np.float64)

    total = counts.sum()
    weights = total / (2.0 * np.maximum(counts, 1.0))

    return torch.tensor(weights, dtype=torch.float32, device=device)


# ============================================================
# 6. METRİKLER
# ============================================================

def compute_ece(y_true, probs, n_bins=15):
    y_true = np.asarray(y_true).astype(int)
    probs = np.asarray(probs).astype(float)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0

    for i in range(n_bins):
        lo = bins[i]
        hi = bins[i + 1]

        if i == n_bins - 1:
            mask = (probs >= lo) & (probs <= hi)
        else:
            mask = (probs >= lo) & (probs < hi)

        if not np.any(mask):
            continue

        conf = probs[mask].mean()
        acc = y_true[mask].mean()
        frac = mask.mean()

        ece += abs(acc - conf) * frac

    return float(ece)


def compute_metrics_from_probs(y_true, probs, threshold=0.5, prefix=""):
    y_true = np.asarray(y_true).astype(int)
    probs = np.asarray(probs).astype(float)

    y_pred = (probs >= threshold).astype(int)

    out = {}

    try:
        out[prefix + "auc"] = float(roc_auc_score(y_true, probs))
    except Exception:
        out[prefix + "auc"] = float("nan")

    try:
        out[prefix + "accuracy"] = float(accuracy_score(y_true, y_pred))
    except Exception:
        out[prefix + "accuracy"] = float("nan")

    try:
        out[prefix + "balanced_accuracy"] = float(balanced_accuracy_score(y_true, y_pred))
    except Exception:
        out[prefix + "balanced_accuracy"] = float("nan")

    try:
        out[prefix + "sensitivity_recall"] = float(recall_score(y_true, y_pred, pos_label=1, zero_division=0))
    except Exception:
        out[prefix + "sensitivity_recall"] = float("nan")

    try:
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        specificity = tn / max(1, tn + fp)
        out[prefix + "specificity"] = float(specificity)
        out[prefix + "tn"] = int(tn)
        out[prefix + "fp"] = int(fp)
        out[prefix + "fn"] = int(fn)
        out[prefix + "tp"] = int(tp)
    except Exception:
        out[prefix + "specificity"] = float("nan")
        out[prefix + "tn"] = 0
        out[prefix + "fp"] = 0
        out[prefix + "fn"] = 0
        out[prefix + "tp"] = 0

    try:
        out[prefix + "precision"] = float(precision_score(y_true, y_pred, pos_label=1, zero_division=0))
    except Exception:
        out[prefix + "precision"] = float("nan")

    try:
        out[prefix + "f1"] = float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))
    except Exception:
        out[prefix + "f1"] = float("nan")

    try:
        out[prefix + "mcc"] = float(matthews_corrcoef(y_true, y_pred))
    except Exception:
        out[prefix + "mcc"] = float("nan")

    try:
        out[prefix + "brier"] = float(brier_score_loss(y_true, probs))
    except Exception:
        out[prefix + "brier"] = float("nan")

    try:
        eps = 1e-7
        out[prefix + "log_loss"] = float(log_loss(y_true, np.clip(probs, eps, 1 - eps), labels=[0, 1]))
    except Exception:
        out[prefix + "log_loss"] = float("nan")

    try:
        out[prefix + "ece15"] = compute_ece(y_true, probs, n_bins=15)
    except Exception:
        out[prefix + "ece15"] = float("nan")

    out[prefix + "threshold"] = float(threshold)

    return out


def val_selection_score(metrics, prefix=""):
    auc = metrics.get(prefix + "auc", float("nan"))
    bacc = metrics.get(prefix + "balanced_accuracy", float("nan"))
    f1 = metrics.get(prefix + "f1", float("nan"))
    mcc = metrics.get(prefix + "mcc", float("nan"))

    vals = [auc, bacc, f1, mcc]

    if any(v is None or math.isnan(v) for v in vals):
        return -1.0

    score = (
        VAL_SELECTION_SCORE_WEIGHTS["auc"] * auc
        + VAL_SELECTION_SCORE_WEIGHTS["balanced_accuracy"] * bacc
        + VAL_SELECTION_SCORE_WEIGHTS["f1"] * f1
        + VAL_SELECTION_SCORE_WEIGHTS["mcc"] * mcc
    )

    return float(score)


def select_threshold_on_val(y_true, probs):
    thresholds = np.round(np.linspace(0.05, 0.95, 181), 3)

    rows = []

    for th in thresholds:
        m = compute_metrics_from_probs(y_true, probs, threshold=float(th), prefix="")
        rows.append({
            "threshold": float(th),
            "auc": m["auc"],
            "balanced_accuracy": m["balanced_accuracy"],
            "sensitivity_recall": m["sensitivity_recall"],
            "specificity": m["specificity"],
            "f1": m["f1"],
            "mcc": m["mcc"],
            "selection_score": val_selection_score(m, prefix=""),
        })

    df = pd.DataFrame(rows)

    guarded = df[df["sensitivity_recall"] >= MIN_SENSITIVITY_GUARD].copy()

    if len(guarded) > 0:
        pick_df = guarded.sort_values(
            ["balanced_accuracy", "selection_score", "f1", "mcc"],
            ascending=[False, False, False, False],
        )
        rule = f"max_balanced_accuracy_with_sensitivity_guard_{MIN_SENSITIVITY_GUARD}"
    else:
        pick_df = df.sort_values(
            ["balanced_accuracy", "selection_score", "f1", "mcc"],
            ascending=[False, False, False, False],
        )
        rule = "max_balanced_accuracy_no_guard_possible"

    best = pick_df.iloc[0].to_dict()

    return float(best["threshold"]), rule, df


# ============================================================
# 7. TRAIN / EVAL
# ============================================================

def train_one_epoch(model, loader, optimizer, criterion, scaler, device):
    model.train()

    total_loss = 0.0
    n = 0

    optimizer.zero_grad(set_to_none=True)

    for images, labels, _ in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        if USE_CHANNELS_LAST:
            images = images.contiguous(memory_format=torch.channels_last)

        with torch.cuda.amp.autocast(enabled=USE_AMP):
            logits = model(images)
            loss = criterion(logits, labels)

        scaler.scale(loss).backward()

        if GRAD_CLIP_NORM is not None:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)

        scaler.step(optimizer)
        scaler.update()

        optimizer.zero_grad(set_to_none=True)

        bs = images.size(0)
        total_loss += float(loss.detach().cpu().item()) * bs
        n += bs

    return total_loss / max(1, n)


@torch.no_grad()
def evaluate_model(model, loader, criterion, device):
    model.eval()

    all_y = []
    all_probs = []
    all_indices = []

    total_loss = 0.0
    n = 0

    for images, labels, indices in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        if USE_CHANNELS_LAST:
            images = images.contiguous(memory_format=torch.channels_last)

        with torch.cuda.amp.autocast(enabled=USE_AMP):
            logits = model(images)
            loss = criterion(logits, labels)
            probs = F.softmax(logits, dim=1)[:, 1]

        bs = images.size(0)

        total_loss += float(loss.detach().cpu().item()) * bs
        n += bs

        all_y.extend(labels.detach().cpu().numpy().tolist())
        all_probs.extend(probs.detach().cpu().numpy().tolist())
        all_indices.extend(indices.detach().cpu().numpy().tolist())

    mean_loss = total_loss / max(1, n)

    return {
        "loss": float(mean_loss),
        "y_true": np.array(all_y, dtype=int),
        "probs": np.array(all_probs, dtype=float),
        "indices": np.array(all_indices, dtype=int),
    }


def save_checkpoint(path, model, optimizer, scheduler, scaler, epoch, best_score, best_epoch, extra):
    ckpt = {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
        "scaler_state": scaler.state_dict() if scaler is not None else None,
        "epoch": int(epoch),
        "best_score": float(best_score),
        "best_epoch": int(best_epoch),
        "extra": extra,
    }

    torch.save(ckpt, path)


def load_checkpoint(path, model, optimizer=None, scheduler=None, scaler=None, device="cuda"):
    ckpt = torch.load(path, map_location=device)

    model.load_state_dict(ckpt["model_state"])

    if optimizer is not None and ckpt.get("optimizer_state") is not None:
        optimizer.load_state_dict(ckpt["optimizer_state"])

    if scheduler is not None and ckpt.get("scheduler_state") is not None:
        scheduler.load_state_dict(ckpt["scheduler_state"])

    if scaler is not None and ckpt.get("scaler_state") is not None:
        scaler.load_state_dict(ckpt["scaler_state"])

    return ckpt


# ============================================================
# 8. SINGLE RUN
# ============================================================

def run_single_experiment(
    df,
    config,
    view,
    seed,
    run_dir,
    device,
):
    config_name = config["config_name"]
    model_name = config["model_name"]
    view_name = view["view_name"]
    path_col = view["path_col"]

    exp_name = f"{config_name}__{view_name}__seed{seed}"

    exp_dir = run_dir / "runs" / exp_name
    ckpt_dir = exp_dir / "checkpoints"
    pred_dir = exp_dir / "predictions"

    ensure_dirs(exp_dir, ckpt_dir, pred_dir)

    completed_flag = exp_dir / "RUN_COMPLETED.flag"
    result_json = exp_dir / "result.json"

    if completed_flag.exists() and result_json.exists():
        print(f"[SKIP COMPLETED] {exp_name}")
        return read_json(result_json)

    header(f"RUN: {exp_name}")

    set_seed(seed)

    batch_size = int(config["batch_size"])

    train_loader, val_loader, test_loader, train_df, val_df, test_df = make_dataloaders(
        df=df,
        path_col=path_col,
        batch_size=batch_size,
    )

    class_weights = make_class_weights(train_df, device)

    print(f"Train n={len(train_df)} | Val n={len(val_df)} | Test n={len(test_df)}")
    print(f"Class weights: {class_weights.detach().cpu().numpy().tolist()}")

    model = build_model(model_name, pretrained=True)
    model = model.to(device)

    if USE_CHANNELS_LAST:
        model = model.to(memory_format=torch.channels_last)

    if TRY_TORCH_COMPILE:
        try:
            model = torch.compile(model)
            print("[torch.compile] enabled")
        except Exception as e:
            print(f"[torch.compile] disabled: {e}")

    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=float(config["label_smoothing"]),
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["lr"]),
        weight_decay=float(config["weight_decay"]),
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=int(config["epochs"]),
        eta_min=float(config["lr"]) * 0.01,
    )

    scaler = torch.cuda.amp.GradScaler(enabled=USE_AMP)

    last_ckpt = ckpt_dir / "last_checkpoint.pt"
    best_ckpt = ckpt_dir / "best_checkpoint.pt"

    start_epoch = 1
    best_score = -1.0
    best_epoch = 0
    epochs_without_improvement = 0

    history = []

    history_path = exp_dir / "history.csv"

    if last_ckpt.exists():
        try:
            ckpt = load_checkpoint(
                last_ckpt,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                device=device,
            )
            start_epoch = int(ckpt["epoch"]) + 1
            best_score = float(ckpt.get("best_score", -1.0))
            best_epoch = int(ckpt.get("best_epoch", 0))
            extra = ckpt.get("extra", {})
            epochs_without_improvement = int(extra.get("epochs_without_improvement", 0))

            if history_path.exists():
                history = pd.read_csv(history_path).to_dict("records")

            print(f"[RESUME] epoch={start_epoch}, best_score={best_score:.6f}, best_epoch={best_epoch}")

        except Exception as e:
            print(f"[RESUME FAILED] Baştan başlanacak: {e}")
            start_epoch = 1
            best_score = -1.0
            best_epoch = 0
            epochs_without_improvement = 0
            history = []

    t0 = time.time()

    for epoch in range(start_epoch, int(config["epochs"]) + 1):
        epoch_start = time.time()

        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            scaler=scaler,
            device=device,
        )

        val_eval = evaluate_model(model, val_loader, criterion, device)

        val_metrics_05 = compute_metrics_from_probs(
            y_true=val_eval["y_true"],
            probs=val_eval["probs"],
            threshold=0.5,
            prefix="val_0p5_",
        )

        # Epoch seçiminde 0.5 threshold kullanıyoruz.
        # Threshold tuning en sonda best checkpoint üzerinden yapılacak.
        epoch_score = val_selection_score(val_metrics_05, prefix="val_0p5_")

        scheduler.step()

        improved = epoch_score > best_score

        if improved:
            best_score = float(epoch_score)
            best_epoch = int(epoch)
            epochs_without_improvement = 0

            save_checkpoint(
                best_ckpt,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                epoch=epoch,
                best_score=best_score,
                best_epoch=best_epoch,
                extra={
                    "config": config,
                    "view": view,
                    "seed": seed,
                    "epochs_without_improvement": epochs_without_improvement,
                },
            )
        else:
            epochs_without_improvement += 1

        save_checkpoint(
            last_ckpt,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            epoch=epoch,
            best_score=best_score,
            best_epoch=best_epoch,
            extra={
                "config": config,
                "view": view,
                "seed": seed,
                "epochs_without_improvement": epochs_without_improvement,
            },
        )

        row = {
            "epoch": int(epoch),
            "train_loss": float(train_loss),
            "val_loss": float(val_eval["loss"]),
            "val_selection_score_0p5": float(epoch_score),
            "best_score": float(best_score),
            "best_epoch": int(best_epoch),
            "lr": float(optimizer.param_groups[0]["lr"]),
            "epoch_time_sec": float(time.time() - epoch_start),
        }

        row.update(val_metrics_05)

        history.append(row)

        pd.DataFrame(history).to_csv(history_path, index=False, encoding="utf-8-sig")

        print(
            f"[{exp_name}] "
            f"Epoch {epoch:03d}/{config['epochs']} | "
            f"train_loss={train_loss:.4f} | "
            f"val_auc={val_metrics_05['val_0p5_auc']:.4f} | "
            f"val_bacc={val_metrics_05['val_0p5_balanced_accuracy']:.4f} | "
            f"val_f1={val_metrics_05['val_0p5_f1']:.4f} | "
            f"score={epoch_score:.4f} | "
            f"best={best_score:.4f}@{best_epoch} | "
            f"no_imp={epochs_without_improvement} | "
            f"time={human_time(time.time() - epoch_start)}",
            flush=True,
        )

        if epochs_without_improvement >= int(config["patience"]):
            print(f"[EARLY STOP] {exp_name} | best_epoch={best_epoch} | best_score={best_score:.6f}")
            break

    # Best checkpoint ile final development val/test report
    if not best_ckpt.exists():
        raise FileNotFoundError(f"Best checkpoint yok: {best_ckpt}")

    load_checkpoint(
        best_ckpt,
        model=model,
        optimizer=None,
        scheduler=None,
        scaler=None,
        device=device,
    )

    val_eval = evaluate_model(model, val_loader, criterion, device)
    test_eval = evaluate_model(model, test_loader, criterion, device)

    best_threshold, threshold_rule, threshold_df = select_threshold_on_val(
        val_eval["y_true"],
        val_eval["probs"],
    )

    threshold_path = exp_dir / "val_threshold_search.csv"
    threshold_df.to_csv(threshold_path, index=False, encoding="utf-8-sig")

    val_05 = compute_metrics_from_probs(
        y_true=val_eval["y_true"],
        probs=val_eval["probs"],
        threshold=0.5,
        prefix="val_0p5_",
    )

    val_tuned = compute_metrics_from_probs(
        y_true=val_eval["y_true"],
        probs=val_eval["probs"],
        threshold=best_threshold,
        prefix="val_tuned_",
    )

    test_05 = compute_metrics_from_probs(
        y_true=test_eval["y_true"],
        probs=test_eval["probs"],
        threshold=0.5,
        prefix="development_test_0p5_",
    )

    test_tuned = compute_metrics_from_probs(
        y_true=test_eval["y_true"],
        probs=test_eval["probs"],
        threshold=best_threshold,
        prefix="development_test_tuned_",
    )

    final_val_selection_score = val_selection_score(val_tuned, prefix="val_tuned_")

    if SAVE_PREDICTIONS:
        val_pred_df = val_df.copy()
        val_pred_df["prob_malignant"] = val_eval["probs"]
        val_pred_df["y_true"] = val_eval["y_true"]
        val_pred_df["pred_0p5"] = (val_eval["probs"] >= 0.5).astype(int)
        val_pred_df["pred_tuned"] = (val_eval["probs"] >= best_threshold).astype(int)

        test_pred_df = test_df.copy()
        test_pred_df["prob_malignant"] = test_eval["probs"]
        test_pred_df["y_true"] = test_eval["y_true"]
        test_pred_df["pred_0p5"] = (test_eval["probs"] >= 0.5).astype(int)
        test_pred_df["pred_tuned"] = (test_eval["probs"] >= best_threshold).astype(int)

        val_pred_df.to_csv(pred_dir / "val_predictions.csv", index=False, encoding="utf-8-sig")
        test_pred_df.to_csv(pred_dir / "development_test_predictions.csv", index=False, encoding="utf-8-sig")

    result = {
        "stage": "stage17e_development_only_cnn_baselines",
        "completed_at": now_str(),
        "exp_name": exp_name,
        "config_name": config_name,
        "model_name": model_name,
        "view_name": view_name,
        "path_col": path_col,
        "seed": int(seed),
        "epochs_ran": int(len(history)),
        "best_epoch": int(best_epoch),
        "best_score_epoch_0p5": float(best_score),
        "best_threshold_from_val": float(best_threshold),
        "threshold_rule": threshold_rule,
        "final_val_selection_score_tuned": float(final_val_selection_score),
        "train_n": int(len(train_df)),
        "val_n": int(len(val_df)),
        "development_test_n": int(len(test_df)),
        "config": config,
        "view": view,
        "best_checkpoint": str(best_ckpt),
        "last_checkpoint": str(last_ckpt),
        "history_csv": str(history_path),
        "threshold_search_csv": str(threshold_path),
        "runtime_sec": float(time.time() - t0),
        "external_udiat_used": False,
    }

    result.update(val_05)
    result.update(val_tuned)
    result.update(test_05)
    result.update(test_tuned)

    write_json(result_json, result)

    completed_flag.write_text(f"completed_at={now_str()}\n", encoding="utf-8")

    print(f"[DONE] {exp_name} | val_tuned_score={final_val_selection_score:.4f} | test_auc={test_tuned['development_test_tuned_auc']:.4f}")

    return result


# ============================================================
# 9. AGGREGATE
# ============================================================

def collect_results(run_dir):
    rows = []

    runs_dir = run_dir / "runs"

    if not runs_dir.exists():
        return pd.DataFrame()

    for result_path in runs_dir.rglob("result.json"):
        try:
            r = read_json(result_path)
            rows.append(r)
        except Exception:
            pass

    return pd.DataFrame(rows)


def mean_std_ci(series):
    vals = pd.to_numeric(series, errors="coerce").dropna().values.astype(float)

    if len(vals) == 0:
        return {
            "mean": np.nan,
            "std": np.nan,
            "ci95": np.nan,
            "n": 0,
        }

    mean = float(np.mean(vals))
    std = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    ci95 = float(1.96 * std / math.sqrt(len(vals))) if len(vals) > 1 else 0.0

    return {
        "mean": mean,
        "std": std,
        "ci95": ci95,
        "n": int(len(vals)),
    }


def aggregate_results(results_df):
    if results_df.empty:
        return pd.DataFrame()

    metric_cols = [
        "val_tuned_auc",
        "val_tuned_balanced_accuracy",
        "val_tuned_sensitivity_recall",
        "val_tuned_specificity",
        "val_tuned_f1",
        "val_tuned_mcc",
        "val_tuned_ece15",
        "final_val_selection_score_tuned",
        "development_test_tuned_auc",
        "development_test_tuned_balanced_accuracy",
        "development_test_tuned_sensitivity_recall",
        "development_test_tuned_specificity",
        "development_test_tuned_f1",
        "development_test_tuned_mcc",
        "development_test_tuned_ece15",
        "best_threshold_from_val",
    ]

    rows = []

    group_cols = ["config_name", "model_name", "view_name"]

    for keys, g in results_df.groupby(group_cols):
        row = {
            "config_name": keys[0],
            "model_name": keys[1],
            "view_name": keys[2],
            "n_seeds": int(len(g)),
            "seeds": ",".join(str(int(x)) for x in sorted(g["seed"].unique().tolist())),
        }

        for m in metric_cols:
            if m in g.columns:
                stats = mean_std_ci(g[m])
                row[f"{m}_mean"] = stats["mean"]
                row[f"{m}_std"] = stats["std"]
                row[f"{m}_ci95"] = stats["ci95"]

        rows.append(row)

    out = pd.DataFrame(rows)

    if not out.empty:
        sort_col = "final_val_selection_score_tuned_mean"
        if sort_col in out.columns:
            out = out.sort_values(sort_col, ascending=False).reset_index(drop=True)

    return out


def make_stage_summary(results_df, aggregate_df):
    if results_df.empty:
        return {
            "n_completed_runs": 0,
            "message": "No completed runs.",
        }

    summary = {
        "stage": "stage17e_development_only_cnn_baselines",
        "created_at": now_str(),
        "n_completed_runs": int(len(results_df)),
        "n_expected_runs": int(len(CNN_CONFIGS) * len(INPUT_VIEWS) * len(SEED_LIST)),
        "external_udiat_used": False,
        "protocol_note": (
            "This stage uses only development data. UDIAT locked external data is not read and not evaluated."
        ),
        "top_by_validation_selection_score": [],
    }

    if not aggregate_df.empty:
        cols = [
            "config_name",
            "view_name",
            "n_seeds",
            "final_val_selection_score_tuned_mean",
            "val_tuned_auc_mean",
            "val_tuned_balanced_accuracy_mean",
            "val_tuned_f1_mean",
            "val_tuned_mcc_mean",
            "development_test_tuned_auc_mean",
            "development_test_tuned_balanced_accuracy_mean",
            "development_test_tuned_f1_mean",
            "development_test_tuned_mcc_mean",
            "best_threshold_from_val_mean",
        ]

        available = [c for c in cols if c in aggregate_df.columns]

        summary["top_by_validation_selection_score"] = aggregate_df[available].head(10).to_dict("records")

    return summary


# ============================================================
# 10. ANA PROGRAM
# ============================================================

def main():
    run_dir = init_run_dir()

    table_dir = run_dir / "tables"
    ensure_dirs(table_dir, run_dir / "runs")

    header("DuoFusion-BUS Stage 17E - Development-only CNN Baselines")

    device = setup_torch()

    stage17d_run, plan, dev_roi_manifest = load_stage17d_plan()

    print(f"PROJECT_ROOT      : {PROJECT_ROOT}")
    print(f"RUN_DIR           : {run_dir}")
    print(f"Stage17D run      : {stage17d_run}")
    print(f"Development ROI   : {dev_roi_manifest}")
    print("UDIAT             : NOT READ / NOT EVALUATED IN THIS STAGE")

    df = pd.read_csv(dev_roi_manifest)

    required_cols = ["split", "binary_label", "class_label", "whole_224_path", "roi_224_path"]

    missing = [c for c in required_cols if c not in df.columns]

    if missing:
        raise KeyError(f"Development ROI manifest eksik kolonlar: {missing}")

    df = df[df["split"].isin(["train", "val", "test"])].copy()
    df["binary_label"] = df["binary_label"].astype(int)

    # Path kontrol
    for col in ["whole_224_path", "roi_224_path"]:
        n_missing = int((~df[col].astype(str).apply(lambda p: Path(p).exists())).sum())

        if n_missing > 0:
            raise FileNotFoundError(f"{col} için eksik crop sayısı: {n_missing}")

    split_counts = df["split"].value_counts().to_dict()
    class_counts = df["class_label"].value_counts().to_dict()

    print(f"Development n: {len(df)}")
    print(f"Split counts : {split_counts}")
    print(f"Class counts : {class_counts}")

    write_json(
        run_dir / "run_config.json",
        {
            "stage": "stage17e_development_only_cnn_baselines",
            "created_at": now_str(),
            "stage17d_run": str(stage17d_run),
            "development_roi_manifest": str(dev_roi_manifest),
            "cnn_configs": CNN_CONFIGS,
            "input_views": INPUT_VIEWS,
            "seed_list": SEED_LIST,
            "selection_metric": "0.40*AUC + 0.30*BalancedAccuracy + 0.20*F1 + 0.10*MCC on development validation",
            "external_udiat_used": False,
            "important_rule": (
                "This stage must not read or evaluate UDIAT. "
                "UDIAT is locked for later Stage 17H final external evaluation."
            ),
            "torch": {
                "torch_version": torch.__version__,
                "cuda_available": torch.cuda.is_available(),
                "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                "use_amp": USE_AMP,
                "use_tf32": USE_TF32,
                "use_channels_last": USE_CHANNELS_LAST,
            },
        },
    )

    expected_total = len(CNN_CONFIGS) * len(INPUT_VIEWS) * len(SEED_LIST)
    run_counter = 0

    all_results = []

    global_start = time.time()

    for view in INPUT_VIEWS:
        for config in CNN_CONFIGS:
            for seed in SEED_LIST:
                run_counter += 1

                print(
                    f"\n[STAGE17E PROGRESS] {run_counter}/{expected_total} | "
                    f"{config['config_name']} | {view['view_name']} | seed={seed}"
                )

                try:
                    result = run_single_experiment(
                        df=df,
                        config=config,
                        view=view,
                        seed=seed,
                        run_dir=run_dir,
                        device=device,
                    )
                    all_results.append(result)

                except RuntimeError as e:
                    # CUDA OOM durumunda cache temizle ve hatayı yükselt.
                    if "out of memory" in str(e).lower():
                        print("[CUDA OOM] Bellek temizleniyor.")
                        torch.cuda.empty_cache()
                    raise

                torch.cuda.empty_cache()

                results_df = collect_results(run_dir)
                per_seed_path = table_dir / "stage17e_per_seed_results_partial.csv"
                results_df.to_csv(per_seed_path, index=False, encoding="utf-8-sig")

                aggregate_df = aggregate_results(results_df)
                aggregate_path = table_dir / "stage17e_aggregate_results_partial.csv"
                aggregate_df.to_csv(aggregate_path, index=False, encoding="utf-8-sig")

    header("Stage 17E aggregation")

    results_df = collect_results(run_dir)

    per_seed_path = table_dir / "stage17e_per_seed_results.csv"
    results_df.to_csv(per_seed_path, index=False, encoding="utf-8-sig")

    aggregate_df = aggregate_results(results_df)

    aggregate_path = table_dir / "stage17e_aggregate_results.csv"
    aggregate_df.to_csv(aggregate_path, index=False, encoding="utf-8-sig")

    summary = make_stage_summary(results_df, aggregate_df)

    summary["runtime_sec"] = float(time.time() - global_start)
    summary["runtime_human"] = human_time(time.time() - global_start)
    summary["outputs"] = {
        "per_seed_results": str(per_seed_path),
        "aggregate_results": str(aggregate_path),
        "run_dir": str(run_dir),
    }

    summary_path = run_dir / "STAGE17E_DEVELOPMENT_ONLY_CNN_BASELINES_SUMMARY.json"
    write_json(summary_path, summary)

    md_lines = []
    md_lines.append("# Stage 17E Development-only CNN Baselines")
    md_lines.append("")
    md_lines.append("## Protocol")
    md_lines.append("")
    md_lines.append("- Development only: BUSI + BUS-BRA + BrEaST")
    md_lines.append("- UDIAT locked external: **not read, not evaluated**")
    md_lines.append("")
    md_lines.append("## Completed runs")
    md_lines.append("")
    md_lines.append(f"- Completed: {summary['n_completed_runs']}")
    md_lines.append(f"- Expected: {summary['n_expected_runs']}")
    md_lines.append("")
    md_lines.append("## Top configurations by validation selection score")
    md_lines.append("")

    if not aggregate_df.empty:
        show_cols = [
            "config_name",
            "view_name",
            "n_seeds",
            "final_val_selection_score_tuned_mean",
            "val_tuned_auc_mean",
            "val_tuned_balanced_accuracy_mean",
            "development_test_tuned_auc_mean",
            "development_test_tuned_balanced_accuracy_mean",
        ]
        show_cols = [c for c in show_cols if c in aggregate_df.columns]
        md_lines.append(aggregate_df[show_cols].head(10).to_markdown(index=False))
    else:
        md_lines.append("No aggregate results.")

    md_path = run_dir / "STAGE17E_DEVELOPMENT_ONLY_CNN_BASELINES_SUMMARY.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    readme = [
        "DuoFusion-BUS Stage 17E - Development-only CNN Baselines",
        "=" * 110,
        "",
        f"Run dir: {run_dir}",
        "",
        "This stage trains CNN baselines only on development data.",
        "UDIAT locked external is NOT read and NOT evaluated.",
        "",
        "Main outputs:",
        f"- {summary_path}",
        f"- {md_path}",
        f"- {per_seed_path}",
        f"- {aggregate_path}",
    ]

    (run_dir / "README_STAGE17E.txt").write_text("\n".join(readme), encoding="utf-8")

    complete_flag = run_dir / "RUN_COMPLETED.flag"
    complete_flag.write_text(f"completed_at={now_str()}\n", encoding="utf-8")

    header("STAGE 17E TAMAMLANDI")

    print(f"Tüm çıktılar burada:\n{run_dir}")

    print("\nBana özellikle şu dosyaları gönderin:")
    print("1) STAGE17E_DEVELOPMENT_ONLY_CNN_BASELINES_SUMMARY.json")
    print("2) STAGE17E_DEVELOPMENT_ONLY_CNN_BASELINES_SUMMARY.md")
    print("3) tables/stage17e_per_seed_results.csv")
    print("4) tables/stage17e_aggregate_results.csv")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("\n[STAGE17E HATA]")
        print(str(e))
        print(traceback.format_exc())
        raise