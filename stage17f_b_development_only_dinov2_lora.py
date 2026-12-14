# -*- coding: utf-8 -*-
"""
DuoFusion-BUS
Stage 17F-B - Development-only DINOv2 ROI LoRA / PEFT

Amaç:
- Yeni model tarafına PEFT/LoRA ile geçiş.
- Sadece development verisini kullanır:
    BUSI + BUS-BRA + BrEaST
- Locked external UDIAT kesinlikle okunmaz ve değerlendirilmez.
- Model, threshold ve hiperparametre seçimi sadece development validation ile yapılır.
- Development test yalnızca report-only hesaplanır.

Model:
- DINOv2 ViT-S/14 backbone
- Backbone tamamen frozen
- Son transformer bloklarında attention qkv/proj katmanlarına LoRA eklenir
- Sadece LoRA parametreleri + MLP classifier head eğitilir

Input:
- roi_224

Configs:
- LoRA last2 r8
- LoRA last4 r8
- LoRA last4 r16

Seeds:
- 0, 1, 2, 3, 4

Resume:
- Her config/seed için checkpoint vardır.
- Elektrik kesilirse kaldığı yerden devam eder.

Çalıştırma:
C:\\Users\\Alper\\anaconda3\\envs\\gleamdr\\python.exe ".\\deneyler\\stage17f_b_development_only_dinov2_lora.py"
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

OUT_ROOT = EXPERIMENTS_ROOT / "stage17f_b_development_only_dinov2_lora_outputs"
LATEST_STAGE17F_B_TXT = EXPERIMENTS_ROOT / "LATEST_STAGE17F_B_DINOV2_LORA.txt"

START_NEW_RUN = False

DEVICE_REQUIRED = "cuda"

SEED_LIST = [0, 1, 2, 3, 4]

INPUT_VIEW = {
    "view_name": "roi_224",
    "path_col": "roi_224_path",
}

LORA_CONFIGS = [
    {
        "config_name": "DINOv2_LoRA_last2_r8",
        "last_n_blocks": 2,
        "lora_r": 8,
        "lora_alpha": 16,
        "lora_dropout": 0.05,
        "target_qkv": True,
        "target_proj": True,
        "head_hidden_dims": [384, 128],
        "head_dropout": 0.40,
        "lr": 1e-4,
        "weight_decay": 1e-4,
        "label_smoothing": 0.03,
        "epochs": 40,
        "patience": 8,
        "batch_size": 24,
    },
    {
        "config_name": "DINOv2_LoRA_last4_r8",
        "last_n_blocks": 4,
        "lora_r": 8,
        "lora_alpha": 16,
        "lora_dropout": 0.05,
        "target_qkv": True,
        "target_proj": True,
        "head_hidden_dims": [384, 128],
        "head_dropout": 0.40,
        "lr": 1e-4,
        "weight_decay": 1e-4,
        "label_smoothing": 0.03,
        "epochs": 40,
        "patience": 8,
        "batch_size": 20,
    },
    {
        "config_name": "DINOv2_LoRA_last4_r16",
        "last_n_blocks": 4,
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "target_qkv": True,
        "target_proj": True,
        "head_hidden_dims": [384, 128],
        "head_dropout": 0.40,
        "lr": 1e-4,
        "weight_decay": 1e-4,
        "label_smoothing": 0.03,
        "epochs": 40,
        "patience": 8,
        "batch_size": 16,
    },
]

NUM_CLASSES = 2
IMAGE_SIZE = 224
FEATURE_DIM = 384

NUM_WORKERS = 6
PIN_MEMORY = True
PERSISTENT_WORKERS = True
PREFETCH_FACTOR = 2

USE_AMP = True
USE_TF32 = True
USE_CHANNELS_LAST = False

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


def torch_load_any(path, map_location="cpu"):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def init_run_dir():
    ensure_dirs(OUT_ROOT)

    if (not START_NEW_RUN) and LATEST_STAGE17F_B_TXT.exists():
        old = Path(LATEST_STAGE17F_B_TXT.read_text(encoding="utf-8").strip())
        if old.exists():
            print(f"[RESUME] Mevcut Stage 17F-B run kullanılacak: {old}")
            return old

    run_dir = OUT_ROOT / ("run_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    ensure_dirs(run_dir)

    LATEST_STAGE17F_B_TXT.write_text(str(run_dir), encoding="utf-8")
    print(f"[NEW RUN] Stage 17F-B run oluşturuldu: {run_dir}")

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


# ============================================================
# 3. STAGE17D PLAN OKUMA
# ============================================================

def load_stage17d_plan():
    stage17d_run = find_latest_stage17d_run()
    plan_path = stage17d_run / "STAGE17D_EXPERIMENT_PLAN_LOCK.json"

    plan = read_json(plan_path)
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
# 5. LORA MODULE
# ============================================================

class LoRALinear(nn.Module):
    def __init__(self, base_layer: nn.Linear, r=8, alpha=16, dropout=0.05):
        super().__init__()

        if not isinstance(base_layer, nn.Linear):
            raise TypeError("LoRALinear sadece nn.Linear için kullanılabilir.")

        self.base_layer = base_layer
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = self.alpha / max(1, self.r)
        self.dropout = nn.Dropout(dropout)

        in_features = base_layer.in_features
        out_features = base_layer.out_features

        for p in self.base_layer.parameters():
            p.requires_grad = False

        self.lora_A = nn.Parameter(torch.zeros(self.r, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, self.r))

        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x):
        base_out = self.base_layer(x)
        lora_out = F.linear(F.linear(self.dropout(x), self.lora_A), self.lora_B)
        return base_out + lora_out * self.scaling


def freeze_all_params(model):
    for p in model.parameters():
        p.requires_grad = False


def replace_linear_with_lora(parent_module, child_name, r, alpha, dropout):
    old = getattr(parent_module, child_name)

    if not isinstance(old, nn.Linear):
        raise TypeError(f"{child_name} nn.Linear değil: {type(old)}")

    new = LoRALinear(old, r=r, alpha=alpha, dropout=dropout)
    setattr(parent_module, child_name, new)


def inject_lora_into_dinov2(backbone, config):
    if not hasattr(backbone, "blocks"):
        raise RuntimeError("DINOv2 modelinde blocks bulunamadı.")

    blocks = backbone.blocks
    n_blocks = len(blocks)

    last_n = int(config["last_n_blocks"])
    start_idx = max(0, n_blocks - last_n)

    injected = []

    for block_idx in range(start_idx, n_blocks):
        block = blocks[block_idx]

        if not hasattr(block, "attn"):
            continue

        attn = block.attn

        if config.get("target_qkv", True) and hasattr(attn, "qkv") and isinstance(attn.qkv, nn.Linear):
            replace_linear_with_lora(
                attn,
                "qkv",
                r=config["lora_r"],
                alpha=config["lora_alpha"],
                dropout=config["lora_dropout"],
            )
            injected.append(f"blocks.{block_idx}.attn.qkv")

        if config.get("target_proj", True) and hasattr(attn, "proj") and isinstance(attn.proj, nn.Linear):
            replace_linear_with_lora(
                attn,
                "proj",
                r=config["lora_r"],
                alpha=config["lora_alpha"],
                dropout=config["lora_dropout"],
            )
            injected.append(f"blocks.{block_idx}.attn.proj")

    if len(injected) == 0:
        raise RuntimeError("Hiçbir LoRA katmanı eklenemedi.")

    return injected


class MLPHead(nn.Module):
    def __init__(self, input_dim, hidden_dims, dropout, num_classes=2):
        super().__init__()

        layers = []
        prev = input_dim

        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.LayerNorm(h))
            layers.append(nn.GELU())
            layers.append(nn.Dropout(dropout))
            prev = h

        layers.append(nn.Linear(prev, num_classes))

        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class DINOv2LoRAClassifier(nn.Module):
    def __init__(self, backbone, head_hidden_dims, head_dropout):
        super().__init__()

        self.backbone = backbone
        self.head = MLPHead(
            input_dim=FEATURE_DIM,
            hidden_dims=head_hidden_dims,
            dropout=head_dropout,
            num_classes=NUM_CLASSES,
        )

    def forward(self, x):
        feat = self.backbone(x)
        logits = self.head(feat)
        return logits


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    return {
        "total_params": int(total),
        "trainable_params": int(trainable),
        "trainable_ratio": float(trainable / max(1, total)),
    }


def load_dinov2_backbone(device):
    print("[DINOv2] Loading dinov2_vits14...")

    try:
        backbone = torch.hub.load(
            "facebookresearch/dinov2",
            "dinov2_vits14",
            pretrained=True,
            verbose=False,
        )
    except Exception as e:
        raise RuntimeError(
            "DINOv2 yüklenemedi. Torch hub cache veya internet erişimi gerekli olabilir. Hata: "
            + str(e)
        )

    backbone.to(device)
    backbone.eval()

    return backbone


def build_lora_model(config, device):
    backbone = load_dinov2_backbone(device)
    freeze_all_params(backbone)

    injected = inject_lora_into_dinov2(backbone, config)

    model = DINOv2LoRAClassifier(
        backbone=backbone,
        head_hidden_dims=config["head_hidden_dims"],
        head_dropout=float(config["head_dropout"]),
    )

    model.to(device)

    param_info = count_params(model)

    return model, injected, param_info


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

    return float(
        VAL_SELECTION_SCORE_WEIGHTS["auc"] * auc
        + VAL_SELECTION_SCORE_WEIGHTS["balanced_accuracy"] * bacc
        + VAL_SELECTION_SCORE_WEIGHTS["f1"] * f1
        + VAL_SELECTION_SCORE_WEIGHTS["mcc"] * mcc
    )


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

    return {
        "loss": total_loss / max(1, n),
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
    ckpt = torch_load_any(path, map_location=device)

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

def run_single_experiment(df, config, seed, run_dir, device):
    config_name = config["config_name"]
    path_col = INPUT_VIEW["path_col"]

    exp_name = f"{config_name}__{INPUT_VIEW['view_name']}__seed{seed}"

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

    train_loader, val_loader, test_loader, train_df, val_df, test_df = make_dataloaders(
        df=df,
        path_col=path_col,
        batch_size=int(config["batch_size"]),
    )

    class_weights = make_class_weights(train_df, device)

    print(f"Train n={len(train_df)} | Val n={len(val_df)} | Test n={len(test_df)}")
    print(f"Class weights: {class_weights.detach().cpu().numpy().tolist()}")

    model, injected_layers, param_info = build_lora_model(config, device)

    print(f"LoRA injected layers: {len(injected_layers)}")
    print(f"First injected layers: {injected_layers[:6]}")
    print(f"Param info: {param_info}")

    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=float(config["label_smoothing"]),
    )

    trainable_params = [p for p in model.parameters() if p.requires_grad]

    optimizer = torch.optim.AdamW(
        trainable_params,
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
                    "seed": seed,
                    "epochs_without_improvement": epochs_without_improvement,
                    "injected_layers": injected_layers,
                    "param_info": param_info,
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
                "seed": seed,
                "epochs_without_improvement": epochs_without_improvement,
                "injected_layers": injected_layers,
                "param_info": param_info,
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
        "stage": "stage17f_b_development_only_dinov2_lora",
        "completed_at": now_str(),
        "exp_name": exp_name,
        "config_name": config_name,
        "model_name": "DINOv2_ViT-S14_LoRA",
        "input_view": INPUT_VIEW["view_name"],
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
        "injected_layers": injected_layers,
        "param_info": param_info,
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

    print(
        f"[DONE] {exp_name} | "
        f"val_tuned_score={final_val_selection_score:.4f} | "
        f"dev_test_auc={test_tuned['development_test_tuned_auc']:.4f}"
    )

    del model
    torch.cuda.empty_cache()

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

    group_cols = ["config_name", "model_name", "input_view"]

    for keys, g in results_df.groupby(group_cols):
        row = {
            "config_name": keys[0],
            "model_name": keys[1],
            "input_view": keys[2],
            "n_seeds": int(len(g)),
            "seeds": ",".join(str(int(x)) for x in sorted(g["seed"].unique().tolist())),
        }

        if "param_info" in g.columns:
            try:
                first_param_info = g.iloc[0]["param_info"]
                if isinstance(first_param_info, str):
                    first_param_info = json.loads(first_param_info)
                if isinstance(first_param_info, dict):
                    row["total_params"] = first_param_info.get("total_params")
                    row["trainable_params"] = first_param_info.get("trainable_params")
                    row["trainable_ratio"] = first_param_info.get("trainable_ratio")
            except Exception:
                pass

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
        "stage": "stage17f_b_development_only_dinov2_lora",
        "created_at": now_str(),
        "n_completed_runs": int(len(results_df)),
        "n_expected_runs": int(len(LORA_CONFIGS) * len(SEED_LIST)),
        "external_udiat_used": False,
        "protocol_note": (
            "This stage uses only development data. UDIAT locked external data is not read and not evaluated."
        ),
        "top_by_validation_selection_score": [],
    }

    if not aggregate_df.empty:
        cols = [
            "config_name",
            "input_view",
            "n_seeds",
            "trainable_params",
            "trainable_ratio",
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

    header("DuoFusion-BUS Stage 17F-B - Development-only DINOv2 LoRA / PEFT")

    device = setup_torch()

    stage17d_run, plan, dev_roi_manifest = load_stage17d_plan()

    print(f"PROJECT_ROOT      : {PROJECT_ROOT}")
    print(f"RUN_DIR           : {run_dir}")
    print(f"Stage17D run      : {stage17d_run}")
    print(f"Development ROI   : {dev_roi_manifest}")
    print("UDIAT             : NOT READ / NOT EVALUATED IN THIS STAGE")

    df = pd.read_csv(dev_roi_manifest)

    required_cols = ["split", "binary_label", "class_label", INPUT_VIEW["path_col"]]
    missing = [c for c in required_cols if c not in df.columns]

    if missing:
        raise KeyError(f"Development ROI manifest eksik kolonlar: {missing}")

    df = df[df["split"].isin(["train", "val", "test"])].copy().reset_index(drop=True)
    df["binary_label"] = df["binary_label"].astype(int)

    n_missing = int((~df[INPUT_VIEW["path_col"]].astype(str).apply(lambda p: Path(p).exists())).sum())

    if n_missing > 0:
        raise FileNotFoundError(f"{INPUT_VIEW['path_col']} için eksik crop sayısı: {n_missing}")

    split_counts = df["split"].value_counts().to_dict()
    class_counts = df["class_label"].value_counts().to_dict()

    print(f"Development n: {len(df)}")
    print(f"Split counts : {split_counts}")
    print(f"Class counts : {class_counts}")

    write_json(
        run_dir / "run_config.json",
        {
            "stage": "stage17f_b_development_only_dinov2_lora",
            "created_at": now_str(),
            "stage17d_run": str(stage17d_run),
            "development_roi_manifest": str(dev_roi_manifest),
            "input_view": INPUT_VIEW,
            "lora_configs": LORA_CONFIGS,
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
            },
        },
    )

    expected_total = len(LORA_CONFIGS) * len(SEED_LIST)
    run_counter = 0

    global_start = time.time()

    for config in LORA_CONFIGS:
        for seed in SEED_LIST:
            run_counter += 1

            print(
                f"\n[STAGE17F-B PROGRESS] {run_counter}/{expected_total} | "
                f"{config['config_name']} | seed={seed}"
            )

            result = run_single_experiment(
                df=df,
                config=config,
                seed=seed,
                run_dir=run_dir,
                device=device,
            )

            torch.cuda.empty_cache()

            results_df = collect_results(run_dir)
            per_seed_path = table_dir / "stage17f_b_per_seed_results_partial.csv"
            results_df.to_csv(per_seed_path, index=False, encoding="utf-8-sig")

            aggregate_df = aggregate_results(results_df)
            aggregate_path = table_dir / "stage17f_b_aggregate_results_partial.csv"
            aggregate_df.to_csv(aggregate_path, index=False, encoding="utf-8-sig")

    header("Stage 17F-B aggregation")

    results_df = collect_results(run_dir)

    per_seed_path = table_dir / "stage17f_b_per_seed_results.csv"
    results_df.to_csv(per_seed_path, index=False, encoding="utf-8-sig")

    aggregate_df = aggregate_results(results_df)

    aggregate_path = table_dir / "stage17f_b_aggregate_results.csv"
    aggregate_df.to_csv(aggregate_path, index=False, encoding="utf-8-sig")

    summary = make_stage_summary(results_df, aggregate_df)

    summary["runtime_sec"] = float(time.time() - global_start)
    summary["runtime_human"] = human_time(time.time() - global_start)
    summary["outputs"] = {
        "per_seed_results": str(per_seed_path),
        "aggregate_results": str(aggregate_path),
        "run_dir": str(run_dir),
    }

    summary_path = run_dir / "STAGE17F_B_DINOV2_LORA_SUMMARY.json"
    write_json(summary_path, summary)

    md_lines = []
    md_lines.append("# Stage 17F-B Development-only DINOv2 LoRA / PEFT")
    md_lines.append("")
    md_lines.append("## Protocol")
    md_lines.append("")
    md_lines.append("- Development only: BUSI + BUS-BRA + BrEaST")
    md_lines.append("- Input view: ROI 224")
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
            "n_seeds",
            "trainable_params",
            "trainable_ratio",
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

    md_path = run_dir / "STAGE17F_B_DINOV2_LORA_SUMMARY.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    readme = [
        "DuoFusion-BUS Stage 17F-B - Development-only DINOv2 LoRA / PEFT",
        "=" * 110,
        "",
        f"Run dir: {run_dir}",
        "",
        "This stage trains DINOv2 LoRA/PEFT models only on development data.",
        "UDIAT locked external is NOT read and NOT evaluated.",
        "",
        "Main outputs:",
        f"- {summary_path}",
        f"- {md_path}",
        f"- {per_seed_path}",
        f"- {aggregate_path}",
    ]

    (run_dir / "README_STAGE17F_B.txt").write_text("\n".join(readme), encoding="utf-8")

    complete_flag = run_dir / "RUN_COMPLETED.flag"
    complete_flag.write_text(f"completed_at={now_str()}\n", encoding="utf-8")

    header("STAGE 17F-B TAMAMLANDI")

    print(f"Tüm çıktılar burada:\n{run_dir}")

    print("\nBana özellikle şu dosyaları gönderin:")
    print("1) STAGE17F_B_DINOV2_LORA_SUMMARY.json")
    print("2) STAGE17F_B_DINOV2_LORA_SUMMARY.md")
    print("3) tables/stage17f_b_per_seed_results.csv")
    print("4) tables/stage17f_b_aggregate_results.csv")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("\n[STAGE17F-B HATA]")
        print(str(e))
        print(traceback.format_exc())
        raise