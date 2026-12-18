# -*- coding: utf-8 -*-
"""
DuoFusion-BUS
Stage 17H - Single Locked UDIAT External Evaluation

Amaç:
- Stage 17G'de kilitlenen final modeli aynen kullanır.
- UDIAT locked external test setini BİR KEZ değerlendirir.
- Model, threshold, fusion ağırlıkları, preprocessing veya seed seçimi değiştirilmez.
- Bu aşamadan sonra UDIAT metriğine bakıp model değiştirmek yasaktır.

Locked model:
- TRIPLE_CNN_LORA_FROZEN_5SEED_ENSEMBLE
- Components, weights and threshold are read from the Stage17G lock file.
- The CNN architecture and the image view (whole_224 / roi_224) are read from the
  CNN run's result.json (model_name, path_col); nothing is hard-coded to one model.
  (Revision: the original script only knew ResNet50 + whole_224.)

Outputs:
- STAGE17H_LOCKED_UDIAT_EXTERNAL_EVALUATION.json
- STAGE17H_LOCKED_UDIAT_EXTERNAL_EVALUATION.md
- predictions/stage17h_locked_udiat_predictions.csv
- tables/stage17h_per_seed_udiat_metrics.csv
- tables/stage17h_bootstrap_ci.csv
"""

from pathlib import Path
import os
from datetime import datetime
import json
import math
import random
import traceback
import warnings

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, TensorDataset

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

STAGE17C_ROOT = EXPERIMENTS_ROOT / "stage17c_roi_crop_qc_outputs"

STAGE17G_ROOT = EXPERIMENTS_ROOT / "stage17g_final_model_lock_outputs"
LATEST_STAGE17G_TXT = EXPERIMENTS_ROOT / "LATEST_STAGE17G_FINAL_MODEL_LOCK.txt"

OUT_ROOT = EXPERIMENTS_ROOT / "stage17h_single_locked_udiat_external_evaluation_outputs"
LATEST_STAGE17H_TXT = EXPERIMENTS_ROOT / "LATEST_STAGE17H_LOCKED_UDIAT_EVALUATION.txt"

START_NEW_RUN = True

DEVICE_REQUIRED = "cuda"

IMAGE_SIZE = 224
NUM_CLASSES = 2
DINO_FEATURE_DIM = 384

BATCH_SIZE_CNN = 32
BATCH_SIZE_DINO = 32
BATCH_SIZE_MLP = 256

NUM_WORKERS = 4
PIN_MEMORY = True
PERSISTENT_WORKERS = True
PREFETCH_FACTOR = 2

USE_AMP = True
USE_TF32 = True

BOOTSTRAP_N = 2000
BOOTSTRAP_SEED = 20260713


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


def init_run_dir():
    ensure_dirs(OUT_ROOT)

    run_dir = OUT_ROOT / ("run_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    ensure_dirs(run_dir)

    LATEST_STAGE17H_TXT.write_text(str(run_dir), encoding="utf-8")

    print(f"[NEW RUN] Stage 17H run oluşturuldu: {run_dir}")

    return run_dir


def find_latest_stage17g_run():
    if LATEST_STAGE17G_TXT.exists():
        p = Path(LATEST_STAGE17G_TXT.read_text(encoding="utf-8").strip())
        if p.exists() and (p / "STAGE17G_FINAL_MODEL_LOCK.json").exists():
            return p

    runs = sorted([p for p in STAGE17G_ROOT.glob("run_*") if p.is_dir()])

    for r in reversed(runs):
        if (r / "STAGE17G_FINAL_MODEL_LOCK.json").exists():
            return r

    raise FileNotFoundError("Stage 17G final lock bulunamadı.")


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

    torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Device: {device}")

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"PyTorch: {torch.__version__}")

    return device


# ============================================================
# 3. UDIAT MANIFEST BULMA
# ============================================================

def find_udiat_manifest():
    candidates = []

    if STAGE17C_ROOT.exists():
        candidates.extend(list(STAGE17C_ROOT.rglob("stage17c_locked_external_udiat_roi_manifest.csv")))

    if not candidates:
        candidates.extend(list(EXPERIMENTS_ROOT.rglob("*udiat*roi_manifest*.csv")))
        candidates.extend(list(EXPERIMENTS_ROOT.rglob("*locked_external*udiat*.csv")))

    candidates = [p for p in candidates if p.exists()]

    if not candidates:
        raise FileNotFoundError("UDIAT locked external ROI manifest bulunamadı.")

    candidates = sorted(candidates, key=lambda p: p.stat().st_mtime, reverse=True)

    return candidates[0]


def load_udiat_manifest():
    manifest_path = find_udiat_manifest()
    df = pd.read_csv(manifest_path)

    required = ["binary_label", "roi_224_path", "whole_224_path"]
    missing = [c for c in required if c not in df.columns]

    if missing:
        raise KeyError(f"UDIAT manifest eksik kolonlar: {missing}")

    df = df.copy().reset_index(drop=True)
    df["binary_label"] = df["binary_label"].astype(int)

    for c in ["roi_224_path", "whole_224_path"]:
        missing_paths = (~df[c].astype(str).apply(lambda p: Path(p).exists())).sum()
        if missing_paths > 0:
            raise FileNotFoundError(f"{c} için eksik dosya sayısı: {missing_paths}")

    if "class_label" not in df.columns:
        df["class_label"] = df["binary_label"].map({0: "benign", 1: "malignant"})

    if "sample_key" not in df.columns:
        if "image_path" in df.columns:
            df["sample_key"] = df["image_path"].astype(str)
        elif "original_image_path" in df.columns:
            df["sample_key"] = df["original_image_path"].astype(str)
        else:
            df["sample_key"] = [f"udiat_{i:04d}" for i in range(len(df))]

    return manifest_path, df


# ============================================================
# 4. DATASET / TRANSFORM
# ============================================================

class ImagePathDataset(Dataset):
    def __init__(self, df, path_col, transform):
        self.df = df.reset_index(drop=True).copy()
        self.path_col = path_col
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        r = self.df.iloc[idx]
        path = Path(str(r[self.path_col]))

        img = Image.open(path)
        img = ImageOps.exif_transpose(img)
        img = img.convert("RGB")

        if self.transform is not None:
            img = self.transform(img)

        y = int(r["binary_label"])

        return img, y, idx


def get_eval_transform():
    return T.Compose([
        T.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]),
    ])


def make_image_loader(df, path_col, batch_size):
    ds = ImagePathDataset(df=df, path_col=path_col, transform=get_eval_transform())

    loader_kwargs = dict(
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
        persistent_workers=PERSISTENT_WORKERS if NUM_WORKERS > 0 else False,
    )

    if NUM_WORKERS > 0:
        loader_kwargs["prefetch_factor"] = PREFETCH_FACTOR

    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        **loader_kwargs,
    )


# ============================================================
# 5. METRİKLER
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
    probs = np.clip(probs, 0.0, 1.0)

    y_pred = (probs >= threshold).astype(int)

    out = {}

    try:
        out[prefix + "auc"] = float(roc_auc_score(y_true, probs))
    except Exception:
        out[prefix + "auc"] = float("nan")

    out[prefix + "accuracy"] = float(accuracy_score(y_true, y_pred))
    out[prefix + "balanced_accuracy"] = float(balanced_accuracy_score(y_true, y_pred))
    out[prefix + "sensitivity_recall"] = float(recall_score(y_true, y_pred, pos_label=1, zero_division=0))

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    out[prefix + "specificity"] = float(tn / max(1, tn + fp))
    out[prefix + "tn"] = int(tn)
    out[prefix + "fp"] = int(fp)
    out[prefix + "fn"] = int(fn)
    out[prefix + "tp"] = int(tp)

    out[prefix + "precision"] = float(precision_score(y_true, y_pred, pos_label=1, zero_division=0))
    out[prefix + "f1"] = float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))
    out[prefix + "mcc"] = float(matthews_corrcoef(y_true, y_pred))

    try:
        out[prefix + "brier"] = float(brier_score_loss(y_true, probs))
    except Exception:
        out[prefix + "brier"] = float("nan")

    try:
        eps = 1e-7
        out[prefix + "log_loss"] = float(log_loss(y_true, np.clip(probs, eps, 1 - eps), labels=[0, 1]))
    except Exception:
        out[prefix + "log_loss"] = float("nan")

    out[prefix + "ece15"] = compute_ece(y_true, probs, n_bins=15)
    out[prefix + "threshold"] = float(threshold)

    return out


def bootstrap_ci(y_true, probs, threshold, n_boot=2000, seed=20260713):
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true).astype(int)
    probs = np.asarray(probs).astype(float)

    metrics = {
        "auc": [],
        "balanced_accuracy": [],
        "sensitivity_recall": [],
        "specificity": [],
        "f1": [],
        "mcc": [],
    }

    n = len(y_true)

    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y_true[idx]
        pb = probs[idx]

        if len(np.unique(yb)) < 2:
            continue

        mb = compute_metrics_from_probs(yb, pb, threshold=threshold, prefix="")

        for k in metrics:
            metrics[k].append(mb[k])

    rows = []

    for k, vals in metrics.items():
        vals = np.asarray(vals, dtype=float)
        vals = vals[~np.isnan(vals)]

        if len(vals) == 0:
            rows.append({
                "metric": k,
                "mean": np.nan,
                "ci95_low": np.nan,
                "ci95_high": np.nan,
                "n_boot_valid": 0,
            })
        else:
            rows.append({
                "metric": k,
                "mean": float(np.mean(vals)),
                "ci95_low": float(np.percentile(vals, 2.5)),
                "ci95_high": float(np.percentile(vals, 97.5)),
                "n_boot_valid": int(len(vals)),
            })

    return pd.DataFrame(rows)


# ============================================================
# 6. MODEL LOADERS
# ============================================================

def strip_prefix_state_dict(sd):
    out = {}

    for k, v in sd.items():
        nk = k
        for prefix in ["module.", "_orig_mod."]:
            if nk.startswith(prefix):
                nk = nk[len(prefix):]
        out[nk] = v

    return out


def load_model_state(model, ckpt_path, device):
    ckpt = torch_load_any(ckpt_path, map_location=device)

    if isinstance(ckpt, dict) and "model_state" in ckpt:
        sd = ckpt["model_state"]
    elif isinstance(ckpt, dict) and "state_dict" in ckpt:
        sd = ckpt["state_dict"]
    else:
        sd = ckpt

    sd = strip_prefix_state_dict(sd)

    try:
        model.load_state_dict(sd, strict=True)
    except Exception:
        model.load_state_dict(sd, strict=False)

    return model


def _git(*args):
    import subprocess
    try:
        return subprocess.check_output(["git", "-C", str(Path(__file__).resolve().parent), *args],
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return None


def git_commit_id():
    return _git("rev-parse", "HEAD")


def git_is_dirty():
    s = _git("status", "--porcelain", "--untracked-files=no")
    return None if s is None else bool(s)


def build_resnet50_model():
    model = tv_models.resnet50(weights=None)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, NUM_CLASSES)
    return model


def build_cnn_model(model_name):
    """Same architectures and heads as Stage 17E build_model (weights come from the checkpoint)."""
    if model_name == "resnet50":
        return build_resnet50_model()

    if model_name == "efficientnet_b0":
        model = tv_models.efficientnet_b0(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, NUM_CLASSES)
        return model

    if model_name == "convnext_tiny":
        model = tv_models.convnext_tiny(weights=None)
        model.classifier[2] = nn.Linear(model.classifier[2].in_features, NUM_CLASSES)
        return model

    raise NotImplementedError(f"Stage17H: unknown CNN model_name in result.json: {model_name}")


# ============================================================
# 7. DINOv2 LoRA
# ============================================================

class LoRALinear(nn.Module):
    def __init__(self, base_layer: nn.Linear, r=8, alpha=16, dropout=0.05):
        super().__init__()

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


def replace_linear_with_lora(parent_module, child_name, r, alpha, dropout):
    old = getattr(parent_module, child_name)
    new = LoRALinear(old, r=r, alpha=alpha, dropout=dropout)
    setattr(parent_module, child_name, new)


def inject_lora_into_dinov2(backbone, config):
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
            replace_linear_with_lora(attn, "qkv", config["lora_r"], config["lora_alpha"], config["lora_dropout"])
            injected.append(f"blocks.{block_idx}.attn.qkv")

        if config.get("target_proj", True) and hasattr(attn, "proj") and isinstance(attn.proj, nn.Linear):
            replace_linear_with_lora(attn, "proj", config["lora_r"], config["lora_alpha"], config["lora_dropout"])
            injected.append(f"blocks.{block_idx}.attn.proj")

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
            input_dim=DINO_FEATURE_DIM,
            hidden_dims=head_hidden_dims,
            dropout=head_dropout,
            num_classes=NUM_CLASSES,
        )

    def forward(self, x):
        feat = self.backbone(x)
        return self.head(feat)


def load_dinov2_backbone(device):
    model = torch.hub.load(
        "facebookresearch/dinov2",
        "dinov2_vits14",
        pretrained=True,
        verbose=False,
    )

    model.to(device)

    return model


def build_lora_model(config, device):
    backbone = load_dinov2_backbone(device)

    for p in backbone.parameters():
        p.requires_grad = False

    inject_lora_into_dinov2(backbone, config)

    model = DINOv2LoRAClassifier(
        backbone=backbone,
        head_hidden_dims=config["head_hidden_dims"],
        head_dropout=float(config["head_dropout"]),
    )

    model.to(device)

    return model


# ============================================================
# 8. FROZEN MLP
# ============================================================

class MLPClassifier(nn.Module):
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


@torch.no_grad()
def extract_dinov2_features_for_udiat(df, device, cache_path):
    if cache_path.exists():
        obj = torch_load_any(cache_path, map_location="cpu")
        return obj["features"], obj["labels"], obj["indices"]

    header("UDIAT DINOv2 ROI feature extraction")

    model = load_dinov2_backbone(device)

    for p in model.parameters():
        p.requires_grad = False

    model.eval()

    loader = make_image_loader(df, "roi_224_path", BATCH_SIZE_DINO)

    feats = []
    labels = []
    indices = []

    for images, y, idx in loader:
        images = images.to(device, non_blocking=True)

        with torch.cuda.amp.autocast(enabled=USE_AMP):
            f = model(images)

        feats.append(f.detach().float().cpu().numpy())
        labels.append(y.numpy())
        indices.append(idx.numpy())

    feats = np.concatenate(feats, axis=0).astype(np.float32)
    labels = np.concatenate(labels, axis=0).astype(np.int64)
    indices = np.concatenate(indices, axis=0).astype(np.int64)

    torch.save(
        {
            "features": feats,
            "labels": labels,
            "indices": indices,
            "note": "UDIAT external features extracted after Stage17G lock for final evaluation only.",
        },
        cache_path,
    )

    del model
    torch.cuda.empty_cache()

    return feats, labels, indices


# ============================================================
# 9. PREDICT FUNCTIONS
# ============================================================

@torch.no_grad()
def predict_image_model(model, loader, device):
    model.eval()

    probs_all = []
    y_all = []
    idx_all = []

    for images, y, idx in loader:
        images = images.to(device, non_blocking=True)

        with torch.cuda.amp.autocast(enabled=USE_AMP):
            logits = model(images)
            probs = F.softmax(logits, dim=1)[:, 1]

        probs_all.append(probs.detach().float().cpu().numpy())
        y_all.append(y.numpy())
        idx_all.append(idx.numpy())

    return (
        np.concatenate(probs_all, axis=0),
        np.concatenate(y_all, axis=0),
        np.concatenate(idx_all, axis=0),
    )


@torch.no_grad()
def predict_tensor_model(model, X, y, device):
    model.eval()

    ds = TensorDataset(
        torch.tensor(X, dtype=torch.float32),
        torch.tensor(y, dtype=torch.long),
    )

    loader = DataLoader(ds, batch_size=BATCH_SIZE_MLP, shuffle=False, drop_last=False)

    probs_all = []
    y_all = []

    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True)

        with torch.cuda.amp.autocast(enabled=USE_AMP):
            logits = model(xb)
            probs = F.softmax(logits, dim=1)[:, 1]

        probs_all.append(probs.detach().float().cpu().numpy())
        y_all.append(yb.numpy())

    return np.concatenate(probs_all, axis=0), np.concatenate(y_all, axis=0)


def read_source_record(source_records_df, model_id, seed):
    g = source_records_df[
        (source_records_df["model_id"] == model_id)
        & (source_records_df["seed"].astype(int) == int(seed))
    ]

    if g.empty:
        raise RuntimeError(f"Source record bulunamadı: {model_id}, seed={seed}")

    return g.iloc[0].to_dict()


def predict_cnn_component(result, df, device):
    # Architecture and image view come from the CNN run's own result.json, not from constants.
    model_name = result["model_name"]
    path_col = result["path_col"]

    if path_col not in df.columns:
        raise KeyError(f"UDIAT manifest has no column {path_col} (from result.json)")

    model = build_cnn_model(model_name)
    model = load_model_state(model, result["best_checkpoint"], device)
    model.to(device)
    model.eval()

    loader = make_image_loader(df, path_col, BATCH_SIZE_CNN)

    probs, y, idx = predict_image_model(model, loader, device)

    del model
    torch.cuda.empty_cache()

    return probs, y, idx


def predict_lora_component(result, df, device):
    config = result["config"]

    model = build_lora_model(config, device)
    model = load_model_state(model, result["best_checkpoint"], device)
    model.to(device)
    model.eval()

    loader = make_image_loader(df, "roi_224_path", BATCH_SIZE_DINO)

    probs, y, idx = predict_image_model(model, loader, device)

    del model
    torch.cuda.empty_cache()

    return probs, y, idx


def predict_frozen_component(result, df, device, feature_cache_path):
    feats, labels, indices = extract_dinov2_features_for_udiat(df, device, feature_cache_path)

    std_obj = torch_load_any(result["standardizer_path"], map_location="cpu")
    mean = std_obj["mean"]
    std = std_obj["std"]

    X = ((feats - mean) / std).astype(np.float32)
    y = labels.astype(np.int64)

    mlp_config = result["mlp_config"]
    input_dim = int(result["input_dim"])

    model = MLPClassifier(
        input_dim=input_dim,
        hidden_dims=mlp_config["hidden_dims"],
        dropout=float(mlp_config["dropout"]),
        num_classes=NUM_CLASSES,
    )

    model = load_model_state(model, result["best_checkpoint"], device)
    model.to(device)
    model.eval()

    probs, y2 = predict_tensor_model(model, X, y, device)

    if not np.array_equal(y, y2):
        raise RuntimeError("Frozen MLP y sırası uyuşmuyor.")

    del model
    torch.cuda.empty_cache()

    return probs, y, indices


def predict_component(model_id, seed, source_records_df, df, device, feature_cache_path):
    r = read_source_record(source_records_df, model_id, seed)
    result = read_json(Path(r["result_json_path"]))

    if model_id.startswith("CNN::"):
        expected = f"CNN::{result['config_name']}::{result['view_name']}"
        if model_id != expected:
            raise RuntimeError(f"Locked model_id {model_id} != result.json identity {expected}")
        return predict_cnn_component(result, df, device)

    if model_id.startswith("LORA::"):
        return predict_lora_component(result, df, device)

    if model_id.startswith("FROZEN::"):
        return predict_frozen_component(result, df, device, feature_cache_path)

    raise RuntimeError(f"Bilinmeyen model_id: {model_id}")


# ============================================================
# 10. MAIN
# ============================================================

def main():
    start_time = datetime.now()

    run_dir = init_run_dir()
    table_dir = run_dir / "tables"
    pred_dir = run_dir / "predictions"
    cache_dir = run_dir / "feature_cache"

    ensure_dirs(table_dir, pred_dir, cache_dir)

    header("DuoFusion-BUS Stage 17H - Single Locked UDIAT External Evaluation")

    device = setup_torch()

    stage17g_run = find_latest_stage17g_run()
    lock_path = stage17g_run / "STAGE17G_FINAL_MODEL_LOCK.json"
    lock = read_json(lock_path)

    if lock.get("external_udiat_used") is not False:
        raise RuntimeError("Stage17G lock external_udiat_used false değil.")

    locked_threshold = float(lock["ensemble_rule"]["locked_threshold"])
    seed_specs = lock["seed_specs"]

    stage17f_c_run = Path(lock["stage17f_c_run"])
    source_records_path = stage17f_c_run / "tables" / "stage17f_c_source_model_records.csv"

    if not source_records_path.exists():
        raise FileNotFoundError(f"Source records bulunamadı: {source_records_path}")

    source_records_df = pd.read_csv(source_records_path)

    udiat_manifest_path, udiat_df = load_udiat_manifest()

    print(f"Stage17G lock: {lock_path}")
    print(f"Stage17F-C source records: {source_records_path}")
    print(f"UDIAT manifest: {udiat_manifest_path}")
    print(f"UDIAT n={len(udiat_df)}")
    print(f"UDIAT class counts: {udiat_df['class_label'].value_counts().to_dict()}")
    print(f"LOCKED threshold: {locked_threshold}")
    print("IMPORTANT: No model/threshold/fusion/preprocessing change is performed here.")

    write_json(
        run_dir / "run_config.json",
        {
            "stage": "stage17h_single_locked_udiat_external_evaluation",
            "created_at": now_str(),
            "stage17g_lock": str(lock_path),
            "stage17g_lock_run_dir": str(Path(lock_path).parent),
            "stage17h_script_git_commit": git_commit_id(),
            "stage17h_script_git_dirty": git_is_dirty(),
            "udiat_manifest": str(udiat_manifest_path),
            "locked_threshold": locked_threshold,
            "external_udiat_used": True,
            "important_rule": (
                "This is the single locked UDIAT external evaluation. "
                "No model, threshold, fusion weight, preprocessing or hyperparameter change is allowed after seeing these results."
            ),
        },
    )

    y_true = udiat_df["binary_label"].astype(int).values

    all_seed_probs = []
    per_seed_rows = []
    component_pred_rows = []
    # Revision: per-sample branch probabilities (reporting only, used for branch-level ablation)
    component_sample_frames = []

    feature_cache_path = cache_dir / "udiat_dinov2_roi_features.pt"

    for spec in seed_specs:
        seed = int(spec["seed"])
        model_ids = spec["model_ids"]
        weights = [float(x) for x in spec["weights"]]

        print("\n" + "-" * 110)
        print(f"Seed {seed} locked fusion")
        print(f"Models : {model_ids}")
        print(f"Weights: {weights}")

        component_probs = []

        for model_id, w in zip(model_ids, weights):
            print(f"[PREDICT] seed={seed} | weight={w} | {model_id}", flush=True)

            probs, y_comp, idx = predict_component(
                model_id=model_id,
                seed=seed,
                source_records_df=source_records_df,
                df=udiat_df,
                device=device,
                feature_cache_path=feature_cache_path,
            )

            if not np.array_equal(y_true, y_comp):
                raise RuntimeError(f"y_true uyuşmuyor: seed={seed}, model={model_id}")

            if not np.array_equal(idx, np.arange(len(udiat_df))):
                raise RuntimeError(f"index sırası uyuşmuyor: seed={seed}, model={model_id}")

            component_probs.append(probs)

            component_sample_frames.append(pd.DataFrame({
                "sample_index": np.arange(len(udiat_df)),
                "image_path": udiat_df["image_path"].astype(str).values,
                "seed": seed,
                "model_id": model_id,
                "weight": float(w),
                "y_true": y_true,
                "prob_malignant": np.asarray(probs, dtype=float),
            }))

            component_pred_rows.append({
                "seed": seed,
                "model_id": model_id,
                "weight": float(w),
                "mean_prob": float(np.mean(probs)),
                "std_prob": float(np.std(probs)),
            })

        fused = np.zeros(len(udiat_df), dtype=float)

        for probs, w in zip(component_probs, weights):
            fused += float(w) * probs

        fused = np.clip(fused, 0.0, 1.0)

        all_seed_probs.append(fused)

        seed_metrics = compute_metrics_from_probs(
            y_true=y_true,
            probs=fused,
            threshold=locked_threshold,
            prefix="udiat_seed_",
        )

        row = {
            "seed": seed,
            "weights": json.dumps(weights),
            "model_ids": " || ".join(model_ids),
            "locked_threshold": locked_threshold,
        }

        row.update(seed_metrics)
        per_seed_rows.append(row)

        print(
            f"Seed {seed} UDIAT AUC={seed_metrics['udiat_seed_auc']:.6f} | "
            f"BAcc={seed_metrics['udiat_seed_balanced_accuracy']:.6f} | "
            f"F1={seed_metrics['udiat_seed_f1']:.6f}"
        )

    all_seed_probs = np.vstack(all_seed_probs)
    final_probs = all_seed_probs.mean(axis=0)

    final_metrics = compute_metrics_from_probs(
        y_true=y_true,
        probs=final_probs,
        threshold=locked_threshold,
        prefix="udiat_locked_",
    )

    per_seed_df = pd.DataFrame(per_seed_rows)
    per_seed_path = table_dir / "stage17h_per_seed_udiat_metrics.csv"
    per_seed_df.to_csv(per_seed_path, index=False, encoding="utf-8-sig")

    component_pred_df = pd.DataFrame(component_pred_rows)
    component_pred_path = table_dir / "stage17h_component_prediction_summary.csv"
    component_pred_df.to_csv(component_pred_path, index=False, encoding="utf-8-sig")

    component_sample_path = pred_dir / "stage17h_component_udiat_probabilities.csv"
    pd.concat(component_sample_frames, ignore_index=True).to_csv(
        component_sample_path, index=False, encoding="utf-8-sig"
    )

    predictions_df = udiat_df.copy()
    predictions_df["y_true"] = y_true
    predictions_df["prob_malignant_locked_ensemble"] = final_probs
    predictions_df["pred_locked"] = (final_probs >= locked_threshold).astype(int)

    for i, spec in enumerate(seed_specs):
        predictions_df[f"seed{int(spec['seed'])}_fused_prob"] = all_seed_probs[i]

    predictions_path = pred_dir / "stage17h_locked_udiat_predictions.csv"
    predictions_df.to_csv(predictions_path, index=False, encoding="utf-8-sig")

    bootstrap_df = bootstrap_ci(
        y_true=y_true,
        probs=final_probs,
        threshold=locked_threshold,
        n_boot=BOOTSTRAP_N,
        seed=BOOTSTRAP_SEED,
    )

    bootstrap_path = table_dir / "stage17h_bootstrap_ci.csv"
    bootstrap_df.to_csv(bootstrap_path, index=False, encoding="utf-8-sig")

    runtime_sec = (datetime.now() - start_time).total_seconds()

    summary = {
        "stage": "stage17h_single_locked_udiat_external_evaluation",
        "created_at": now_str(),
        "external_udiat_used": True,
        "protocol_note": (
            "This is the single locked UDIAT external evaluation. "
            "The model, threshold, fusion weights and preprocessing were locked in Stage17G before reading UDIAT metrics."
        ),
        "stage17g_lock": str(lock_path),
        "udiat_manifest": str(udiat_manifest_path),
        "locked_model_type": lock["locked_model_type"],
        "selected_fusion_id": lock["selected_fusion_id"],
        "locked_threshold": locked_threshold,
        "n_udiat": int(len(udiat_df)),
        "class_counts": {
            str(k): int(v) for k, v in udiat_df["class_label"].value_counts().to_dict().items()
        },
        "final_locked_udiat_metrics": final_metrics,
        "bootstrap_ci": bootstrap_df.to_dict("records"),
        "per_seed_metrics": per_seed_df.to_dict("records"),
        "component_prediction_summary": component_pred_df.to_dict("records"),
        "runtime_sec": float(runtime_sec),
        "runtime_human": human_time(runtime_sec),
        "post_evaluation_rule": [
            "No model change after seeing UDIAT metrics.",
            "No threshold change after seeing UDIAT metrics.",
            "No fusion weight change after seeing UDIAT metrics.",
            "No preprocessing change after seeing UDIAT metrics.",
            "Only reporting, statistical analysis and manuscript writing are allowed."
        ],
        "outputs": {
            "predictions": str(predictions_path),
            "per_seed_metrics": str(per_seed_path),
            "bootstrap_ci": str(bootstrap_path),
            "component_prediction_summary": str(component_pred_path),
            "run_dir": str(run_dir),
        },
    }

    summary_path = run_dir / "STAGE17H_LOCKED_UDIAT_EXTERNAL_EVALUATION.json"
    write_json(summary_path, summary)

    md_lines = []
    md_lines.append("# Stage 17H Locked UDIAT External Evaluation")
    md_lines.append("")
    md_lines.append("## Protocol")
    md_lines.append("")
    md_lines.append("- UDIAT was evaluated once using the Stage 17G locked model.")
    md_lines.append("- No model, threshold, fusion-weight or preprocessing change was made.")
    md_lines.append("- After this result, only reporting/statistical analysis/manuscript writing is allowed.")
    md_lines.append("")
    md_lines.append("## Locked model")
    md_lines.append("")
    md_lines.append(f"- Model type: `{lock['locked_model_type']}`")
    md_lines.append(f"- Fusion: `{lock['selected_fusion_id']}`")
    md_lines.append(f"- Locked threshold: `{locked_threshold:.6f}`")
    md_lines.append("")
    md_lines.append("## UDIAT external metrics")
    md_lines.append("")
    md_lines.append(f"- n: `{len(udiat_df)}`")
    md_lines.append(f"- AUC: `{final_metrics['udiat_locked_auc']:.6f}`")
    md_lines.append(f"- Accuracy: `{final_metrics['udiat_locked_accuracy']:.6f}`")
    md_lines.append(f"- Balanced accuracy: `{final_metrics['udiat_locked_balanced_accuracy']:.6f}`")
    md_lines.append(f"- Sensitivity/Recall: `{final_metrics['udiat_locked_sensitivity_recall']:.6f}`")
    md_lines.append(f"- Specificity: `{final_metrics['udiat_locked_specificity']:.6f}`")
    md_lines.append(f"- Precision: `{final_metrics['udiat_locked_precision']:.6f}`")
    md_lines.append(f"- F1: `{final_metrics['udiat_locked_f1']:.6f}`")
    md_lines.append(f"- MCC: `{final_metrics['udiat_locked_mcc']:.6f}`")
    md_lines.append(f"- Brier: `{final_metrics['udiat_locked_brier']:.6f}`")
    md_lines.append(f"- ECE15: `{final_metrics['udiat_locked_ece15']:.6f}`")
    md_lines.append("")
    md_lines.append("## Confusion matrix")
    md_lines.append("")
    md_lines.append(f"- TN: `{final_metrics['udiat_locked_tn']}`")
    md_lines.append(f"- FP: `{final_metrics['udiat_locked_fp']}`")
    md_lines.append(f"- FN: `{final_metrics['udiat_locked_fn']}`")
    md_lines.append(f"- TP: `{final_metrics['udiat_locked_tp']}`")
    md_lines.append("")
    md_lines.append("## Bootstrap CI")
    md_lines.append("")
    try:
        md_lines.append(bootstrap_df.to_markdown(index=False))
    except Exception:
        md_lines.append(bootstrap_df.to_string(index=False))

    md_path = run_dir / "STAGE17H_LOCKED_UDIAT_EXTERNAL_EVALUATION.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    readme = [
        "DuoFusion-BUS Stage 17H - Single Locked UDIAT External Evaluation",
        "=" * 110,
        "",
        f"Run dir: {run_dir}",
        "",
        "This is the single locked external evaluation.",
        "Do not change model, threshold, fusion weights or preprocessing after these results.",
        "",
        "Main outputs:",
        f"- {summary_path}",
        f"- {md_path}",
        f"- {predictions_path}",
        f"- {per_seed_path}",
        f"- {bootstrap_path}",
    ]

    (run_dir / "README_STAGE17H.txt").write_text("\n".join(readme), encoding="utf-8")
    (run_dir / "RUN_COMPLETED.flag").write_text(f"completed_at={now_str()}\n", encoding="utf-8")

    header("STAGE 17H LOCKED UDIAT EXTERNAL EVALUATION TAMAMLANDI")

    print(f"Tüm çıktılar burada:\n{run_dir}")

    print("\nUDIAT locked external final metrics:")
    print(f"AUC       : {final_metrics['udiat_locked_auc']:.6f}")
    print(f"Accuracy  : {final_metrics['udiat_locked_accuracy']:.6f}")
    print(f"BAcc      : {final_metrics['udiat_locked_balanced_accuracy']:.6f}")
    print(f"Sens      : {final_metrics['udiat_locked_sensitivity_recall']:.6f}")
    print(f"Spec      : {final_metrics['udiat_locked_specificity']:.6f}")
    print(f"F1        : {final_metrics['udiat_locked_f1']:.6f}")
    print(f"MCC       : {final_metrics['udiat_locked_mcc']:.6f}")

    print("\nBana özellikle şu dosyaları gönderin:")
    print("1) STAGE17H_LOCKED_UDIAT_EXTERNAL_EVALUATION.json")
    print("2) STAGE17H_LOCKED_UDIAT_EXTERNAL_EVALUATION.md")
    print("3) tables/stage17h_per_seed_udiat_metrics.csv")
    print("4) tables/stage17h_bootstrap_ci.csv")
    print("5) predictions/stage17h_locked_udiat_predictions.csv")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("\n[STAGE17H HATA]")
        print(str(e))
        print(traceback.format_exc())
        raise