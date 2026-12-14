# -*- coding: utf-8 -*-
"""
DuoFusion-BUS
Stage 17F-C - Development-only Late Fusion Search v3

Bu sürüm v2'deki uzun Windows path hatasını düzeltir.

Amaç:
- Stage 17E CNN, Stage 17F-A frozen foundation ve Stage 17F-B DINOv2-LoRA tahminlerini kullanır.
- Yeni model eğitmez.
- Sadece development validation üzerinde fusion ağırlığı ve threshold seçer.
- Development test yalnızca report-only hesaplanır.
- UDIAT kesinlikle okunmaz ve değerlendirilmez.

v3 düzeltmeleri:
- Her fusion adayı için uzun prediction klasörü oluşturmaz.
- Böylece Windows path length / folder not found hatası engellenir.
- Prediction hizalama:
    1) sample-key merge denenir.
    2) Başarısız olursa row-order fallback kullanılır.
    3) Row-order fallback yalnızca y_true dizileri birebir aynıysa kabul edilir.

Çalıştırma:
C:\\Users\\Alper\\anaconda3\\envs\\gleamdr\\python.exe ".\\deneyler\\stage17f_c_development_only_late_fusion.py"
"""

from pathlib import Path
import os
from datetime import datetime
import json
import math
import traceback
import warnings
import time

import numpy as np
import pandas as pd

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
# 1. PATH AYARLARI
# ============================================================

# Set the DUOFUSION_PROJECT_ROOT environment variable to run the pipeline on another machine.
PROJECT_ROOT = Path(os.environ.get("DUOFUSION_PROJECT_ROOT", r"C:\Users\Alper\Desktop\Alper\Makaleler\ultrasonMeme"))
EXPERIMENTS_ROOT = PROJECT_ROOT / "deneyler"

STAGE17D_ROOT = EXPERIMENTS_ROOT / "stage17d_experiment_plan_lock_outputs"
LATEST_STAGE17D_TXT = EXPERIMENTS_ROOT / "LATEST_STAGE17D_EXPERIMENT_PLAN_LOCK.txt"

STAGE17E_ROOT = EXPERIMENTS_ROOT / "stage17e_development_only_cnn_baselines_outputs"
LATEST_STAGE17E_TXT = EXPERIMENTS_ROOT / "LATEST_STAGE17E_DEVELOPMENT_ONLY_CNN_BASELINES.txt"

STAGE17F_A_ROOT = EXPERIMENTS_ROOT / "stage17f_a_development_only_frozen_foundation_baselines_outputs"
LATEST_STAGE17F_A_TXT = EXPERIMENTS_ROOT / "LATEST_STAGE17F_A_FROZEN_FOUNDATION_BASELINES.txt"

STAGE17F_B_ROOT = EXPERIMENTS_ROOT / "stage17f_b_development_only_dinov2_lora_outputs"
LATEST_STAGE17F_B_TXT = EXPERIMENTS_ROOT / "LATEST_STAGE17F_B_DINOV2_LORA.txt"

OUT_ROOT = EXPERIMENTS_ROOT / "stage17f_c_development_only_late_fusion_outputs"
LATEST_STAGE17F_C_TXT = EXPERIMENTS_ROOT / "LATEST_STAGE17F_C_LATE_FUSION.txt"

START_NEW_RUN = True

SEED_LIST = [0, 1, 2, 3, 4]

TOP_N_CNN = 3
TOP_N_LORA = 3
TOP_N_FROZEN = 3

PAIR_WEIGHT_STEP = 0.05
TRIPLE_WEIGHT_STEP = 0.10

MIN_SENSITIVITY_GUARD = 0.75

VAL_SELECTION_SCORE_WEIGHTS = {
    "auc": 0.40,
    "balanced_accuracy": 0.30,
    "f1": 0.20,
    "mcc": 0.10,
}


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

    LATEST_STAGE17F_C_TXT.write_text(str(run_dir), encoding="utf-8")

    print(f"[NEW RUN] Stage 17F-C v3 run oluşturuldu: {run_dir}")

    return run_dir


def find_latest_run(latest_txt: Path, root: Path, required_file: str):
    if latest_txt.exists():
        p = Path(latest_txt.read_text(encoding="utf-8").strip())
        if p.exists() and (p / required_file).exists():
            return p

    runs = sorted([p for p in root.glob("run_*") if p.is_dir()])

    for r in reversed(runs):
        if (r / required_file).exists():
            return r

    raise FileNotFoundError(f"Uygun run bulunamadı: {root} / {required_file}")


# ============================================================
# 3. METRİKLER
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

    try:
        out[prefix + "accuracy"] = float(accuracy_score(y_true, y_pred))
    except Exception:
        out[prefix + "accuracy"] = float("nan")

    try:
        out[prefix + "balanced_accuracy"] = float(balanced_accuracy_score(y_true, y_pred))
    except Exception:
        out[prefix + "balanced_accuracy"] = float("nan")

    try:
        out[prefix + "sensitivity_recall"] = float(
            recall_score(y_true, y_pred, pos_label=1, zero_division=0)
        )
    except Exception:
        out[prefix + "sensitivity_recall"] = float("nan")

    try:
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        out[prefix + "specificity"] = float(tn / max(1, tn + fp))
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
        out[prefix + "precision"] = float(
            precision_score(y_true, y_pred, pos_label=1, zero_division=0)
        )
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
        out[prefix + "log_loss"] = float(
            log_loss(y_true, np.clip(probs, eps, 1 - eps), labels=[0, 1])
        )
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

    return float(best["threshold"]), rule


# ============================================================
# 4. STAGE RUN OKUMA
# ============================================================

def read_all_result_jsons(run_dir):
    rows = []

    runs_path = run_dir / "runs"

    if not runs_path.exists():
        raise FileNotFoundError(f"runs klasörü yok: {runs_path}")

    for p in runs_path.rglob("result.json"):
        try:
            r = read_json(p)
            r["_result_json_path"] = str(p)
            r["_exp_dir"] = str(p.parent)
            rows.append(r)
        except Exception:
            pass

    return pd.DataFrame(rows)


def load_stage_runs():
    stage17d_run = find_latest_run(
        LATEST_STAGE17D_TXT,
        STAGE17D_ROOT,
        "STAGE17D_EXPERIMENT_PLAN_LOCK.json"
    )

    stage17e_run = find_latest_run(
        LATEST_STAGE17E_TXT,
        STAGE17E_ROOT,
        "STAGE17E_DEVELOPMENT_ONLY_CNN_BASELINES_SUMMARY.json"
    )

    stage17f_a_run = find_latest_run(
        LATEST_STAGE17F_A_TXT,
        STAGE17F_A_ROOT,
        "STAGE17F_A_FROZEN_FOUNDATION_BASELINES_SUMMARY.json"
    )

    stage17f_b_run = find_latest_run(
        LATEST_STAGE17F_B_TXT,
        STAGE17F_B_ROOT,
        "STAGE17F_B_DINOV2_LORA_SUMMARY.json"
    )

    plan = read_json(stage17d_run / "STAGE17D_EXPERIMENT_PLAN_LOCK.json")
    protocol = plan.get("protocol", {})

    if protocol.get("locked_external_dataset") != ["UDIAT"]:
        raise RuntimeError("Stage17D locked external UDIAT değil.")

    if protocol.get("external_used_for_model_selection") is not False:
        raise RuntimeError("Stage17D protocol violation.")

    return stage17d_run, stage17e_run, stage17f_a_run, stage17f_b_run, plan


def make_model_records(stage17e_run, stage17f_a_run, stage17f_b_run):
    records = []

    cnn_df = read_all_result_jsons(stage17e_run)

    if cnn_df.empty:
        raise RuntimeError("Stage17E CNN result dosyaları okunamadı.")

    for _, r in cnn_df.iterrows():
        model_id = f"CNN::{r['config_name']}::{r['view_name']}"

        records.append({
            "family": "CNN",
            "model_id": model_id,
            "seed": int(r["seed"]),
            "exp_dir": r["_exp_dir"],
            "result_json_path": r["_result_json_path"],
            "val_score": float(r.get("final_val_selection_score_tuned", np.nan)),
            "val_auc": float(r.get("val_tuned_auc", np.nan)),
            "devtest_auc": float(r.get("development_test_tuned_auc", np.nan)),
        })

    frozen_df = read_all_result_jsons(stage17f_a_run)

    if frozen_df.empty:
        raise RuntimeError("Stage17F-A result dosyaları okunamadı.")

    for _, r in frozen_df.iterrows():
        model_id = f"FROZEN::{r['feature_name']}::{r['mlp_name']}"

        records.append({
            "family": "FROZEN",
            "model_id": model_id,
            "seed": int(r["seed"]),
            "exp_dir": r["_exp_dir"],
            "result_json_path": r["_result_json_path"],
            "val_score": float(r.get("final_val_selection_score_tuned", np.nan)),
            "val_auc": float(r.get("val_tuned_auc", np.nan)),
            "devtest_auc": float(r.get("development_test_tuned_auc", np.nan)),
        })

    lora_df = read_all_result_jsons(stage17f_b_run)

    if lora_df.empty:
        raise RuntimeError("Stage17F-B LoRA result dosyaları okunamadı.")

    for _, r in lora_df.iterrows():
        model_id = f"LORA::{r['config_name']}"

        records.append({
            "family": "LORA",
            "model_id": model_id,
            "seed": int(r["seed"]),
            "exp_dir": r["_exp_dir"],
            "result_json_path": r["_result_json_path"],
            "val_score": float(r.get("final_val_selection_score_tuned", np.nan)),
            "val_auc": float(r.get("val_tuned_auc", np.nan)),
            "devtest_auc": float(r.get("development_test_tuned_auc", np.nan)),
        })

    return pd.DataFrame(records)


def aggregate_model_records(records_df):
    rows = []

    for (family, model_id), g in records_df.groupby(["family", "model_id"]):
        rows.append({
            "family": family,
            "model_id": model_id,
            "n_seeds": int(len(g)),
            "val_score_mean": float(g["val_score"].mean()),
            "val_score_std": float(g["val_score"].std(ddof=1)) if len(g) > 1 else 0.0,
            "val_auc_mean": float(g["val_auc"].mean()),
            "devtest_auc_mean": float(g["devtest_auc"].mean()),
        })

    out = pd.DataFrame(rows)
    out = out.sort_values(["family", "val_score_mean"], ascending=[True, False]).reset_index(drop=True)

    return out


def choose_top_models(model_agg_df):
    cnn_top = (
        model_agg_df[model_agg_df["family"] == "CNN"]
        .sort_values("val_score_mean", ascending=False)
        .head(TOP_N_CNN)
        ["model_id"]
        .tolist()
    )

    lora_top = (
        model_agg_df[model_agg_df["family"] == "LORA"]
        .sort_values("val_score_mean", ascending=False)
        .head(TOP_N_LORA)
        ["model_id"]
        .tolist()
    )

    frozen_top = (
        model_agg_df[model_agg_df["family"] == "FROZEN"]
        .sort_values("val_score_mean", ascending=False)
        .head(TOP_N_FROZEN)
        ["model_id"]
        .tolist()
    )

    if len(cnn_top) == 0 or len(lora_top) == 0 or len(frozen_top) == 0:
        raise RuntimeError("Top source model listelerinden biri boş.")

    return cnn_top, lora_top, frozen_top


# ============================================================
# 5. PREDICTION HİZALAMA
# ============================================================

def read_prediction_files(exp_dir):
    exp_dir = Path(exp_dir)

    val_path = exp_dir / "predictions" / "val_predictions.csv"
    test_path = exp_dir / "predictions" / "development_test_predictions.csv"

    if not val_path.exists():
        raise FileNotFoundError(f"Val prediction bulunamadı: {val_path}")

    if not test_path.exists():
        raise FileNotFoundError(f"Test prediction bulunamadı: {test_path}")

    val_df = pd.read_csv(val_path)
    test_df = pd.read_csv(test_path)

    return val_df, test_df


def choose_key_col(df):
    priority_cols = [
        "original_image_path",
        "source_image_path",
        "image_path",
        "img_path",
        "path",
        "original_path",
        "image",
        "filename",
        "file_name",
        "case_id",
        "sample_id",
        "id",
    ]

    for c in priority_cols:
        if c in df.columns:
            return c

    if "roi_224_path" in df.columns:
        return "roi_224_path"

    if "whole_224_path" in df.columns:
        return "whole_224_path"

    return None


def prepare_pred_df(df, model_label):
    df = df.copy().reset_index(drop=True)

    if "y_true" not in df.columns:
        raise KeyError("Prediction dosyasında y_true yok.")

    if "prob_malignant" not in df.columns:
        raise KeyError("Prediction dosyasında prob_malignant yok.")

    key_col = choose_key_col(df)

    if key_col is not None:
        out = df[[key_col, "y_true", "prob_malignant"]].copy()
        out = out.rename(columns={
            key_col: "sample_key",
            "prob_malignant": f"prob__{model_label}",
            "y_true": f"y_true__{model_label}",
        })
        out["sample_key"] = out["sample_key"].astype(str)
        return out

    out = pd.DataFrame({
        "sample_key": [f"row_{i:06d}" for i in range(len(df))],
        f"y_true__{model_label}": df["y_true"].astype(int).values,
        f"prob__{model_label}": df["prob_malignant"].astype(float).values,
    })

    return out


def get_record(records_df, model_id, seed):
    g = records_df[(records_df["model_id"] == model_id) & (records_df["seed"] == seed)]

    if g.empty:
        return None

    return g.iloc[0].to_dict()


def load_aligned_predictions(records_df, model_ids, seed, split_name):
    raw_pred_dfs = []
    prepared_dfs = []

    for i, mid in enumerate(model_ids):
        r = get_record(records_df, mid, seed)

        if r is None:
            return None

        val_df, test_df = read_prediction_files(r["exp_dir"])
        pred_df = val_df if split_name == "val" else test_df
        pred_df = pred_df.copy().reset_index(drop=True)

        raw_pred_dfs.append(pred_df)
        prepared_dfs.append(prepare_pred_df(pred_df, f"m{i}"))

    # 1) Key-based merge
    merged = prepared_dfs[0].copy()

    for d in prepared_dfs[1:]:
        merged = merged.merge(d, on="sample_key", how="inner")

    y_cols = [c for c in merged.columns if c.startswith("y_true__")]

    if len(merged) > 0 and len(y_cols) == len(model_ids):
        y0 = merged[y_cols[0]].astype(int).values
        ok = True

        for c in y_cols[1:]:
            if not np.array_equal(y0, merged[c].astype(int).values):
                ok = False
                break

        if ok:
            prob_cols = [f"prob__m{i}" for i in range(len(model_ids))]
            return {
                "df": merged,
                "y_true": y0,
                "prob_cols": prob_cols,
                "alignment_method": "sample_key_merge",
            }

    # 2) Row-order fallback
    lengths = [len(x) for x in raw_pred_dfs]

    if len(set(lengths)) != 1:
        raise RuntimeError(
            f"Prediction uzunlukları farklı. Row fallback yapılamaz. "
            f"model_ids={model_ids}, seed={seed}, split={split_name}, lengths={lengths}"
        )

    y_arrays = []

    for pred_df in raw_pred_dfs:
        y_arrays.append(pred_df["y_true"].astype(int).values)

    y0 = y_arrays[0]

    for y in y_arrays[1:]:
        if not np.array_equal(y0, y):
            raise RuntimeError(
                f"Row-order fallback başarısız: y_true sıraları farklı. "
                f"model_ids={model_ids}, seed={seed}, split={split_name}"
            )

    out = pd.DataFrame({
        "sample_key": [f"row_{i:06d}" for i in range(lengths[0])]
    })

    for i, pred_df in enumerate(raw_pred_dfs):
        out[f"y_true__m{i}"] = pred_df["y_true"].astype(int).values
        out[f"prob__m{i}"] = pred_df["prob_malignant"].astype(float).values

    prob_cols = [f"prob__m{i}" for i in range(len(model_ids))]

    return {
        "df": out,
        "y_true": y0,
        "prob_cols": prob_cols,
        "alignment_method": "row_order_fallback_ytrue_checked",
    }


# ============================================================
# 6. FUSION
# ============================================================

def pair_weights(step=0.05):
    vals = np.round(np.arange(0.0, 1.0 + 1e-9, step), 4)
    return [(float(w), float(round(1.0 - w, 4))) for w in vals]


def triple_weights(step=0.10):
    vals = np.round(np.arange(0.0, 1.0 + 1e-9, step), 4)

    weights = []

    for w1 in vals:
        for w2 in vals:
            w3 = 1.0 - w1 - w2

            if w3 < -1e-9:
                continue

            if w3 < 0:
                w3 = 0.0

            weights.append((float(w1), float(w2), float(round(w3, 4))))

    uniq = []
    seen = set()

    for w in weights:
        key = tuple(round(x, 4) for x in w)

        if key not in seen:
            uniq.append(w)
            seen.add(key)

    return uniq


def fuse_probs(pred_pack, weights):
    df = pred_pack["df"]
    prob_cols = pred_pack["prob_cols"]

    probs = np.zeros(len(df), dtype=float)

    for w, c in zip(weights, prob_cols):
        probs += float(w) * df[c].astype(float).values

    return np.clip(probs, 0.0, 1.0)


def search_best_fusion_on_val(y_true, val_pack, weights):
    rows = []

    for w in weights:
        probs = fuse_probs(val_pack, w)
        best_th, threshold_rule = select_threshold_on_val(y_true, probs)

        m = compute_metrics_from_probs(
            y_true=y_true,
            probs=probs,
            threshold=best_th,
            prefix="val_tuned_",
        )

        score = val_selection_score(m, prefix="val_tuned_")

        row = {
            "weights": json.dumps([float(x) for x in w]),
            "threshold": float(best_th),
            "threshold_rule": threshold_rule,
            "selection_score": float(score),
        }

        row.update(m)
        rows.append(row)

    df = pd.DataFrame(rows)

    if df.empty:
        raise RuntimeError("Fusion weight search boş döndü.")

    df = df.sort_values(
        ["selection_score", "val_tuned_auc", "val_tuned_balanced_accuracy", "val_tuned_f1"],
        ascending=[False, False, False, False],
    ).reset_index(drop=True)

    return df.iloc[0].to_dict()


def build_fusion_candidates(cnn_top, lora_top, frozen_top):
    candidates = []

    for cnn in cnn_top:
        for lora in lora_top:
            candidates.append({
                "fusion_id": f"PAIR_CNN_LORA::{cnn} + {lora}",
                "fusion_type": "PAIR_CNN_LORA",
                "model_ids": [cnn, lora],
            })

    for lora in lora_top:
        for frozen in frozen_top:
            candidates.append({
                "fusion_id": f"PAIR_LORA_FROZEN::{lora} + {frozen}",
                "fusion_type": "PAIR_LORA_FROZEN",
                "model_ids": [lora, frozen],
            })

    for cnn in cnn_top:
        for lora in lora_top:
            for frozen in frozen_top:
                candidates.append({
                    "fusion_id": f"TRIPLE_CNN_LORA_FROZEN::{cnn} + {lora} + {frozen}",
                    "fusion_type": "TRIPLE_CNN_LORA_FROZEN",
                    "model_ids": [cnn, lora, frozen],
                })

    return candidates


def evaluate_fusion_candidate(candidate, records_df, seed):
    model_ids = candidate["model_ids"]
    n_models = len(model_ids)

    val_pack = load_aligned_predictions(records_df, model_ids, seed, split_name="val")
    test_pack = load_aligned_predictions(records_df, model_ids, seed, split_name="test")

    if val_pack is None or test_pack is None:
        return None

    if n_models == 2:
        weights = pair_weights(PAIR_WEIGHT_STEP)
    elif n_models == 3:
        weights = triple_weights(TRIPLE_WEIGHT_STEP)
    else:
        raise ValueError("Sadece pair/triple fusion desteklenir.")

    best = search_best_fusion_on_val(
        y_true=val_pack["y_true"],
        val_pack=val_pack,
        weights=weights,
    )

    best_weights = tuple(json.loads(best["weights"]))
    best_threshold = float(best["threshold"])

    val_probs = fuse_probs(val_pack, best_weights)
    test_probs = fuse_probs(test_pack, best_weights)

    val_metrics = compute_metrics_from_probs(
        y_true=val_pack["y_true"],
        probs=val_probs,
        threshold=best_threshold,
        prefix="val_tuned_",
    )

    test_metrics = compute_metrics_from_probs(
        y_true=test_pack["y_true"],
        probs=test_probs,
        threshold=best_threshold,
        prefix="development_test_tuned_",
    )

    final_val_score = val_selection_score(val_metrics, prefix="val_tuned_")

    row = {
        "fusion_id": candidate["fusion_id"],
        "fusion_type": candidate["fusion_type"],
        "model_ids": " || ".join(model_ids),
        "n_models": int(n_models),
        "seed": int(seed),
        "weights": json.dumps([float(x) for x in best_weights]),
        "threshold": float(best_threshold),
        "threshold_rule": best["threshold_rule"],
        "alignment_val": val_pack.get("alignment_method", ""),
        "alignment_test": test_pack.get("alignment_method", ""),
        "final_val_selection_score_tuned": float(final_val_score),
        "external_udiat_used": False,
    }

    row.update(val_metrics)
    row.update(test_metrics)

    return row


# ============================================================
# 7. AGGREGATION
# ============================================================

def mean_std_ci(series):
    vals = pd.to_numeric(series, errors="coerce").dropna().values.astype(float)

    if len(vals) == 0:
        return {"mean": np.nan, "std": np.nan, "ci95": np.nan, "n": 0}

    mean = float(np.mean(vals))
    std = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    ci95 = float(1.96 * std / math.sqrt(len(vals))) if len(vals) > 1 else 0.0

    return {"mean": mean, "std": std, "ci95": ci95, "n": int(len(vals))}


def aggregate_fusion_results(per_seed_df):
    if per_seed_df.empty:
        return pd.DataFrame()

    metric_cols = [
        "final_val_selection_score_tuned",
        "val_tuned_auc",
        "val_tuned_balanced_accuracy",
        "val_tuned_sensitivity_recall",
        "val_tuned_specificity",
        "val_tuned_f1",
        "val_tuned_mcc",
        "val_tuned_ece15",
        "development_test_tuned_auc",
        "development_test_tuned_balanced_accuracy",
        "development_test_tuned_sensitivity_recall",
        "development_test_tuned_specificity",
        "development_test_tuned_f1",
        "development_test_tuned_mcc",
        "development_test_tuned_ece15",
        "threshold",
    ]

    rows = []

    group_cols = ["fusion_id", "fusion_type", "model_ids", "n_models"]

    for keys, g in per_seed_df.groupby(group_cols):
        row = {
            "fusion_id": keys[0],
            "fusion_type": keys[1],
            "model_ids": keys[2],
            "n_models": int(keys[3]),
            "n_seeds": int(len(g)),
            "seeds": ",".join(str(int(x)) for x in sorted(g["seed"].unique().tolist())),
        }

        row["weights_by_seed"] = " | ".join(
            f"seed{int(r['seed'])}:{r['weights']}"
            for _, r in g.sort_values("seed").iterrows()
        )

        if "alignment_val" in g.columns:
            row["alignment_val_modes"] = " | ".join(sorted(g["alignment_val"].astype(str).unique().tolist()))

        if "alignment_test" in g.columns:
            row["alignment_test_modes"] = " | ".join(sorted(g["alignment_test"].astype(str).unique().tolist()))

        for m in metric_cols:
            if m in g.columns:
                stats = mean_std_ci(g[m])
                row[f"{m}_mean"] = stats["mean"]
                row[f"{m}_std"] = stats["std"]
                row[f"{m}_ci95"] = stats["ci95"]

        rows.append(row)

    out = pd.DataFrame(rows)

    if not out.empty:
        out = out.sort_values("final_val_selection_score_tuned_mean", ascending=False).reset_index(drop=True)

    return out


def make_summary(per_seed_df, aggregate_df, model_agg_df, cnn_top, lora_top, frozen_top, errors, runtime_sec):
    summary = {
        "stage": "stage17f_c_development_only_late_fusion_v3",
        "created_at": now_str(),
        "external_udiat_used": False,
        "protocol_note": (
            "This stage uses only development validation/test predictions. "
            "UDIAT locked external data is not read and not evaluated."
        ),
        "n_completed_fusion_seed_runs": int(len(per_seed_df)),
        "n_errors": int(len(errors)),
        "runtime_sec": float(runtime_sec),
        "runtime_human": human_time(runtime_sec),
        "top_source_models": {
            "cnn_top": cnn_top,
            "lora_top": lora_top,
            "frozen_top": frozen_top,
        },
        "source_model_aggregate": model_agg_df.to_dict("records"),
        "top_fusion_by_validation_selection_score": [],
    }

    if not aggregate_df.empty:
        cols = [
            "fusion_id",
            "fusion_type",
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
            "threshold_mean",
            "weights_by_seed",
            "alignment_val_modes",
            "alignment_test_modes",
        ]

        available = [c for c in cols if c in aggregate_df.columns]
        summary["top_fusion_by_validation_selection_score"] = (
            aggregate_df[available].head(20).to_dict("records")
        )

    return summary


# ============================================================
# 8. ANA PROGRAM
# ============================================================

def main():
    t0 = time.time()

    run_dir = init_run_dir()

    table_dir = run_dir / "tables"
    ensure_dirs(table_dir)

    header("DuoFusion-BUS Stage 17F-C v3 - Development-only Late Fusion")

    stage17d_run, stage17e_run, stage17f_a_run, stage17f_b_run, plan = load_stage_runs()

    print(f"PROJECT_ROOT : {PROJECT_ROOT}")
    print(f"RUN_DIR      : {run_dir}")
    print(f"Stage17D run : {stage17d_run}")
    print(f"Stage17E run : {stage17e_run}")
    print(f"Stage17F-A   : {stage17f_a_run}")
    print(f"Stage17F-B   : {stage17f_b_run}")
    print("UDIAT        : NOT READ / NOT EVALUATED")

    write_json(
        run_dir / "run_config.json",
        {
            "stage": "stage17f_c_development_only_late_fusion_v3",
            "created_at": now_str(),
            "stage17d_run": str(stage17d_run),
            "stage17e_run": str(stage17e_run),
            "stage17f_a_run": str(stage17f_a_run),
            "stage17f_b_run": str(stage17f_b_run),
            "top_n_cnn": TOP_N_CNN,
            "top_n_lora": TOP_N_LORA,
            "top_n_frozen": TOP_N_FROZEN,
            "pair_weight_step": PAIR_WEIGHT_STEP,
            "triple_weight_step": TRIPLE_WEIGHT_STEP,
            "external_udiat_used": False,
            "important_rule": (
                "This stage must not read or evaluate UDIAT. "
                "It only uses development validation/test predictions from prior development-only stages."
            ),
            "v3_fix": "No long per-candidate prediction folders are created.",
        },
    )

    header("1) Önceki stage result dosyaları okunuyor")

    records_df = make_model_records(stage17e_run, stage17f_a_run, stage17f_b_run)

    records_path = table_dir / "stage17f_c_source_model_records.csv"
    records_df.to_csv(records_path, index=False, encoding="utf-8-sig")

    model_agg_df = aggregate_model_records(records_df)

    model_agg_path = table_dir / "stage17f_c_source_model_aggregate.csv"
    model_agg_df.to_csv(model_agg_path, index=False, encoding="utf-8-sig")

    print("\nSource model aggregate:")
    print(model_agg_df.to_string(index=False))

    cnn_top, lora_top, frozen_top = choose_top_models(model_agg_df)

    print("\nSelected top source models:")
    print("CNN top   :", cnn_top)
    print("LoRA top  :", lora_top)
    print("Frozen top:", frozen_top)

    header("2) Fusion adayları oluşturuluyor")

    candidates = build_fusion_candidates(cnn_top, lora_top, frozen_top)

    candidates_df = pd.DataFrame(candidates)
    candidates_path = table_dir / "stage17f_c_fusion_candidates.csv"
    candidates_df.to_csv(candidates_path, index=False, encoding="utf-8-sig")

    print(f"Fusion candidate sayısı: {len(candidates)}")
    print(f"Beklenen seed-level fusion sayısı: {len(candidates) * len(SEED_LIST)}")

    header("3) Validation üzerinde ağırlık/threshold seçimi, dev-test report-only")

    rows = []
    errors = []

    total = len(candidates) * len(SEED_LIST)
    counter = 0

    for cand in candidates:
        for seed in SEED_LIST:
            counter += 1

            print(
                f"[FUSION] {counter}/{total} | "
                f"{cand['fusion_type']} | seed={seed}",
                flush=True,
            )

            try:
                row = evaluate_fusion_candidate(
                    candidate=cand,
                    records_df=records_df,
                    seed=seed,
                )

                if row is not None:
                    rows.append(row)

            except Exception as e:
                err = {
                    "fusion_id": cand["fusion_id"],
                    "fusion_type": cand["fusion_type"],
                    "model_ids": " || ".join(cand["model_ids"]),
                    "seed": int(seed),
                    "error": str(e),
                }
                errors.append(err)
                print(f"[FUSION WARNING] aday atlandı: {cand['fusion_type']} seed={seed} | {e}")

            if counter % 20 == 0:
                partial_df = pd.DataFrame(rows)
                partial_df.to_csv(
                    table_dir / "stage17f_c_per_seed_fusion_results_partial.csv",
                    index=False,
                    encoding="utf-8-sig"
                )

                partial_agg = aggregate_fusion_results(partial_df)
                partial_agg.to_csv(
                    table_dir / "stage17f_c_aggregate_fusion_results_partial.csv",
                    index=False,
                    encoding="utf-8-sig"
                )

                pd.DataFrame(errors).to_csv(
                    table_dir / "stage17f_c_fusion_errors_partial.csv",
                    index=False,
                    encoding="utf-8-sig"
                )

    per_seed_df = pd.DataFrame(rows)

    per_seed_path = table_dir / "stage17f_c_per_seed_fusion_results.csv"
    per_seed_df.to_csv(per_seed_path, index=False, encoding="utf-8-sig")

    aggregate_df = aggregate_fusion_results(per_seed_df)

    aggregate_path = table_dir / "stage17f_c_aggregate_fusion_results.csv"
    aggregate_df.to_csv(aggregate_path, index=False, encoding="utf-8-sig")

    error_path = table_dir / "stage17f_c_fusion_errors.csv"

    if errors:
        pd.DataFrame(errors).to_csv(error_path, index=False, encoding="utf-8-sig")
    else:
        pd.DataFrame(columns=["fusion_id", "fusion_type", "model_ids", "seed", "error"]).to_csv(
            error_path,
            index=False,
            encoding="utf-8-sig"
        )

    header("4) Final özet")

    runtime_sec = time.time() - t0

    print(f"\nTamamlanan seed-level fusion sayısı: {len(per_seed_df)}")
    print(f"Hatalı/atlanmış fusion sayısı: {len(errors)}")
    print(f"Süre: {human_time(runtime_sec)}")

    print("\nTop fusion results:")

    if not aggregate_df.empty:
        show_cols = [
            "fusion_type",
            "n_seeds",
            "final_val_selection_score_tuned_mean",
            "val_tuned_auc_mean",
            "val_tuned_balanced_accuracy_mean",
            "development_test_tuned_auc_mean",
            "development_test_tuned_balanced_accuracy_mean",
            "alignment_val_modes",
            "alignment_test_modes",
        ]
        show_cols = [c for c in show_cols if c in aggregate_df.columns]
        print(aggregate_df[show_cols].head(15).to_string(index=False))
    else:
        print("Fusion sonucu yok. Hata dosyasına bakın:")
        print(error_path)

    summary = make_summary(
        per_seed_df=per_seed_df,
        aggregate_df=aggregate_df,
        model_agg_df=model_agg_df,
        cnn_top=cnn_top,
        lora_top=lora_top,
        frozen_top=frozen_top,
        errors=errors,
        runtime_sec=runtime_sec,
    )

    summary["outputs"] = {
        "source_model_records": str(records_path),
        "source_model_aggregate": str(model_agg_path),
        "fusion_candidates": str(candidates_path),
        "per_seed_fusion_results": str(per_seed_path),
        "aggregate_fusion_results": str(aggregate_path),
        "fusion_errors": str(error_path),
        "run_dir": str(run_dir),
    }

    summary_path = run_dir / "STAGE17F_C_LATE_FUSION_SUMMARY.json"
    write_json(summary_path, summary)

    md_lines = []
    md_lines.append("# Stage 17F-C Development-only Late Fusion v3")
    md_lines.append("")
    md_lines.append("## Protocol")
    md_lines.append("")
    md_lines.append("- Development validation/test predictions only")
    md_lines.append("- UDIAT locked external: **not read, not evaluated**")
    md_lines.append("- v3 fix: no long per-candidate prediction folders")
    md_lines.append("")
    md_lines.append("## Source top models")
    md_lines.append("")
    md_lines.append(f"- CNN top: `{cnn_top}`")
    md_lines.append(f"- LoRA top: `{lora_top}`")
    md_lines.append(f"- Frozen top: `{frozen_top}`")
    md_lines.append("")
    md_lines.append("## Completed fusion runs")
    md_lines.append("")
    md_lines.append(f"- Seed-level completed fusion runs: {len(per_seed_df)}")
    md_lines.append(f"- Fusion errors/skipped: {len(errors)}")
    md_lines.append(f"- Runtime: {human_time(runtime_sec)}")
    md_lines.append("")
    md_lines.append("## Top fusion configurations")
    md_lines.append("")

    if not aggregate_df.empty:
        show_cols = [
            "fusion_id",
            "fusion_type",
            "n_seeds",
            "final_val_selection_score_tuned_mean",
            "val_tuned_auc_mean",
            "val_tuned_balanced_accuracy_mean",
            "development_test_tuned_auc_mean",
            "development_test_tuned_balanced_accuracy_mean",
        ]
        show_cols = [c for c in show_cols if c in aggregate_df.columns]

        try:
            md_lines.append(aggregate_df[show_cols].head(10).to_markdown(index=False))
        except Exception:
            md_lines.append(aggregate_df[show_cols].head(10).to_string(index=False))
    else:
        md_lines.append("No fusion results.")

    md_path = run_dir / "STAGE17F_C_LATE_FUSION_SUMMARY.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    readme = [
        "DuoFusion-BUS Stage 17F-C v3 - Development-only Late Fusion",
        "=" * 110,
        "",
        f"Run dir: {run_dir}",
        "",
        "This stage uses only development validation/test predictions.",
        "UDIAT locked external is NOT read and NOT evaluated.",
        "",
        "Main outputs:",
        f"- {summary_path}",
        f"- {md_path}",
        f"- {per_seed_path}",
        f"- {aggregate_path}",
        f"- {candidates_path}",
        f"- {error_path}",
    ]

    (run_dir / "README_STAGE17F_C.txt").write_text("\n".join(readme), encoding="utf-8")

    complete_flag = run_dir / "RUN_COMPLETED.flag"
    complete_flag.write_text(f"completed_at={now_str()}\n", encoding="utf-8")

    header("STAGE 17F-C v3 TAMAMLANDI")

    print(f"Tüm çıktılar burada:\n{run_dir}")

    print("\nBana özellikle şu dosyaları gönderin:")
    print("1) STAGE17F_C_LATE_FUSION_SUMMARY.json")
    print("2) STAGE17F_C_LATE_FUSION_SUMMARY.md")
    print("3) tables/stage17f_c_source_model_aggregate.csv")
    print("4) tables/stage17f_c_fusion_candidates.csv")
    print("5) tables/stage17f_c_per_seed_fusion_results.csv")
    print("6) tables/stage17f_c_aggregate_fusion_results.csv")
    print("7) tables/stage17f_c_fusion_errors.csv")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("\n[STAGE17F-C v3 HATA]")
        print(str(e))
        print(traceback.format_exc())
        raise