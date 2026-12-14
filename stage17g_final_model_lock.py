# -*- coding: utf-8 -*-
"""
DuoFusion-BUS
Stage 17G - Final Model Lock

Amaç:
- Stage 17F-C sonuçlarına göre final modeli kilitler.
- UDIAT locked external verisini OKUMAZ ve DEĞERLENDİRMEZ.
- Final model, fusion bileşenleri, seed-specific ağırlıklar ve ensemble threshold sadece development validation ile belirlenir.
- Stage 17H'de bu kilit dosyası kullanılacak ve UDIAT bir kez değerlendirilecek.

Seçim kuralı:
- Stage17F-C aggregate sonuçlarında final_val_selection_score_tuned_mean en yüksek fusion seçilir.
- Sonra seçilen fusion için 5 seed prediction ortalaması alınır.
- Ensemble threshold yalnızca development validation üzerinde seçilir.
- Development test yalnızca report-only hesaplanır.

Çalıştırma:
C:\\Users\\Alper\\anaconda3\\envs\\gleamdr\\python.exe ".\\deneyler\\stage17g_final_model_lock.py"
"""

from pathlib import Path
import os
from datetime import datetime
import json
import math
import traceback
import warnings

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

STAGE17F_C_ROOT = EXPERIMENTS_ROOT / "stage17f_c_development_only_late_fusion_outputs"
LATEST_STAGE17F_C_TXT = EXPERIMENTS_ROOT / "LATEST_STAGE17F_C_LATE_FUSION.txt"

OUT_ROOT = EXPERIMENTS_ROOT / "stage17g_final_model_lock_outputs"
LATEST_STAGE17G_TXT = EXPERIMENTS_ROOT / "LATEST_STAGE17G_FINAL_MODEL_LOCK.txt"

START_NEW_RUN = True

SEED_LIST = [0, 1, 2, 3, 4]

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


def init_run_dir():
    ensure_dirs(OUT_ROOT)

    run_dir = OUT_ROOT / ("run_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    ensure_dirs(run_dir)

    LATEST_STAGE17G_TXT.write_text(str(run_dir), encoding="utf-8")

    print(f"[NEW RUN] Stage 17G run oluşturuldu: {run_dir}")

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


def safe_float(x):
    try:
        if pd.isna(x):
            return None
        return float(x)
    except Exception:
        return None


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

    return float(best["threshold"]), rule, df


# ============================================================
# 4. STAGE 17D / 17F-C OKUMA
# ============================================================

def load_inputs():
    stage17d_run = find_latest_run(
        LATEST_STAGE17D_TXT,
        STAGE17D_ROOT,
        "STAGE17D_EXPERIMENT_PLAN_LOCK.json"
    )

    stage17f_c_run = find_latest_run(
        LATEST_STAGE17F_C_TXT,
        STAGE17F_C_ROOT,
        "STAGE17F_C_LATE_FUSION_SUMMARY.json"
    )

    plan = read_json(stage17d_run / "STAGE17D_EXPERIMENT_PLAN_LOCK.json")
    protocol = plan.get("protocol", {})

    if protocol.get("locked_external_dataset") != ["UDIAT"]:
        raise RuntimeError("Stage17D locked external UDIAT değil.")

    if protocol.get("external_used_for_model_selection") is not False:
        raise RuntimeError("Stage17D protocol violation.")

    summary = read_json(stage17f_c_run / "STAGE17F_C_LATE_FUSION_SUMMARY.json")

    if summary.get("external_udiat_used") is not False:
        raise RuntimeError("Stage17F-C summary external_udiat_used false değil.")

    tables_dir = stage17f_c_run / "tables"

    aggregate_path = tables_dir / "stage17f_c_aggregate_fusion_results.csv"
    per_seed_path = tables_dir / "stage17f_c_per_seed_fusion_results.csv"
    source_records_path = tables_dir / "stage17f_c_source_model_records.csv"

    for p in [aggregate_path, per_seed_path, source_records_path]:
        if not p.exists():
            raise FileNotFoundError(f"Gerekli dosya yok: {p}")

    aggregate_df = pd.read_csv(aggregate_path)
    per_seed_df = pd.read_csv(per_seed_path)
    source_records_df = pd.read_csv(source_records_path)

    if aggregate_df.empty:
        raise RuntimeError("Stage17F-C aggregate fusion sonuçları boş.")

    if per_seed_df.empty:
        raise RuntimeError("Stage17F-C per-seed fusion sonuçları boş.")

    return stage17d_run, stage17f_c_run, plan, summary, aggregate_df, per_seed_df, source_records_df


def select_final_fusion(aggregate_df):
    sort_col = "final_val_selection_score_tuned_mean"

    if sort_col not in aggregate_df.columns:
        raise KeyError(f"Aggregate içinde {sort_col} yok.")

    aggregate_df = aggregate_df.sort_values(sort_col, ascending=False).reset_index(drop=True)

    selected = aggregate_df.iloc[0].to_dict()

    return selected


# ============================================================
# 5. PREDICTION OKUMA VE HİZALAMA
# ============================================================

def read_prediction_files(exp_dir):
    exp_dir = Path(exp_dir)

    val_path = exp_dir / "predictions" / "val_predictions.csv"
    test_path = exp_dir / "predictions" / "development_test_predictions.csv"

    if not val_path.exists():
        raise FileNotFoundError(f"Val prediction bulunamadı: {val_path}")

    if not test_path.exists():
        raise FileNotFoundError(f"Test prediction bulunamadı: {test_path}")

    return pd.read_csv(val_path), pd.read_csv(test_path)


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


def get_source_record(source_records_df, model_id, seed):
    g = source_records_df[
        (source_records_df["model_id"] == model_id)
        & (source_records_df["seed"].astype(int) == int(seed))
    ]

    if g.empty:
        raise RuntimeError(f"Source record bulunamadı: model_id={model_id}, seed={seed}")

    return g.iloc[0].to_dict()


def load_aligned_predictions(source_records_df, model_ids, seed, split_name):
    raw_pred_dfs = []
    prepared_dfs = []

    for i, model_id in enumerate(model_ids):
        r = get_source_record(source_records_df, model_id, seed)
        val_df, test_df = read_prediction_files(r["exp_dir"])

        pred_df = val_df if split_name == "val" else test_df
        pred_df = pred_df.copy().reset_index(drop=True)

        raw_pred_dfs.append(pred_df)
        prepared_dfs.append(prepare_pred_df(pred_df, f"m{i}"))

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

    lengths = [len(x) for x in raw_pred_dfs]

    if len(set(lengths)) != 1:
        raise RuntimeError(
            f"Prediction uzunlukları farklı. Row fallback yapılamaz. "
            f"model_ids={model_ids}, seed={seed}, split={split_name}, lengths={lengths}"
        )

    y_arrays = [x["y_true"].astype(int).values for x in raw_pred_dfs]
    y0 = y_arrays[0]

    for y in y_arrays[1:]:
        if not np.array_equal(y0, y):
            raise RuntimeError(
                f"Row-order fallback başarısız: y_true farklı. "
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


def fuse_probs(pred_pack, weights):
    df = pred_pack["df"]
    prob_cols = pred_pack["prob_cols"]

    probs = np.zeros(len(df), dtype=float)

    for w, c in zip(weights, prob_cols):
        probs += float(w) * df[c].astype(float).values

    return np.clip(probs, 0.0, 1.0)


def parse_model_ids(model_ids_str):
    return [x.strip() for x in str(model_ids_str).split("||")]


def parse_weights(weights_str):
    return [float(x) for x in json.loads(str(weights_str))]


# ============================================================
# 6. FINAL LOCK ENSEMBLE
# ============================================================

def build_locked_ensemble_predictions(selected_fusion, per_seed_df, source_records_df):
    fusion_id = selected_fusion["fusion_id"]

    selected_seed_rows = per_seed_df[per_seed_df["fusion_id"] == fusion_id].copy()

    if selected_seed_rows.empty:
        raise RuntimeError("Seçilen fusion için per-seed satır bulunamadı.")

    selected_seed_rows["seed"] = selected_seed_rows["seed"].astype(int)
    selected_seed_rows = selected_seed_rows.sort_values("seed").reset_index(drop=True)

    if sorted(selected_seed_rows["seed"].tolist()) != SEED_LIST:
        raise RuntimeError(
            f"Seçilen fusion için seed listesi beklenenden farklı: {selected_seed_rows['seed'].tolist()}"
        )

    seed_val_probs = []
    seed_test_probs = []
    seed_thresholds = []
    seed_specs = []

    val_sample_key = None
    test_sample_key = None
    y_val = None
    y_test = None

    alignment_modes = []

    for _, row in selected_seed_rows.iterrows():
        seed = int(row["seed"])
        model_ids = parse_model_ids(row["model_ids"])
        weights = parse_weights(row["weights"])
        seed_threshold = float(row["threshold"])

        val_pack = load_aligned_predictions(
            source_records_df=source_records_df,
            model_ids=model_ids,
            seed=seed,
            split_name="val",
        )

        test_pack = load_aligned_predictions(
            source_records_df=source_records_df,
            model_ids=model_ids,
            seed=seed,
            split_name="test",
        )

        val_probs = fuse_probs(val_pack, weights)
        test_probs = fuse_probs(test_pack, weights)

        if val_sample_key is None:
            val_sample_key = val_pack["df"]["sample_key"].astype(str).values
            y_val = val_pack["y_true"]
        else:
            if not np.array_equal(val_sample_key, val_pack["df"]["sample_key"].astype(str).values):
                raise RuntimeError(f"Val sample_key seedler arasında farklı: seed={seed}")
            if not np.array_equal(y_val, val_pack["y_true"]):
                raise RuntimeError(f"Val y_true seedler arasında farklı: seed={seed}")

        if test_sample_key is None:
            test_sample_key = test_pack["df"]["sample_key"].astype(str).values
            y_test = test_pack["y_true"]
        else:
            if not np.array_equal(test_sample_key, test_pack["df"]["sample_key"].astype(str).values):
                raise RuntimeError(f"Test sample_key seedler arasında farklı: seed={seed}")
            if not np.array_equal(y_test, test_pack["y_true"]):
                raise RuntimeError(f"Test y_true seedler arasında farklı: seed={seed}")

        seed_val_probs.append(val_probs)
        seed_test_probs.append(test_probs)
        seed_thresholds.append(seed_threshold)

        alignment_modes.append({
            "seed": seed,
            "val_alignment": val_pack.get("alignment_method", ""),
            "test_alignment": test_pack.get("alignment_method", ""),
        })

        seed_specs.append({
            "seed": seed,
            "model_ids": model_ids,
            "weights": weights,
            "seed_threshold_from_stage17f_c": seed_threshold,
        })

    seed_val_probs = np.vstack(seed_val_probs)
    seed_test_probs = np.vstack(seed_test_probs)

    ensemble_val_probs = seed_val_probs.mean(axis=0)
    ensemble_test_probs = seed_test_probs.mean(axis=0)

    return {
        "fusion_id": fusion_id,
        "fusion_type": selected_fusion.get("fusion_type", ""),
        "seed_specs": seed_specs,
        "alignment_modes": alignment_modes,
        "val_sample_key": val_sample_key,
        "test_sample_key": test_sample_key,
        "y_val": y_val,
        "y_test": y_test,
        "seed_val_probs": seed_val_probs,
        "seed_test_probs": seed_test_probs,
        "ensemble_val_probs": ensemble_val_probs,
        "ensemble_test_probs": ensemble_test_probs,
        "seed_thresholds": seed_thresholds,
    }


# ============================================================
# 7. ANA PROGRAM
# ============================================================

def main():
    run_dir = init_run_dir()

    table_dir = run_dir / "tables"
    pred_dir = run_dir / "predictions"
    ensure_dirs(table_dir, pred_dir)

    header("DuoFusion-BUS Stage 17G - Final Model Lock")

    (
        stage17d_run,
        stage17f_c_run,
        plan,
        stage17f_c_summary,
        aggregate_df,
        per_seed_df,
        source_records_df,
    ) = load_inputs()

    print(f"PROJECT_ROOT : {PROJECT_ROOT}")
    print(f"RUN_DIR      : {run_dir}")
    print(f"Stage17D run : {stage17d_run}")
    print(f"Stage17F-C   : {stage17f_c_run}")
    print("UDIAT        : NOT READ / NOT EVALUATED")

    selected_fusion = select_final_fusion(aggregate_df)

    print("\nSeçilen final fusion:")
    print(f"fusion_id : {selected_fusion['fusion_id']}")
    print(f"fusion_type : {selected_fusion.get('fusion_type')}")
    print(f"val_score_mean : {selected_fusion.get('final_val_selection_score_tuned_mean')}")
    print(f"val_auc_mean   : {selected_fusion.get('val_tuned_auc_mean')}")
    print(f"devtest_auc_mean: {selected_fusion.get('development_test_tuned_auc_mean')}")

    lock_pack = build_locked_ensemble_predictions(
        selected_fusion=selected_fusion,
        per_seed_df=per_seed_df,
        source_records_df=source_records_df,
    )

    ensemble_threshold, threshold_rule, threshold_search_df = select_threshold_on_val(
        y_true=lock_pack["y_val"],
        probs=lock_pack["ensemble_val_probs"],
    )

    val_metrics = compute_metrics_from_probs(
        y_true=lock_pack["y_val"],
        probs=lock_pack["ensemble_val_probs"],
        threshold=ensemble_threshold,
        prefix="locked_val_",
    )

    test_metrics = compute_metrics_from_probs(
        y_true=lock_pack["y_test"],
        probs=lock_pack["ensemble_test_probs"],
        threshold=ensemble_threshold,
        prefix="locked_development_test_",
    )

    locked_val_score = val_selection_score(val_metrics, prefix="locked_val_")

    print("\nLocked ensemble validation:")
    print(f"AUC  : {val_metrics['locked_val_auc']:.6f}")
    print(f"BAcc : {val_metrics['locked_val_balanced_accuracy']:.6f}")
    print(f"F1   : {val_metrics['locked_val_f1']:.6f}")
    print(f"MCC  : {val_metrics['locked_val_mcc']:.6f}")
    print(f"Score: {locked_val_score:.6f}")
    print(f"Threshold: {ensemble_threshold:.6f}")

    print("\nLocked ensemble development-test report-only:")
    print(f"AUC  : {test_metrics['locked_development_test_auc']:.6f}")
    print(f"BAcc : {test_metrics['locked_development_test_balanced_accuracy']:.6f}")
    print(f"F1   : {test_metrics['locked_development_test_f1']:.6f}")
    print(f"MCC  : {test_metrics['locked_development_test_mcc']:.6f}")

    # Prediction dosyaları
    val_pred_df = pd.DataFrame({
        "sample_key": lock_pack["val_sample_key"],
        "y_true": lock_pack["y_val"],
        "prob_malignant_locked_ensemble": lock_pack["ensemble_val_probs"],
        "pred_locked": (lock_pack["ensemble_val_probs"] >= ensemble_threshold).astype(int),
    })

    test_pred_df = pd.DataFrame({
        "sample_key": lock_pack["test_sample_key"],
        "y_true": lock_pack["y_test"],
        "prob_malignant_locked_ensemble": lock_pack["ensemble_test_probs"],
        "pred_locked": (lock_pack["ensemble_test_probs"] >= ensemble_threshold).astype(int),
    })

    val_pred_path = pred_dir / "locked_validation_predictions.csv"
    test_pred_path = pred_dir / "locked_development_test_predictions.csv"

    val_pred_df.to_csv(val_pred_path, index=False, encoding="utf-8-sig")
    test_pred_df.to_csv(test_pred_path, index=False, encoding="utf-8-sig")

    threshold_search_path = table_dir / "locked_validation_threshold_search.csv"
    threshold_search_df.to_csv(threshold_search_path, index=False, encoding="utf-8-sig")

    selected_fusion_table_path = table_dir / "selected_fusion_from_stage17f_c.csv"
    pd.DataFrame([selected_fusion]).to_csv(selected_fusion_table_path, index=False, encoding="utf-8-sig")

    seed_specs_path = table_dir / "locked_seed_specs.csv"
    pd.DataFrame(lock_pack["seed_specs"]).to_csv(seed_specs_path, index=False, encoding="utf-8-sig")

    alignment_path = table_dir / "locked_alignment_modes.csv"
    pd.DataFrame(lock_pack["alignment_modes"]).to_csv(alignment_path, index=False, encoding="utf-8-sig")

    final_lock = {
        "stage": "stage17g_final_model_lock",
        "created_at": now_str(),
        "external_udiat_used": False,
        "protocol_note": (
            "Final model, fusion weights, seed ensemble rule and threshold were locked using development data only. "
            "UDIAT locked external data was not read or evaluated in this stage."
        ),
        "stage17d_run": str(stage17d_run),
        "stage17f_c_run": str(stage17f_c_run),
        "selection_rule": (
            "Select top Stage17F-C fusion by final_val_selection_score_tuned_mean. "
            "Then build 5-seed ensemble by averaging seed-specific fused probabilities. "
            "Select final threshold only on development validation."
        ),
        "locked_model_name": "DuoFusion-BUS Locked Ensemble",
        "locked_model_type": "TRIPLE_CNN_LORA_FROZEN_5SEED_ENSEMBLE",
        "selected_fusion_id": selected_fusion["fusion_id"],
        "selected_fusion_type": selected_fusion.get("fusion_type", ""),
        "selected_stage17f_c_aggregate_metrics": {
            k: safe_float(v)
            for k, v in selected_fusion.items()
            if isinstance(k, str) and (
                k.endswith("_mean")
                or k.endswith("_std")
                or k in ["n_seeds", "n_models"]
            )
        },
        "seed_specs": lock_pack["seed_specs"],
        "ensemble_rule": {
            "per_seed_rule": "For each seed, fuse component probabilities using the seed-specific weights selected on development validation.",
            "five_seed_rule": "Average the five seed-specific fused probabilities.",
            "locked_threshold": float(ensemble_threshold),
            "threshold_rule": threshold_rule,
            "seed_thresholds_from_stage17f_c_not_used_for_final_ensemble": [
                float(x) for x in lock_pack["seed_thresholds"]
            ],
        },
        "locked_validation_metrics": val_metrics,
        "locked_validation_selection_score": float(locked_val_score),
        "locked_development_test_metrics_report_only": test_metrics,
        "alignment_modes": lock_pack["alignment_modes"],
        "forbidden_after_this_lock": [
            "No architecture change",
            "No hyperparameter change",
            "No model reselection",
            "No fusion weight change",
            "No threshold change",
            "No preprocessing change before UDIAT evaluation",
        ],
        "next_stage": {
            "stage": "stage17h_single_locked_udiat_external_evaluation",
            "instruction": (
                "Evaluate UDIAT once using exactly this lock file. "
                "Do not change model, weights, threshold or preprocessing after seeing UDIAT metrics."
            ),
        },
        "outputs": {
            "locked_validation_predictions": str(val_pred_path),
            "locked_development_test_predictions": str(test_pred_path),
            "threshold_search": str(threshold_search_path),
            "selected_fusion_table": str(selected_fusion_table_path),
            "seed_specs": str(seed_specs_path),
            "alignment_modes": str(alignment_path),
            "run_dir": str(run_dir),
        },
    }

    lock_path = run_dir / "STAGE17G_FINAL_MODEL_LOCK.json"
    write_json(lock_path, final_lock)

    md_lines = []
    md_lines.append("# Stage 17G Final Model Lock")
    md_lines.append("")
    md_lines.append("## Protocol")
    md_lines.append("")
    md_lines.append("- Final model locked using development data only.")
    md_lines.append("- UDIAT locked external: **not read, not evaluated**.")
    md_lines.append("- After this lock, no model, threshold, fusion-weight or preprocessing changes are allowed before Stage 17H.")
    md_lines.append("")
    md_lines.append("## Locked model")
    md_lines.append("")
    md_lines.append(f"- Model type: `{final_lock['locked_model_type']}`")
    md_lines.append(f"- Selected fusion: `{final_lock['selected_fusion_id']}`")
    md_lines.append(f"- Final threshold: `{ensemble_threshold:.6f}`")
    md_lines.append("")
    md_lines.append("## Locked validation metrics")
    md_lines.append("")
    md_lines.append(f"- AUC: `{val_metrics['locked_val_auc']:.6f}`")
    md_lines.append(f"- Balanced accuracy: `{val_metrics['locked_val_balanced_accuracy']:.6f}`")
    md_lines.append(f"- F1: `{val_metrics['locked_val_f1']:.6f}`")
    md_lines.append(f"- MCC: `{val_metrics['locked_val_mcc']:.6f}`")
    md_lines.append(f"- Selection score: `{locked_val_score:.6f}`")
    md_lines.append("")
    md_lines.append("## Development-test report-only metrics")
    md_lines.append("")
    md_lines.append(f"- AUC: `{test_metrics['locked_development_test_auc']:.6f}`")
    md_lines.append(f"- Balanced accuracy: `{test_metrics['locked_development_test_balanced_accuracy']:.6f}`")
    md_lines.append(f"- F1: `{test_metrics['locked_development_test_f1']:.6f}`")
    md_lines.append(f"- MCC: `{test_metrics['locked_development_test_mcc']:.6f}`")
    md_lines.append("")
    md_lines.append("## Seed-specific fusion specs")
    md_lines.append("")
    for spec in lock_pack["seed_specs"]:
        md_lines.append(
            f"- Seed {spec['seed']}: weights `{spec['weights']}` | models `{spec['model_ids']}`"
        )
    md_lines.append("")
    md_lines.append("## Next stage")
    md_lines.append("")
    md_lines.append("Stage 17H: single locked UDIAT external evaluation.")

    md_path = run_dir / "STAGE17G_FINAL_MODEL_LOCK.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    readme = [
        "DuoFusion-BUS Stage 17G - Final Model Lock",
        "=" * 110,
        "",
        f"Run dir: {run_dir}",
        "",
        "Final model locked using development data only.",
        "UDIAT locked external is NOT read and NOT evaluated.",
        "",
        "Main outputs:",
        f"- {lock_path}",
        f"- {md_path}",
        f"- {val_pred_path}",
        f"- {test_pred_path}",
        f"- {threshold_search_path}",
    ]

    (run_dir / "README_STAGE17G.txt").write_text("\n".join(readme), encoding="utf-8")

    (run_dir / "RUN_COMPLETED.flag").write_text(f"completed_at={now_str()}\n", encoding="utf-8")

    header("STAGE 17G FINAL MODEL LOCK TAMAMLANDI")

    print(f"Tüm çıktılar burada:\n{run_dir}")

    print("\nBana özellikle şu dosyaları gönderin:")
    print("1) STAGE17G_FINAL_MODEL_LOCK.json")
    print("2) STAGE17G_FINAL_MODEL_LOCK.md")
    print("3) tables/locked_seed_specs.csv")
    print("4) tables/selected_fusion_from_stage17f_c.csv")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("\n[STAGE17G HATA]")
        print(str(e))
        print(traceback.format_exc())
        raise