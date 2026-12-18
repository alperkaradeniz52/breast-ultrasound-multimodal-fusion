# -*- coding: utf-8 -*-
"""
DuoFusion-BUS
Stage 5F - single locked external evaluation of the Step 5 model (new Stage 17H).

Locked model, weights, calibration / gates and threshold are read from STAGE5E_FINAL_MODEL_LOCK.json and are not changed.
Order of work (nothing about the external sets influences anything):
  0. guard: refuses to run a second time for the same lock
  1. pipeline check on DEVELOPMENT VALIDATION data only: the inference code used here must reproduce the locked
     validation ensemble probabilities of Stage 5E (otherwise stop)
  2. BUS-UCLM (primary, locked external, 36 patients) and UDIAT (secondary, previously used twice; no decision)
  3. metrics at the locked threshold, image-level bootstrap and patient-level (cluster) bootstrap for BUS-UCLM,
     per-seed metrics, per-sample component probabilities (and gate weights for a gated model)
"""

from datetime import datetime
from pathlib import Path
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import stage17f_c_development_only_late_fusion as fc
import stage17h_single_locked_udiat_external_evaluation as h
import stage17f_a_development_only_frozen_foundation_baselines as fa
import stage5c_candidates as c5
import stage5d_gated_fusion as g5

PROJECT_ROOT = Path(os.environ.get("DUOFUSION_PROJECT_ROOT", r"C:\Users\Alper\Desktop\Alper\Makaleler\ultrasonMeme_v3"))
EXP = PROJECT_ROOT / "deneyler"
OUT_ROOT = EXP / "stage5f_external_evaluation_outputs"
BOOT_N, BOOT_SEED = 2000, 20260713
SEEDS = fc.SEED_LIST
h.NUM_WORKERS, h.PERSISTENT_WORKERS = 2, False
fa.FEATURE_NUM_WORKERS, fa.PERSISTENT_WORKERS = 2, False


def latest(name):
    return Path((EXP / name).read_text(encoding="utf-8").strip())


def git_info():
    def g(*a):
        try:
            return subprocess.check_output(["git", "-C", str(Path(__file__).resolve().parent), *a], stderr=subprocess.DEVNULL, text=True).strip()
        except Exception:
            return None
    d = g("status", "--porcelain", "--untracked-files=no")
    return {"commit": g("rev-parse", "HEAD"), "dirty": None if d is None else bool(d)}


# ------------------------------------------------------------------ component predictions
_FEAT_CACHE = {}


def frozen_features(feature_name, df, device, tag):
    key = (feature_name, tag)
    if key in _FEAT_CACHE:
        return _FEAT_CACHE[key]
    loader = None
    parts = []
    if feature_name in ("DINOv2_ROI", "DINOv2_USFM_CONCAT_ROI"):
        loader = fa.make_feature_loader(df, path_col="roi_224_path")
        m = fa.load_dinov2_model(device)
        f, _, idx = fa.extract_dinov2_features(model=m, loader=loader, device=device)
        assert np.array_equal(idx, np.arange(len(df)))
        parts.append(f)
        del m
        torch.cuda.empty_cache()
    if feature_name in ("USFM_ROI", "DINOv2_USFM_CONCAT_ROI"):
        loader = fa.make_feature_loader(df, path_col="roi_224_path")
        m, _ = fa.load_usfm_model(device)
        f, _, idx = fa.extract_usfm_features(model=m, loader=loader, device=device)
        assert np.array_equal(idx, np.arange(len(df)))
        parts.append(f)
        del m
        torch.cuda.empty_cache()
    feats = np.concatenate(parts, axis=1).astype(np.float32)
    _FEAT_CACHE[key] = feats
    return feats


def predict_frozen(result, df, device, model_id, tag):
    feature_name = model_id.split("::")[1]
    feats = frozen_features(feature_name, df, device, tag)
    std_obj = h.torch_load_any(result["standardizer_path"], map_location="cpu")
    X = ((feats - std_obj["mean"]) / std_obj["std"]).astype(np.float32)
    y = df["binary_label"].astype(int).values
    cfg = result["mlp_config"]
    model = h.MLPClassifier(input_dim=int(result["input_dim"]), hidden_dims=cfg["hidden_dims"], dropout=float(cfg["dropout"]),
                            num_classes=h.NUM_CLASSES)
    model = h.load_model_state(model, result["best_checkpoint"], device)
    model.to(device).eval()
    probs, y2 = h.predict_tensor_model(model, X, y, device)
    assert np.array_equal(y, y2)
    del model
    torch.cuda.empty_cache()
    return probs


def predict_component(model_id, seed, records_df, df, device, tag):
    r = fc.get_record(records_df, model_id, seed)
    result = h.read_json(Path(r["result_json_path"]))
    if model_id.startswith("CNN::"):
        expected = f"CNN::{result['config_name']}::{result['view_name']}"
        if model_id != expected:
            raise RuntimeError(f"{model_id} != {expected}")
        p, _, idx = h.predict_cnn_component(result, df, device)
    elif model_id.startswith("LORA::"):
        p, _, idx = h.predict_lora_component(result, df, device)
    elif model_id.startswith("FROZEN::"):
        return predict_frozen(result, df, device, model_id, tag)
    else:
        raise ValueError(model_id)
    assert np.array_equal(idx, np.arange(len(df)))
    return np.asarray(p, dtype=float)


def predict_gated(ss, df, records_df, device, tag):
    d = Path(ss["gated_run_dir"])
    ck = torch.load(d / "model.pt", map_location="cpu", weights_only=False)
    embs = []
    for mid in ck["branch_model_ids"]:
        embs.append(g5.extract_embeddings(mid, ss["seed"], records_df, df, device))
    norm = [(e - np.array(mu, dtype=np.float32)) / np.array(sd, dtype=np.float32) for e, mu, sd in zip(embs, ck["mu"], ck["sd"])]
    model = g5.GatedFusion(ck["dims"], ck["dropout"]).to(device)
    model.load_state_dict(ck["state_dict"])
    p, gates = g5.predict(model, g5.to_t(norm, device))
    return p, gates


def seed_probability(spec, ss, records_df, df, device, tag, store):
    """Fused probability of one seed for every row of df (and component probabilities / gates for the report)."""
    if spec["kind"] == "gated":
        p, gates = predict_gated(ss, df, records_df, device, tag)
        store.append({"seed": ss["seed"], "model_id": "GATE", "prob": gates})
        return np.asarray(p, dtype=float)
    fused = np.zeros(len(df))
    for i, (mid, w) in enumerate(zip(ss["model_ids"], ss["weights"])):
        p = predict_component(mid, ss["seed"], records_df, df, device, tag)
        if spec.get("calibrated"):
            p = c5.apply_temperature(p, ss["temperatures"][i])
        store.append({"seed": ss["seed"], "model_id": mid, "weight": float(w), "prob": np.asarray(p, dtype=float)})
        fused += float(w) * np.asarray(p, dtype=float)
    return np.clip(fused, 0.0, 1.0)


def run_model(spec, records_df, df, device, tag):
    per_seed, store = [], []
    for ss in spec["seed_specs"]:
        per_seed.append(seed_probability(spec, ss, records_df, df, device, tag, store))
        print(f"  [{tag}] seed {ss['seed']} done", flush=True)
    return np.vstack(per_seed), store


# ------------------------------------------------------------------ bootstrap
def cluster_bootstrap(y, p, groups, thr, n_boot=BOOT_N, seed=BOOT_SEED):
    rng = np.random.default_rng(seed)
    ids = pd.unique(groups)
    index = {g: np.where(groups == g)[0] for g in ids}
    names = ["auc", "balanced_accuracy", "sensitivity_recall", "specificity", "f1", "mcc"]
    vals = {k: [] for k in names}
    for _ in range(n_boot):
        pick = rng.integers(0, len(ids), size=len(ids))
        idx = np.concatenate([index[ids[i]] for i in pick])
        yb = y[idx]
        if len(np.unique(yb)) < 2:
            continue
        m = h.compute_metrics_from_probs(yb, p[idx], threshold=thr, prefix="")
        for k in names:
            vals[k].append(m[k])
    rows = []
    for k in names:
        v = np.asarray(vals[k], dtype=float)
        v = v[~np.isnan(v)]
        rows.append({"metric": k, "mean": float(v.mean()), "ci95_low": float(np.percentile(v, 2.5)),
                     "ci95_high": float(np.percentile(v, 97.5)), "n_boot_valid": int(len(v))})
    return pd.DataFrame(rows)


def main():
    lock_run = latest("LATEST_STAGE5E_FINAL_MODEL_LOCK.txt")
    lock = json.loads((lock_run / "STAGE5E_FINAL_MODEL_LOCK.json").read_text(encoding="utf-8"))
    assert lock["external_udiat_used"] is False and lock["external_bus_uclm_used"] is False
    spec, thr = lock["spec"], float(lock["ensemble_rule"]["locked_threshold"])

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    for old in OUT_ROOT.glob("run_*"):
        if (old / "EVALUATION_DONE.flag").exists() and (old / "lock_used.txt").exists() and \
                (old / "lock_used.txt").read_text(encoding="utf-8").strip() == str(lock_run):
            raise SystemExit(f"This lock was already evaluated once ({old}). Not repeating.")
    run_dir = OUT_ROOT / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    (run_dir / "predictions").mkdir(parents=True)
    (run_dir / "tables").mkdir()
    (run_dir / "lock_used.txt").write_text(str(lock_run), encoding="utf-8")

    records_df, runs = c5.build_records(include_ctx=True)
    device = torch.device("cuda")
    gi = git_info()
    (run_dir / "run_config.json").write_text(json.dumps({
        "stage": "stage5f_external_evaluation", "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "stage5e_lock_run_dir": str(lock_run), "locked_threshold": thr, "selected_fusion_id": lock["selected_fusion_id"],
        "script_git_commit": gi["commit"], "script_git_dirty": gi["dirty"], "bootstrap": {"n": BOOT_N, "seed": BOOT_SEED},
        "important_rule": "Single evaluation. No model, calibration, gate, weight, threshold or preprocessing change after seeing these results."},
        indent=2), encoding="utf-8")

    # ---- 1. pipeline check on development validation
    crops = latest("LATEST_STAGE5A_CROPS.txt")
    dev = pd.read_csv(crops / "manifests" / "development_manifest_v3.csv", encoding="utf-8-sig")
    val = dev[dev["split"] == "val"].reset_index(drop=True)
    ref = pd.read_csv(lock_run / "predictions" / "locked_validation_predictions.csv")
    probs, _ = run_model(spec, records_df, val, device, "dev_val_check")
    ens = probs.mean(0)
    refm = ref.set_index("sample_key")["prob_malignant_locked_ensemble"].reindex(val["image_path"].astype(str).values)
    if refm.isna().any():
        raise RuntimeError("validation sample keys do not match the lock predictions")
    diff = float(np.abs(ens - refm.values).max())
    auc_new = h.compute_metrics_from_probs(val["binary_label"].astype(int).values, ens, thr)["auc"]
    auc_ref = h.compute_metrics_from_probs(val["binary_label"].astype(int).values, refm.values, thr)["auc"]
    chk = {"max_abs_diff_ensemble_prob": diff, "auc_inference": auc_new, "auc_locked": auc_ref, "n_val": int(len(val))}
    (run_dir / "pipeline_check_development_validation.json").write_text(json.dumps(chk, indent=2), encoding="utf-8")
    print("[CHECK] development validation:", chk, flush=True)
    if abs(auc_new - auc_ref) > 0.002 or diff > 0.05:
        raise SystemExit("Pipeline check failed: inference code does not reproduce the locked validation ensemble. Stopped before any external data.")

    # ---- 2./3. external sets
    results = {}
    for name, fname in [("BUS-UCLM", "bus_uclm_manifest_v3.csv"), ("UDIAT", "udiat_manifest_v3.csv")]:
        df = pd.read_csv(crops / "manifests" / fname, encoding="utf-8-sig").reset_index(drop=True)
        y = df["binary_label"].astype(int).values
        print(f"[{name}] n={len(df)} malignant={int(y.sum())}", flush=True)
        probs, store = run_model(spec, records_df, df, device, name)
        ens = probs.mean(0)
        tag = name.replace("-", "").lower()
        out = df[["dataset", "class_label", "binary_label", "image_path"] + (["patient_id"] if "patient_id" in df.columns else [])].copy()
        out["prob_malignant_locked_ensemble"] = ens
        out["pred_locked"] = (ens >= thr).astype(int)
        for s, pr in zip(SEEDS, probs):
            out[f"seed{s}_fused_prob"] = pr
        out.to_csv(run_dir / "predictions" / f"{tag}_locked_predictions.csv", index=False)
        comp = []
        for c in store:
            arr = np.asarray(c["prob"])
            if arr.ndim == 1:
                comp.append(pd.DataFrame({"sample_index": np.arange(len(df)), "seed": c["seed"], "model_id": c["model_id"],
                                          "weight": c.get("weight", np.nan), "prob_malignant": arr}))
            else:
                for gi_, lab in enumerate("WLX"[:arr.shape[1]]):
                    comp.append(pd.DataFrame({"sample_index": np.arange(len(df)), "seed": c["seed"], "model_id": f"GATE_{lab}",
                                              "weight": np.nan, "prob_malignant": arr[:, gi_]}))
        pd.concat(comp).to_csv(run_dir / "predictions" / f"{tag}_component_probabilities.csv", index=False)
        m = h.compute_metrics_from_probs(y, ens, thr)
        ci_img = h.bootstrap_ci(y, ens, thr, n_boot=BOOT_N, seed=BOOT_SEED)
        ci_img.to_csv(run_dir / "tables" / f"{tag}_bootstrap_ci_image_level.csv", index=False)
        if "patient_id" in df.columns:
            ci_cl = cluster_bootstrap(y, ens, df["patient_id"].values, thr)
            ci_cl.to_csv(run_dir / "tables" / f"{tag}_bootstrap_ci_patient_level.csv", index=False)
        rows = []
        for s, pr in zip(SEEDS, probs):
            ms = h.compute_metrics_from_probs(y, pr, thr)
            ms["seed"] = s
            rows.append(ms)
        pd.DataFrame(rows).to_csv(run_dir / "tables" / f"{tag}_per_seed_metrics.csv", index=False)
        results[name] = {"n": int(len(df)), "n_malignant": int(y.sum()), "threshold": thr, **{k: float(v) for k, v in m.items()}}
        print(f"[{name}] AUC {m['auc']:.4f} BA {m['balanced_accuracy']:.4f} sens {m['sensitivity_recall']:.4f} spec {m['specificity']:.4f}", flush=True)

    (run_dir / "STAGE5F_EXTERNAL_EVALUATION.json").write_text(json.dumps(
        {"lock": str(lock_run), "selected_fusion_id": lock["selected_fusion_id"], "results": results,
         "primary_external": "BUS-UCLM", "secondary_external": "UDIAT (used before for the original and the revised model)"},
        indent=2), encoding="utf-8")
    (run_dir / "EVALUATION_DONE.flag").write_text("ok", encoding="utf-8")
    (EXP / "LATEST_STAGE5F_EXTERNAL_EVALUATION.txt").write_text(str(run_dir), encoding="utf-8")
    print(f"[DONE] {run_dir}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
