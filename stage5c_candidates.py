# -*- coding: utf-8 -*-
"""
DuoFusion-BUS
Stage 5C - late-fusion candidate families A, B, D (Step 5). Development validation / development test only.

Uses the Stage 17F-C functions themselves (weight grids, threshold rule, selection score, per-seed evaluation)
from stage17f_c_development_only_late_fusion; only the candidate lists differ. UDIAT and BUS-UCLM are never read.

  python stage5c_candidates.py E_CHECK   # re-evaluates two existing 17F-C candidates and compares with the v2 results
  python stage5c_candidates.py A         # view-diverse late fusion (>= 1 whole_224 branch and >= 1 ROI-view branch)
  python stage5c_candidates.py B         # multi-scale ROI (needs the Stage 5B context CNNs)
  python stage5c_candidates.py D         # calibrated late fusion (temperature scaling fitted on validation)
Candidate definitions: ADIM5_ON_KAYIT.md.
"""

from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

import stage17f_c_development_only_late_fusion as fc

PROJECT_ROOT = Path(os.environ.get("DUOFUSION_PROJECT_ROOT", r"C:\Users\Alper\Desktop\Alper\Makaleler\ultrasonMeme_v3"))
EXP = PROJECT_ROOT / "deneyler"
V2_EXP = Path(os.environ.get("DUOFUSION_V2_EXPERIMENTS", r"C:\Users\Alper\Desktop\Alper\Makaleler\ultrasonMeme_v2\deneyler"))
SEEDS = fc.SEED_LIST
WORKERS = int(os.environ.get("DUOFUSION_WORKERS", "44"))


def ptr(root, name):
    return Path((Path(root) / name).read_text(encoding="utf-8").strip())


def build_records(include_ctx):
    e = ptr(V2_EXP, "LATEST_STAGE17E_DEVELOPMENT_ONLY_CNN_BASELINES.txt")
    a = ptr(V2_EXP, "LATEST_STAGE17F_A_FROZEN_FOUNDATION_BASELINES.txt")
    b = ptr(V2_EXP, "LATEST_STAGE17F_B_DINOV2_LORA.txt")
    rec = fc.make_model_records(e, a, b)
    runs = {"stage17e": str(e), "stage17f_a": str(a), "stage17f_b": str(b)}
    if include_ctx:
        x = ptr(EXP, "LATEST_STAGE5B_CONTEXT_CNN_BASELINES.txt")
        runs["stage5b"] = str(x)
        df = fc.read_all_result_jsons(x)
        rows = []
        for _, r in df.iterrows():
            rows.append({"family": "CNN", "model_id": f"CNN::{r['config_name']}::{r['view_name']}", "seed": int(r["seed"]),
                         "exp_dir": r["_exp_dir"], "result_json_path": r["_result_json_path"],
                         "val_score": float(r["final_val_selection_score_tuned"]), "val_auc": float(r["val_tuned_auc"]),
                         "devtest_auc": float(r["development_test_tuned_auc"])})
        rec = pd.concat([rec, pd.DataFrame(rows)], ignore_index=True)
    return rec, runs


def tops(records_df):
    """The 17F-C top-3 lists of the v2 run (context models are not in them)."""
    base = records_df[~records_df["model_id"].str.endswith("::ctx_224")]
    agg = fc.aggregate_model_records(base)
    return fc.choose_top_models(agg), agg


def cand(ftype, ids, prefix=""):
    return {"fusion_id": f"{prefix}{ftype}::" + " + ".join(ids), "fusion_type": (prefix + ftype).rstrip(":"), "model_ids": list(ids)}


def cnn_ids(view):
    return [f"CNN::{c}::{view}" for c in ("ResNet50_ImageNet", "EfficientNetB0_ImageNet", "ConvNeXtTiny_ImageNet")]


def candidates_A(records_df):
    (cnn_top, lora_top, frozen_top), _ = tops(records_df)
    W, R = cnn_ids("whole_224"), cnn_ids("roi_224")
    c = []
    for w in W:
        for r in R:
            c.append(cand("PAIR_W_R", [w, r], "A_"))
        for l in lora_top:
            c.append(cand("PAIR_W_L", [w, l], "A_"))
        for f in frozen_top:
            c.append(cand("PAIR_W_F", [w, f], "A_"))
    for w in W:
        for l in lora_top:
            for f in frozen_top:
                c.append(cand("TRIPLE_W_L_F", [w, l, f], "A_"))
    return c


def candidates_B(records_df):
    (cnn_top, lora_top, frozen_top), agg = tops(records_df)
    l_star = lora_top[0]            # lora_top is ordered by validation S
    R, X = cnn_ids("roi_224"), cnn_ids("ctx_224")
    c = []
    for r in R:
        for x in X:
            c.append(cand("PAIR_R_X", [r, x], "B_"))
    for r in R:
        for x in X:
            c.append(cand("TRIPLE_R_X_L", [r, x, l_star], "B_"))
    return c


def candidates_E(records_df):
    (cnn_top, lora_top, frozen_top), _ = tops(records_df)
    return fc.build_fusion_candidates(cnn_top, lora_top, frozen_top)


# ------------------------------------------------------------------ temperature scaling (candidate D)
def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit_temperature(y, p):
    z = _logit(p)
    y = np.asarray(y).astype(float)

    def nll(logT):
        q = 1 / (1 + np.exp(-z / np.exp(logT)))
        q = np.clip(q, 1e-9, 1 - 1e-9)
        return float(-(y * np.log(q) + (1 - y) * np.log(1 - q)).mean())

    r = minimize_scalar(nll, bounds=(np.log(0.25), np.log(5.0)), method="bounded")
    return float(np.exp(r.x)), float(nll(0.0)), float(r.fun)


def apply_temperature(p, T):
    return 1 / (1 + np.exp(-_logit(p) / T))


def calibrate_records(records_df, model_ids, out_dir):
    rows, trows = [], []
    for mid in model_ids:
        for seed in SEEDS:
            r = fc.get_record(records_df, mid, seed)
            val_df, test_df = fc.read_prediction_files(r["exp_dir"])
            T, nll0, nll1 = fit_temperature(val_df["y_true"].values, val_df["prob_malignant"].values)
            d = out_dir / (mid.replace("::", "__").replace(" ", "_") + f"__seed{seed}") / "predictions"
            d.mkdir(parents=True, exist_ok=True)
            for df, name in [(val_df, "val_predictions.csv"), (test_df, "development_test_predictions.csv")]:
                o = df.copy()
                o["prob_malignant_uncalibrated"] = o["prob_malignant"]
                o["prob_malignant"] = apply_temperature(o["prob_malignant"].values, T)
                o.to_csv(d / name, index=False)
            rr = dict(r)
            rr["exp_dir"] = str(d.parent)
            rows.append(rr)
            trows.append({"model_id": mid, "seed": seed, "temperature": T, "val_nll_before": nll0, "val_nll_after": nll1})
    return pd.DataFrame(rows), pd.DataFrame(trows)


# ------------------------------------------------------------------ parallel evaluation
def eval_job(job):
    candidate, records_df, seed = job
    try:
        return fc.evaluate_fusion_candidate(candidate, records_df, seed)
    except Exception as ex:  # reported, never silently dropped
        return {"error": f"{candidate['fusion_id']} seed={seed}: {ex}"}


def run_candidates(candidates, records_df, tag, extra=None):
    run_dir = EXP / f"stage5c_{tag}_outputs" / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    (run_dir / "tables").mkdir(parents=True)
    pd.DataFrame(candidates).to_csv(run_dir / "tables" / "candidates.csv", index=False, encoding="utf-8-sig")
    jobs = [(c, records_df, s) for c in candidates for s in SEEDS]
    print(f"[{tag}] {len(candidates)} candidates, {len(jobs)} seed-level searches, {WORKERS} workers", flush=True)
    t0 = time.time()
    rows, errors = [], []
    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        for i, r in enumerate(ex.map(eval_job, jobs, chunksize=1)):
            if r is None:
                errors.append("missing predictions")
            elif "error" in r:
                errors.append(r["error"])
            else:
                rows.append(r)
            if (i + 1) % 25 == 0:
                print(f"  {i + 1}/{len(jobs)} ({time.time() - t0:.0f}s)", flush=True)
    if errors:
        (run_dir / "errors.txt").write_text("\n".join(errors), encoding="utf-8")
        raise RuntimeError(f"{len(errors)} candidate/seed evaluations failed, e.g. {errors[0]}")
    per = pd.DataFrame(rows)
    per.to_csv(run_dir / "tables" / "per_seed_results.csv", index=False, encoding="utf-8-sig")
    agg = fc.aggregate_fusion_results(per)
    agg.to_csv(run_dir / "tables" / "aggregate_results.csv", index=False, encoding="utf-8-sig")
    if extra is not None:
        extra.to_csv(run_dir / "tables" / "temperatures.csv", index=False, encoding="utf-8-sig")
    (run_dir / "run_config.json").write_text(json.dumps({
        "stage": f"stage5c_{tag}", "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "n_candidates": len(candidates), "seeds": SEEDS, "runtime_sec": round(time.time() - t0),
        "uses_udiat_or_bus_uclm": False,
        "selection": "17F-C functions (weight grids, 181-point threshold rule, S) via stage17f_c module"}, indent=2), encoding="utf-8")
    (run_dir / "RUN_COMPLETED.flag").write_text("ok", encoding="utf-8")
    (EXP / f"LATEST_STAGE5C_{tag.upper()}.txt").write_text(str(run_dir), encoding="utf-8")
    top = agg.head(5)[["fusion_id", "final_val_selection_score_tuned_mean", "val_tuned_auc_mean", "development_test_tuned_auc_mean"]]
    print(top.to_string(index=False))
    print(f"[{tag}] done in {time.time() - t0:.0f}s -> {run_dir}", flush=True)
    return run_dir, agg


def main():
    what = sys.argv[1]
    if what == "E_CHECK":
        records_df, _ = build_records(include_ctx=False)
        allc = candidates_E(records_df)
        pick = [c for c in allc if c["fusion_type"] == "PAIR_CNN_LORA"][:1] + [c for c in allc if c["fusion_type"] == "TRIPLE_CNN_LORA_FROZEN"][:1]
        run_dir, agg = run_candidates(pick, records_df, "echeck")
        old_run = ptr(V2_EXP, "LATEST_STAGE17F_C_LATE_FUSION.txt")
        old = pd.read_csv(old_run / "tables" / "stage17f_c_per_seed_fusion_results.csv")
        new = pd.read_csv(run_dir / "tables" / "per_seed_results.csv")
        m = new.merge(old, on=["fusion_id", "seed"], suffixes=("", "_old"))
        ok = (len(m) == len(new) and (m["weights"] == m["weights_old"]).all() and
              np.allclose(m["threshold"], m["threshold_old"]) and
              np.allclose(m["final_val_selection_score_tuned"], m["final_val_selection_score_tuned_old"], atol=1e-12))
        print(f"[E_CHECK] {len(m)} seed-level rows compared with the v2 Stage 17F-C results: {'IDENTICAL' if ok else 'DIFFERENT'}")
        if not ok:
            raise SystemExit(3)
        return
    if what == "A":
        records_df, runs = build_records(include_ctx=False)
        run_candidates(candidates_A(records_df), records_df, "a")
    elif what == "B":
        records_df, runs = build_records(include_ctx=True)
        run_candidates(candidates_B(records_df), records_df, "b")
    elif what == "D":
        records_df, runs = build_records(include_ctx=False)
        cands = candidates_E(records_df)
        mids = sorted({m for c in cands for m in c["model_ids"]})
        cal_dir = EXP / "stage5c_d_calibrated_predictions"
        cal_records, temps = calibrate_records(records_df, mids, cal_dir)
        print(temps.groupby("model_id")["temperature"].agg(["mean", "min", "max"]).to_string())
        dc = [{"fusion_id": "D_" + c["fusion_id"], "fusion_type": "D_" + c["fusion_type"], "model_ids": c["model_ids"]} for c in cands]
        run_candidates(dc, cal_records, "d", extra=temps)
    else:
        raise SystemExit("unknown mode")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
