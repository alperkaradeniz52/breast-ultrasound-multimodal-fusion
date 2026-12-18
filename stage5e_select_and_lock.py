# -*- coding: utf-8 -*-
"""
DuoFusion-BUS
Stage 5E - candidate pool, pre-registered selection rule and model lock (new Stage 17G). Development data only.

Rule (ADIM5_ON_KAYIT.md):
 1. F* = best fusion candidate (families E existing 17F-C, A, B, C*, D) by five-seed mean S (ties: validation AUC);
    T* = best single branch by five-seed mean S.
 2. S(F*) - S(T*) >= 0.005  -> lock F*, otherwise lock T*.
 3. Seed-level specs are kept; the five-seed ensemble threshold is chosen on development validation with the
    Stage 17F-C / 17G rule. Internal test numbers are written for the report only.
UDIAT and BUS-UCLM are not read here.
"""

from datetime import datetime
from pathlib import Path
import json
import os
import sys

import numpy as np
import pandas as pd

import stage17f_c_development_only_late_fusion as fc
import stage5c_candidates as c5

PROJECT_ROOT = Path(os.environ.get("DUOFUSION_PROJECT_ROOT", r"C:\Users\Alper\Desktop\Alper\Makaleler\ultrasonMeme_v3"))
EXP = PROJECT_ROOT / "deneyler"
OUT_ROOT = EXP / "stage5e_select_and_lock_outputs"
MARGIN = 0.005
SEEDS = fc.SEED_LIST
COLS = ["fusion_id", "fusion_type", "model_ids", "n_models", "final_val_selection_score_tuned_mean", "val_tuned_auc_mean",
        "val_tuned_balanced_accuracy_mean", "val_tuned_sensitivity_recall_mean", "val_tuned_specificity_mean",
        "development_test_tuned_auc_mean", "development_test_tuned_balanced_accuracy_mean"]


def latest(name):
    return Path((EXP / name).read_text(encoding="utf-8").strip())


def read_group(run, fname, group):
    df = pd.read_csv(run / "tables" / fname)
    df = df[[c for c in COLS if c in df.columns]].copy()
    df["group"] = group
    return df


def singles_table(records_df):
    agg = fc.aggregate_model_records(records_df)
    out = pd.DataFrame({
        "fusion_id": agg["model_id"], "fusion_type": "SINGLE_" + agg["family"], "model_ids": agg["model_id"], "n_models": 1,
        "final_val_selection_score_tuned_mean": agg["val_score_mean"], "val_tuned_auc_mean": agg["val_auc_mean"],
        "development_test_tuned_auc_mean": agg["devtest_auc_mean"], "group": "T"})
    return out


# ------------------------------------------------------------------ specs and ensembles
def per_seed_rows(fid, group):
    if group == "E":
        run = Path(os.environ.get("DUOFUSION_V2_EXPERIMENTS", r"C:\Users\Alper\Desktop\Alper\Makaleler\ultrasonMeme_v2\deneyler")) / ""
        run = c5.ptr(run, "LATEST_STAGE17F_C_LATE_FUSION.txt")
        df = pd.read_csv(run / "tables" / "stage17f_c_per_seed_fusion_results.csv")
    elif group == "C":
        run = latest("LATEST_STAGE5D_GATED_FUSION.txt")
        df = pd.read_csv(run / "tables" / "per_seed_results.csv")
    else:
        run = latest(f"LATEST_STAGE5C_{group}.txt")
        df = pd.read_csv(run / "tables" / "per_seed_results.csv")
    df = df[df["fusion_id"] == fid].sort_values("seed")
    if len(df) != len(SEEDS):
        raise RuntimeError(f"{fid}: expected {len(SEEDS)} seed rows, found {len(df)}")
    return df, run


def build_spec(row, records_df, cal_records):
    group, fid = row["group"], row["fusion_id"]
    if group == "T":
        specs = [{"seed": s, "model_ids": [fid], "weights": [1.0]} for s in SEEDS]
        return {"kind": "single", "calibrated": False, "seed_specs": specs}, None
    df, run = per_seed_rows(fid, group)
    specs = []
    if group == "C":
        cfg_name = fid.split("::", 1)[1]
        for _, r in df.iterrows():
            d = run / "runs" / f"{cfg_name}__seed{int(r['seed'])}"
            specs.append({"seed": int(r["seed"]), "model_ids": r["model_ids"].split(" || "), "weights": None,
                          "gated_run_dir": str(d), "seed_threshold": float(r["threshold"])})
        return {"kind": "gated", "calibrated": False, "seed_specs": specs}, run
    for _, r in df.iterrows():
        specs.append({"seed": int(r["seed"]), "model_ids": r["model_ids"].split(" || "), "weights": json.loads(r["weights"]),
                      "seed_threshold": float(r["threshold"])})
    return {"kind": "late_fusion", "calibrated": group == "D", "seed_specs": specs}, run


def seed_probs(spec, ss, split, records_df, cal_records):
    """Probabilities of one seed on 'val' or 'test' as a Series indexed by sample key."""
    if spec["kind"] == "gated":
        d = Path(ss["gated_run_dir"]) / "predictions" / ("val_predictions.csv" if split == "val" else "development_test_predictions.csv")
        x = pd.read_csv(d)
        return pd.Series(x["prob_malignant"].values, index=x["image_path"].astype(str).values), x["y_true"].values
    recs = cal_records if spec["calibrated"] else records_df
    pack = fc.load_aligned_predictions(recs, ss["model_ids"], ss["seed"], split)
    p = fc.fuse_probs(pack, ss["weights"])
    return pd.Series(p, index=pack["df"]["sample_key"].values), pack["y_true"]


def ensemble(spec, split, records_df, cal_records):
    ps, ys = [], []
    for ss in spec["seed_specs"]:
        p, y = seed_probs(spec, ss, split, records_df, cal_records)
        ps.append(p)
        ys.append(pd.Series(y, index=p.index))
    keys = ps[0].index
    for p in ps[1:]:
        if not p.index.equals(keys):
            p = p.reindex(keys)
    mat = np.vstack([p.reindex(keys).values for p in ps])
    if np.isnan(mat).any():
        raise RuntimeError("seed predictions are not aligned on the same samples")
    y0 = ys[0].reindex(keys).values
    for y in ys[1:]:
        if not np.array_equal(y.reindex(keys).values, y0):
            raise RuntimeError("y_true differs between seeds")
    return keys.values, y0.astype(int), mat.mean(0)


def main():
    run_dir = OUT_ROOT / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    (run_dir / "tables").mkdir(parents=True)
    (run_dir / "predictions").mkdir()
    records_df, runs = c5.build_records(include_ctx=True)

    v2 = Path(os.environ.get("DUOFUSION_V2_EXPERIMENTS", r"C:\Users\Alper\Desktop\Alper\Makaleler\ultrasonMeme_v2\deneyler"))
    e_run = c5.ptr(v2, "LATEST_STAGE17F_C_LATE_FUSION.txt")
    parts = [
        read_group(e_run, "stage17f_c_aggregate_fusion_results.csv", "E"),
        read_group(latest("LATEST_STAGE5C_A.txt"), "aggregate_results.csv", "A"),
        read_group(latest("LATEST_STAGE5C_B.txt"), "aggregate_results.csv", "B"),
        read_group(latest("LATEST_STAGE5C_D.txt"), "aggregate_results.csv", "D"),
    ]
    c_run = latest("LATEST_STAGE5D_GATED_FUSION.txt")
    csel = pd.read_csv(c_run / "tables" / "selected_per_variant.csv")
    csel = csel[[c for c in COLS if c in csel.columns]].copy()
    csel["group"] = "C"
    parts.append(csel)
    fus = pd.concat(parts, ignore_index=True)
    sing = singles_table(records_df)
    pool = pd.concat([fus, sing], ignore_index=True)
    S = "final_val_selection_score_tuned_mean"
    pool = pool.sort_values([S, "val_tuned_auc_mean"], ascending=False).reset_index(drop=True)
    pool.to_csv(run_dir / "tables" / "candidate_pool_ranked.csv", index=False, encoding="utf-8-sig")

    f_star = fus.sort_values([S, "val_tuned_auc_mean"], ascending=False).iloc[0]
    t_star = sing.sort_values([S, "val_tuned_auc_mean"], ascending=False).iloc[0]
    diff = float(f_star[S] - t_star[S])
    chosen = f_star if diff >= MARGIN - 1e-12 else t_star
    rationale = (f"F* = {f_star['fusion_id']} (group {f_star['group']}, S={f_star[S]:.4f}); "
                 f"T* = {t_star['fusion_id']} (S={t_star[S]:.4f}); S(F*) - S(T*) = {diff:+.4f}; "
                 f"margin {MARGIN} -> {'fusion F* selected' if chosen is f_star else 'single branch T* selected'}")
    print(rationale, flush=True)
    best_by_group = pool.groupby("group").head(1)[["group", "fusion_id", S, "val_tuned_auc_mean", "development_test_tuned_auc_mean"]]
    print(best_by_group.to_string(index=False))

    # the cal_records for candidate D (calibrated predictions) are rebuilt from the saved folders
    cal_dir = EXP / "stage5c_d_calibrated_predictions"
    cal_records = records_df.copy()
    cal_records["exp_dir"] = [str(cal_dir / (m.replace("::", "__").replace(" ", "_") + f"__seed{s}"))
                              for m, s in zip(cal_records["model_id"], cal_records["seed"])]
    spec, _ = build_spec(chosen, records_df, cal_records)
    if spec["calibrated"]:
        temps = pd.read_csv(latest("LATEST_STAGE5C_D.txt") / "tables" / "temperatures.csv")
        for ss in spec["seed_specs"]:
            ss["temperatures"] = [float(temps[(temps["model_id"] == m) & (temps["seed"] == ss["seed"])]["temperature"].iloc[0])
                                  for m in ss["model_ids"]]

    kv, yv, pv = ensemble(spec, "val", records_df, cal_records)
    kt, yt, pt = ensemble(spec, "test", records_df, cal_records)
    thr, rule = fc.select_threshold_on_val(yv, pv)
    mv = fc.compute_metrics_from_probs(yv, pv, threshold=thr, prefix="locked_val_")
    mt = fc.compute_metrics_from_probs(yt, pt, threshold=thr, prefix="locked_development_test_")
    pd.DataFrame({"sample_key": kv, "y_true": yv, "prob_malignant_locked_ensemble": pv,
                  "pred_locked": (pv >= thr).astype(int)}).to_csv(run_dir / "predictions" / "locked_validation_predictions.csv", index=False)
    pd.DataFrame({"sample_key": kt, "y_true": yt, "prob_malignant_locked_ensemble": pt,
                  "pred_locked": (pt >= thr).astype(int)}).to_csv(run_dir / "predictions" / "locked_development_test_predictions.csv", index=False)

    # alternative (reporting only): the other of F* / T*
    other = t_star if chosen is f_star else f_star
    lock = {
        "stage": "stage5e_select_and_lock", "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "external_udiat_used": False, "external_bus_uclm_used": False,
        "selection_rule": f"best fusion F* beats best single T* by >= {MARGIN} in five-seed mean S, else T*",
        "rationale": rationale, "selected_fusion_id": chosen["fusion_id"], "selected_group": chosen["group"],
        "selected_fusion_type": chosen["fusion_type"], "f_star": f_star["fusion_id"], "f_star_group": f_star["group"],
        "t_star": t_star["fusion_id"], "other_candidate_for_reporting": other["fusion_id"],
        "other_candidate_group": other["group"], "selected_aggregate": {k: (None if pd.isna(chosen.get(k)) else float(chosen[k])) for k in
                                                                         COLS if k.endswith("_mean")},
        "spec": spec,
        "ensemble_rule": {"locked_threshold": float(thr), "threshold_rule": rule, "mean_of_seed_probabilities": True},
        "locked_validation_metrics": {k: float(v) for k, v in mv.items()},
        "locked_development_test_metrics_report_only": {k: float(v) for k, v in mt.items()},
        "forbidden_after_this_lock": ["no model, weight, calibration, gate, threshold or preprocessing change after seeing BUS-UCLM or UDIAT results"],
        "source_runs": runs,
    }
    (run_dir / "STAGE5E_FINAL_MODEL_LOCK.json").write_text(json.dumps(lock, indent=2, ensure_ascii=False), encoding="utf-8")
    (run_dir / "RUN_COMPLETED.flag").write_text("ok", encoding="utf-8")
    (EXP / "LATEST_STAGE5E_FINAL_MODEL_LOCK.txt").write_text(str(run_dir), encoding="utf-8")
    print(f"locked threshold {thr}; val AUC {mv['locked_val_auc']:.4f} BA {mv['locked_val_balanced_accuracy']:.4f}; "
          f"internal test AUC {mt['locked_development_test_auc']:.4f}")
    print(f"[DONE] {run_dir}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
