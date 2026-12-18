# -*- coding: utf-8 -*-
"""
DuoFusion-BUS
Stage 17J - Revision reporting (no training, no model or threshold change)

Runs after Stage 17H. Everything here is reporting only. Weights and
thresholds are chosen on development validation with the Stage 17F-C / 17G
functions themselves; UDIAT is only scored.

1. Branch-level ablation of the locked fusion components
   (CNN = C, DINOv2-LoRA = L, frozen DINOv2 MLP = F; the CNN name is read from the lock):
   C, L, F, C+L, C+F, L+F, C+L+F.
   - single branch : the branch probability of each seed
   - pair          : per-seed weights from the Stage 17F-C pair grid (step 0.05),
                     searched on validation with search_best_fusion_on_val
   - triple        : the per-seed weights locked in Stage 17G
   Five-seed mean probability; threshold chosen on validation with the
   Stage 17G rule (select_threshold_on_val). Metrics on validation,
   development test and UDIAT (UDIAT branch probabilities from Stage 17H).
   C+F is not a Stage 17F-C candidate and never enters model selection.
2. CNN branch five-seed mean vs locked fusion five-seed mean: AUC difference
   with DeLong's paired test and a paired bootstrap CI (development test,
   and UDIAT for reference). The same comparison is given for every subset
   against the triple.
3. Locked ensemble metrics with and without the near-duplicate images that
   carry conflicting labels (from the Stage 17B patient-level split report).
4. Fusion-type summary of Stage 17F-C (best candidate per type).
5. Original (image-level split) vs revised (patient-level split) results.
"""

from pathlib import Path
from datetime import datetime
from itertools import combinations
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

import stage17f_c_development_only_late_fusion as fc

PROJECT_ROOT = Path(os.environ.get("DUOFUSION_PROJECT_ROOT", r"C:\Users\Alper\Desktop\Alper\Makaleler\ultrasonMeme"))
EXP = PROJECT_ROOT / "deneyler"
OUT_ROOT = EXP / "stage17j_revision_reporting_outputs"

ORIGINAL_EXP = Path(os.environ.get(
    "DUOFUSION_ORIGINAL_EXPERIMENTS",
    r"C:\Users\Alper\Desktop\Alper\Makaleler\ultrasonMeme\deneyler",
))

BOOT_N = 2000
BOOT_SEED = 20260713
SEEDS = [0, 1, 2, 3, 4]
SHORT = {"CNN": "C", "LORA": "L", "FROZEN": "F"}
NAMES = {"C": "CNN", "L": "DINOv2-LoRA", "F": "Frozen DINOv2"}  # "C" is set from the lock file at run time
MAIN_METRICS = ["auc", "balanced_accuracy", "sensitivity_recall", "specificity", "f1", "mcc", "brier", "ece15"]


def latest(name):
    return Path((EXP / name).read_text(encoding="utf-8").strip())


def family(model_id):
    return model_id.split("::")[0]


# ------------------------------------------------------------------ statistics
def _midrank(x):
    j = np.argsort(x)
    z = x[j]
    n = len(x)
    t = np.zeros(n)
    i = 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]:
            k += 1
        t[i:k] = 0.5 * (i + k - 1) + 1
        i = k
    out = np.empty(n)
    out[j] = t
    return out


def delong_paired(y, p1, p2):
    """DeLong test for two correlated AUCs (Sun & Xu 2014 fast algorithm)."""
    y = np.asarray(y).astype(int)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    m, n = len(pos), len(neg)
    aucs, v01, v10 = [], [], []
    for p in (np.asarray(p1, float), np.asarray(p2, float)):
        tx, ty, tz = _midrank(p[pos]), _midrank(p[neg]), _midrank(np.concatenate([p[pos], p[neg]]))
        auc = tz[:m].sum() / m / n - (m + 1.0) / 2.0 / n
        aucs.append(auc)
        v01.append((tz[:m] - tx) / n)
        v10.append(1.0 - (tz[m:] - ty) / m)
    sx, sy = np.cov(np.vstack(v01)), np.cov(np.vstack(v10))
    s = sx / m + sy / n
    var = s[0, 0] + s[1, 1] - 2 * s[0, 1]
    diff = aucs[0] - aucs[1]
    z = diff / np.sqrt(var) if var > 0 else np.nan
    p = 2 * norm.sf(abs(z)) if var > 0 else np.nan
    return aucs[0], aucs[1], diff, z, p


def bootstrap_ci(y, probs, thr, extra=None):
    """Percentile CIs for AUC/BA/sens/spec; optional paired AUC difference vs `extra`."""
    rng = np.random.default_rng(BOOT_SEED)
    y = np.asarray(y).astype(int)
    probs = np.asarray(probs, float)
    n = len(y)
    rows = []
    for _ in range(BOOT_N):
        idx = rng.integers(0, n, n)
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        pb = probs[idx]
        pred = pb >= thr
        tp = np.sum(pred & (yb == 1)); fn = np.sum(~pred & (yb == 1))
        tn = np.sum(~pred & (yb == 0)); fp = np.sum(pred & (yb == 0))
        sens, spec = tp / (tp + fn), tn / (tn + fp)
        r = {"auc": roc_auc_score(yb, pb), "sensitivity_recall": sens,
             "specificity": spec, "balanced_accuracy": (sens + spec) / 2}
        if extra is not None:
            r["auc_diff_vs_ref"] = r["auc"] - roc_auc_score(yb, np.asarray(extra, float)[idx])
        rows.append(r)
    b = pd.DataFrame(rows)
    return {f"{c}_ci_low": float(b[c].quantile(0.025)) for c in b.columns} | \
           {f"{c}_ci_high": float(b[c].quantile(0.975)) for c in b.columns} | {"n_boot_valid": int(len(b))}


def metrics(y, p, thr):
    m = fc.compute_metrics_from_probs(np.asarray(y).astype(int), np.asarray(p, float), threshold=thr, prefix="")
    return {k: m.get(k, np.nan) for k in MAIN_METRICS + ["tp", "tn", "fp", "fn"] if k in m}


# ------------------------------------------------------------------ ensembles
def seed_fused(records, model_ids, seed, split, weights):
    pack = fc.load_aligned_predictions(records, model_ids, seed, split_name=split)
    probs = fc.fuse_probs(pack, weights)
    keys = pack["df"]["sample_key"].astype(str).values
    return pd.Series(probs, index=keys), pd.Series(pack["y_true"], index=keys)


def five_seed(records, model_ids, weights_by_seed, split):
    probs, y_ref = [], None
    for s in SEEDS:
        p, y = seed_fused(records, model_ids, s, split, weights_by_seed[s])
        if y_ref is None:
            y_ref = y
        else:
            if set(p.index) != set(y_ref.index):
                raise RuntimeError(f"sample keys differ between seeds ({split})")
            p = p.reindex(y_ref.index)
        probs.append(p.values)
    return y_ref.index.values, y_ref.values.astype(int), np.vstack(probs)


def pair_weights_on_val(records, model_ids, seed):
    val_pack = fc.load_aligned_predictions(records, model_ids, seed, split_name="val")
    best = fc.search_best_fusion_on_val(val_pack["y_true"], val_pack, fc.pair_weights(fc.PAIR_WEIGHT_STEP))
    return tuple(json.loads(best["weights"]))


def udiat_five_seed(comp_df, model_ids, weights_by_seed):
    out, y = [], None
    for s in SEEDS:
        acc = None
        for mid, w in zip(model_ids, weights_by_seed[s]):
            d = comp_df[(comp_df["seed"] == s) & (comp_df["model_id"] == mid)].sort_values("sample_index")
            if d.empty:
                return None, None
            acc = (0 if acc is None else acc) + float(w) * d["prob_malignant"].values
            y = d["y_true"].values.astype(int)
        out.append(np.clip(acc, 0, 1))
    return y, np.vstack(out)


# ------------------------------------------------------------------ main
def main():
    # Windows consoles default to a legacy code page; the summary contains non-ASCII characters
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    run_dir = OUT_ROOT / ("run_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    tdir = run_dir / "tables"
    pdir = run_dir / "predictions"
    tdir.mkdir(parents=True, exist_ok=True)
    pdir.mkdir(parents=True, exist_ok=True)

    r17g = latest("LATEST_STAGE17G_FINAL_MODEL_LOCK.txt")
    r17h = latest("LATEST_STAGE17H_LOCKED_UDIAT_EVALUATION.txt")
    r17fc = latest("LATEST_STAGE17F_C_LATE_FUSION.txt")
    lock = json.loads((r17g / "STAGE17G_FINAL_MODEL_LOCK.json").read_text(encoding="utf-8"))
    locked_thr = float(lock["ensemble_rule"]["locked_threshold"])
    comp_df = pd.read_csv(r17h / "predictions" / "stage17h_component_udiat_probabilities.csv")
    h_pred = pd.read_csv(r17h / "predictions" / "stage17h_locked_udiat_predictions.csv")

    _, r17e, r17fa, r17fb, _ = fc.load_stage_runs()
    records = fc.make_model_records(r17e, r17fa, r17fb)
    model_agg = fc.aggregate_model_records(records)

    # components: the locked fusion's models; a missing family -> its top model by validation score
    spec0 = lock["seed_specs"][0]
    comp = {SHORT[family(m)]: m for m in spec0["model_ids"]}
    for fam, k in SHORT.items():
        if k not in comp:
            comp[k] = model_agg[model_agg["family"] == fam].sort_values("val_score_mean", ascending=False)["model_id"].iloc[0]
    locked_letters = "".join(SHORT[family(m)] for m in spec0["model_ids"])
    for m in spec0["model_ids"]:
        if family(m) == "CNN":
            _, cfg, view = m.split("::")
            NAMES["C"] = f"{cfg.replace('_ImageNet', '')} ({view})"
        elif family(m) == "LORA":
            NAMES["L"] = f"{m.split('::')[1]}"
        elif family(m) == "FROZEN":
            NAMES["F"] = f"{m.split('::')[1]} {m.split('::')[2]}"
    locked_w = {int(s["seed"]): [float(x) for x in s["weights"]] for s in lock["seed_specs"]}

    subsets = ["C", "L", "F", "CL", "CF", "LF", "CLF"]
    rows, deltas, weights_rows = [], [], []
    store = {}
    for sub in subsets:
        mids = [comp[k] for k in sub]
        if sub == locked_letters:
            order = [SHORT[family(m)] for m in spec0["model_ids"]]
            mids = list(spec0["model_ids"])
            wbs = {s: tuple(locked_w[s]) for s in SEEDS}
            wsrc = "Stage 17G lock"
        elif len(sub) == 1:
            wbs = {s: (1.0,) for s in SEEDS}
            wsrc = "single branch"
        elif len(sub) == 2:
            wbs = {s: pair_weights_on_val(records, mids, s) for s in SEEDS}
            wsrc = "pair grid 0.05 on validation (17F-C function)"
        else:
            wbs = {}
            for s in SEEDS:
                vp = fc.load_aligned_predictions(records, mids, s, split_name="val")
                best = fc.search_best_fusion_on_val(vp["y_true"], vp, fc.triple_weights(fc.TRIPLE_WEIGHT_STEP))
                wbs[s] = tuple(json.loads(best["weights"]))
            wsrc = "triple grid 0.10 on validation (17F-C function)"
        for s in SEEDS:
            weights_rows.append({"subset": sub, "seed": s, "model_ids": " || ".join(mids),
                                 "weights": json.dumps(list(wbs[s])), "weight_source": wsrc})

        kv, yv, pv = five_seed(records, mids, wbs, "val")
        kt, yt, pt = five_seed(records, mids, wbs, "test")
        ev, et = pv.mean(0), pt.mean(0)
        thr, rule = fc.select_threshold_on_val(yv, ev)
        if sub == locked_letters and abs(thr - locked_thr) > 1e-9:
            raise RuntimeError(f"Recomputed threshold {thr} != locked {locked_thr}")
        yu, pu = udiat_five_seed(comp_df, mids, wbs)
        eu = pu.mean(0) if pu is not None else None
        if sub == locked_letters:
            ref = h_pred["prob_malignant_locked_ensemble"].values
            if not np.allclose(eu, ref, atol=1e-6):
                raise RuntimeError("Recomputed UDIAT ensemble differs from Stage 17H")
        store[sub] = dict(kv=kv, yv=yv, ev=ev, kt=kt, yt=yt, et=et, yu=yu, eu=eu, thr=thr, mids=mids)
        pd.DataFrame({"sample_key": kv, "y_true": yv, "prob": ev}).to_csv(pdir / f"val_{sub}.csv", index=False)
        pd.DataFrame({"sample_key": kt, "y_true": yt, "prob": et}).to_csv(pdir / f"test_{sub}.csv", index=False)
        if eu is not None:
            pd.DataFrame({"sample_index": np.arange(len(yu)), "y_true": yu, "prob": eu}).to_csv(
                pdir / f"udiat_{sub}.csv", index=False)

        for split, y, p in [("validation", yv, ev), ("development_test", yt, et), ("UDIAT", yu, eu)]:
            if p is None:
                continue
            r = {"subset": sub, "branches": " + ".join(NAMES[k] for k in sub),
                 "split": split, "n": len(y), "threshold": thr, "threshold_rule": rule,
                 "in_stage17f_c_candidate_set": sub in ("CL", "LF", "CLF"),
                 "is_locked_model": sub == locked_letters}
            r.update(metrics(y, p, thr))
            if split != "validation":
                r.update(bootstrap_ci(y, p, thr))
            rows.append(r)

    abl = pd.DataFrame(rows)
    abl.to_csv(tdir / "branch_ablation_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(weights_rows).to_csv(tdir / "branch_ablation_weights.csv", index=False, encoding="utf-8-sig")

    # paired AUC comparisons vs the locked model
    ref = store[locked_letters]
    for sub in subsets:
        if sub == locked_letters:
            continue
        s = store[sub]
        for split, key, y_ref, p_ref, k_sub, p_sub in [
            ("development_test", "kt", ref["yt"], ref["et"], s["kt"], s["et"]),
            ("UDIAT", None, ref["yu"], ref["eu"], None, s["eu"]),
        ]:
            if p_sub is None:
                continue
            if key is not None:
                p_sub = pd.Series(p_sub, index=k_sub).reindex(ref["kt"]).values
            a_sub, a_ref, diff, z, pval = delong_paired(y_ref, p_sub, p_ref)
            ci = bootstrap_ci(y_ref, p_sub, s["thr"], extra=p_ref)
            deltas.append({"comparison": f"{sub} vs {locked_letters}",
                           "model": " + ".join(NAMES[k] for k in sub),
                           "reference": " + ".join(NAMES[k] for k in locked_letters),
                           "split": split, "n": len(y_ref), "auc_model": a_sub, "auc_reference": a_ref,
                           "auc_diff": diff, "delong_z": z, "delong_p": pval,
                           "bootstrap_diff_ci_low": ci["auc_diff_vs_ref_ci_low"],
                           "bootstrap_diff_ci_high": ci["auc_diff_vs_ref_ci_high"]})
    dl = pd.DataFrame(deltas)
    dl.to_csv(tdir / "paired_auc_comparisons_vs_locked.csv", index=False, encoding="utf-8-sig")

    # label-conflict exclusion (locked ensemble, locked threshold)
    split_rep_dir = Path((EXP / "LATEST_STAGE17B_NEW_PROTOCOL_MANIFEST.txt").read_text(encoding="utf-8").strip())
    sp_runs = sorted((EXP / "stage17b_patient_level_split_outputs").glob("run_*"))
    conf = pd.read_csv(sp_runs[-1] / "near_duplicate_label_conflicts.csv")
    conf_names = set()
    for side in ("a", "b"):
        for ds, img in zip(conf[f"dataset_{side}"], conf[f"image_{side}"]):
            conf_names.add((ds, img))
    folder = {"BUSI": "busi", "BUS-BRA": "busbra", "BrEaST": "breast-lesions"}

    def is_conflict(key):
        k = str(key).replace("/", "\\").lower()
        name = k.split("\\")[-1]
        return any(name == img.lower() and folder[ds] in k for ds, img in conf_names)

    ex_rows = []
    for split, keys, y, p in [("validation", ref["kv"], ref["yv"], ref["ev"]),
                              ("development_test", ref["kt"], ref["yt"], ref["et"])]:
        mask = np.array([is_conflict(k) for k in keys])
        for label, sel in [("all images", np.ones_like(mask)), ("label-conflict near-duplicates excluded", ~mask)]:
            r = {"split": split, "set": label, "n": int(sel.sum()), "n_excluded": int((~sel).sum())}
            r.update(metrics(y[sel], p[sel], locked_thr))
            ex_rows.append(r)
    ex = pd.DataFrame(ex_rows)
    ex.to_csv(tdir / "label_conflict_exclusion_metrics.csv", index=False, encoding="utf-8-sig")

    # Stage 17F-C fusion-type summary
    agg = pd.read_csv(r17fc / "tables" / "stage17f_c_aggregate_fusion_results.csv")
    best_type = (agg.sort_values("final_val_selection_score_tuned_mean", ascending=False)
                 .groupby("fusion_type", as_index=False).head(1))
    cols = ["fusion_type", "fusion_id", "final_val_selection_score_tuned_mean", "val_tuned_auc_mean",
            "val_tuned_auc_std", "development_test_tuned_auc_mean", "development_test_tuned_auc_std",
            "development_test_tuned_balanced_accuracy_mean"]
    best_type[[c for c in cols if c in best_type.columns]].to_csv(
        tdir / "stage17f_c_best_per_fusion_type.csv", index=False, encoding="utf-8-sig")

    # original vs revised
    def lock_rows(lock_json, h_json, tag):
        v, t = lock_json["locked_validation_metrics"], lock_json["locked_development_test_metrics_report_only"]
        hm = next(x for x in h_json.values() if isinstance(x, dict) and "udiat_locked_auc" in x)
        out = []
        for split, d, pre in [("validation", v, "locked_val_"), ("development_test", t, "locked_development_test_"),
                              ("UDIAT", hm, "udiat_locked_")]:
            out.append({"protocol": tag, "split": split, "model": lock_json["selected_fusion_id"],
                        "threshold": lock_json["ensemble_rule"]["locked_threshold"],
                        **{m: d.get(pre + m, np.nan) for m in MAIN_METRICS}})
        return out

    o17g = sorted((ORIGINAL_EXP / "stage17g_final_model_lock_outputs").glob("run_*"))[-1]
    o17h = sorted((ORIGINAL_EXP / "stage17h_single_locked_udiat_external_evaluation_outputs").glob("run_*"))[-1]
    rd = lambda p: json.loads(p.read_text(encoding="utf-8"))
    comp_rows = lock_rows(rd(o17g / "STAGE17G_FINAL_MODEL_LOCK.json"),
                          rd(o17h / "STAGE17H_LOCKED_UDIAT_EXTERNAL_EVALUATION.json"),
                          "original (image-level split; UDIAT first use)")
    comp_rows += lock_rows(lock, rd(r17h / "STAGE17H_LOCKED_UDIAT_EXTERNAL_EVALUATION.json"),
                           "revised (patient-level split; UDIAT second use)")
    oc = pd.DataFrame(comp_rows)
    oc.to_csv(tdir / "original_vs_revised_locked_model.csv", index=False, encoding="utf-8-sig")

    # summary
    def fmt(x):
        return "" if pd.isna(x) else f"{x:.4f}"

    md = ["# Stage 17J – revision reporting", "",
          f"Created: {datetime.now():%Y-%m-%d %H:%M:%S}",
          f"Stage 17G lock: `{r17g}`", f"Stage 17H run: `{r17h}`", "",
          "All weights and thresholds were selected on development validation. UDIAT was only scored.", "",
          "## Original vs revised locked model", "",
          "| Protocol | Split | AUC | BA | Sens | Spec | F1 | MCC | Brier | ECE15 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in oc.iterrows():
        md.append(f"| {r['protocol']} | {r['split']} | " + " | ".join(fmt(r[m]) for m in MAIN_METRICS) + " |")
    md += ["", "## Branch ablation (five-seed mean, validation-selected weights and thresholds)", "",
           "| Branches | Split | Thr | AUC [95% CI] | BA | Sens | Spec |", "|---|---|---|---|---|---|---|"]
    for _, r in abl.iterrows():
        ci = "" if pd.isna(r.get("auc_ci_low", np.nan)) else f" [{r['auc_ci_low']:.4f}–{r['auc_ci_high']:.4f}]"
        md.append(f"| {r['branches']}{' (locked)' if r['is_locked_model'] else ''} | {r['split']} | {r['threshold']:.3f} | "
                  f"{r['auc']:.4f}{ci} | {r['balanced_accuracy']:.4f} | {r['sensitivity_recall']:.4f} | {r['specificity']:.4f} |")
    md += ["", "## Paired AUC comparison against the locked model", "",
           "| Model | Split | AUC model | AUC locked | Δ | DeLong p | Bootstrap 95% CI of Δ |", "|---|---|---|---|---|---|---|"]
    for _, r in dl.iterrows():
        md.append(f"| {r['model']} | {r['split']} | {r['auc_model']:.4f} | {r['auc_reference']:.4f} | {r['auc_diff']:+.4f} | "
                  f"{r['delong_p']:.4g} | [{r['bootstrap_diff_ci_low']:+.4f}, {r['bootstrap_diff_ci_high']:+.4f}] |")
    md += ["", "## Label-conflict near-duplicates excluded (locked ensemble, locked threshold)", "",
           "| Split | Set | n | Excluded | AUC | BA | Sens | Spec |", "|---|---|---|---|---|---|---|---|"]
    for _, r in ex.iterrows():
        md.append(f"| {r['split']} | {r['set']} | {r['n']} | {r['n_excluded']} | {fmt(r['auc'])} | "
                  f"{fmt(r['balanced_accuracy'])} | {fmt(r['sensitivity_recall'])} | {fmt(r['specificity'])} |")
    md += ["", "## Stage 17F-C: best candidate per fusion type (validation score)", "",
           "| Type | Val score | Val AUC | Dev-test AUC |", "|---|---|---|---|"]
    for _, r in best_type.iterrows():
        md.append(f"| {r['fusion_type']} | {r['final_val_selection_score_tuned_mean']:.4f} | "
                  f"{r['val_tuned_auc_mean']:.4f} | {r['development_test_tuned_auc_mean']:.4f} |")
    (run_dir / "STAGE17J_REVISION_SUMMARY.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (run_dir / "RUN_COMPLETED.flag").write_text(datetime.now().isoformat(), encoding="utf-8")
    (EXP / "LATEST_STAGE17J_REVISION_REPORTING.txt").write_text(str(run_dir), encoding="utf-8")
    print("\n".join(md))
    print(f"\nOutputs: {run_dir}")


if __name__ == "__main__":
    main()
