# -*- coding: utf-8 -*-
"""
Step 6.5 - member-matched homogeneous ensembles versus the locked fusion.

Members: ConvNeXt-Tiny ROI and ConvNeXt-Tiny context, seeds 0-14 each (seeds 0-4 from the earlier stages, 5-14 from the Step 6.5
training run with identical hyperparameters). Ensembles (15 members each):
  (a) 15 x ConvNeXt ROI, (b) 15 x ConvNeXt context,
  (c) 15 x (ROI + context): per seed, the pair weights are searched on development validation with the Stage 17F-C grid (step 0.05).
Probabilities are averaged over the 15 members; the threshold is chosen on development validation with the Stage 17G rule.
Comparison with the locked fusion (5 x ROI + 5 x context + 5 x LoRA): AUC, BA, sensitivity, specificity on internal test, BUS-UCLM and
UDIAT; DeLong p with Holm-Bonferroni over the three comparisons of each set; paired cluster-bootstrap AUC-difference interval
(internal test: development groups, BUS-UCLM: patients, UDIAT: images; 2000 resamples, seed 20260713).
BUS-UCLM / UDIAT are only scored; nothing is selected with them. Before any external data are touched, the inference code is checked on
development validation data against the stored predictions of the new models.
"""

from datetime import datetime
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import torch

import adim6_common as a6
import stage17f_c_development_only_late_fusion as fc
import stage17h_single_locked_udiat_external_evaluation as h
import stage17j_revision_reporting as j

h.NUM_WORKERS, h.PERSISTENT_WORKERS = 2, False
ALL_SEEDS = list(range(15))
NEW_SEEDS = list(range(5, 15))


def build_records_15(ctx):
    run = a6.latest("LATEST_ADIM6_EXTRA_SEEDS.txt")
    assert (run / "RUN_COMPLETED.flag").exists()
    df = fc.read_all_result_jsons(run)
    rows = []
    for _, r in df.iterrows():
        rows.append({"family": "CNN", "model_id": f"CNN::{r['config_name']}::{r['view_name']}", "seed": int(r["seed"]), "exp_dir": r["_exp_dir"],
                     "result_json_path": r["_result_json_path"], "val_score": float(r["final_val_selection_score_tuned"]),
                     "val_auc": float(r["val_tuned_auc"]), "devtest_auc": float(r["development_test_tuned_auc"])})
    new = pd.DataFrame(rows)
    assert sorted(new["seed"].unique()) == NEW_SEEDS and len(new) == 20
    return pd.concat([ctx["records_df"], new], ignore_index=True), run


def ens_dev(records, mids, wbs, split):
    """15-member ensemble probabilities on val/test, aligned to the first member's sample order."""
    mats, y_ref, keys_ref = [], None, None
    for s in ALL_SEEDS:
        pack = fc.load_aligned_predictions(records, mids, s, split_name=split)
        p = pd.Series(fc.fuse_probs(pack, wbs[s]), index=pack["df"]["sample_key"].astype(str).values)
        y = pd.Series(pack["y_true"], index=p.index)
        if keys_ref is None:
            keys_ref, y_ref = p.index, y
        else:
            assert set(p.index) == set(keys_ref)
            p, y = p.reindex(keys_ref), y.reindex(keys_ref)
            assert np.array_equal(y.values, y_ref.values)
        mats.append(p.values)
    return keys_ref.values, y_ref.values.astype(int), np.vstack(mats)


def predict_members(records, mid, seeds, df, device):
    out = {}
    for s in seeds:
        r = fc.get_record(records, mid, s)
        result = h.read_json(Path(r["result_json_path"]))
        assert f"CNN::{result['config_name']}::{result['view_name']}" == mid
        p, _, idx = h.predict_cnn_component(result, df, device)
        assert np.array_equal(idx, np.arange(len(df)))
        out[s] = np.asarray(p, dtype=float)
    return out


def md_table(df):
    def f(v):
        if isinstance(v, (float, np.floating)):
            if np.isnan(v):
                return ""
            return f"{v:.2e}" if (v != 0 and abs(v) < 1e-3) else f"{v:.4f}"
        return str(v)
    cols = list(df.columns)
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"] +
                     ["| " + " | ".join(f(r[c]) for c in cols) + " |" for _, r in df.iterrows()])


def main():
    out = a6.EXP / "adim6_65_outputs" / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True)
    ctx = a6.load_context()
    store = a6.build_store(ctx)
    records, extra_run = build_records_15(ctx)
    L, thr_lock = ctx["L"], ctx["thr"]
    R, X = L["R"], L["X"]
    device = torch.device("cuda")
    dev = ctx["dev"]

    # ---- 1. inference check on development validation (before any external data)
    val_df = dev[dev["split"] == "val"].reset_index(drop=True)
    chk = {}
    for mid, s in [(R, 5), (R, 14), (X, 5), (X, 14)]:
        p = predict_members(records, mid, [s], val_df, device)[s]
        rec = fc.get_record(records, mid, s)
        stored = pd.read_csv(Path(rec["exp_dir"]) / "predictions" / "val_predictions.csv")
        stored = stored.set_index(stored["image_path"].astype(str))["prob_malignant"].reindex(val_df["image_path"].astype(str).values).values
        chk[f"{mid}|seed{s}"] = {"max_abs_diff": float(np.abs(p - stored).max()),
                                 "auc_inference": float(h.compute_metrics_from_probs(val_df["binary_label"].values, p, 0.5)["auc"]),
                                 "auc_stored": float(h.compute_metrics_from_probs(val_df["binary_label"].values, stored, 0.5)["auc"])}
        assert abs(chk[f"{mid}|seed{s}"]["auc_inference"] - chk[f"{mid}|seed{s}"]["auc_stored"]) < 2e-3
        assert chk[f"{mid}|seed{s}"]["max_abs_diff"] < 0.05
    (out / "inference_check_development_validation.json").write_text(json.dumps(chk, indent=2), encoding="utf-8")
    print("[CHECK] inference code reproduces stored development predictions:", json.dumps(chk)[:400], flush=True)

    # ---- 2. weights per seed for the (ROI + context) pair (validation only)
    w_pair = {}
    for s in ALL_SEEDS:
        w_pair[s] = list(j.pair_weights_on_val(records, [R, X], s))
    for s in range(5):   # seeds 0-4 must equal the Step 5 ablation pair 'RX'
        assert np.allclose(w_pair[s], store["RX"]["weights"][s]), "pair weights of seeds 0-4 differ from the Step 5 RX ablation"
    ens_defs = {"15 x ConvNeXt ROI": ([R], {s: [1.0] for s in ALL_SEEDS}),
                "15 x ConvNeXt context": ([X], {s: [1.0] for s in ALL_SEEDS}),
                "15 x (ConvNeXt ROI + context)": ([R, X], w_pair)}

    # ---- 3. external member predictions (seeds 0-4 from Stage 5F, 5-14 by inference)
    ext = {}
    for name, df_, comp in [("BUS-UCLM", ctx["uclm"], ctx["comp_u"]), ("UDIAT", ctx["udiat"], ctx["comp_d"])]:
        per = {}
        for mid in (R, X):
            old = {s: comp[(comp["seed"] == s) & (comp["model_id"] == mid)].sort_values("sample_index")["prob_malignant"].values for s in range(5)}
            new = predict_members(records, mid, NEW_SEEDS, df_.reset_index(drop=True), device)
            per[mid] = {**old, **new}
            print(f"[{name}] {mid}: members {sorted(per[mid])}", flush=True)
        ext[name] = per

    groups = a6.groups_for(ctx, store)
    ref = store["RXL"]
    ys = {"internal_test": ref["internal_test"][0], "BUS-UCLM": ref["BUS-UCLM"][0], "UDIAT": ref["UDIAT"][0]}
    ref_keys = ref["internal_test"][2]
    res = {}
    for name, (mids, wbs) in ens_defs.items():
        kv, yv, pv = ens_dev(records, mids, wbs, "val")
        kt, yt, pt = ens_dev(records, mids, wbs, "test")
        assert set(kt) == set(ref_keys)
        order = pd.Series(np.arange(len(kt)), index=kt).reindex(ref_keys).values
        pv_m, pt_m = pv.mean(0), pt.mean(0)[order]
        thr, rule = fc.select_threshold_on_val(yv, pv_m)
        probs = {"validation": (yv, pv_m), "internal_test": (ys["internal_test"], pt_m)}
        for dn in ("BUS-UCLM", "UDIAT"):
            acc = []
            for s in ALL_SEEDS:
                a = 0
                for mid, w in zip(mids, wbs[s]):
                    a = a + float(w) * ext[dn][mid][s]
                acc.append(np.clip(a, 0, 1))
            probs[dn] = (ys[dn], np.mean(acc, axis=0))
        res[name] = {"thr": thr, "probs": probs, "n_members": 15 * len(mids)}
    res["Locked fusion (5 ROI + 5 context + 5 LoRA)"] = {"thr": thr_lock, "n_members": 15, "probs": {
        "validation": (ref["val"][0], ref["val"][1]), "internal_test": (ys["internal_test"], ref["internal_test"][1]),
        "BUS-UCLM": (ys["BUS-UCLM"], ref["BUS-UCLM"][1]), "UDIAT": (ys["UDIAT"], ref["UDIAT"][1])}}

    # ---- 4. table
    rows = []
    locked_name = "Locked fusion (5 ROI + 5 context + 5 LoRA)"
    homo = [n for n in res if n != locked_name]
    for sname in ["validation", "internal_test", "BUS-UCLM", "UDIAT"]:
        part = []
        for n in homo:
            y, p = res[n]["probs"][sname]
            m = h.compute_metrics_from_probs(y, p, res[n]["thr"])
            r = {"set": sname, "ensemble": n, "members": res[n]["n_members"], "threshold": res[n]["thr"], "n": len(y), "auc": m["auc"],
                 "balanced_accuracy": m["balanced_accuracy"], "sensitivity": m["sensitivity_recall"], "specificity": m["specificity"],
                 "tn": m["tn"], "fp": m["fp"], "fn": m["fn"], "tp": m["tp"]}
            if sname != "validation":
                yl, pl = res[locked_name]["probs"][sname]
                a1, a0, diff, z, pv_ = j.delong_paired(yl, p, pl)
                lo, hi, nv, ncl = a6.cluster_auc_diff(yl, p, pl, groups[sname])
                r.update({"auc_locked": a0, "auc_diff_vs_locked": diff, "delong_p": pv_, "cluster_boot_diff_ci_low": lo, "cluster_boot_diff_ci_high": hi,
                          "resampling_unit": {"internal_test": "development group", "BUS-UCLM": "patient", "UDIAT": "image"}[sname]})
            part.append(r)
        if sname != "validation":
            adj = a6.holm([r["delong_p"] for r in part])
            for r, a_ in zip(part, adj):
                r["delong_p_holm"] = a_
        y, p = res[locked_name]["probs"][sname]
        m = h.compute_metrics_from_probs(y, p, thr_lock)
        part.append({"set": sname, "ensemble": locked_name, "members": 15, "threshold": thr_lock, "n": len(y), "auc": m["auc"],
                     "balanced_accuracy": m["balanced_accuracy"], "sensitivity": m["sensitivity_recall"], "specificity": m["specificity"],
                     "tn": m["tn"], "fp": m["fp"], "fn": m["fn"], "tp": m["tp"]})
        rows += part
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "tablo_homojen_topluluk.csv", index=False, encoding="utf-8-sig")
    cap = ("# Member-matched homogeneous ensembles vs the locked fusion\n\nEvery ensemble averages the probabilities of 15 members; thresholds were chosen on development "
           "validation with the Stage 17G rule (for the pair ensemble, per-seed weights from the Stage 17F-C grid on validation). The locked fusion is 5 x ConvNeXt ROI + "
           "5 x ConvNeXt context + 5 x DINOv2-LoRA with its locked weights and threshold. AUC differences are homogeneous ensemble minus locked fusion; DeLong p values "
           "treat images as independent and are Holm-corrected over the three homogeneous ensembles within each set; the interval is a paired cluster bootstrap "
           "(2000 resamples, seed 20260713; resampling units: development groups, patients, images). BUS-UCLM and UDIAT were only scored.\n\n")
    (out / "tablo_homojen_topluluk.md").write_text(cap + md_table(tab) + "\n", encoding="utf-8")
    (out / "run_info.json").write_text(json.dumps({"extra_seeds_run": str(extra_run), "pair_weights": {str(k): v for k, v in w_pair.items()},
                                                    "thresholds": {n: res[n]["thr"] for n in res}}, indent=2), encoding="utf-8")
    (a6.EXP / "LATEST_ADIM6_65.txt").write_text(str(out), encoding="utf-8")
    pd.set_option("display.width", 250)
    print(tab[["set", "ensemble", "threshold", "auc", "balanced_accuracy", "sensitivity", "specificity"] +
              [c for c in ["auc_diff_vs_locked", "delong_p", "delong_p_holm", "cluster_boot_diff_ci_low", "cluster_boot_diff_ci_high"] if c in tab.columns]]
          .round(4).to_string(index=False))
    print(f"[DONE] {out}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
