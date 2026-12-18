# -*- coding: utf-8 -*-
"""
Step 6.7 (optional) - sensitivity analysis: the locked configuration retrained without the 20 label-conflict images.

The 20 images (BUSI 18, BUS-BRA 2) are removed from training and validation (17 + 3 images; the internal test set contains none).
Everything else follows the locked recipe: 5 x ConvNeXt-Tiny ROI + 5 x ConvNeXt-Tiny context + 5 x DINOv2-LoRA last2 r8, same hyperparameters and seeds,
per-seed triple weights searched on the (reduced) validation set with the Stage 17F-C grid, ensemble threshold with the Stage 17G rule.
The locked model of Step 5 is NOT changed; this is reported only as a sensitivity analysis. BUS-UCLM and UDIAT are only scored.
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
SEEDS = [0, 1, 2, 3, 4]


def build_records_67(ctx):
    cn = a6.latest("LATEST_ADIM6_67_CONVNEXT.txt")
    lo = a6.latest("LATEST_ADIM6_67_LORA.txt")
    assert (cn / "RUN_COMPLETED.flag").exists() and (lo / "RUN_COMPLETED.flag").exists()
    rows = []
    for _, r in fc.read_all_result_jsons(cn).iterrows():
        rows.append({"family": "CNN", "model_id": f"CNN::{r['config_name']}::{r['view_name']}", "seed": int(r["seed"]), "exp_dir": r["_exp_dir"],
                     "result_json_path": r["_result_json_path"], "val_score": float(r["final_val_selection_score_tuned"]),
                     "val_auc": float(r["val_tuned_auc"]), "devtest_auc": float(r["development_test_tuned_auc"])})
    for _, r in fc.read_all_result_jsons(lo).iterrows():
        rows.append({"family": "LORA", "model_id": f"LORA::{r['config_name']}", "seed": int(r["seed"]), "exp_dir": r["_exp_dir"],
                     "result_json_path": r["_result_json_path"], "val_score": float(r["final_val_selection_score_tuned"]),
                     "val_auc": float(r["val_tuned_auc"]), "devtest_auc": float(r["development_test_tuned_auc"])})
    rec = pd.DataFrame(rows)
    assert len(rec) == 15 and rec["val_auc"].min() >= 0.70, "unexpected number of runs or a validation AUC below 0.70"
    return rec, cn, lo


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
    out = a6.EXP / "adim6_67_outputs" / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True)
    ctx = a6.load_context()
    store = a6.build_store(ctx)
    groups = a6.groups_for(ctx, store)
    ref = store["RXL"]
    rec, cn_run, lo_run = build_records_67(ctx)
    L = ctx["L"]
    ids = [L["R"], L["X"], L["L"]]
    device = torch.device("cuda")
    man = pd.read_csv(a6.EXP / "adim6_67_data" / "development_manifest_v3_noconflict.csv", encoding="utf-8-sig")
    val_df = man[man["split"] == "val"].reset_index(drop=True)

    # ---- per-seed triple weights on the reduced validation set (17F-C functions)
    cand = {"fusion_id": "RETRAINED_TRIPLE", "fusion_type": "TRIPLE", "model_ids": ids}
    srows = [fc.evaluate_fusion_candidate(cand, rec, s) for s in SEEDS]
    wbs = {s: json.loads(r["weights"]) for s, r in zip(SEEDS, srows)}
    print("per-seed weights (retrained):", wbs, flush=True)

    # ---- inference check on the reduced validation set, then development ensembles
    def predict(mid, seed, df):
        r = fc.get_record(rec, mid, seed)
        result = h.read_json(Path(r["result_json_path"]))
        if mid.startswith("CNN::"):
            p, _, idx = h.predict_cnn_component(result, df.reset_index(drop=True), device)
        else:
            p, _, idx = h.predict_lora_component(result, df.reset_index(drop=True), device)
        assert np.array_equal(idx, np.arange(len(df)))
        return np.asarray(p, dtype=float)

    chk = {}
    for mid, s in [(ids[0], 0), (ids[1], 4), (ids[2], 0)]:
        p = predict(mid, s, val_df)
        r = fc.get_record(rec, mid, s)
        st = pd.read_csv(Path(r["exp_dir"]) / "predictions" / "val_predictions.csv")
        st = st.set_index(st["image_path"].astype(str))["prob_malignant"].reindex(val_df["image_path"].astype(str).values).values
        c = {"max_abs_diff": float(np.abs(p - st).max()),
             "auc_inference": float(h.compute_metrics_from_probs(val_df["binary_label"].values, p, 0.5)["auc"]),
             "auc_stored": float(h.compute_metrics_from_probs(val_df["binary_label"].values, st, 0.5)["auc"])}
        chk[f"{mid}|seed{s}"] = c
        assert abs(c["auc_inference"] - c["auc_stored"]) < 3e-3 and c["max_abs_diff"] < 0.1, c
    (out / "inference_check_development_validation.json").write_text(json.dumps(chk, indent=2), encoding="utf-8")
    print("[CHECK]", json.dumps(chk)[:300], flush=True)

    def ens_dev(split):
        mats, keys_ref, y_ref = [], None, None
        for s in SEEDS:
            pack = fc.load_aligned_predictions(rec, ids, s, split_name=split)
            p = pd.Series(fc.fuse_probs(pack, wbs[s]), index=pack["df"]["sample_key"].astype(str).values)
            y = pd.Series(pack["y_true"], index=p.index)
            if keys_ref is None:
                keys_ref, y_ref = p.index, y
            else:
                p, y = p.reindex(keys_ref), y.reindex(keys_ref)
            mats.append(p.values)
        return keys_ref.values, y_ref.values.astype(int), np.mean(mats, axis=0)

    kv, yv, pv = ens_dev("val")
    kt, yt, pt = ens_dev("test")
    order = pd.Series(np.arange(len(kt)), index=kt).reindex(ref["internal_test"][2]).values
    assert not np.isnan(order).any()
    pt = pt[order.astype(int)]
    thr, _ = fc.select_threshold_on_val(yv, pv)
    probs = {"validation": (yv, pv), "internal_test": (ref["internal_test"][0], pt)}
    for dn, df_ in [("BUS-UCLM", ctx["uclm"]), ("UDIAT", ctx["udiat"])]:
        acc = []
        for s in SEEDS:
            a = 0
            for mid, w in zip(ids, wbs[s]):
                a = a + float(w) * predict(mid, s, df_)
            acc.append(np.clip(a, 0, 1))
        probs[dn] = (ref[dn][0], np.mean(acc, axis=0))
        print(f"[{dn}] scored", flush=True)

    rows = []
    for sname in ["validation", "internal_test", "BUS-UCLM", "UDIAT"]:
        y, p = probs[sname]
        m = h.compute_metrics_from_probs(y, p, thr)
        rr = {"set": sname, "model": "Retrained without label-conflict images (sensitivity analysis)", "threshold": thr, "n": len(y), "auc": m["auc"],
              "balanced_accuracy": m["balanced_accuracy"], "sensitivity": m["sensitivity_recall"], "specificity": m["specificity"],
              "tn": m["tn"], "fp": m["fp"], "fn": m["fn"], "tp": m["tp"]}
        if sname != "validation":
            yl, pl = ref[sname][0], ref[sname][1]
            a1, a0, diff, z, pv_ = j.delong_paired(yl, p, pl)
            lo, hi, nv, ncl = a6.cluster_auc_diff(yl, p, pl, groups[sname])
            rr.update({"auc_locked": a0, "auc_diff_vs_locked": diff, "delong_p": pv_, "cluster_boot_diff_ci_low": lo, "cluster_boot_diff_ci_high": hi,
                       "resampling_unit": {"internal_test": "development group", "BUS-UCLM": "patient", "UDIAT": "image"}[sname]})
        yl, pl = (ref["val"][0], ref["val"][1]) if sname == "validation" else (ref[sname][0], ref[sname][1])
        ml = h.compute_metrics_from_probs(yl, pl, ctx["thr"])
        rows += [rr, {"set": sname, "model": "Locked model (Step 5, unchanged)", "threshold": ctx["thr"], "n": len(yl), "auc": ml["auc"],
                      "balanced_accuracy": ml["balanced_accuracy"], "sensitivity": ml["sensitivity_recall"], "specificity": ml["specificity"],
                      "tn": ml["tn"], "fp": ml["fp"], "fn": ml["fn"], "tp": ml["tp"]}]
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "tablo_etiket_celiskisi_duyarlilik.csv", index=False, encoding="utf-8-sig")
    cap = ("# Sensitivity analysis: locked configuration retrained without the 20 label-conflict images\n\nThe 20 images of near-duplicate pairs with conflicting labels "
           "(BUSI 18, BUS-BRA 2) were removed from training (17) and validation (3); the internal test set contains none. Same architectures, hyperparameters and seeds; per-seed "
           "triple weights and the ensemble threshold were re-selected on the reduced validation set (so the 'validation' rows are different samples: 409 vs 412 images). "
           "The locked model is unchanged; this is a sensitivity analysis only. Differences are retrained minus locked; DeLong treats images as independent; intervals are paired "
           "cluster bootstraps (2000 resamples, seed 20260713).\n\n")
    (out / "tablo_etiket_celiskisi_duyarlilik.md").write_text(cap + md_table(tab) + "\n", encoding="utf-8")
    (out / "run_info.json").write_text(json.dumps({"convnext_run": str(cn_run), "lora_run": str(lo_run), "weights": {str(k): v for k, v in wbs.items()},
                                                    "threshold": thr}, indent=2), encoding="utf-8")
    (a6.EXP / "LATEST_ADIM6_67.txt").write_text(str(out), encoding="utf-8")
    pd.set_option("display.width", 250)
    print(tab[["set", "model", "threshold", "auc", "balanced_accuracy", "sensitivity", "specificity"] +
              [c for c in ["auc_diff_vs_locked", "delong_p", "cluster_boot_diff_ci_low", "cluster_boot_diff_ci_high"] if c in tab.columns]].round(4).to_string(index=False))
    print(f"[DONE] {out}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
