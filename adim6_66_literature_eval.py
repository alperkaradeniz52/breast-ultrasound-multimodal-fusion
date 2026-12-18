# -*- coding: utf-8 -*-
"""
Step 6.6 - evaluation of the literature-style comparison models against the locked fusion.

Per model the learning rate is chosen on development validation only (five-seed mean of the validation selection score S; ties: validation AUC),
exactly as fixed in ADIM6_ON_KAYIT.md. The selected configuration's five seeds are averaged, the threshold is chosen on validation with the
Stage 17G rule. BUS-UCLM and UDIAT are only scored. The inference code is first checked against stored development validation predictions.
Comparison with the locked fusion: AUC, BA, sensitivity, specificity; DeLong p with Holm (two comparisons per set); paired cluster-bootstrap
AUC-difference interval (development groups / patients / images; 2000 resamples, seed 20260713).
"""

from datetime import datetime
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import torch

import adim6_common as a6
import adim6_lit_models as lm
import stage17f_c_development_only_late_fusion as fc
import stage17h_single_locked_udiat_external_evaluation as h
import stage17j_revision_reporting as j

h.NUM_WORKERS, h.PERSISTENT_WORKERS = 2, False
SEEDS = [0, 1, 2, 3, 4]
LABEL = {"deit_vit_concat": "DeiT-S + ViT-S feature-concatenation network (Al-Tam-style)", "vit_r26_hybrid": "CNN-ViT hybrid reference (R26 + ViT-S)"}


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


def load_run_predictions(exp_dir, split):
    f = Path(exp_dir) / "predictions" / ("val_predictions.csv" if split == "val" else "development_test_predictions.csv")
    d = pd.read_csv(f)
    return pd.Series(d["prob_malignant"].values, index=d["image_path"].astype(str).values), pd.Series(d["y_true"].values, index=d["image_path"].astype(str).values)


def main():
    out = a6.EXP / "adim6_66_outputs" / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True)
    ctx = a6.load_context()
    store = a6.build_store(ctx)
    groups = a6.groups_for(ctx, store)
    ref = store["RXL"]
    run = a6.latest("LATEST_ADIM6_LITERATURE.txt")
    assert (run / "RUN_COMPLETED.flag").exists()
    res = fc.read_all_result_jsons(run)
    assert len(res) == 20, f"expected 20 runs, found {len(res)}"
    res["val_auc"] = res["val_tuned_auc"].astype(float)
    res["lr"] = res["config"].map(lambda c: float(c["lr"]))
    assert res["val_auc"].min() >= 0.70, "a run has validation AUC < 0.70 (stop condition)"
    agg = res.groupby(["model_name", "config_name", "lr"]).agg(n_seeds=("seed", "size"), S_mean=("final_val_selection_score_tuned", "mean"),
                                                                val_auc_mean=("val_auc", "mean"), val_auc_min=("val_auc", "min"),
                                                                devtest_auc_mean=("development_test_tuned_auc", "mean")).reset_index()
    agg["selected"] = False
    chosen = {}
    for mn, g in agg.groupby("model_name"):
        best = g.sort_values(["S_mean", "val_auc_mean"], ascending=False).iloc[0]
        chosen[mn] = best["config_name"]
        agg.loc[(agg["model_name"] == mn) & (agg["config_name"] == best["config_name"]), "selected"] = True
    print(agg.round(4).to_string(index=False), flush=True)

    device = torch.device("cuda")
    dev = ctx["dev"]
    val_df = dev[dev["split"] == "val"].reset_index(drop=True)

    def infer(result, df):
        model = lm.build_lit_model(result["model_name"], pretrained=False)
        model = h.load_model_state(model, result["best_checkpoint"], device)
        model.to(device).eval()
        loader = h.make_image_loader(df.reset_index(drop=True), "roi_224_path", 32)
        p, _, idx = h.predict_image_model(model, loader, device)
        del model
        torch.cuda.empty_cache()
        assert np.array_equal(idx, np.arange(len(df)))
        return np.asarray(p, dtype=float)

    rows, comp_rows = [], []
    probs_by_model = {}
    chk = {}
    for mn, cfg in chosen.items():
        runs = res[(res["config_name"] == cfg)].sort_values("seed")
        assert list(runs["seed"]) == SEEDS
        # development predictions (stored) and the inference check on validation (seed 0 and 4)
        pv, pt = [], []
        for _, r in runs.iterrows():
            ps, ys = load_run_predictions(r["_exp_dir"], "val")
            pv.append(ps)
            pst, yst = load_run_predictions(r["_exp_dir"], "test")
            pt.append(pst)
        keys_v = pv[0].index
        keys_t = ref["internal_test"][2]
        yv = ys.reindex(keys_v).values.astype(int)
        pv_m = np.mean([p.reindex(keys_v).values for p in pv], axis=0)
        pt_m = np.mean([p.reindex(keys_t).values for p in pt], axis=0)
        assert not np.isnan(pt_m).any()
        thr, _ = fc.select_threshold_on_val(yv, pv_m)
        for s in (0, 4):
            r = runs[runs["seed"] == s].iloc[0]
            result = h.read_json(Path(r["_result_json_path"]))
            p_inf = infer(result, val_df)
            stored = load_run_predictions(r["_exp_dir"], "val")[0].reindex(val_df["image_path"].astype(str).values).values
            c = {"max_abs_diff": float(np.abs(p_inf - stored).max()),
                 "auc_inference": float(h.compute_metrics_from_probs(val_df["binary_label"].values, p_inf, 0.5)["auc"]),
                 "auc_stored": float(h.compute_metrics_from_probs(val_df["binary_label"].values, stored, 0.5)["auc"])}
            chk[f"{cfg}|seed{s}"] = c
            assert abs(c["auc_inference"] - c["auc_stored"]) < 3e-3 and c["max_abs_diff"] < 0.1, f"inference check failed for {cfg} seed {s}: {c}"
        probs = {"validation": (yv, pv_m), "internal_test": (ref["internal_test"][0], pt_m)}
        for dn, df_ in [("BUS-UCLM", ctx["uclm"]), ("UDIAT", ctx["udiat"])]:
            ps_ = [infer(h.read_json(Path(r["_result_json_path"])), df_) for _, r in runs.iterrows()]
            probs[dn] = (ref[dn][0], np.mean(ps_, axis=0))
            print(f"[{dn}] {cfg}: 5 seeds scored", flush=True)
        probs_by_model[mn] = {"cfg": cfg, "thr": thr, "probs": probs}
    (out / "inference_check_development_validation.json").write_text(json.dumps(chk, indent=2), encoding="utf-8")

    for sname in ["validation", "internal_test", "BUS-UCLM", "UDIAT"]:
        part = []
        for mn, d in probs_by_model.items():
            y, p = d["probs"][sname]
            m = h.compute_metrics_from_probs(y, p, d["thr"])
            r = {"set": sname, "model": LABEL[mn], "config": d["cfg"], "threshold": d["thr"], "n": len(y), "auc": m["auc"],
                 "balanced_accuracy": m["balanced_accuracy"], "sensitivity": m["sensitivity_recall"], "specificity": m["specificity"],
                 "tn": m["tn"], "fp": m["fp"], "fn": m["fn"], "tp": m["tp"]}
            if sname != "validation":
                yl, pl = ref[sname][0], ref[sname][1]
                a1, a0, diff, z, pv_ = j.delong_paired(yl, p, pl)
                lo, hi, nv, ncl = a6.cluster_auc_diff(yl, p, pl, groups[sname])
                r.update({"auc_locked": a0, "auc_diff_vs_locked": diff, "delong_p": pv_, "cluster_boot_diff_ci_low": lo, "cluster_boot_diff_ci_high": hi,
                          "resampling_unit": {"internal_test": "development group", "BUS-UCLM": "patient", "UDIAT": "image"}[sname]})
            part.append(r)
        if sname != "validation":
            for r, a_ in zip(part, a6.holm([r["delong_p"] for r in part])):
                r["delong_p_holm"] = a_
        y, p = ref["val"][:2] if sname == "validation" else ref[sname][:2]
        m = h.compute_metrics_from_probs(y, p, ctx["thr"])
        part.append({"set": sname, "model": "Locked fusion (5 ROI + 5 context + 5 LoRA)", "config": "locked", "threshold": ctx["thr"], "n": len(y),
                     "auc": m["auc"], "balanced_accuracy": m["balanced_accuracy"], "sensitivity": m["sensitivity_recall"], "specificity": m["specificity"],
                     "tn": m["tn"], "fp": m["fp"], "fn": m["fn"], "tp": m["tp"]})
        rows += part
    tab = pd.DataFrame(rows)
    agg.to_csv(out / "tablo_ayni_protokol_literatur_secim.csv", index=False, encoding="utf-8-sig")
    tab.to_csv(out / "tablo_ayni_protokol_literatur.csv", index=False, encoding="utf-8-sig")
    cap = ("# Literature-style comparison models under the same protocol\n\nSame split (patient/group level), ROI input (delta = 0.20, 224 x 224), same augmentation, class balancing, "
           "five seeds and threshold rule as the locked model (Stage 17G rule on validation). Learning rate chosen per model on validation (grid {1e-4, 3e-5}). "
           "No official code was found for CTMF-Net or for Al-Tam et al.; the models below are re-implementations following the published description with the deviations "
           "listed in ADIM6_ON_KAYIT.md (Small backbones, end-to-end fine-tuning, ROI input; the hybrid is a CNN-ViT reference model, not CTMF-Net). "
           "AUC differences are model minus locked fusion; DeLong p values treat images as independent and are Holm-corrected over the two models within each set; "
           "intervals are paired cluster bootstraps (2000 resamples, seed 20260713).\n\n## Learning-rate selection (validation only)\n\n")
    (out / "tablo_ayni_protokol_literatur.md").write_text(cap + md_table(agg) + "\n\n## Comparison with the locked fusion\n\n" + md_table(tab) + "\n", encoding="utf-8")
    (a6.EXP / "LATEST_ADIM6_66.txt").write_text(str(out), encoding="utf-8")
    pd.set_option("display.width", 250)
    print(tab[["set", "model", "threshold", "auc", "balanced_accuracy", "sensitivity", "specificity"] +
              [c for c in ["auc_diff_vs_locked", "delong_p", "delong_p_holm", "cluster_boot_diff_ci_low", "cluster_boot_diff_ci_high"] if c in tab.columns]]
          .round(4).to_string(index=False))
    print(f"[DONE] {out}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
