# -*- coding: utf-8 -*-
"""
DuoFusion-BUS - Step 6 shared helpers (reporting only; nothing here trains or selects with BUS-UCLM / UDIAT).

load_context()  : lock, external evaluation outputs, manifests, records, branch ids and locked weights
build_store()   : five-seed ensemble probabilities of every branch subset of the locked model
                  (R = ConvNeXt-Tiny ROI, X = ConvNeXt-Tiny context, L = DINOv2-LoRA last2 r8) on validation,
                  internal test, BUS-UCLM and UDIAT; pair weights and thresholds are chosen on validation only
                  (same procedure as Stage 5G); cached in deneyler/adim6_cache
group helpers   : cluster bootstrap with paired metrics, Holm-Bonferroni
"""

from pathlib import Path
import json
import os
import pickle

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import stage17f_c_development_only_late_fusion as fc
import stage17j_revision_reporting as j
import stage5c_candidates as c5

PROJECT_ROOT = Path(os.environ.get("DUOFUSION_PROJECT_ROOT", r"C:\Users\Alper\Desktop\Alper\Makaleler\ultrasonMeme_v3"))
EXP = PROJECT_ROOT / "deneyler"
CACHE = EXP / "adim6_cache"
SEEDS = fc.SEED_LIST
BOOT_N, BOOT_SEED = 2000, 20260713
NAMES = {"R": "ConvNeXt-Tiny ROI", "X": "ConvNeXt-Tiny context", "L": "DINOv2-LoRA last2 r8"}
SETS = ["internal_test", "BUS-UCLM", "UDIAT"]


def latest(name):
    return Path((EXP / name).read_text(encoding="utf-8").strip())


def rd(p):
    return pd.read_csv(p, encoding="utf-8-sig")


def load_context():
    lock_run = latest("LATEST_STAGE5E_FINAL_MODEL_LOCK.txt")
    ev_run = latest("LATEST_STAGE5F_EXTERNAL_EVALUATION.txt")
    crops = latest("LATEST_STAGE5A_CROPS.txt")
    lock = json.loads((lock_run / "STAGE5E_FINAL_MODEL_LOCK.json").read_text(encoding="utf-8"))
    assert lock_run.name == "run_20261215_171808", "the Step 5 lock must be the one named in the Step 6 plan"
    spec = lock["spec"]
    ids = spec["seed_specs"][0]["model_ids"]
    L = {"R": ids[0], "X": ids[1], "L": ids[2]}
    assert L["R"].endswith("::roi_224") and L["X"].endswith("::ctx_224") and L["L"].startswith("LORA::")
    ctx = {
        "lock": lock, "lock_run": lock_run, "ev_run": ev_run, "crops": crops, "spec": spec, "L": L,
        "thr": float(lock["ensemble_rule"]["locked_threshold"]),
        "w_locked": {int(s["seed"]): [float(x) for x in s["weights"]] for s in spec["seed_specs"]},
        "dev": rd(crops / "manifests" / "development_manifest_v3.csv"),
        "uclm": rd(crops / "manifests" / "bus_uclm_manifest_v3.csv"),
        "udiat": rd(crops / "manifests" / "udiat_manifest_v3.csv"),
    }
    ctx["records_df"], ctx["runs"] = c5.build_records(include_ctx=True)
    ctx["pred_u"] = rd(ev_run / "predictions" / "busuclm_locked_predictions.csv")
    ctx["pred_d"] = rd(ev_run / "predictions" / "udiat_locked_predictions.csv")
    ctx["comp_u"] = rd(ev_run / "predictions" / "busuclm_component_probabilities.csv")
    ctx["comp_d"] = rd(ev_run / "predictions" / "udiat_component_probabilities.csv")
    return ctx


def ext_probs(comp, mids, wbs):
    out = []
    for s in SEEDS:
        acc = 0
        for m_, w_ in zip(mids, wbs[s]):
            d_ = comp[(comp["seed"] == s) & (comp["model_id"] == m_)].sort_values("sample_index")
            acc = acc + float(w_) * d_["prob_malignant"].values
        out.append(np.clip(acc, 0, 1))
    return np.vstack(out)


def build_store(ctx, force=False):
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / "ablation_store.pkl"
    if f.exists() and not force:
        return pickle.loads(f.read_bytes())
    L, thr, w_locked, records_df = ctx["L"], ctx["thr"], ctx["w_locked"], ctx["records_df"]
    store = {}
    for sub in ["R", "X", "L", "RX", "RL", "XL", "RXL"]:
        mids = [L[c] for c in sub]
        if len(sub) == 1:
            wbs = {s: [1.0] for s in SEEDS}
        elif len(sub) == 2:
            wbs = {s: list(j.pair_weights_on_val(records_df, mids, s)) for s in SEEDS}
        else:
            wbs = {s: [w_locked[s][["R", "X", "L"].index(c)] for c in sub] for s in SEEDS}
        kv, yv, pv = j.five_seed(records_df, mids, wbs, "val")
        kt, yt, pt = j.five_seed(records_df, mids, wbs, "test")
        thr_s, _ = fc.select_threshold_on_val(yv, pv.mean(0)) if len(sub) < 3 else (thr, "locked")
        if len(sub) == 3:
            chk, _ = fc.select_threshold_on_val(yv, pv.mean(0))
            assert abs(chk - thr) < 1e-9
        pu = ext_probs(ctx["comp_u"], mids, wbs).mean(0)
        pdd = ext_probs(ctx["comp_d"], mids, wbs).mean(0)
        store[sub] = {"thr": thr_s, "weights": wbs, "val": (yv, pv.mean(0), kv), "internal_test": (yt, pt.mean(0), kt),
                      "BUS-UCLM": (ctx["pred_u"]["binary_label"].values.astype(int), pu),
                      "UDIAT": (ctx["pred_d"]["binary_label"].values.astype(int), pdd)}
    # the full model must equal the stored locked predictions
    lp = rd(ctx["lock_run"] / "predictions" / "locked_development_test_predictions.csv")
    assert np.allclose(store["RXL"]["internal_test"][1], lp["prob_malignant_locked_ensemble"].values, atol=1e-9)
    assert np.allclose(store["RXL"]["BUS-UCLM"][1], ctx["pred_u"]["prob_malignant_locked_ensemble"].values, atol=1e-9)
    assert np.allclose(store["RXL"]["UDIAT"][1], ctx["pred_d"]["prob_malignant_locked_ensemble"].values, atol=1e-9)
    f.write_bytes(pickle.dumps(store))
    return store


def groups_for(ctx, store):
    """Resampling units: development group_id (internal test), BUS-UCLM patient, UDIAT image (no patient id)."""
    keys = store["RXL"]["internal_test"][2]
    gmap = ctx["dev"].set_index("image_path")["group_id"].to_dict()
    g_test = np.array([gmap[str(k)] for k in keys])
    g_uclm = ctx["pred_u"]["patient_id"].values
    g_udiat = np.arange(len(ctx["pred_d"]))
    return {"internal_test": g_test, "BUS-UCLM": g_uclm, "UDIAT": g_udiat}


def cluster_auc_diff(y, p1, p2, groups, n_boot=BOOT_N, seed=BOOT_SEED):
    """Paired cluster bootstrap of AUC(p1) - AUC(p2); resamples with one class are discarded."""
    rng = np.random.default_rng(seed)
    ids = pd.unique(groups)
    index = {g: np.where(groups == g)[0] for g in ids}
    d = []
    for _ in range(n_boot):
        idx = np.concatenate([index[ids[i]] for i in rng.integers(0, len(ids), len(ids))])
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        d.append(roc_auc_score(yb, p1[idx]) - roc_auc_score(yb, p2[idx]))
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), int(len(d)), int(len(ids))


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * p[i]))
        adj[i] = run
    return adj
