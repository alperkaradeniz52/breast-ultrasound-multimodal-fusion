# -*- coding: utf-8 -*-
"""
DuoFusion-BUS
Stage 5G - results package of Step 5 (figures + tables). Reporting only; nothing is trained, selected or changed.

Inputs: Stage 5E lock, Stage 5F single external evaluation (BUS-UCLM primary, UDIAT secondary), Stage 5C/5D candidate
tables, the Stage 5A manifests and, for the comparison with the previous (Step 1-4) model, the v2 lock / UDIAT outputs.
UDIAT never selects anything. Ablation weights and thresholds are chosen on development validation only.

  python stage5g_reporting_package.py <output_dir>
"""

from datetime import datetime
from pathlib import Path
import json
import os
import platform
import shutil
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.metrics import roc_curve, precision_recall_curve, average_precision_score, roc_auc_score

import stage17f_c_development_only_late_fusion as fc
import stage17j_revision_reporting as j
import stage17k_revision_package as k
import stage5c_candidates as c5

PROJECT_ROOT = Path(os.environ.get("DUOFUSION_PROJECT_ROOT", r"C:\Users\Alper\Desktop\Alper\Makaleler\ultrasonMeme_v3"))
EXP = PROJECT_ROOT / "deneyler"
V2_EXP = Path(os.environ.get("DUOFUSION_V2_EXPERIMENTS", r"C:\Users\Alper\Desktop\Alper\Makaleler\ultrasonMeme_v2\deneyler"))
SEEDS = fc.SEED_LIST
SETS = ["validation", "internal_test", "BUS-UCLM", "UDIAT"]
LABEL = {"validation": "Validation", "internal_test": "Internal test", "BUS-UCLM": "BUS-UCLM (primary external)",
         "UDIAT": "UDIAT (secondary external)"}
STYLE = {"validation": dict(color="#0072B2", ls="-", marker="o"), "internal_test": dict(color="#D55E00", ls="--", marker="s"),
         "BUS-UCLM": dict(color="#009E73", ls=":", marker="D"), "UDIAT": dict(color="#000000", ls="-.", marker="^")}
PT = 0.20


def latest(name, root=EXP):
    return Path((Path(root) / name).read_text(encoding="utf-8").strip())


def rd(p):
    return pd.read_csv(p, encoding="utf-8-sig")


# ------------------------------------------------------------------ cluster bootstrap of an AUC difference
def cluster_auc_diff(y, p1, p2, groups, n_boot=2000, seed=20260713):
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
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


# ------------------------------------------------------------------ figures (4 sets)
def fig_roc(P, thr):
    fig, ax = plt.subplots(figsize=(4.6, 4.6))
    for s in SETS:
        y, p = P[s]
        f, t, _ = roc_curve(y, p)
        st = STYLE[s]
        ax.plot(f, t, color=st["color"], ls=st["ls"], label=f"{LABEL[s]}, AUC {roc_auc_score(y, p):.3f}")
        fo, to, _ = k.op_point(y, p, thr)
        ax.plot([fo], [to], marker=st["marker"], ms=7, mfc="white", mec=st["color"], mew=1.6, ls="none")
    ax.plot([0, 1], [0, 1], color="0.6", lw=0.9, ls=":")
    ax.plot([], [], marker="o", ms=7, mfc="white", mec="0.2", mew=1.4, ls="none", label=f"Locked threshold {thr:.3f}")
    ax.set_xlabel("1 − Specificity (false-positive rate)")
    ax.set_ylabel("Sensitivity (true-positive rate)")
    ax.set_xlim(-0.01, 1.01); ax.set_ylim(-0.01, 1.01); ax.set_aspect("equal")
    ax.legend(loc="lower right", frameon=False, fontsize=7.2)
    return fig


def fig_pr(P, thr):
    fig, ax = plt.subplots(figsize=(4.6, 4.6))
    for s in SETS:
        y, p = P[s]
        pr, rc, _ = precision_recall_curve(y, p)
        st = STYLE[s]
        ax.plot(rc, pr, color=st["color"], ls=st["ls"], label=f"{LABEL[s]}, AP {average_precision_score(y, p):.3f}")
        ax.axhline(np.mean(y), color=st["color"], lw=0.7, ls=":", alpha=0.6)
        _, t, ppv = k.op_point(y, p, thr)
        ax.plot([t], [ppv], marker=st["marker"], ms=7, mfc="white", mec=st["color"], mew=1.6, ls="none")
    ax.plot([], [], color="0.4", lw=0.8, ls=":", label="Prevalence (no-skill) per set")
    ax.plot([], [], marker="o", ms=7, mfc="white", mec="0.2", mew=1.4, ls="none", label=f"Locked threshold {thr:.3f}")
    ax.set_xlabel("Recall (sensitivity)"); ax.set_ylabel("Precision (positive predictive value)")
    ax.set_xlim(-0.01, 1.01); ax.set_ylim(0.0, 1.03)
    ax.legend(loc="lower left", frameon=False, fontsize=7)
    return fig


def fig_confusion(P, thr):
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 7.0))
    for ax, s in zip(axes.ravel(), SETS):
        y, p = P[s]
        pred = (np.asarray(p) >= thr).astype(int)
        cm = np.array([[((y == a) & (pred == b)).sum() for b in (0, 1)] for a in (0, 1)])
        rown = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(rown, cmap="Greys", vmin=0, vmax=1.15)
        for i in range(2):
            for jx in range(2):
                ax.text(jx, i, f"{cm[i, jx]}\n({100 * rown[i, jx]:.1f}%)", ha="center", va="center",
                        color="white" if rown[i, jx] > 0.55 else "black", fontsize=10)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Benign", "Malignant"])
        ax.set_yticks([0, 1]); ax.set_yticklabels(["Benign", "Malignant"])
        ax.set_xlabel(f"Predicted class\n{LABEL[s]}, n = {len(y)}")
        ax.set_ylabel("Reference class")
        ax.spines[:].set_visible(False); ax.tick_params(length=0)
    fig.text(0.5, -0.01, f"Locked threshold {thr:.3f}; cells show counts and row percentages", ha="center", fontsize=8, color="0.25")
    fig.tight_layout()
    return fig


def fig_calibration(P):
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 7.2), sharey=True)
    for ax, s in zip(axes.ravel(), SETS):
        y, p = P[s]
        b = k.calib_bins(y, p)
        st = STYLE[s]
        ax.plot([0, 1], [0, 1], color="0.6", ls=":", lw=1.0)
        ax.plot(b[:, 0], b[:, 1], color=st["color"], ls=st["ls"], lw=1.2)
        ax.scatter(b[:, 0], b[:, 1], s=14 + 5 * np.sqrt(b[:, 2]), facecolor="white", edgecolor=st["color"], linewidth=1.5,
                   marker=st["marker"], zorder=3)
        ax.set_xlabel(f"Mean predicted probability\n{LABEL[s]} (ECE {j.fc.compute_ece(y, p, 15):.3f}, 15 bins)")
        ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02); ax.set_aspect("equal")
    for ax in axes[:, 0]:
        ax.set_ylabel("Observed fraction malignant")
    axes[1, 1].text(0.98, 0.04, "marker size ∝ √(bin count)", ha="right", va="bottom", fontsize=7, color="0.3")
    fig.tight_layout()
    return fig


def fig_threshold_curves(P, thr):
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 6.6), sharey=True)
    grid = np.linspace(0.0, 1.0, 201)
    for ax, s in zip(axes.ravel(), SETS):
        y, p = P[s]
        y = np.asarray(y).astype(int); p = np.asarray(p)
        sens = np.array([((p >= t) & (y == 1)).sum() / (y == 1).sum() for t in grid])
        spec = np.array([((p < t) & (y == 0)).sum() / (y == 0).sum() for t in grid])
        ax.plot(grid, sens, color="#0072B2", ls="-", label="Sensitivity")
        ax.plot(grid, spec, color="#D55E00", ls="--", label="Specificity")
        ax.axvline(thr, color="0.25", lw=1.0, ls=":")
        ax.text(thr + 0.012, 0.03, f"locked {thr:.3f}", rotation=90, fontsize=7.5, va="bottom", color="0.2")
        ax.set_xlabel(f"Decision threshold\n{LABEL[s]}")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    for ax in axes[:, 0]:
        ax.set_ylabel("Sensitivity / specificity")
    axes[0, 0].legend(loc="lower left", bbox_to_anchor=(0.46, 0.04), frameon=False, fontsize=7.5)
    fig.tight_layout()
    return fig


def fig_decision(P):
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.0), sharey=True)
    for ax, s in zip(axes, ["BUS-UCLM", "UDIAT"]):
        y, p = P[s]
        y = np.asarray(y).astype(int)
        pts = np.arange(0.01, 0.601, 0.005)
        ax.plot(pts, [k.net_benefit(y, p, t, t) for t in pts], color="#0072B2", lw=2.0, label="Locked ensemble (positive if p ≥ pₜ)")
        ax.plot(pts, [k.net_benefit_all(y, t) for t in pts], color="0.35", ls="--", label="Treat all")
        ax.plot(pts, np.zeros_like(pts), color="0.1", ls=":", lw=1.2, label="Treat none")
        ax.axvline(PT, color="#D55E00", lw=1.0, ls="-.")
        ax.set_xlabel(f"Threshold probability pₜ\n{LABEL[s]}")
        ax.set_xlim(0, 0.6); ax.set_ylim(-0.05, float(np.mean(y)) + 0.05)
    axes[0].set_ylabel("Net benefit")
    axes[0].legend(loc="upper right", frameon=False, fontsize=7.5)
    fig.tight_layout()
    return fig


def fig_ablation(abl, names):
    order = ["R", "X", "L", "RX", "RL", "XL", "RXL"]
    fig, ax = plt.subplots(figsize=(8.0, 5.4))
    ypos = np.arange(len(order))[::-1]
    off = {"internal_test": 0.24, "BUS-UCLM": 0.0, "UDIAT": -0.24}
    sty = {"internal_test": ("o", "#D55E00", "#D55E00"), "BUS-UCLM": ("D", "#009E73", "#009E73"), "UDIAT": ("s", "#000000", "white")}
    for s in ["internal_test", "BUS-UCLM", "UDIAT"]:
        for kk, yy in zip(order, ypos):
            r = abl[(abl["subset"] == kk) & (abl["split"] == s)].iloc[0]
            m, c, mf = sty[s]
            ax.errorbar(r["auc"], yy + off[s], xerr=[[r["auc"] - r["auc_ci_low"]], [r["auc_ci_high"] - r["auc"]]], fmt=m, color=c,
                        mfc=mf, mec=c, ms=6, capsize=2.5, lw=1.2, label=LABEL[s] if kk == "R" else None)
    ax.set_yticks(ypos)
    ax.set_yticklabels([" + ".join(names[c] for c in kk) + ("  (locked)" if kk == "RXL" else "") for kk in order])
    ax.set_xlabel("AUC (point estimate and bootstrap 95% CI)")
    ax.set_xlim(0.78, 1.0)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=8)
    fig.tight_layout()
    return fig


def fig_pool(pool):
    groups = ["T", "E", "A", "B", "C", "D"]
    names = {"T": "Single branches", "E": "Existing late fusion (17F-C)", "A": "A: whole + ROI view-diverse", "B": "B: multi-scale ROI",
             "C": "C: gated feature fusion", "D": "D: calibrated late fusion"}
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    S = "final_val_selection_score_tuned_mean"
    rng = np.random.default_rng(0)
    for i, g in enumerate(groups[::-1]):
        d = pool[pool["group"] == g]
        ax.scatter(d[S], np.full(len(d), i) + rng.uniform(-0.15, 0.15, len(d)), s=16, color="#0072B2" if g != "T" else "#555555",
                   alpha=0.55, edgecolors="none")
        b = d.sort_values(S, ascending=False).iloc[0]
        ax.scatter([b[S]], [i], s=60, marker="D", facecolor="white", edgecolor="#D55E00", linewidth=1.6, zorder=3)
    ax.set_yticks(range(len(groups)))
    ax.set_yticklabels([names[g] for g in groups[::-1]])
    ax.set_xlabel("Validation selection score S (five-seed mean)")
    ax.scatter([], [], s=60, marker="D", facecolor="white", edgecolor="#D55E00", linewidth=1.6, label="Best of the group")
    ax.legend(loc="lower left", frameon=False, fontsize=8)
    fig.tight_layout()
    return fig


def fig_seeds(per, ens, set_name):
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.8))
    xs = np.arange(len(per))
    ax = axes[0]
    ax.plot(xs, per["auc"], color="#0072B2", marker="o", ms=7, mfc="white", mew=1.6, label="Single seed (AUC)")
    ax.axhline(ens["auc"], color="0.1", ls="--", lw=1.2, label=f"Five-seed ensemble ({ens['auc']:.3f})")
    ax.set_xticks(xs); ax.set_xticklabels([f"Seed {s}" for s in per["seed"]])
    ax.set_ylabel(f"{set_name} AUC")
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    ax = axes[1]
    ax.plot(xs, per["sensitivity_recall"], color="#0072B2", marker="o", ms=7, mfc="white", mew=1.6, label="Sensitivity (seed)")
    ax.plot(xs, per["specificity"], color="#D55E00", marker="s", ms=7, mfc="white", mew=1.6, ls="--", label="Specificity (seed)")
    ax.axhline(ens["sensitivity_recall"], color="#0072B2", ls=":", lw=1.2)
    ax.axhline(ens["specificity"], color="#D55E00", ls=":", lw=1.2)
    ax.plot([], [], color="0.2", ls=":", lw=1.2, label="Ensemble (same colours)")
    ax.set_xticks(xs); ax.set_xticklabels([f"Seed {s}" for s in per["seed"]])
    ax.set_ylabel(f"{set_name} sensitivity / specificity")
    ax.set_ylim(0.4, 1.02)
    ax.legend(loc="lower right", frameon=False, fontsize=7.5)
    fig.tight_layout()
    return fig


def fig_gate(gd):
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.8), sharey=True)
    cols = {"W": "#E69F00", "L": "#0072B2", "X": "#009E73"}
    labs = {"W": "Whole image (EfficientNet-B0)", "L": "ROI (DINOv2-LoRA)", "X": "Context (ConvNeXt-Tiny)"}
    for ax, cls in zip(axes, ["benign", "malignant"]):
        d = gd[gd["class_label"] == cls]
        data = [d[f"gate_{b}"].values for b in "WLX"]
        bp = ax.boxplot(data, patch_artist=True, widths=0.55, showfliers=False)
        for patch, b, hatch in zip(bp["boxes"], "WLX", ["//", "..", "xx"]):
            patch.set_facecolor("white"); patch.set_edgecolor(cols[b]); patch.set_hatch(hatch); patch.set_linewidth(1.4)
        for med in bp["medians"]:
            med.set_color("black")
        ax.set_xticks([1, 2, 3]); ax.set_xticklabels(["Whole", "ROI", "Context"])
        ax.set_xlabel(f"Gate branch, {cls} lesions")
    axes[0].set_ylabel("Gate weight g")
    fig.tight_layout()
    return fig


def fig_examples(rows, df_man):
    n = len(rows)
    fig, axes = plt.subplots(n, 3, figsize=(5.6, 1.9 * n))
    for r, (idx, ax_row) in enumerate(zip(rows, axes)):
        rec = df_man.loc[idx["manifest_index"]]
        for c, (col, nm) in enumerate([("whole_224_path", "Whole"), ("roi_224_path", "ROI"), ("ctx_224_path", "Context")]):
            ax_row[c].imshow(Image.open(rec[col]).convert("RGB"))
            ax_row[c].set_xticks([]); ax_row[c].set_yticks([])
            if r == 0:
                ax_row[c].set_xlabel(nm, fontsize=8)
                ax_row[c].xaxis.set_label_position("top")
        ax_row[0].set_ylabel(f"{rec['class_label'][:3]}.\ng W/L/X\n{idx['gW']:.2f}/{idx['gL']:.2f}/{idx['gX']:.2f}", fontsize=7)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ main
def main():
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(r"C:\Users\Alper\Desktop\DuoFusion_revizyon_paketi_v2")
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"Output directory is not empty, refusing to overwrite: {out_dir}")
    k.setup_plot_style()
    pkg = k.Package(out_dir)
    gi = k.git_info()
    started = datetime.now()

    lock_run = latest("LATEST_STAGE5E_FINAL_MODEL_LOCK.txt")
    ev_run = latest("LATEST_STAGE5F_EXTERNAL_EVALUATION.txt")
    crops_run = latest("LATEST_STAGE5A_CROPS.txt")
    uclm_run = latest("LATEST_STAGE5A_BUS_UCLM_MANIFEST.txt")
    gate_run = latest("LATEST_STAGE5D_GATED_FUSION.txt")
    v2_g = latest("LATEST_STAGE17G_FINAL_MODEL_LOCK.txt", V2_EXP)
    v2_h = latest("LATEST_STAGE17H_LOCKED_UDIAT_EVALUATION.txt", V2_EXP)
    inputs = {"stage5e_lock": lock_run, "stage5f_external_evaluation": ev_run, "stage5a_crops": crops_run,
              "stage5a_bus_uclm_manifest": uclm_run, "stage5d_gated": gate_run, "v2_stage17g_lock": v2_g, "v2_stage17h": v2_h}
    lock = json.loads((lock_run / "STAGE5E_FINAL_MODEL_LOCK.json").read_text(encoding="utf-8"))
    ev = json.loads((ev_run / "STAGE5F_EXTERNAL_EVALUATION.json").read_text(encoding="utf-8"))
    ev_cfg = json.loads((ev_run / "run_config.json").read_text(encoding="utf-8"))
    assert (ev_run / "lock_used.txt").read_text(encoding="utf-8").strip() == str(lock_run)
    thr = float(lock["ensemble_rule"]["locked_threshold"])
    spec = lock["spec"]
    ids = spec["seed_specs"][0]["model_ids"]
    w_locked = {int(s["seed"]): [float(x) for x in s["weights"]] for s in spec["seed_specs"]}
    L = {"R": ids[0], "X": ids[1], "L": ids[2]}
    NAMES = {"R": "ConvNeXt-Tiny ROI", "X": "ConvNeXt-Tiny context", "L": "DINOv2-LoRA last2 r8"}
    assert L["R"].endswith("::roi_224") and L["X"].endswith("::ctx_224") and L["L"].startswith("LORA::")

    records_df, runs = c5.build_records(include_ctx=True)
    dev = rd(crops_run / "manifests" / "development_manifest_v3.csv")
    uclm = rd(crops_run / "manifests" / "bus_uclm_manifest_v3.csv")
    udiat = rd(crops_run / "manifests" / "udiat_manifest_v3.csv")

    # ---------------------------------------------------------------- locked ensemble predictions per set
    pred_v = rd(lock_run / "predictions" / "locked_validation_predictions.csv")
    pred_t = rd(lock_run / "predictions" / "locked_development_test_predictions.csv")
    pred_u = rd(ev_run / "predictions" / "busuclm_locked_predictions.csv")
    pred_d = rd(ev_run / "predictions" / "udiat_locked_predictions.csv")
    P = {"validation": (pred_v["y_true"].values.astype(int), pred_v["prob_malignant_locked_ensemble"].values),
         "internal_test": (pred_t["y_true"].values.astype(int), pred_t["prob_malignant_locked_ensemble"].values),
         "BUS-UCLM": (pred_u["binary_label"].values.astype(int), pred_u["prob_malignant_locked_ensemble"].values),
         "UDIAT": (pred_d["binary_label"].values.astype(int), pred_d["prob_malignant_locked_ensemble"].values)}
    M = {s: k.full_metrics(*P[s], thr) for s in SETS}
    assert abs(M["validation"]["auc"] - lock["locked_validation_metrics"]["locked_val_auc"]) < 1e-9
    assert abs(M["BUS-UCLM"]["auc"] - ev["results"]["BUS-UCLM"]["auc"]) < 1e-9
    assert abs(M["UDIAT"]["auc"] - ev["results"]["UDIAT"]["auc"]) < 1e-9
    print("[CHECK] recomputed metrics match the lock and the external evaluation", flush=True)

    # ---------------------------------------------------------------- tables 1-2: candidate pool and selection
    pool = rd(lock_run / "tables" / "candidate_pool_ranked.csv")
    keep = ["group", "fusion_id", "n_models", "final_val_selection_score_tuned_mean", "val_tuned_auc_mean", "val_tuned_balanced_accuracy_mean",
            "val_tuned_sensitivity_recall_mean", "val_tuned_specificity_mean", "development_test_tuned_auc_mean",
            "development_test_tuned_balanced_accuracy_mean"]
    pkg.table(pool[[c for c in keep if c in pool.columns]], "table01_candidate_pool",
              "Table 1. All candidates ranked by validation S (five-seed mean)",
              "Groups: T = single branches, E = existing Stage 17F-C late fusion (45), A = view-diverse late fusion (whole + ROI, 54), "
              "B = multi-scale ROI late fusion (18), C = gated feature fusion (best setting per variant), D = calibrated late fusion (45). "
              "S = 0.40·AUC + 0.30·BA + 0.20·F1 + 0.10·MCC at each seed's validation-tuned threshold. Validation and internal-test "
              "columns come from the development pool only.")
    pool_f = pool[pool["group"] != "T"].sort_values(["final_val_selection_score_tuned_mean", "val_tuned_auc_mean"], ascending=False)
    pool_t = pool[pool["group"] == "T"].sort_values(["final_val_selection_score_tuned_mean", "val_tuned_auc_mean"], ascending=False)
    S = "final_val_selection_score_tuned_mean"
    sel = pd.DataFrame([
        {"item": "Best fusion candidate F*", "candidate": pool_f.iloc[0]["fusion_id"], "group": pool_f.iloc[0]["group"], "S": pool_f.iloc[0][S]},
        {"item": "Best single branch T*", "candidate": pool_t.iloc[0]["fusion_id"], "group": "T", "S": pool_t.iloc[0][S]},
        {"item": "S(F*) − S(T*)", "candidate": "", "group": "", "S": pool_f.iloc[0][S] - pool_t.iloc[0][S]},
        {"item": "Pre-registered margin", "candidate": "", "group": "", "S": 0.005},
        {"item": "Locked model", "candidate": lock["selected_fusion_id"], "group": lock["selected_group"], "S": np.nan},
        {"item": "Locked ensemble threshold", "candidate": "", "group": "", "S": thr}])
    pkg.table(sel, "table02_selection_rule", "Table 2. Pre-registered selection rule and outcome",
              "A fusion candidate is locked only if it beats the best single branch by at least 0.005 in S; otherwise the single branch is locked.")

    # ---------------------------------------------------------------- table 3: locked-model metrics
    t3 = pd.DataFrame([{"set": LABEL[s], **{c: M[s][c] for c in k.METRIC_COLS}} for s in SETS])
    pkg.table(t3, "table03_locked_model_metrics", "Table 3. Locked model: validation, internal test, BUS-UCLM and UDIAT",
              f"Five-seed ensemble of {lock['selected_fusion_id']}; locked threshold {thr:.3f} (fixed on development validation). "
              "BUS-UCLM is the primary locked external set; UDIAT is the secondary set that had already been used twice and did not "
              "influence any decision.")

    # ---------------------------------------------------------------- table 4: external bootstrap CIs
    rows = []
    for ds, tag in [("BUS-UCLM", "busuclm"), ("UDIAT", "udiat")]:
        for level, fname in [("image-level bootstrap", f"{tag}_bootstrap_ci_image_level.csv"),
                             ("patient-level (cluster) bootstrap", f"{tag}_bootstrap_ci_patient_level.csv")]:
            f = ev_run / "tables" / fname
            if not f.exists():
                continue
            d = rd(f)
            for _, r in d.iterrows():
                rows.append({"dataset": ds, "interval": level, "metric": r["metric"], "point_estimate": M[ds][r["metric"]] if r["metric"] in M[ds] else np.nan,
                             "bootstrap_mean": r["mean"], "ci95_low": r["ci95_low"], "ci95_high": r["ci95_high"], "n_boot_valid": r["n_boot_valid"]})
    pkg.table(pd.DataFrame(rows), "table04_external_bootstrap_ci", "Table 4. External bootstrap 95% confidence intervals",
              f"{k.h.BOOTSTRAP_N} resamples, seed {k.h.BOOTSTRAP_SEED}. BUS-UCLM: images resampled (image level) and the 36 patients with lesion images "
              "resampled with all their images (patient level, the more appropriate interval because images of one patient are correlated). "
              "UDIAT has no patient identifier in the manifest, so only the image-level interval is given.")

    # ---------------------------------------------------------------- table 5: seeds
    per_us = rd(ev_run / "tables" / "busuclm_per_seed_metrics.csv")
    per_ud = rd(ev_run / "tables" / "udiat_per_seed_metrics.csv")
    rows = []
    for ss in spec["seed_specs"]:
        s = ss["seed"]
        u = per_us[per_us["seed"] == s].iloc[0]
        d = per_ud[per_ud["seed"] == s].iloc[0]
        rows.append({"seed": s, "weight_roi": ss["weights"][0], "weight_context": ss["weights"][1], "weight_lora": ss["weights"][2],
                     "bus_uclm_auc": u["auc"], "bus_uclm_ba": u["balanced_accuracy"], "bus_uclm_sensitivity": u["sensitivity_recall"],
                     "bus_uclm_specificity": u["specificity"], "udiat_auc": d["auc"], "udiat_ba": d["balanced_accuracy"],
                     "udiat_sensitivity": d["sensitivity_recall"], "udiat_specificity": d["specificity"]})
    rows.append({"seed": "ensemble", "bus_uclm_auc": M["BUS-UCLM"]["auc"], "bus_uclm_ba": M["BUS-UCLM"]["balanced_accuracy"],
                 "bus_uclm_sensitivity": M["BUS-UCLM"]["sensitivity_recall"], "bus_uclm_specificity": M["BUS-UCLM"]["specificity"],
                 "udiat_auc": M["UDIAT"]["auc"], "udiat_ba": M["UDIAT"]["balanced_accuracy"], "udiat_sensitivity": M["UDIAT"]["sensitivity_recall"],
                 "udiat_specificity": M["UDIAT"]["specificity"]})
    pkg.table(pd.DataFrame(rows), "table05_per_seed_weights_and_external", "Table 5. Seed-level fusion weights and external results",
              f"Weights (ROI, context, LoRA) were searched on development validation (Stage 5C, 17F-C rules). Each row uses the common locked threshold {thr:.3f}.")

    # ---------------------------------------------------------------- table 6: ablation + DeLong
    comp_u = rd(ev_run / "predictions" / "busuclm_component_probabilities.csv")
    comp_d = rd(ev_run / "predictions" / "udiat_component_probabilities.csv")

    def ext_probs(comp, mids, wbs):
        out = []
        for s in SEEDS:
            acc = 0
            for m_, w_ in zip(mids, wbs[s]):
                d_ = comp[(comp["seed"] == s) & (comp["model_id"] == m_)].sort_values("sample_index")
                acc = acc + float(w_) * d_["prob_malignant"].values
            out.append(np.clip(acc, 0, 1))
        return np.vstack(out)

    subsets = ["R", "X", "L", "RX", "RL", "XL", "RXL"]
    store, rows, delong_rows = {}, [], []
    for sub in subsets:
        mids = [L[c] for c in sub]
        if len(sub) == 1:
            wbs = {s: [1.0] for s in SEEDS}
        elif len(sub) == 2:
            wbs = {s: list(j.pair_weights_on_val(records_df, mids, s)) for s in SEEDS}
        else:
            wbs = {s: [w_locked[s][["R", "X", "L"].index(c)] for c in sub] for s in SEEDS}
        kv, yv, pv = j.five_seed(records_df, mids, wbs, "val")
        kt, yt, pt = j.five_seed(records_df, mids, wbs, "test")
        thr_s, rule = fc.select_threshold_on_val(yv, pv.mean(0)) if len(sub) < 3 else (thr, "locked")
        if len(sub) == 3:
            chk, _ = fc.select_threshold_on_val(yv, pv.mean(0))
            assert abs(chk - thr) < 1e-9, "recomputed threshold differs from the lock"
        pu = ext_probs(comp_u, mids, wbs).mean(0)
        pd_ = ext_probs(comp_d, mids, wbs).mean(0)
        store[sub] = {"thr": thr_s, "val": (yv, pv.mean(0)), "internal_test": (yt, pt.mean(0), kt), "BUS-UCLM": (P["BUS-UCLM"][0], pu),
                      "UDIAT": (P["UDIAT"][0], pd_)}
        for s_, (y_, p_) in [("validation", store[sub]["val"]), ("internal_test", store[sub]["internal_test"][:2]),
                             ("BUS-UCLM", store[sub]["BUS-UCLM"]), ("UDIAT", store[sub]["UDIAT"])]:
            r = {"subset": sub, "branches": " + ".join(NAMES[c] for c in sub), "split": s_, "n": len(y_), "threshold": thr_s,
                 "is_locked_model": sub == "RXL"}
            r.update(j.metrics(y_, p_, thr_s))
            if s_ != "validation":
                r.update(j.bootstrap_ci(y_, p_, thr_s))
            rows.append(r)
    # the locked-model rows must equal the stored locked predictions
    assert np.allclose(store["RXL"]["BUS-UCLM"][1], P["BUS-UCLM"][1], atol=1e-9) and np.allclose(store["RXL"]["UDIAT"][1], P["UDIAT"][1], atol=1e-9)
    assert np.allclose(store["RXL"]["internal_test"][1], P["internal_test"][1], atol=1e-9)
    abl = pd.DataFrame(rows)
    pkg.table(abl, "table06a_branch_ablation", "Table 6a. Branch ablation of the locked model (five-seed mean probability)",
              "R = ConvNeXt-Tiny ROI, X = ConvNeXt-Tiny context, L = DINOv2-LoRA last2 r8. Pair weights (17F-C grid, step 0.05) and all thresholds of the "
              "sub-models were chosen on development validation; the triple uses the locked weights and threshold.")
    ref = store["RXL"]
    grp = uclm["patient_id"].values
    for sub in subsets[:-1]:
        for s_ in ["internal_test", "BUS-UCLM", "UDIAT"]:
            y_ref, p_ref = ref[s_][0], ref[s_][1]
            p_sub = store[sub][s_][1]
            a1, a0, diff, z, pv_ = j.delong_paired(y_ref, p_sub, p_ref)
            ci = j.bootstrap_ci(y_ref, p_sub, store[sub]["thr"], extra=p_ref)
            row = {"comparison": f"{sub} vs RXL", "model": " + ".join(NAMES[c] for c in sub), "split": s_, "n": len(y_ref), "auc_model": a1,
                   "auc_locked": a0, "auc_diff": diff, "delong_z": z, "delong_p": pv_, "image_bootstrap_diff_ci_low": ci["auc_diff_vs_ref_ci_low"],
                   "image_bootstrap_diff_ci_high": ci["auc_diff_vs_ref_ci_high"]}
            if s_ == "BUS-UCLM":
                lo, hi = cluster_auc_diff(y_ref, p_sub, p_ref, grp)
                row["patient_bootstrap_diff_ci_low"], row["patient_bootstrap_diff_ci_high"] = lo, hi
            delong_rows.append(row)
    pkg.table(pd.DataFrame(delong_rows), "table06b_delong_vs_locked", "Table 6b. Paired AUC comparison of every ablation model against the locked model",
              "DeLong's paired test (images treated as independent; on BUS-UCLM the patient-level bootstrap interval is the cluster-aware check). "
              "Not adjusted for multiple comparisons.")

    # ---------------------------------------------------------------- table 7: previous model comparison
    pv_t = rd(v2_g / "predictions" / "locked_development_test_predictions.csv").set_index("sample_key")["prob_malignant_locked_ensemble"]
    new_keys = store["RXL"]["internal_test"][2]
    prev_t = pv_t.reindex(new_keys).values
    assert not np.isnan(prev_t).any(), "internal test sets of the two models differ"
    prev_d_df = rd(v2_h / "predictions" / "stage17h_locked_udiat_predictions.csv")
    assert (prev_d_df["image_path"].astype(str).values == pred_d["image_path"].astype(str).values).all()
    prev_u = prev_d_df["prob_malignant_locked_ensemble"].values
    prev_thr = float(json.loads((v2_g / "STAGE17G_FINAL_MODEL_LOCK.json").read_text(encoding="utf-8"))["ensemble_rule"]["locked_threshold"])
    rows = []
    for s_, y_, pn, pp in [("internal_test", P["internal_test"][0], P["internal_test"][1], prev_t), ("UDIAT", P["UDIAT"][0], P["UDIAT"][1], prev_u)]:
        mn, mp = k.full_metrics(y_, pn, thr), k.full_metrics(y_, pp, prev_thr)
        a1, a0, diff, z, pv_ = j.delong_paired(y_, pn, pp)
        for tag, m_, t_ in [("Step 1-4 revised model (ConvNeXt-Tiny ROI + LoRA + frozen DINOv2)", mp, prev_thr), ("Step 5 locked model", mn, thr)]:
            rows.append({"set": LABEL[s_], "model": tag, "threshold": t_, **{c: m_[c] for c in ["auc", "ap", "balanced_accuracy", "sensitivity_recall",
                                                                                              "specificity", "f1", "mcc", "brier", "ece15", "tn", "fp", "fn", "tp"]}})
        rows.append({"set": LABEL[s_], "model": "difference (Step 5 − Step 1-4), DeLong", "auc": diff, "balanced_accuracy": mn["balanced_accuracy"] - mp["balanced_accuracy"],
                     "sensitivity_recall": delong_p if False else pv_})
    comp_t = pd.DataFrame(rows)
    for c_ in ["tn", "fp", "fn", "tp"]:
        comp_t[c_] = pd.Series([int(v) if pd.notna(v) else np.nan for v in comp_t[c_]], index=comp_t.index, dtype=object)
    comp_t.loc[comp_t["model"].str.startswith("difference"), "sensitivity_recall"] = np.nan
    comp_t["delong_p_auc_difference"] = np.nan
    comp_t.loc[comp_t["model"].str.startswith("difference"), "delong_p_auc_difference"] = [x for x in [
        j.delong_paired(P["internal_test"][0], P["internal_test"][1], prev_t)[4], j.delong_paired(P["UDIAT"][0], P["UDIAT"][1], prev_u)[4]]]
    pkg.table(comp_t, "table07_previous_model_comparison", "Table 7. Step 5 model vs the Step 1-4 revised model",
              "Both models use the same patient-level development split (identical internal test set) and the same UDIAT images. The Step 1-4 model was not "
              "evaluated on BUS-UCLM (no additional external evaluation was made). UDIAT had been used for the Step 1-4 model before; for the Step 5 model "
              "it is a further use and did not influence any decision.")

    # ---------------------------------------------------------------- table 8: BUS-UCLM description
    pp_ = rd(uclm_run / "bus_uclm_per_patient.csv")
    rep = json.loads((uclm_run / "STAGE5A_BUS_UCLM_REPORT.json").read_text(encoding="utf-8"))
    desc = [("Images in the public release", rep["n_images_total"]), ("Normal images (no lesion mask), excluded", rep["status_counts"].get("normal_excluded", 0)),
            ("Lesion images used", rep["n_lesion_images"]), ("  benign", rep["class_counts"]["benign"]), ("  malignant", rep["class_counts"]["malignant"]),
            ("Patients in the release (file-name prefix)", rep["n_patients_all"]), ("Patients with lesion images (bootstrap clusters)", rep["n_patients_with_lesion_images"]),
            ("  benign-only patients", rep["patient_class_counts"].get("benign", 0)), ("  malignant-only patients", rep["patient_class_counts"].get("malignant", 0)),
            ("  patients with both benign and malignant images", rep["patient_class_counts"].get("both", 0)),
            ("Lesion images per patient (min / median / max)", f"{rep['images_per_patient']['min']} / {rep['images_per_patient']['median']} / {rep['images_per_patient']['max']}"),
            ("Mixed-colour or ambiguous masks", len(rep["mixed_colour_images"]) + len(rep["ambiguous_small_images"])),
            ("Near-duplicate hits vs development pool and UDIAT", rep["near_duplicate_hits_vs_development_and_udiat"]),
            ("Label rule", "green mask = benign, red mask = malignant; any red lesion pixel -> malignant (rule fixed before any prediction)"),
            ("Scanner / site", "Siemens ACUSON S2000, Hospital General de Ciudad Real, Spain (public release: Mendeley Data 7fvgj4jsp7; confirm the licence of the version used)")]
    pkg.table(pd.DataFrame(desc, columns=["item", "value"]), "table08_bus_uclm_description", "Table 8. BUS-UCLM external set")
    pkg.table(pp_, "table08b_bus_uclm_per_patient", "Table 8b. BUS-UCLM lesion images per patient")

    # ---------------------------------------------------------------- table 9: gate weights (candidate C, development data only)
    c_sel = rd(gate_run / "tables" / "selected_per_variant.csv")
    c3 = c_sel[c_sel["fusion_type"] == "C_GATED_C3"].iloc[0]["fusion_id"].split("::", 1)[1]
    gates = []
    man_idx = {str(p): i for i, p in enumerate(dev["image_path"])}
    ds_of = dev.set_index("image_path")["dataset"].to_dict()
    for s in SEEDS:
        for split_name, fname in [("val", "val_predictions.csv"), ("test", "development_test_predictions.csv")]:
            g = rd(gate_run / "runs" / f"{c3}__seed{s}" / "predictions" / fname)
            g["seed"], g["split"] = s, split_name
            g["dataset"] = g["image_path"].map(ds_of)
            g["class_label"] = np.where(g["y_true"] == 1, "malignant", "benign")
            g["manifest_index"] = g["image_path"].map(man_idx)
            gates.append(g)
    gd = pd.concat(gates, ignore_index=True)
    gt = gd.groupby(["dataset", "class_label"])[["gate_W", "gate_L", "gate_X"]].agg(["mean", "std"]).reset_index()
    gt.columns = ["_".join([c for c in col if c]) for col in gt.columns.values]
    allr = gd.groupby("class_label")[["gate_W", "gate_L", "gate_X"]].agg(["mean", "std"]).reset_index()
    allr.columns = ["_".join([c for c in col if c]) for col in allr.columns.values]
    allr.insert(0, "dataset", "all development")
    pkg.table(pd.concat([allr, gt], ignore_index=True), "table09_gate_weights_candidate_C",
              "Table 9. Gate weights of the gated feature fusion (candidate C, best C3 setting), development validation + test",
              f"Setting {c3}; mean ± sd over the five seeds' samples. Candidate C was not selected (S below the late-fusion candidates) and therefore "
              "was not evaluated on BUS-UCLM or UDIAT; gate weights are shown for development data only. W = whole image (EfficientNet-B0), "
              "L = ROI (DINOv2-LoRA), X = context (ConvNeXt-Tiny).")

    # ---------------------------------------------------------------- figures
    pkg.figure(fig_roc(P, thr), "fig01_roc", "ROC curves (validation, internal test, BUS-UCLM, UDIAT)")
    pkg.figure(fig_pr(P, thr), "fig02_precision_recall", "Precision-recall curves")
    pkg.figure(fig_confusion(P, thr), "fig03_confusion_matrices", f"Confusion matrices at the locked threshold {thr:.3f}")
    pkg.figure(fig_calibration(P), "fig04_calibration", "Reliability diagrams (15 bins)")
    pkg.figure(fig_threshold_curves(P, thr), "fig05_threshold_sensitivity_specificity", "Sensitivity and specificity vs decision threshold")
    pkg.figure(fig_decision(P), "fig06_decision_curves_external", "Decision curves on BUS-UCLM and UDIAT")
    pkg.figure(fig_ablation(abl, NAMES), "fig07_branch_ablation", "AUC of every branch subset (internal test, BUS-UCLM, UDIAT)")
    pkg.figure(fig_pool(pool), "fig08_candidate_pool", "Validation S of every candidate by family")
    pkg.figure(fig_seeds(per_us, M["BUS-UCLM"], "BUS-UCLM"), "fig09_bus_uclm_per_seed", "BUS-UCLM results of the five seeds and the ensemble")
    pkg.figure(fig_seeds(per_ud, M["UDIAT"], "UDIAT"), "fig10_udiat_per_seed", "UDIAT results of the five seeds and the ensemble")
    pkg.figure(fig_gate(gd), "fig11_gate_weights_candidate_C", "Gate weight distribution of candidate C by class (development data)")
    g0 = gd[(gd["seed"] == 0) & (gd["split"] == "test")].reset_index(drop=True)
    picks = []
    for col in ["gate_W", "gate_L", "gate_X"]:
        for _, r in g0.sort_values(col, ascending=False).head(2).iterrows():
            picks.append({"manifest_index": int(r["manifest_index"]), "gW": r["gate_W"], "gL": r["gate_L"], "gX": r["gate_X"]})
    pkg.figure(fig_examples(picks, dev), "fig12_gate_examples_candidate_C", "Example test images with the highest gate weight per branch (candidate C, seed 0)")

    # ---------------------------------------------------------------- slim data + info
    def slim(df, imgcol, extra=()):
        d = pd.DataFrame({"image": [Path(str(x)).name for x in df[imgcol]]})
        for c in extra:
            d[c] = df[c].values
        return d
    d = slim(pred_u, "image_path", ["patient_id", "class_label", "binary_label"])
    d["prob_malignant_locked_ensemble"] = pred_u["prob_malignant_locked_ensemble"].values
    for s in SEEDS:
        d[f"seed{s}_fused_prob"] = pred_u[f"seed{s}_fused_prob"].values
    d.to_csv(pkg.data / "predictions_bus_uclm.csv", index=False)
    d = slim(pred_d, "image_path", ["class_label", "binary_label"])
    d["prob_malignant_locked_ensemble"] = pred_d["prob_malignant_locked_ensemble"].values
    for s in SEEDS:
        d[f"seed{s}_fused_prob"] = pred_d[f"seed{s}_fused_prob"].values
    d.to_csv(pkg.data / "predictions_udiat.csv", index=False)
    for nm, df_ in [("validation", pred_v), ("internal_test", pred_t)]:
        pd.DataFrame({"dataset": [ds_of.get(x, "") for x in df_["sample_key"]], "image": [Path(str(x)).name for x in df_["sample_key"]],
                      "y_true": df_["y_true"].values, "prob_malignant_locked_ensemble": df_["prob_malignant_locked_ensemble"].values}
                     ).to_csv(pkg.data / f"predictions_{nm}.csv", index=False)
    shutil.copy2(lock_run / "STAGE5E_FINAL_MODEL_LOCK.json", pkg.data / "STAGE5E_FINAL_MODEL_LOCK.json")
    shutil.copy2(PROJECT_ROOT / "ADIM5_ON_KAYIT.md", pkg.out / "ADIM5_ON_KAYIT.md")
    shutil.copy2(PROJECT_ROOT / "yeniden_deney_gunlugu_v3.md", pkg.out / "yeniden_deney_gunlugu_v3.md")
    shutil.copy2(Path(__file__), pkg.code / Path(__file__).name)

    versions = {}
    for mod in ("numpy", "pandas", "sklearn", "matplotlib", "torch", "torchvision", "scipy"):
        try:
            versions[mod] = __import__(mod).__version__
        except Exception:
            pass
    info = {"created_at": started.strftime("%Y-%m-%d %H:%M:%S"), "command": "python stage5g_reporting_package.py " + str(out_dir),
            "env": {"DUOFUSION_PROJECT_ROOT": str(PROJECT_ROOT)}, "git": gi, "stage5f_script_git_commit": ev_cfg.get("script_git_commit"),
            "python": platform.python_version(), "versions": versions, "inputs": {kk: str(v) for kk, v in inputs.items()},
            "locked_model": lock["selected_fusion_id"], "locked_threshold": thr}
    (pkg.out / "paket_bilgisi.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = ["# DuoFusion-BUS Step 5 results package", "", f"Created: {info['created_at']}", "", "## Provenance", "",
             f"- Command: `{info['command']}` (cwd `{Path(__file__).resolve().parent}`)",
             f"- `DUOFUSION_PROJECT_ROOT={PROJECT_ROOT}`", f"- Python {info['python']}; " + ", ".join(f"{a} {b}" for a, b in versions.items()),
             f"- Git branch `{gi['branch']}`, commit `{gi['commit']}` (dirty: {gi['dirty']})",
             f"- External evaluation (Stage 5F) was run with script commit `{ev_cfg.get('script_git_commit')}` on the lock `{lock_run.name}`", "", "Input runs:", ""]
    lines += [f"- {a}: `{b}`" for a, b in inputs.items()]
    lines += ["", "## Rules followed", "",
              "- Locked model: " + lock["selected_fusion_id"] + f"; threshold {thr:.3f}; selection rule and candidate sets were written before any B/C/D result and any external prediction (ADIM5_ON_KAYIT.md).",
              "- BUS-UCLM and UDIAT were scored once, after the lock; they selected nothing. UDIAT is a secondary set that had already been used twice.",
              "- Ablation weights and thresholds come from development validation only. Candidate C was not evaluated externally.",
              "- Figures: no titles, 300 dpi PNG, Okabe-Ito colours with distinct line styles/markers (readable in grayscale).", "", "## Contents", ""]
    for kind, name, cap in pkg.index:
        lines.append(f"- {'figures' if kind == 'figure' else 'tables'}/{name}.{'png' if kind == 'figure' else 'csv / md'} — {cap}")
    lines += ["- data/predictions_*.csv — per-image ensemble probabilities (dataset and file name only)", "- data/STAGE5E_FINAL_MODEL_LOCK.json — the lock",
              "- ADIM5_ON_KAYIT.md, yeniden_deney_gunlugu_v3.md — pre-registration and experiment log", "- code/ — this script", ""]
    (pkg.out / "README_PACKAGE.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[DONE] package written to {out_dir} ({(datetime.now() - started).seconds}s)")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
