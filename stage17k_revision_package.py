# -*- coding: utf-8 -*-
"""
DuoFusion-BUS
Stage 17K - Revision results package (figures + tables). Reporting only.

Nothing is trained and no model, weight, threshold or preprocessing is changed.
Every number is computed from the stored per-sample probabilities of Stage 17G
(validation, development test), Stage 17H (UDIAT) and Stage 17J (branch ablation),
plus the Stage 17B split report. UDIAT is only scored; it never selects a
threshold or any other setting. Post-hoc operating points (sensitivity >= 0.90,
Youden) are chosen on the development VALIDATION set and only then applied to
the development test set and to UDIAT.

Usage:
    python stage17k_revision_package.py <output_dir>
"""

from pathlib import Path
from datetime import datetime
import json
import os
import platform
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from sklearn.metrics import roc_curve, precision_recall_curve, average_precision_score, roc_auc_score

import stage17h_single_locked_udiat_external_evaluation as h  # same metric and bootstrap code as Stage 17H

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = Path(os.environ.get("DUOFUSION_PROJECT_ROOT", r"C:\Users\Alper\Desktop\Alper\Makaleler\ultrasonMeme_v2"))
EXP = PROJECT_ROOT / "deneyler"
ORIGINAL_EXP = Path(os.environ.get(
    "DUOFUSION_ORIGINAL_EXPERIMENTS", r"C:\Users\Alper\Desktop\Alper\Makaleler\ultrasonMeme\deneyler"))

PT = 0.20                      # decision-curve threshold probability for the fixed net-benefit analysis
THR_GRID = np.round(np.linspace(0.05, 0.95, 181), 3)   # same grid as the Stage 17F-C / 17G threshold search
SENS_TARGET = 0.90
SET_ORDER = ["validation", "internal_test", "UDIAT"]
SET_LABEL = {"validation": "Validation", "internal_test": "Internal test", "UDIAT": "UDIAT (external)"}

# colour-blind-safe (Okabe-Ito) colours, always paired with a distinct line style / marker
# so that every figure stays readable in grayscale
STYLE = {
    "validation": dict(color="#0072B2", ls="-", marker="o"),
    "internal_test": dict(color="#D55E00", ls="--", marker="s"),
    "UDIAT": dict(color="#000000", ls="-.", marker="^"),
}
DPI = 300


# ------------------------------------------------------------------ helpers
def read_lines(p):
    return Path(p).read_text(encoding="utf-8-sig").strip()


def latest_run(exp_root, pattern):
    files = sorted(Path(exp_root).glob(pattern))
    if len(files) != 1:
        raise RuntimeError(f"Expected exactly one pointer for {pattern} in {exp_root}, found {len(files)}")
    return Path(read_lines(files[0]))


def newest_run_dir(exp_root, stage_dir):
    return sorted((Path(exp_root) / stage_dir).glob("run_*"))[-1]


def fmt(v):
    if isinstance(v, (bool, np.bool_)):
        return str(v)
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        if np.isnan(v):
            return ""
        if v != 0 and abs(v) < 1e-3:
            return f"{v:.2e}"
        return f"{v:.4f}"
    return "" if v is None else str(v)


def md_table(df):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(fmt(r[c]).replace("|", "/") for c in cols) + " |")
    return "\n".join(out)


class Package:
    def __init__(self, out_dir):
        self.out = Path(out_dir)
        self.fig = self.out / "figures"
        self.tab = self.out / "tables"
        self.data = self.out / "data"
        self.code = self.out / "code"
        for d in (self.fig, self.tab, self.data, self.code):
            d.mkdir(parents=True, exist_ok=True)
        self.index = []

    def table(self, df, name, caption, notes=None):
        df.to_csv(self.tab / f"{name}.csv", index=False, encoding="utf-8-sig")
        text = [f"# {caption}", ""]
        if notes:
            text += [notes, ""]
        text += [md_table(df), ""]
        (self.tab / f"{name}.md").write_text("\n".join(text), encoding="utf-8")
        self.index.append(("table", name, caption))
        print(f"[TABLE] {name}: {len(df)} rows", flush=True)

    def figure(self, fig, name, caption):
        path = self.fig / f"{name}.png"
        fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        self.index.append(("figure", name, caption))
        print(f"[FIGURE] {name}", flush=True)


def setup_plot_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 9.5, "legend.fontsize": 8,
        "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.7,
        "figure.dpi": 100, "savefig.dpi": DPI,
    })


def git_info():
    def g(*a):
        try:
            return subprocess.check_output(["git", "-C", str(HERE), *a], stderr=subprocess.DEVNULL, text=True).strip()
        except Exception:
            return None
    dirty = g("status", "--porcelain", "--untracked-files=no")
    return {"commit": g("rev-parse", "HEAD"), "branch": g("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": None if dirty is None else bool(dirty), "subject": g("log", "-1", "--format=%s")}


# ------------------------------------------------------------------ metrics
def full_metrics(y, p, thr):
    y = np.asarray(y).astype(int)
    p = np.asarray(p).astype(float)
    m = h.compute_metrics_from_probs(y, p, threshold=thr, prefix="")
    tn, fp, fn, tp = m["tn"], m["fp"], m["fn"], m["tp"]
    m["ap"] = float(average_precision_score(y, p))
    m["ppv"] = float(tp / max(1, tp + fp))
    m["npv"] = float(tn / max(1, tn + fn))
    m["n"] = int(len(y))
    m["n_benign"] = int((y == 0).sum())
    m["n_malignant"] = int((y == 1).sum())
    return m


METRIC_COLS = ["n", "n_benign", "n_malignant", "threshold", "auc", "ap", "accuracy", "balanced_accuracy",
               "sensitivity_recall", "specificity", "ppv", "npv", "f1", "mcc", "brier", "ece15",
               "tn", "fp", "fn", "tp"]


def net_benefit(y, p, thr, pt):
    y = np.asarray(y).astype(int)
    pred = np.asarray(p) >= thr
    n = len(y)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    return tp / n - fp / n * pt / (1.0 - pt)


def net_benefit_all(y, pt):
    y = np.asarray(y).astype(int)
    prev = y.mean()
    return prev - (1 - prev) * pt / (1.0 - pt)


# ------------------------------------------------------------------ figures
def op_point(y, p, thr):
    pred = np.asarray(p) >= thr
    y = np.asarray(y).astype(int)
    tpr = (pred & (y == 1)).sum() / max(1, (y == 1).sum())
    fpr = (pred & (y == 0)).sum() / max(1, (y == 0).sum())
    ppv = (pred & (y == 1)).sum() / max(1, pred.sum())
    return fpr, tpr, ppv


def fig_roc(P, thr):
    fig, ax = plt.subplots(figsize=(4.4, 4.4))
    for s in SET_ORDER:
        y, p = P[s]
        fpr, tpr, _ = roc_curve(y, p)
        st = STYLE[s]
        ax.plot(fpr, tpr, color=st["color"], ls=st["ls"], label=f"{SET_LABEL[s]}, AUC {roc_auc_score(y, p):.3f}")
        f, t, _ = op_point(y, p, thr)
        ax.plot([f], [t], marker=st["marker"], ms=7, mfc="white", mec=st["color"], mew=1.6, ls="none")
    ax.plot([0, 1], [0, 1], color="0.6", lw=0.9, ls=":")
    ax.plot([], [], marker="o", ms=7, mfc="white", mec="0.2", mew=1.4, ls="none", label=f"Locked threshold {thr:.2f}")
    ax.set_xlabel("1 − Specificity (false-positive rate)")
    ax.set_ylabel("Sensitivity (true-positive rate)")
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    ax.set_aspect("equal")
    ax.legend(loc="lower right", frameon=False)
    return fig


def fig_roc_orig_vs_new(Pn, Po, thr_new, thr_old):
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.3))
    for ax, s in zip(axes, ["internal_test", "UDIAT"]):
        for lab, P, col, ls, thr in [("Original (image-level split)", Po, "#E69F00", "--", thr_old),
                                     ("Revised (patient-level split)", Pn, "#0072B2", "-", thr_new)]:
            y, p = P[s]
            fpr, tpr, _ = roc_curve(y, p)
            ax.plot(fpr, tpr, color=col, ls=ls, label=f"{lab} (AUC {roc_auc_score(y, p):.3f})")
            f, t, _ = op_point(y, p, thr)
            ax.plot([f], [t], marker="o", ms=7, mfc="white", mec=col, mew=1.6, ls="none")
        ax.plot([0, 1], [0, 1], color="0.6", lw=0.9, ls=":")
        ax.set_xlabel(f"1 − Specificity, {SET_LABEL[s]}")
        ax.set_xlim(-0.01, 1.01)
        ax.set_ylim(-0.01, 1.01)
        ax.set_aspect("equal")
        ax.legend(loc="lower right", frameon=False, fontsize=7.5)
    axes[0].set_ylabel("Sensitivity")
    fig.tight_layout()
    return fig


def fig_pr(P, thr):
    fig, ax = plt.subplots(figsize=(4.4, 4.4))
    for s in SET_ORDER:
        y, p = P[s]
        pr, rc, _ = precision_recall_curve(y, p)
        st = STYLE[s]
        ax.plot(rc, pr, color=st["color"], ls=st["ls"], label=f"{SET_LABEL[s]}, AP {average_precision_score(y, p):.3f}")
        ax.axhline(np.mean(y), color=st["color"], lw=0.8, ls=":", alpha=0.7)
        f, t, ppv = op_point(y, p, thr)
        ax.plot([t], [ppv], marker=st["marker"], ms=7, mfc="white", mec=st["color"], mew=1.6, ls="none")
    ax.plot([], [], color="0.4", lw=0.8, ls=":", label="Prevalence (no-skill) per set")
    ax.plot([], [], marker="o", ms=7, mfc="white", mec="0.2", mew=1.4, ls="none", label=f"Locked threshold {thr:.2f}")
    ax.set_xlabel("Recall (sensitivity)")
    ax.set_ylabel("Precision (positive predictive value)")
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(0.0, 1.03)
    ax.legend(loc="lower left", frameon=False, fontsize=7.5)
    return fig


def fig_confusion(P, thr):
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.6))
    for ax, s in zip(axes, SET_ORDER):
        y, p = P[s]
        pred = (np.asarray(p) >= thr).astype(int)
        cm = np.array([[((y == a) & (pred == b)).sum() for b in (0, 1)] for a in (0, 1)])
        rown = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(rown, cmap="Greys", vmin=0, vmax=1.15)
        for i in range(2):
            for j in range(2):
                col = "white" if rown[i, j] > 0.55 else "black"
                ax.text(j, i, f"{cm[i, j]}\n({100 * rown[i, j]:.1f}%)", ha="center", va="center", color=col, fontsize=10)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Benign", "Malignant"])
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["Benign", "Malignant"])
        ax.set_xlabel(f"Predicted class\n{SET_LABEL[s]}, n = {len(y)}")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
    axes[0].set_ylabel("Reference class")
    fig.text(0.5, -0.02, f"Locked threshold {thr:.2f}; cells show counts and row percentages", ha="center", fontsize=8, color="0.25")
    fig.tight_layout()
    return fig


def calib_bins(y, p, n_bins=15):
    y = np.asarray(y).astype(int)
    p = np.asarray(p).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    rows = []
    for i in range(n_bins):
        m = (p >= edges[i]) & ((p <= edges[i + 1]) if i == n_bins - 1 else (p < edges[i + 1]))
        if m.any():
            rows.append((p[m].mean(), y[m].mean(), int(m.sum())))
    return np.array(rows)


def fig_calibration(P):
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.7), sharey=True)
    for ax, s in zip(axes, SET_ORDER):
        y, p = P[s]
        b = calib_bins(y, p)
        st = STYLE[s]
        ax.plot([0, 1], [0, 1], color="0.6", ls=":", lw=1.0)
        ax.plot(b[:, 0], b[:, 1], color=st["color"], ls=st["ls"], lw=1.2)
        ax.scatter(b[:, 0], b[:, 1], s=14 + 5 * np.sqrt(b[:, 2]), facecolor="white", edgecolor=st["color"],
                   linewidth=1.5, marker=st["marker"], zorder=3)
        ax.set_xlabel(f"Mean predicted probability\n{SET_LABEL[s]} (ECE {h.compute_ece(y, p, 15):.3f}, 15 bins)")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_aspect("equal")
    axes[0].set_ylabel("Observed fraction malignant")
    axes[-1].text(0.98, 0.04, "marker size ∝ √(bin count)", ha="right", va="bottom", fontsize=7, color="0.3")
    fig.tight_layout()
    return fig


def fig_threshold_curves(P, thr):
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.5), sharey=True)
    grid = np.linspace(0.0, 1.0, 201)
    for ax, s in zip(axes, SET_ORDER):
        y, p = P[s]
        y = np.asarray(y).astype(int)
        p = np.asarray(p)
        sens = np.array([((p >= t) & (y == 1)).sum() / (y == 1).sum() for t in grid])
        spec = np.array([((p < t) & (y == 0)).sum() / (y == 0).sum() for t in grid])
        ax.plot(grid, sens, color="#0072B2", ls="-", label="Sensitivity")
        ax.plot(grid, spec, color="#D55E00", ls="--", label="Specificity")
        ax.axvline(thr, color="0.25", lw=1.0, ls=":")
        ax.text(thr + 0.012, 0.03, f"locked {thr:.2f}", rotation=90, fontsize=7.5, va="bottom", color="0.2")
        ax.set_xlabel(f"Decision threshold\n{SET_LABEL[s]}")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
    axes[0].set_ylabel("Sensitivity / specificity")
    axes[0].legend(loc="lower left", bbox_to_anchor=(0.46, 0.04), frameon=False)
    fig.tight_layout()
    return fig


def fig_decision_curve(y, p, thr_locked):
    y = np.asarray(y).astype(int)
    pts = np.arange(0.01, 0.601, 0.005)
    nb_model = np.array([net_benefit(y, p, t, t) for t in pts])        # classify as positive when p >= pt
    nb_all = np.array([net_benefit_all(y, t) for t in pts])
    fig, ax = plt.subplots(figsize=(5.0, 4.0))
    ax.plot(pts, nb_model, color="#0072B2", ls="-", lw=2.0, label="Locked ensemble (positive if p ≥ pₜ)")
    ax.plot(pts, nb_all, color="0.35", ls="--", label="Treat all")
    ax.plot(pts, np.zeros_like(pts), color="0.1", ls=":", lw=1.2, label="Treat none")
    ax.axvline(PT, color="#D55E00", lw=1.0, ls="-.")
    ax.text(PT + 0.006, -0.045, f"pₜ = {PT:.2f}", rotation=90, fontsize=7.5,
            color="#D55E00", va="bottom")
    ax.set_xlabel("Threshold probability pₜ")
    ax.set_ylabel("Net benefit")
    ax.set_xlim(0, 0.6)
    ax.set_ylim(-0.05, float(np.mean(y)) + 0.04)
    ax.legend(loc="upper right", frameon=False)
    return fig


def fig_ablation(abl, names):
    order = ["C", "L", "F", "CL", "CF", "LF", "CLF"]
    labels = {k: (" + ".join(names[c] for c in k)) for k in order}
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    ypos = np.arange(len(order))[::-1]
    off = {"development_test": 0.17, "UDIAT": -0.17}
    sty = {"development_test": dict(color="#0072B2", marker="o", mfc="#0072B2", label="Internal test"),
           "UDIAT": dict(color="#000000", marker="s", mfc="white", label="UDIAT (external)")}
    for split in ("development_test", "UDIAT"):
        for k, yy in zip(order, ypos):
            r = abl[(abl["subset"] == k) & (abl["split"] == split)].iloc[0]
            s = sty[split]
            ax.errorbar(r["auc"], yy + off[split], xerr=[[r["auc"] - r["auc_ci_low"]], [r["auc_ci_high"] - r["auc"]]],
                        fmt=s["marker"], color=s["color"], mfc=s["mfc"], mec=s["color"], ms=6.5, capsize=2.5, lw=1.3,
                        label=s["label"] if k == "C" else None)
    ax.set_yticks(ypos)
    ax.set_yticklabels([labels[k] + ("  (locked)" if k == "CLF" else "") for k in order])
    ax.axvline(float(abl[(abl["subset"] == "CLF") & (abl["split"] == "development_test")]["auc"].iloc[0]),
               color="#0072B2", lw=0.8, ls=":")
    ax.axvline(float(abl[(abl["subset"] == "CLF") & (abl["split"] == "UDIAT")]["auc"].iloc[0]),
               color="0.2", lw=0.8, ls=":")
    ax.set_xlabel("AUC (point estimate and bootstrap 95% CI)")
    ax.set_xlim(0.74, 1.0)
    ax.legend(loc="upper left", frameon=False)
    fig.tight_layout()
    return fig


def fig_seeds(seed_df, ens):
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.8))
    xs = np.arange(len(seed_df))
    ax = axes[0]
    ax.plot(xs, seed_df["udiat_seed_auc"], color="#0072B2", marker="o", ms=7, mfc="white", mew=1.6, ls="-",
            label="Single seed (UDIAT AUC)")
    ax.axhline(ens["auc"], color="0.1", ls="--", lw=1.2, label=f"Five-seed ensemble ({ens['auc']:.3f})")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"Seed {s}" for s in seed_df["seed"]])
    ax.set_ylabel("UDIAT AUC")
    lo = min(seed_df["udiat_seed_auc"].min(), ens["auc"])
    hi = max(seed_df["udiat_seed_auc"].max(), ens["auc"])
    ax.set_ylim(lo - 0.02, hi + 0.02)
    ax.legend(loc="lower right", frameon=False)
    ax = axes[1]
    ax.plot(xs, seed_df["udiat_seed_sensitivity_recall"], color="#0072B2", marker="o", ms=7, mfc="white", mew=1.6,
            ls="-", label="Sensitivity (seed)")
    ax.plot(xs, seed_df["udiat_seed_specificity"], color="#D55E00", marker="s", ms=7, mfc="white", mew=1.6,
            ls="--", label="Specificity (seed)")
    ax.axhline(ens["sensitivity_recall"], color="#0072B2", ls=":", lw=1.2)
    ax.axhline(ens["specificity"], color="#D55E00", ls=":", lw=1.2)
    ax.plot([], [], color="0.2", ls=":", lw=1.2, label="Ensemble (same colours)")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"Seed {s}" for s in seed_df["seed"]])
    ax.set_ylabel(f"UDIAT sensitivity / specificity (threshold {ens['threshold']:.2f})")
    ax.set_ylim(0.55, 1.0)
    ax.legend(loc="lower right", frameon=False, fontsize=7.5)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ main
def main():
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(r"C:\Users\Alper\Desktop\DuoFusion_revizyon_paketi")
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"Output directory is not empty, refusing to overwrite: {out_dir}")
    setup_plot_style()
    pkg = Package(out_dir)
    gi = git_info()
    started = datetime.now()

    # ---- inputs
    r17b = newest_run_dir(EXP, "stage17b_patient_level_split_outputs")
    r17g = latest_run(EXP, "LATEST_STAGE17G*.txt")
    r17h = latest_run(EXP, "LATEST_STAGE17H*.txt")
    r17j = latest_run(EXP, "LATEST_STAGE17J*.txt")
    o17g = latest_run(ORIGINAL_EXP, "LATEST_STAGE17G*.txt")
    o17h = latest_run(ORIGINAL_EXP, "LATEST_STAGE17H*.txt")
    inputs = {"stage17b_patient_level_split": r17b, "stage17g_lock": r17g, "stage17h_udiat": r17h,
              "stage17j_reporting": r17j, "original_stage17g_lock": o17g, "original_stage17h_udiat": o17h}
    for k, v in inputs.items():
        print(f"[INPUT] {k}: {v}")

    lock = json.loads((r17g / "STAGE17G_FINAL_MODEL_LOCK.json").read_text(encoding="utf-8-sig"))
    olock = json.loads((o17g / "STAGE17G_FINAL_MODEL_LOCK.json").read_text(encoding="utf-8-sig"))
    thr = float(lock["ensemble_rule"]["locked_threshold"])
    othr = float(olock["ensemble_rule"]["locked_threshold"])
    hjson = json.loads((r17h / "STAGE17H_LOCKED_UDIAT_EXTERNAL_EVALUATION.json").read_text(encoding="utf-8-sig"))
    run_cfg = json.loads((r17h / "run_config.json").read_text(encoding="utf-8-sig"))

    def rd(p):
        return pd.read_csv(p, encoding="utf-8-sig")

    def load_sets(g_dir, h_dir):
        v = rd(g_dir / "predictions" / "locked_validation_predictions.csv")
        t = rd(g_dir / "predictions" / "locked_development_test_predictions.csv")
        u = rd(h_dir / "predictions" / "stage17h_locked_udiat_predictions.csv")
        col = "prob_malignant_locked_ensemble"
        return ({"validation": (v["y_true"].values.astype(int), v[col].values),
                 "internal_test": (t["y_true"].values.astype(int), t[col].values),
                 "UDIAT": (u["y_true"].values.astype(int), u[col].values)}, v, t, u)

    P, v_df, t_df, u_df = load_sets(r17g, r17h)
    Po, ov_df, ot_df, ou_df = load_sets(o17g, o17h)

    # ---- computed metrics, checked against the stored stage outputs
    M = {s: full_metrics(*P[s], thr) for s in SET_ORDER}
    MO = {s: full_metrics(*Po[s], othr) for s in SET_ORDER}
    lv = lock["locked_validation_metrics"]
    lt = lock["locked_development_test_metrics_report_only"]
    assert abs(M["validation"]["auc"] - lv["locked_val_auc"]) < 1e-9
    assert abs(M["internal_test"]["auc"] - lt["locked_development_test_auc"]) < 1e-9
    hm = next(x for x in hjson.values() if isinstance(x, dict) and "udiat_locked_auc" in x)
    assert abs(M["UDIAT"]["auc"] - hm["udiat_locked_auc"]) < 1e-9
    olv, olt = olock["locked_validation_metrics"], olock["locked_development_test_metrics_report_only"]
    assert abs(MO["validation"]["auc"] - olv["locked_val_auc"]) < 1e-9
    assert abs(MO["internal_test"]["auc"] - olt["locked_development_test_auc"]) < 1e-9
    print("[CHECK] recomputed AUCs match the stored lock/evaluation files")

    # ============================================================ TABLE 1: split distribution
    man = rd(r17b / "stage17b_all_manifest_patient_level.csv")
    rows = []

    def add_rows(scope, d):
        for sp in ["train", "val", "test"]:
            new = d[d["split"] == sp]
            old = d[d["original_split"] == sp]
            rows.append({
                "scope": scope, "subset": {"val": "validation", "test": "internal_test"}.get(sp, sp),
                "n_images": len(new), "benign": int((new["binary_label"] == 0).sum()),
                "malignant": int((new["binary_label"] == 1).sum()),
                "malignant_pct": 100 * new["binary_label"].mean(), "share_pct": 100 * len(new) / len(d),
                "n_groups": new["group_id"].nunique(),
                "original_n_images": len(old), "original_malignant_pct": 100 * old["binary_label"].mean(),
                "original_share_pct": 100 * len(old) / len(d)})

    dev = man[man["dataset"] != "UDIAT"]
    add_rows("Development pool (all)", dev)
    for ds in ["BUS-BRA", "BUSI", "BrEaST"]:
        add_rows(ds, dev[dev["dataset"] == ds])
    ud = man[man["dataset"] == "UDIAT"]
    rows.append({"scope": "UDIAT (locked external)", "subset": "external", "n_images": len(ud),
                 "benign": int((ud["binary_label"] == 0).sum()), "malignant": int((ud["binary_label"] == 1).sum()),
                 "malignant_pct": 100 * ud["binary_label"].mean(), "share_pct": 100.0, "n_groups": ud["group_id"].nunique(),
                 "original_n_images": len(ud), "original_malignant_pct": 100 * ud["binary_label"].mean(),
                 "original_share_pct": 100.0})
    t1 = pd.DataFrame(rows)
    pkg.table(t1, "table01_split_distribution", "Table 1. Patient-level split of the development pool (revised) vs the original image-level split",
              "Groups are BUS-BRA patients, BrEaST cases and BUSI near-duplicate components (group_id). "
              "No group, BUS-BRA patient or BrEaST case is shared between train, validation and internal test.")

    # ============================================================ TABLE 2: metrics
    t2 = pd.DataFrame([{"set": SET_LABEL[s], **{c: M[s][c] for c in METRIC_COLS}} for s in SET_ORDER])
    pkg.table(t2, "table02_locked_model_metrics", "Table 2. Revised locked model: validation, internal test and UDIAT metrics",
              f"Five-seed ensemble, locked threshold {thr:.2f} (fixed on validation in Stage 17G). "
              "TN/FP/FN/TP: benign = negative, malignant = positive. UDIAT is the second use of this external set.")

    # ============================================================ TABLE 3: UDIAT bootstrap CIs
    yu, pu = P["UDIAT"]
    yo, po = Po["UDIAT"]
    ci_new = h.bootstrap_ci(yu, pu, thr, n_boot=h.BOOTSTRAP_N, seed=h.BOOTSTRAP_SEED)
    ci_old = h.bootstrap_ci(yo, po, othr, n_boot=h.BOOTSTRAP_N, seed=h.BOOTSTRAP_SEED)
    stored_new = rd(r17h / "tables" / "stage17h_bootstrap_ci.csv")
    stored_old = rd(o17h / "tables" / "stage17h_bootstrap_ci.csv")
    for a, b, nm in [(ci_new, stored_new, "revised"), (ci_old, stored_old, "original")]:
        m = a.merge(b, on="metric", suffixes=("", "_stored"))
        for c in ("mean", "ci95_low", "ci95_high"):
            assert np.allclose(m[c], m[c + "_stored"], atol=1e-9), f"bootstrap mismatch ({nm}, {c})"
    print("[CHECK] bootstrap CIs reproduce the stored Stage 17H tables for both models")
    point_new = {"auc": M["UDIAT"]["auc"], "balanced_accuracy": M["UDIAT"]["balanced_accuracy"],
                 "sensitivity_recall": M["UDIAT"]["sensitivity_recall"], "specificity": M["UDIAT"]["specificity"],
                 "f1": M["UDIAT"]["f1"], "mcc": M["UDIAT"]["mcc"]}
    point_old = {k: MO["UDIAT"][k] for k in point_new}
    rows = []
    for mname, ci, pt_, thr_m, fusion in [
            ("Original (image-level split; first UDIAT use)", ci_old, point_old, othr, olock["selected_fusion_id"]),
            ("Revised (patient-level split; second UDIAT use)", ci_new, point_new, thr, lock["selected_fusion_id"])]:
        for _, r in ci.iterrows():
            rows.append({"model": mname, "threshold": thr_m, "metric": r["metric"], "point_estimate": pt_[r["metric"]],
                         "bootstrap_mean": r["mean"], "ci95_low": r["ci95_low"], "ci95_high": r["ci95_high"],
                         "n_boot_valid": r["n_boot_valid"]})
    t3 = pd.DataFrame(rows)
    pkg.table(t3, "table03_udiat_bootstrap_ci", "Table 3. UDIAT bootstrap 95% confidence intervals, original and revised model",
              f"{h.BOOTSTRAP_N} resamples with replacement over the 163 UDIAT images, seed {h.BOOTSTRAP_SEED}; "
              "resamples with one class are discarded; percentile interval. Same function and seed for both models "
              "(Stage 17H bootstrap_ci); the numbers reproduce the stored Stage 17H tables exactly.")

    # ============================================================ TABLE 4: per-seed weights and UDIAT results
    specs = rd(r17g / "tables" / "locked_seed_specs.csv")
    per = rd(r17h / "tables" / "stage17h_per_seed_udiat_metrics.csv")
    names_by_idx = [m.split("::")[0] for m in json.loads(specs["model_ids"].iloc[0].replace("'", '"'))]
    rows = []
    for _, s in specs.iterrows():
        w = json.loads(s["weights"])
        pr = per[per["seed"] == s["seed"]].iloc[0]
        row = {"seed": int(s["seed"]), **{f"weight_{n}": float(x) for n, x in zip(names_by_idx, w)},
               "seed_threshold_17F_C": float(s["seed_threshold_from_stage17f_c"]), "applied_threshold": thr,
               "udiat_auc": pr["udiat_seed_auc"], "udiat_balanced_accuracy": pr["udiat_seed_balanced_accuracy"],
               "udiat_sensitivity": pr["udiat_seed_sensitivity_recall"], "udiat_specificity": pr["udiat_seed_specificity"],
               "udiat_f1": pr["udiat_seed_f1"], "udiat_mcc": pr["udiat_seed_mcc"], "udiat_ece15": pr["udiat_seed_ece15"],
               "tn": int(pr["udiat_seed_tn"]), "fp": int(pr["udiat_seed_fp"]), "fn": int(pr["udiat_seed_fn"]),
               "tp": int(pr["udiat_seed_tp"])}
        rows.append(row)
    mu = M["UDIAT"]
    rows.append({"seed": "ensemble (mean of five seed probabilities)", **{f"weight_{n}": np.nan for n in names_by_idx},
                 "seed_threshold_17F_C": np.nan, "applied_threshold": thr, "udiat_auc": mu["auc"],
                 "udiat_balanced_accuracy": mu["balanced_accuracy"], "udiat_sensitivity": mu["sensitivity_recall"],
                 "udiat_specificity": mu["specificity"], "udiat_f1": mu["f1"], "udiat_mcc": mu["mcc"],
                 "udiat_ece15": mu["ece15"], "tn": mu["tn"], "fp": mu["fp"], "fn": mu["fn"], "tp": mu["tp"]})
    t4 = pd.DataFrame(rows)
    comp_names = {"CNN": "ConvNeXt-Tiny ROI", "LORA": "DINOv2-LoRA last2 r8", "FROZEN": "frozen DINOv2 ROI MLP 384-128"}
    pkg.table(t4, "table04_per_seed_weights_and_udiat", "Table 4. Seed-level fusion weights and UDIAT results",
              "Weights were searched on development validation (Stage 17F-C) and locked in Stage 17G; components: "
              + ", ".join(f"{k} = {v}" for k, v in comp_names.items()) +
              f". Each seed row uses the common locked threshold {thr:.2f} on UDIAT for reporting.")

    # ============================================================ TABLE 5: ablation + DeLong
    abl = rd(r17j / "tables" / "branch_ablation_metrics.csv")
    pairs = rd(r17j / "tables" / "paired_auc_comparisons_vs_locked.csv")
    wts = rd(r17j / "tables" / "branch_ablation_weights.csv")
    keep = ["subset", "branches", "split", "n", "threshold", "in_stage17f_c_candidate_set", "is_locked_model", "auc",
            "auc_ci_low", "auc_ci_high", "balanced_accuracy", "sensitivity_recall", "specificity", "f1", "mcc", "brier",
            "ece15", "tp", "tn", "fp", "fn"]
    pkg.table(abl[keep], "table05a_branch_ablation", "Table 5a. Branch ablation of the locked fusion (five-seed mean probability)",
              "C = ConvNeXt-Tiny (ROI), L = DINOv2-LoRA, F = frozen DINOv2 MLP. Pair weights and all thresholds were chosen "
              "on development validation with the Stage 17F-C / 17G functions; the triple uses the locked weights. "
              "C+F is not a Stage 17F-C candidate and never entered model selection. CIs: bootstrap, 2000 resamples.")
    pkg.table(pairs, "table05b_delong_paired_auc", "Table 5b. Paired AUC comparison of every ablation model against the locked model",
              "DeLong's paired test and a paired bootstrap interval of the AUC difference (model − locked). "
              "p-values are not adjusted for multiple comparisons.")
    pkg.table(wts, "table05c_ablation_weights", "Table 5c. Per-seed weights used in the branch ablation")

    # ============================================================ TABLE 6: post-hoc thresholds
    yv, pv = P["validation"]
    grid = []
    for t_ in THR_GRID:
        mm = h.compute_metrics_from_probs(yv, pv, threshold=float(t_), prefix="")
        grid.append((float(t_), mm["sensitivity_recall"], mm["specificity"]))
    gdf = pd.DataFrame(grid, columns=["thr", "sens", "spec"])
    ok = gdf[gdf["sens"] >= SENS_TARGET - 1e-12]
    best_spec = ok["spec"].max()
    thr_sens90 = float(ok[ok["spec"] >= best_spec - 1e-12]["thr"].max())     # ties -> higher threshold
    gdf["youden"] = gdf["sens"] + gdf["spec"] - 1
    thr_youden = float(gdf[gdf["youden"] >= gdf["youden"].max() - 1e-12]["thr"].max())
    op = [("Locked threshold (Stage 17G rule)", thr),
          (f"Post-hoc: sensitivity ≥ {SENS_TARGET:.2f} on validation (max specificity)", thr_sens90),
          ("Post-hoc: Youden index on validation", thr_youden),
          (f"Decision-curve cut-off p ≥ pₜ = {PT:.2f}", PT)]
    rows = []
    wgt = PT / (1 - PT)
    for rule, tt in op:
        for s in SET_ORDER:
            y, p = P[s]
            m = full_metrics(y, p, tt)
            nb = net_benefit(y, p, tt, PT)
            nba = net_benefit_all(y, PT)
            rows.append({"operating_point": rule, "threshold": tt, "set": SET_LABEL[s], "n": m["n"],
                         "sensitivity": m["sensitivity_recall"], "specificity": m["specificity"], "ppv": m["ppv"],
                         "npv": m["npv"], "balanced_accuracy": m["balanced_accuracy"], "tp": m["tp"], "fp": m["fp"],
                         "tn": m["tn"], "fn": m["fn"], f"net_benefit_pt{PT:.2f}": nb,
                         f"net_benefit_treat_all_pt{PT:.2f}": nba, "nb_minus_treat_all": nb - nba})
    t6 = pd.DataFrame(rows)
    pkg.table(t6, "table06_posthoc_threshold_analysis", "Table 6. Post-hoc operating points and net benefit at pₜ = 0.20",
              f"The sensitivity ≥ {SENS_TARGET:.2f} threshold ({thr_sens90:.3f}) and the Youden threshold ({thr_youden:.3f}) were "
              f"chosen on the development VALIDATION set only (grid 0.05-0.95, step 0.005; ties go to the higher threshold) and "
              f"then applied unchanged to the internal test set and UDIAT. They are exploratory and do NOT replace the locked "
              f"threshold {thr:.2f}. Net benefit = TP/n − FP/n × pₜ/(1 − pₜ) with pₜ = {PT:.2f} (odds {wgt:.2f}); treat-all "
              f"net benefit = prevalence − (1 − prevalence) × odds; treat-none = 0."
              + (f" On this validation set both post-hoc rules select exactly the locked threshold ({thr:.2f}), so their rows repeat the locked-threshold rows."
                 if abs(thr_sens90 - thr) < 1e-9 and abs(thr_youden - thr) < 1e-9 else ""))

    # ============================================================ TABLE 7: original vs revised
    rows = []
    for tag, MM, th_, fus in [("Original (image-level split)", MO, othr, olock["selected_fusion_id"]),
                              ("Revised (patient-level split)", M, thr, lock["selected_fusion_id"])]:
        for s in SET_ORDER:
            rows.append({"protocol": tag + ("; UDIAT first use" if (tag.startswith("Orig") and s == "UDIAT") else
                                             "; UDIAT second use" if s == "UDIAT" else ""),
                         "set": SET_LABEL[s], "fusion": fus, "threshold": th_, **{c: MM[s][c] for c in METRIC_COLS if c != "threshold"}})
    t7 = pd.DataFrame(rows)
    pkg.table(t7, "table07_original_vs_revised", "Table 7. Original vs revised locked model",
              "Same metric code for both rows. The original model belongs to the image-level split and its UDIAT result is the "
              "first use of UDIAT; the revised model's UDIAT result is a second use of the same images and not a pristine external test.")
    dl = []
    for s in SET_ORDER:
        d = {"set": SET_LABEL[s]}
        for c in ["auc", "ap", "balanced_accuracy", "sensitivity_recall", "specificity", "f1", "mcc", "brier", "ece15"]:
            d[f"delta_{c}"] = M[s][c] - MO[s][c]
        dl.append(d)
    pkg.table(pd.DataFrame(dl), "table07b_delta_revised_minus_original", "Table 7b. Revised minus original (point estimates)",
              "Differences are descriptive; the two models were evaluated on different test sets (different split), except UDIAT.")

    # ============================================================ TABLE 8: near duplicates
    key_split = {(r["dataset"], Path(str(r["image_path"])).name): r["split"] for _, r in man.iterrows()}
    pairs_all = rd(r17b / "near_duplicate_pairs.csv")
    conf = rd(r17b / "near_duplicate_label_conflicts.csv")
    pairs_all["new_split_a"] = [key_split.get((d, i)) for d, i in zip(pairs_all["dataset_a"], pairs_all["image_a"])]
    pairs_all["new_split_b"] = [key_split.get((d, i)) for d, i in zip(pairs_all["dataset_b"], pairs_all["image_b"])]
    cross_orig = int((pairs_all["original_split_a"] != pairs_all["original_split_b"]).sum())
    cross_new = int((pairs_all["new_split_a"] != pairs_all["new_split_b"]).sum())
    rep = json.loads((r17b / "STAGE17B_PATIENT_LEVEL_SPLIT_REPORT.json").read_text(encoding="utf-8-sig"))
    busi = dev[dev["dataset"] == "BUSI"]
    gs = busi.groupby("group_id").size()
    cimg = set()
    for _, r in conf.iterrows():
        cimg.add((r["dataset_a"], r["image_a"]))
        cimg.add((r["dataset_b"], r["image_b"]))
    c_by_ds = {}
    for ds, im in cimg:
        c_by_ds.setdefault(ds, []).append(key_split[(ds, im)])
    summ = [
        ("Development images", len(dev)),
        ("Groups used for splitting (all datasets)", rep["n_groups"]),
        ("  BUS-BRA groups (patients)", rep["n_groups_by_dataset"]["BUS-BRA"]),
        ("  BUSI groups (near-duplicate components)", rep["n_groups_by_dataset"]["BUSI"]),
        ("  BrEaST groups (cases)", rep["n_groups_by_dataset"]["BrEaST"]),
        ("BUSI images before grouping", len(busi)),
        ("BUSI groups with ≥ 2 images", int((gs >= 2).sum())),
        ("BUSI images inside multi-image groups", int(gs[gs >= 2].sum())),
        ("Largest group (images)", int(rep["max_group_size"])),
        ("Linked near-duplicate pairs (total)", rep["n_linked_pairs"]),
        ("  BUSI pairs", rep["n_linked_pairs_by_dataset_pair"].get("BUSI|BUSI", 0)),
        ("  BUS-BRA pairs", rep["n_linked_pairs_by_dataset_pair"].get("BUS-BRA|BUS-BRA", 0)),
        ("Images that belong to a linked pair", rep["n_images_in_linked_pairs"]),
        ("Linked pairs spanning two subsets in the ORIGINAL image-level split", cross_orig),
        ("Linked pairs spanning two subsets in the REVISED split", cross_new),
        ("Label-conflict pairs (near-identical image, different label)", len(conf)),
        ("  of which BUSI", int((conf["dataset_a"] == "BUSI").sum())),
        ("  of which BUS-BRA", int((conf["dataset_a"] == "BUS-BRA").sum())),
        ("Images in label-conflict pairs (BUSI)", len(c_by_ds.get("BUSI", []))),
        ("Images in label-conflict pairs (BUS-BRA)", len(c_by_ds.get("BUS-BRA", []))),
        ("BUSI label-conflict images in revised train / validation / internal test",
         " / ".join(str(c_by_ds.get("BUSI", []).count(x)) for x in ["train", "val", "test"])),
        ("BUS-BRA label-conflict images in revised train / validation / internal test",
         " / ".join(str(c_by_ds.get("BUS-BRA", []).count(x)) for x in ["train", "val", "test"])),
        ("Cross-dataset near-duplicate candidates (reported, not merged)", rep["n_cross_dataset_candidates_not_merged"]),
        ("Shared groups between subsets (train/val, train/test, val/test)",
         " / ".join(str(x["shared"]) for x in rep["shared_groups_between_subsets"] if x["key"] == "group_id")),
    ]
    pkg.table(pd.DataFrame(summ, columns=["item", "value"]), "table08a_near_duplicate_summary",
              "Table 8a. BUSI near-duplicate and label-conflict summary",
              "Rule: (pHash ≤ 10 and thumbnail correlation ≥ 0.75) or correlation ≥ 0.93 or (correlation ≥ 0.88, mask IoU ≥ 0.60, "
              "pHash ≤ 20); within a dataset only. BUS-BRA groups are patients; BrEaST groups are cases. BUSI has no patient "
              "identifier, so BUSI groups are near-duplicate components rather than verified patients.")
    cf = conf[["dataset_a", "image_a", "label_a", "dataset_b", "image_b", "label_b", "phash_dist", "thumb_corr", "mask_iou",
               "original_split_a", "original_split_b"]].copy()
    cf["revised_split_a"] = [key_split.get((d, i)) for d, i in zip(conf["dataset_a"], conf["image_a"])]
    cf["revised_split_b"] = [key_split.get((d, i)) for d, i in zip(conf["dataset_b"], conf["image_b"])]
    pkg.table(cf, "table08b_label_conflict_pairs", "Table 8b. Near-duplicate pairs with conflicting labels")
    lce = rd(r17j / "tables" / "label_conflict_exclusion_metrics.csv")
    pkg.table(lce, "table08c_label_conflict_exclusion", "Table 8c. Locked model with and without label-conflict images (report only)",
              "The revised internal test set contains none of the conflicting images, so its metrics do not change.")

    # ============================================================ FIGURES
    pkg.figure(fig_roc(P, thr), "fig01_roc", "ROC curves, validation / internal test / UDIAT, locked threshold marked")
    pkg.figure(fig_roc_orig_vs_new(P, Po, thr, othr), "fig02_roc_original_vs_revised",
               "ROC curves of the original and revised locked model (internal test, UDIAT)")
    pkg.figure(fig_pr(P, thr), "fig03_precision_recall", "Precision-recall curves with prevalence baselines")
    pkg.figure(fig_confusion(P, thr), "fig04_confusion_matrices", f"Confusion matrices at the locked threshold {thr:.2f}")
    pkg.figure(fig_calibration(P), "fig05_calibration", "Reliability diagrams, 15 equal-width bins")
    pkg.figure(fig_threshold_curves(P, thr), "fig06_threshold_sensitivity_specificity",
               "Sensitivity and specificity as a function of the decision threshold")
    pkg.figure(fig_decision_curve(yu, pu, thr), "fig07_decision_curve_udiat", "Decision curve on UDIAT")
    names = {"C": "ConvNeXt-Tiny (ROI)", "L": "DINOv2-LoRA", "F": "Frozen DINOv2 MLP"}
    pkg.figure(fig_ablation(abl, names), "fig08_branch_ablation", "AUC of every branch subset (internal test and UDIAT)")
    seed_df = per.sort_values("seed").reset_index(drop=True)
    pkg.figure(fig_seeds(seed_df, M["UDIAT"]), "fig09_udiat_per_seed", "UDIAT results of the five seeds and the ensemble")

    # ============================================================ DATA (slim, no local paths)
    path_ds = {str(r["image_path"]): r["dataset"] for _, r in man.iterrows()}

    def slim(df, key, extra=None):
        d = pd.DataFrame({"dataset": [path_ds.get(str(k), "") for k in df[key]],
                          "image": [Path(str(k)).name for k in df[key]], "y_true": df["y_true"].values,
                          "prob_malignant_locked_ensemble": df["prob_malignant_locked_ensemble"].values})
        return d

    slim(v_df, "sample_key").to_csv(pkg.data / "predictions_validation.csv", index=False)
    slim(t_df, "sample_key").to_csv(pkg.data / "predictions_internal_test.csv", index=False)
    slim(u_df, "image_path").to_csv(pkg.data / "predictions_udiat.csv", index=False)
    shutil.copy2(Path(__file__), pkg.code / Path(__file__).name)
    shutil.copy2(r17g / "STAGE17G_FINAL_MODEL_LOCK.json", pkg.data / "STAGE17G_FINAL_MODEL_LOCK.json")

    # ============================================================ INFO FILE
    versions = {}
    for mod in ("numpy", "pandas", "sklearn", "matplotlib", "torch", "torchvision", "scipy"):
        try:
            versions[mod] = __import__(mod).__version__
        except Exception:
            pass
    info = {
        "created_at": started.strftime("%Y-%m-%d %H:%M:%S"),
        "command": "python stage17k_revision_package.py " + str(out_dir),
        "working_directory": str(HERE),
        "env": {"DUOFUSION_PROJECT_ROOT": str(PROJECT_ROOT), "DUOFUSION_ORIGINAL_EXPERIMENTS": str(ORIGINAL_EXP)},
        "git": gi,
        "stage17h_run_config": {k: run_cfg.get(k) for k in ("stage17h_script_git_commit", "stage17h_script_git_dirty",
                                                           "stage17g_lock_run_dir", "locked_threshold")},
        "python": platform.python_version(), "versions": versions, "inputs": {k: str(v) for k, v in inputs.items()},
        "locked_threshold": thr, "original_locked_threshold": othr, "posthoc_thresholds": {
            "sensitivity_ge_0.90_on_validation": thr_sens90, "youden_on_validation": thr_youden},
        "pt_for_net_benefit": PT,
    }
    (pkg.out / "paket_bilgisi.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = ["# DuoFusion-BUS revision results package", "",
             f"Created: {info['created_at']}", "",
             "## Provenance", "",
             f"- Command: `{info['command']}` (cwd `{HERE}`)",
             f"- Environment variable: `DUOFUSION_PROJECT_ROOT={PROJECT_ROOT}`",
             f"- Python {info['python']}; " + ", ".join(f"{k} {v}" for k, v in versions.items()),
             f"- Git branch `{gi['branch']}`, commit `{gi['commit']}` (working tree dirty: {gi['dirty']}) — \"{gi['subject']}\"",
             f"- Stage 17H was run with script commit `{run_cfg.get('stage17h_script_git_commit')}` on the Stage 17G lock "
             f"`{Path(str(run_cfg.get('stage17g_lock_run_dir'))).name}`",
             "", "Input runs:", ""] + [f"- {k}: `{v}`" for k, v in inputs.items()] + [
             "", "## Rules followed", "",
             "- No training, no model, weight, threshold or preprocessing change. All values are computed from stored per-sample probabilities.",
             f"- Locked threshold {thr:.2f} (Stage 17G, chosen on validation). UDIAT never selected anything.",
             f"- Post-hoc thresholds (sensitivity ≥ 0.90: {thr_sens90:.3f}; Youden: {thr_youden:.3f}) come from the validation set only and are exploratory.",
             f"- Decision curve and net benefit use pₜ = {PT:.2f}; the model is applied as p ≥ pₜ.",
             "- UDIAT results of the revised model are a SECOND use of UDIAT; the original model's result is the first use.",
             "- Figures: no titles, 300 dpi PNG, Okabe-Ito colours with distinct line styles/markers (readable in grayscale).",
             "", "## Contents", ""]
    for kind, name, cap in pkg.index:
        folder = "figures" if kind == "figure" else "tables"
        ext = "png" if kind == "figure" else "csv / md"
        lines.append(f"- {folder}/{name}.{ext} — {cap}")
    lines += ["- data/predictions_*.csv — per-image ensemble probabilities (dataset and file name only, no local paths)",
              "- data/STAGE17G_FINAL_MODEL_LOCK.json — the lock file", "- code/stage17k_revision_package.py — this script",
              "- paket_bilgisi.json — machine-readable provenance", ""]
    (pkg.out / "README_PACKAGE.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[DONE] package written to {out_dir}  ({(datetime.now() - started).seconds}s)")


if __name__ == "__main__":
    main()
