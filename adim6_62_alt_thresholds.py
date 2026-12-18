# -*- coding: utf-8 -*-
"""
Step 6.2 - alternative operating points of the locked model (no training).

Thresholds are chosen on the development VALIDATION set only: the highest threshold of the 181-point grid (0.05-0.95, as in
Stage 17F-C / 17G) whose validation sensitivity is >= 0.90 and >= 0.95 (if a target is not reached on the grid the grid is
extended downwards in steps of 0.005 to 0.01, and this is noted). The locked threshold stays the final result; the two others are
exploratory. Reported on internal test (group-level CI), BUS-UCLM (patient-level CI) and UDIAT (image-level CI), bootstrap 2000,
seed 20260713: sensitivity, specificity, PPV, NPV, BA, F1, MCC, confusion matrix and net benefit at pt = 0.20.
"""

from datetime import datetime
import json
import sys

import numpy as np
import pandas as pd

import adim6_common as a6

PT = 0.20
TARGETS = [0.90, 0.95]
METRICS = ["sensitivity", "specificity", "ppv", "npv", "balanced_accuracy", "f1", "mcc", "net_benefit"]


def counts(y, p, thr):
    pred = p >= thr
    tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum())
    tn = int((~pred & (y == 0)).sum()); fn = int((~pred & (y == 1)).sum())
    return tp, fp, tn, fn


def metric_vec(y, p, thr):
    tp, fp, tn, fn = counts(y, p, thr)
    n = tp + fp + tn + fn
    sens = tp / max(1, tp + fn); spec = tn / max(1, tn + fp)
    ppv = tp / (tp + fp) if tp + fp else np.nan
    npv = tn / (tn + fn) if tn + fn else np.nan
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else np.nan
    den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / den if den > 0 else 0.0
    nb = tp / n - fp / n * PT / (1 - PT)
    return {"sensitivity": sens, "specificity": spec, "ppv": ppv, "npv": npv, "balanced_accuracy": (sens + spec) / 2, "f1": f1,
            "mcc": mcc, "net_benefit": nb}


def cluster_ci(y, p, thr, groups, n_boot=a6.BOOT_N, seed=a6.BOOT_SEED):
    rng = np.random.default_rng(seed)
    ids = pd.unique(groups)
    index = {g: np.where(groups == g)[0] for g in ids}
    vals = {m: [] for m in METRICS}
    for _ in range(n_boot):
        idx = np.concatenate([index[ids[i]] for i in rng.integers(0, len(ids), len(ids))])
        if y[idx].min() == y[idx].max():
            continue
        mv = metric_vec(y[idx], p[idx], thr)
        for m in METRICS:
            vals[m].append(mv[m])
    out = {}
    for m in METRICS:
        v = np.asarray(vals[m], dtype=float)
        v = v[~np.isnan(v)]
        out[m] = (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
    return out, len(ids)


def md_cell(v, ci=None):
    if ci is None or np.isnan(v):
        return "" if np.isnan(v) else f"{v:.3f}"
    return f"{v:.3f} [{ci[0]:.3f}-{ci[1]:.3f}]"


def main():
    out = a6.EXP / "adim6_62_outputs" / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True)
    ctx = a6.load_context()
    store = a6.build_store(ctx)
    groups = a6.groups_for(ctx, store)
    ref = store["RXL"]
    yv, pv = ref["val"][0], ref["val"][1]
    grid = np.round(np.linspace(0.05, 0.95, 181), 3)
    notes = []
    chosen = {}
    for tgt in TARGETS:
        ok = [t for t in grid if metric_vec(yv, pv, t)["sensitivity"] >= tgt - 1e-12]
        if not ok:
            ext = np.round(np.arange(0.01, 0.0451, 0.005), 3)
            ok = [t for t in ext if metric_vec(yv, pv, t)["sensitivity"] >= tgt - 1e-12]
            notes.append(f"sensitivity >= {tgt:.2f} was not reached on the 0.05-0.95 grid; the grid was extended to 0.01-0.045 (step 0.005)")
        if not ok:
            raise RuntimeError(f"validation sensitivity {tgt} cannot be reached even at threshold 0.01")
        chosen[tgt] = float(max(ok))
    ops = [("locked threshold (final)", ctx["thr"]),
           (f"exploratory: highest validation threshold with sensitivity >= 0.90", chosen[0.90]),
           (f"exploratory: highest validation threshold with sensitivity >= 0.95", chosen[0.95])]
    print("thresholds:", ops, notes, flush=True)

    rows, mdrows = [], []
    sets = [("validation", yv, pv, None), ("internal_test", ref["internal_test"][0], ref["internal_test"][1], groups["internal_test"]),
            ("BUS-UCLM", ref["BUS-UCLM"][0], ref["BUS-UCLM"][1], groups["BUS-UCLM"]), ("UDIAT", ref["UDIAT"][0], ref["UDIAT"][1], groups["UDIAT"])]
    unit = {"validation": "none (selection set)", "internal_test": "development group", "BUS-UCLM": "patient", "UDIAT": "image"}
    for label, thr in ops:
        for sname, y, p, g in sets:
            y = np.asarray(y).astype(int)
            mv = metric_vec(y, p, thr)
            tp, fp, tn, fn = counts(y, p, thr)
            prev = y.mean()
            nb_all = prev - (1 - prev) * PT / (1 - PT)
            ci, ncl = ({m: (np.nan, np.nan) for m in METRICS}, 0) if g is None else cluster_ci(y, np.asarray(p), thr, g)
            r = {"operating_point": label, "threshold": thr, "set": sname, "n": len(y), "n_malignant": int(y.sum()), "tp": tp, "fp": fp, "tn": tn,
                 "fn": fn, "net_benefit_treat_all_pt0.20": nb_all, "ci_resampling_unit": unit[sname], "ci_n_clusters": ncl}
            for m in METRICS:
                r[m] = mv[m]
                r[m + "_ci_low"], r[m + "_ci_high"] = ci[m]
            rows.append(r)
            md = {"operating_point": label, "threshold": f"{thr:.3f}", "set": sname, "n": len(y), "TP/FP/TN/FN": f"{tp}/{fp}/{tn}/{fn}"}
            for m in METRICS:
                md[m] = md_cell(mv[m], None if g is None else ci[m])
            md["NB treat-all"] = f"{nb_all:.3f}"
            mdrows.append(md)
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "tablo_alternatif_esikler.csv", index=False, encoding="utf-8-sig")
    mdt = pd.DataFrame(mdrows)
    cols = list(mdt.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"] + \
            ["| " + " | ".join(str(r[c]) for c in cols) + " |" for _, r in mdt.iterrows()]
    caption = ("# Alternative operating points of the locked model\n\n"
               "The locked threshold is the final result. The two other thresholds are exploratory: each is the highest threshold of the validation grid "
               f"(0.05-0.95, 181 points) whose validation sensitivity is >= 0.90 or >= 0.95 (chosen on development validation only). "
               + (" ".join(notes) + ". " if notes else "") +
               "Intervals: percentile bootstrap, 2000 resamples, seed 20260713; resampling units are development groups (internal test), patients (BUS-UCLM) "
               f"and images (UDIAT); resamples with one class are discarded. Net benefit at pt = {PT:.2f}: TP/n - FP/n x pt/(1-pt); treat-all net benefit "
               "shown for reference. Cells show estimate [95% CI].\n\n")
    (out / "tablo_alternatif_esikler.md").write_text(caption + "\n".join(lines) + "\n", encoding="utf-8")
    (out / "thresholds.json").write_text(json.dumps({"locked": ctx["thr"], "sens_ge_0.90": chosen[0.90], "sens_ge_0.95": chosen[0.95], "notes": notes}, indent=2), encoding="utf-8")
    (a6.EXP / "LATEST_ADIM6_62.txt").write_text(str(out), encoding="utf-8")
    print(mdt.drop(columns=["net_benefit"]).to_string(index=False)[:6000])
    print(f"[DONE] {out}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
