# -*- coding: utf-8 -*-
"""
Step 6.1 - group-level statistics for the branch ablation (no training).

For the six ablation comparisons (R, X, L, RX, RL, XL versus the locked model RXL):
  * paired AUC difference with a cluster bootstrap (2000 resamples, seed 20260713, single-class resamples discarded);
    internal test: development group_id (BUS-BRA patient, BrEaST case, BUSI near-duplicate group);
    BUS-UCLM: patient (36 clusters); UDIAT: image level (no patient identifier).
  * DeLong p values (images treated as independent, as in Step 5) with Holm-Bonferroni correction over the six
    comparisons of each set.
Checks against the Step 5 package: DeLong p values and the BUS-UCLM patient-level intervals must reproduce; the
Holm-adjusted p values of the L rows must be about 0.017 (BUS-UCLM) and 0.095 (internal test).
"""

from datetime import datetime
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

import adim6_common as a6
import stage17j_revision_reporting as j

STEP5_PKG = Path(r"C:\Users\Alper\Desktop\DuoFusion_revizyon_paketi_v2\tables\table06b_delong_vs_locked.csv")


def md_table(df):
    def f(v):
        if isinstance(v, (float, np.floating)):
            if np.isnan(v):
                return ""
            return f"{v:.2e}" if (v != 0 and abs(v) < 1e-3) else f"{v:.4f}"
        return str(v)
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(f(r[c]) for c in cols) + " |")
    return "\n".join(out)


def main():
    out = a6.EXP / "adim6_61_outputs" / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True)
    ctx = a6.load_context()
    store = a6.build_store(ctx)
    groups = a6.groups_for(ctx, store)
    ref = store["RXL"]
    rows = []
    for s_ in a6.SETS:
        y_ref, p_ref = ref[s_][0], ref[s_][1]
        part = []
        for sub in ["R", "X", "L", "RX", "RL", "XL"]:
            p_sub = store[sub][s_][1]
            a1, a0, diff, z, pv = j.delong_paired(y_ref, p_sub, p_ref)
            lo, hi, nvalid, ncl = a6.cluster_auc_diff(y_ref, p_sub, p_ref, groups[s_])
            part.append({"set": s_, "comparison": f"{sub} vs RXL", "model": " + ".join(a6.NAMES[c] for c in sub), "n_images": len(y_ref),
                         "resampling_unit": {"internal_test": "development group", "BUS-UCLM": "patient", "UDIAT": "image"}[s_],
                         "n_clusters": ncl, "auc_model": a1, "auc_locked": a0, "auc_diff": diff, "delong_z": z, "delong_p": pv,
                         "cluster_boot_diff_ci_low": lo, "cluster_boot_diff_ci_high": hi, "n_boot_valid": nvalid})
        adj = a6.holm([r["delong_p"] for r in part])
        for r, ap in zip(part, adj):
            r["delong_p_holm"] = ap
            r["holm_significant_0.05"] = bool(ap < 0.05)
            r["ci_excludes_zero"] = bool(r["cluster_boot_diff_ci_low"] > 0 or r["cluster_boot_diff_ci_high"] < 0)
        rows += part
    tab = pd.DataFrame(rows)

    # ---- checks against the Step 5 package
    chk = {}
    if STEP5_PKG.exists():
        old = pd.read_csv(STEP5_PKG, encoding="utf-8-sig")
        old = old.rename(columns={"split": "set"})
        m = tab.merge(old[["comparison", "set", "delong_p", "patient_bootstrap_diff_ci_low", "patient_bootstrap_diff_ci_high", "auc_diff"]],
                      on=["comparison", "set"], suffixes=("", "_step5"))
        chk["delong_p_max_abs_diff"] = float(np.abs(m["delong_p"] - m["delong_p_step5"]).max())
        u = m[m["set"] == "BUS-UCLM"]
        chk["bus_uclm_patient_ci_max_abs_diff"] = float(max(np.abs(u["cluster_boot_diff_ci_low"] - u["patient_bootstrap_diff_ci_low"]).max(),
                                                          np.abs(u["cluster_boot_diff_ci_high"] - u["patient_bootstrap_diff_ci_high"]).max()))
        assert chk["delong_p_max_abs_diff"] < 1e-9, "DeLong p values do not reproduce the Step 5 package"
        assert chk["bus_uclm_patient_ci_max_abs_diff"] < 1e-9, "BUS-UCLM patient-level intervals do not reproduce"
    l_uclm = float(tab[(tab["set"] == "BUS-UCLM") & (tab["comparison"] == "L vs RXL")]["delong_p_holm"].iloc[0])
    l_test = float(tab[(tab["set"] == "internal_test") & (tab["comparison"] == "L vs RXL")]["delong_p_holm"].iloc[0])
    chk["holm_L_BUS_UCLM"], chk["holm_L_internal_test"] = l_uclm, l_test
    assert abs(l_uclm - 0.017) < 0.001 and abs(l_test - 0.095) < 0.001, f"Holm control values differ: {l_uclm}, {l_test}"
    print("[CHECK]", json.dumps(chk), flush=True)

    tab.to_csv(out / "tablo_ablasyon_grup_bootstrap_holm.csv", index=False, encoding="utf-8-sig")
    note = ("Branch ablation of the locked model (R = ConvNeXt-Tiny ROI, X = ConvNeXt-Tiny context, L = DINOv2-LoRA last2 r8) against the "
            "locked model RXL. AUC-difference intervals: paired cluster bootstrap, 2000 resamples, seed 20260713, single-class resamples "
            "discarded; clusters = development groups (BUS-BRA patients, BrEaST cases, BUSI near-duplicate groups) for the internal test set, patients "
            "for BUS-UCLM, images for UDIAT (no patient identifier). DeLong p values treat images as independent; Holm-Bonferroni is applied to the six "
            "comparisons within each set. Checks: DeLong p values and BUS-UCLM patient-level intervals reproduce the Step 5 package exactly.")
    (out / "tablo_ablasyon_grup_bootstrap_holm.md").write_text("# Ablation with group-level bootstrap and Holm correction\n\n" + note + "\n\n" +
                                                                md_table(tab) + "\n", encoding="utf-8")
    (out / "checks.json").write_text(json.dumps(chk, indent=2), encoding="utf-8")
    (a6.EXP / "LATEST_ADIM6_61.txt").write_text(str(out), encoding="utf-8")
    print(tab[["set", "comparison", "auc_diff", "delong_p", "delong_p_holm", "cluster_boot_diff_ci_low", "cluster_boot_diff_ci_high"]].round(4).to_string(index=False))
    print(f"[DONE] {out}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
