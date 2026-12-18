# -*- coding: utf-8 -*-
"""
Step 6.3 - cross-dataset duplicate audit (no training).

Datasets: BUSI, BUS-BRA, BrEaST (development), BUS-UCLM, UDIAT. Images audited are those used in the study
(development pool 2774, BUS-UCLM lesion images 264, UDIAT 163).
  exact copy : SHA-256 of the file bytes and SHA-256 of the 128x128 grayscale (Lanczos) pixel array
  near copy  : the Stage 17B rule applied to pairs from DIFFERENT datasets
               (pHash <= 10 and corr >= 0.75) or corr >= 0.93 or (corr >= 0.88, mask IoU >= 0.60, pHash <= 20)
Besides the rule hits, the closest pairs of every external pair type (by thumbnail correlation) are saved side by side
for manual review. A real overlap involving BUS-UCLM or UDIAT must stop the work (reported by exit code 3).
"""

from datetime import datetime
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import pandas as pd
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import adim6_common as a6
import stage17b_patient_level_split as sp

EXTERNAL = {"BUS-UCLM", "UDIAT"}


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha_gray(p):
    g = Image.open(p).convert("L").resize((128, 128), Image.LANCZOS)
    return hashlib.sha256(np.asarray(g, dtype=np.uint8).tobytes()).hexdigest()


def side_by_side(rows, out_png):
    n = len(rows)
    fig, axes = plt.subplots(n, 2, figsize=(5.4, 2.6 * n), squeeze=False)
    for i, r in enumerate(rows):
        for k, (ds, path) in enumerate([(r["dataset_a"], r["path_a"]), (r["dataset_b"], r["path_b"])]):
            ax = axes[i][k]
            ax.imshow(Image.open(path).convert("L"), cmap="gray")
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_xlabel(f"{ds}: {Path(path).name}", fontsize=7)
        axes[i][0].set_ylabel(f"corr {r['thumb_corr']:.2f}\npHash {r['phash_dist']}", fontsize=7)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150, facecolor="white")
    plt.close(fig)


def main():
    out = a6.EXP / "adim6_63_outputs" / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    (out / "sekil_supheli_ciftler").mkdir(parents=True)
    ctx = a6.load_context()
    cols = ["dataset", "image_path", "mask_path"]
    df = pd.concat([ctx["dev"][cols], ctx["uclm"][cols], ctx["udiat"][cols]], ignore_index=True)
    ds = np.array(df["dataset"].astype(str).tolist(), dtype=object)
    n = len(df)
    print(f"{n} images: {pd.Series(ds).value_counts().to_dict()}", flush=True)

    # ---- exact copies
    df["sha_file"] = [sha_file(p) for p in df["image_path"]]
    df["sha_gray128"] = [sha_gray(p) for p in df["image_path"]]
    ex_rows = []
    for col in ("sha_file", "sha_gray128"):
        for h, g in df.groupby(col):
            if g["dataset"].nunique() > 1:
                for a in range(len(g)):
                    for b in range(a + 1, len(g)):
                        ra, rb = g.iloc[a], g.iloc[b]
                        if ra["dataset"] != rb["dataset"]:
                            ex_rows.append({"hash_type": col, "dataset_a": ra["dataset"], "image_a": Path(ra["image_path"]).name,
                                            "dataset_b": rb["dataset"], "image_b": Path(rb["image_path"]).name})
    exact = pd.DataFrame(ex_rows, columns=["hash_type", "dataset_a", "image_a", "dataset_b", "image_b"])
    print(f"exact cross-dataset pairs: {len(exact)}", flush=True)

    # ---- near copies (Stage 17B rule, different datasets only) + closest pairs for review
    P, D, T, M = sp.describe(df)
    Pi, Di, Mi = P.astype(np.int16), D.astype(np.int16), M.astype(np.int32)
    msum = Mi.sum(1)
    hits, best = [], {}
    chunk = 256
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        hp = (Pi[s:e, None, :] != Pi[None, :, :]).sum(-1)
        corr = T[s:e] @ T.T
        inter = Mi[s:e] @ Mi.T
        iou = inter / (msum[s:e, None] + msum[None, :] - inter + 1e-9)
        diff_ds = ds[s:e, None] != ds[None, :]
        link = ((hp <= sp.PHASH_MAX) & (corr >= sp.PHASH_CORR_MIN)) | (corr >= sp.CORR_MIN) | (
            (corr >= sp.CORR_MASK_MIN) & (iou >= sp.IOU_MIN) & (hp <= sp.PHASH_MASK_MAX))
        link &= diff_ds
        ii, jj = np.nonzero(link)
        for a, b in zip(ii, jj):
            if s + a < b:
                hits.append((s + a, int(b), int(hp[a, b]), float(corr[a, b]), float(iou[a, b])))
        # closest cross-dataset neighbour (by correlation) of every image whose pair involves an external set
        c2 = np.where(diff_ds, corr, -1.0)
        for a in range(e - s):
            b = int(np.argmax(c2[a]))
            best[s + a] = (b, float(c2[a, b]), int(hp[a, b]), float(iou[a, b]))
    near = pd.DataFrame([{"dataset_a": ds[a], "image_a": Path(df.iloc[a]["image_path"]).name, "dataset_b": ds[b],
                          "image_b": Path(df.iloc[b]["image_path"]).name, "phash_dist": hpd, "thumb_corr": c, "mask_iou": iou,
                          "path_a": df.iloc[a]["image_path"], "path_b": df.iloc[b]["image_path"]} for a, b, hpd, c, iou in hits],
                        columns=["dataset_a", "image_a", "dataset_b", "image_b", "phash_dist", "thumb_corr", "mask_iou", "path_a", "path_b"])
    print(f"near-duplicate rule hits (different datasets): {len(near)}", flush=True)

    # ---- pair-type summary
    def ptype(a, b):
        return " - ".join(sorted([a, b]))
    dev_ds = ["BUSI", "BUS-BRA", "BrEaST"]
    types = [("BUSI", "BUS-BRA"), ("BUSI", "BrEaST"), ("BUS-BRA", "BrEaST")] + [(d, "BUS-UCLM") for d in dev_ds] + \
            [(d, "UDIAT") for d in dev_ds] + [("BUS-UCLM", "UDIAT")]
    idx = {d: np.where(ds == d)[0] for d in set(ds)}
    rows = []
    for a, b in types:
        key = ptype(a, b)
        n_pairs = len(idx[a]) * len(idx[b])
        ne_f = int(((exact["hash_type"] == "sha_file") & exact.apply(lambda r: ptype(r["dataset_a"], r["dataset_b"]) == key, axis=1)).sum()) if len(exact) else 0
        ne_g = int(((exact["hash_type"] == "sha_gray128") & exact.apply(lambda r: ptype(r["dataset_a"], r["dataset_b"]) == key, axis=1)).sum()) if len(exact) else 0
        nn = int(near.apply(lambda r: ptype(r["dataset_a"], r["dataset_b"]) == key, axis=1).sum()) if len(near) else 0
        # closest neighbour correlation / phash over images of both datasets towards the other dataset
        ca = [best[i][1] for i in idx[a] if ds[best[i][0]] == b]
        cb = [best[i][1] for i in idx[b] if ds[best[i][0]] == a]
        rows.append({"dataset_pair": key, "pairs_compared": n_pairs, "exact_file_bytes": ne_f, "exact_gray128_pixels": ne_g,
                     "near_duplicate_rule_hits": nn,
                     "images_whose_closest_cross_dataset_neighbour_is_in_this_pair": len(ca) + len(cb),
                     "max_thumb_corr_of_those_closest_neighbours": max(ca + cb) if (ca or cb) else np.nan})
    summ = pd.DataFrame(rows)

    # ---- review figures: all rule hits (cap 20) and the closest pairs of each external pair type
    review = []
    for _, r in near.head(20).iterrows():
        review.append(("rule_hit", r.to_dict()))
    for a, b in [t for t in types if t[1] in EXTERNAL or t[0] in EXTERNAL]:
        cand = []
        for i in list(idx[a]) + list(idx[b]):
            j_, c, hpd, iou = best[i]
            if ds[j_] in (a, b) and ds[i] != ds[j_] and {ds[i], ds[j_]} == {a, b}:
                cand.append((c, i, j_, hpd, iou))
        for c, i, j_, hpd, iou in sorted(cand, reverse=True)[:4]:
            review.append((f"closest_{a}_{b}", {"dataset_a": ds[i], "path_a": df.iloc[i]["image_path"], "dataset_b": ds[j_], "path_b": df.iloc[j_]["image_path"],
                                               "thumb_corr": c, "phash_dist": hpd, "image_a": Path(df.iloc[i]["image_path"]).name,
                                               "image_b": Path(df.iloc[j_]["image_path"]).name, "mask_iou": iou}))
    groups = {}
    for tag, r in review:
        groups.setdefault(tag, []).append(r)
    manual = []
    for tag, rs in groups.items():
        for k in range(0, len(rs), 4):
            png = out / "sekil_supheli_ciftler" / f"{tag}_{k // 4 + 1:02d}.png"
            side_by_side(rs[k:k + 4], png)
        for r in rs:
            manual.append({"review_group": tag, "dataset_a": r["dataset_a"], "image_a": r["image_a"], "dataset_b": r["dataset_b"], "image_b": r["image_b"],
                           "phash_dist": r["phash_dist"], "thumb_corr": r["thumb_corr"], "mask_iou": r["mask_iou"], "manual_verdict": ""})
    manual_df = pd.DataFrame(manual)

    summ.to_csv(out / "tablo_veri_setleri_arasi_kopya.csv", index=False, encoding="utf-8-sig")
    near.drop(columns=["path_a", "path_b"]).to_csv(out / "near_duplicate_rule_hits.csv", index=False, encoding="utf-8-sig")
    exact.to_csv(out / "exact_copies.csv", index=False, encoding="utf-8-sig")
    manual_df.to_csv(out / "manuel_kontrol_listesi.csv", index=False, encoding="utf-8-sig")
    ext_hits = near[near.apply(lambda r: r["dataset_a"] in EXTERNAL or r["dataset_b"] in EXTERNAL, axis=1)] if len(near) else near
    ext_exact = exact[exact.apply(lambda r: r["dataset_a"] in EXTERNAL or r["dataset_b"] in EXTERNAL, axis=1)] if len(exact) else exact
    report = {"n_images": int(n), "per_dataset": pd.Series(ds).value_counts().to_dict(), "exact_pairs_total": int(len(exact)),
              "near_rule_hits_total": int(len(near)), "external_near_rule_hits": int(len(ext_hits)), "external_exact_pairs": int(len(ext_exact)),
              "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    cols_ = list(summ.columns)
    lines = ["| " + " | ".join(cols_) + " |", "|" + "|".join("---" for _ in cols_) + "|"] + \
            ["| " + " | ".join(f"{r[c]:.3f}" if isinstance(r[c], float) else str(r[c]) for c in cols_) + " |" for _, r in summ.iterrows()]
    (out / "tablo_veri_setleri_arasi_kopya.md").write_text(
        "# Cross-dataset duplicate audit\n\nImages used in the study: " + ", ".join(f"{k} {v}" for k, v in report["per_dataset"].items()) +
        ". Exact copies: SHA-256 of file bytes and of the 128x128 grayscale pixel array. Near copies: Stage 17B rule applied to pairs from different datasets. "
        "Side-by-side images of every rule hit and of the closest pairs of each external pair type are in `sekil_supheli_ciftler/`; "
        "`manuel_kontrol_listesi.csv` lists them for manual verdicts.\n\n" + "\n".join(lines) + "\n", encoding="utf-8")
    (a6.EXP / "LATEST_ADIM6_63.txt").write_text(str(out), encoding="utf-8")
    print(summ.to_string(index=False))
    print(json.dumps(report))
    print(f"[DONE] {out}")
    if len(ext_hits) or len(ext_exact):
        print("[STOP] cross-dataset overlap involving BUS-UCLM or UDIAT - needs manual review before anything else")
        sys.exit(3)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
