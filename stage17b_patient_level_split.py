# -*- coding: utf-8 -*-
"""
DuoFusion-BUS
Stage 17B (revision) - Patient-level re-split of the development pool

The released split (stage17b_all_manifest.csv) was made at the image level.
BUS-BRA stores two images per patient (bus_XXXX-l / -r), and BUSI contains
near-duplicate images of the same lesion, so images of one patient could fall
into different subsets. This script builds a group-level split instead.

Group identity
- BUS-BRA : patient code from bus_data.csv ("Case"), equal to the bus_XXXX prefix.
- BrEaST  : case code (caseNNN); the clinical sheet lists one image per case.
- BUSI    : no patient identifier. Images are linked when they are near
            duplicates (rule below) and linked images form one group
            (connected components).
- The same near-duplicate rule is also applied inside BUS-BRA and BrEaST
  (across patient / case codes) and any link found there is merged into the
  groups as well (conservative).
- Cross-dataset pairs are only reported (cross_dataset_candidates.csv). The
  three datasets come from different institutions and countries and cannot
  share patients; the candidates were inspected visually and are not merged.

Near-duplicate rule (fixed before splitting, from visual inspection of BUSI pairs)
  (pHash Hamming distance <= 10 AND correlation >= 0.75)
  OR  Pearson correlation of 32x32 grey thumbnails >= 0.93
  OR  (correlation >= 0.88 AND mask IoU (64x64) >= 0.60 AND pHash <= 20)

Split
- Each dataset is split separately with StratifiedGroupKFold (20 folds,
  shuffled, fixed seed) on the malignancy label: folds 0-13 -> train,
  14-16 -> val, 17-19 -> test (70/15/15). Groups never cross subsets.
- UDIAT rows are copied unchanged (locked external set).

Outputs (under <project-root>/deneyler/stage17b_patient_level_split_outputs/run_<ts>/)
- stage17b_all_manifest_patient_level.csv  (released columns + group_id, original_split)
- near_duplicate_pairs.csv                 (every within-dataset linked pair with its scores)
- cross_dataset_candidates.csv             (cross-dataset pairs meeting the rule; reported, not merged)
- near_duplicate_label_conflicts.csv       (linked pairs with different labels)
- split_group_overlap.csv                  (shared groups between subsets; must be 0)
- split_summary_vs_original.csv            (sizes and malignant ratios vs the original split)
- STAGE17B_PATIENT_LEVEL_SPLIT_REPORT.json

Usage:
    python stage17b_patient_level_split.py --data-root "<folder replacing ...\\ultrasonMeme\\dataSets>"
"""

from pathlib import Path
from datetime import datetime
import argparse
import json
import os

import numpy as np
import pandas as pd
from PIL import Image
from scipy.fft import dctn
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import StratifiedGroupKFold

from stage17b_prepare_from_manifest import remap_path

PROJECT_ROOT = Path(os.environ.get(
    "DUOFUSION_PROJECT_ROOT",
    r"C:\Users\Alper\Desktop\Alper\Makaleler\ultrasonMeme",
))
EXPERIMENTS_ROOT = PROJECT_ROOT / "deneyler"
OUT_ROOT = EXPERIMENTS_ROOT / "stage17b_patient_level_split_outputs"

MANIFEST_NAME = "stage17b_all_manifest.csv"
OUTPUT_MANIFEST_NAME = "stage17b_all_manifest_patient_level.csv"

SPLIT_SEED = 2026
N_FOLDS = 20
FOLD_TO_SPLIT = {**{k: "train" for k in range(0, 14)},
                 **{k: "val" for k in range(14, 17)},
                 **{k: "test" for k in range(17, 20)}}

PHASH_MAX = 10
PHASH_CORR_MIN = 0.75
CORR_MIN = 0.93
CORR_MASK_MIN = 0.88
IOU_MIN = 0.60
PHASH_MASK_MAX = 20
MASK_THRESHOLD = 10


# ------------------------------------------------------------------
# image descriptors
# ------------------------------------------------------------------
def phash_bits(gray):
    a = np.asarray(gray.resize((32, 32), Image.LANCZOS), dtype=np.float64)
    d = dctn(a, norm="ortho")[:8, :8].ravel()
    return d > np.median(d[1:])


def dhash_bits(gray):
    a = np.asarray(gray.resize((9, 8), Image.LANCZOS), dtype=np.float64)
    return (a[:, 1:] > a[:, :-1]).ravel()


def thumb_vector(gray):
    t = np.asarray(gray.resize((32, 32), Image.BILINEAR), dtype=np.float64).ravel()
    t = (t - t.mean()) / (t.std() + 1e-8)
    return t / np.sqrt(t.size)


def mask_vector(mask_path):
    m = Image.open(mask_path).convert("L").resize((64, 64), Image.NEAREST)
    return (np.asarray(m) > MASK_THRESHOLD).ravel()


def describe(df):
    P, D, T, M = [], [], [], []
    for i, r in enumerate(df.itertuples(index=False)):
        g = Image.open(r.image_path).convert("L")
        P.append(phash_bits(g))
        D.append(dhash_bits(g))
        T.append(thumb_vector(g))
        M.append(mask_vector(r.mask_path))
        if (i + 1) % 500 == 0:
            print(f"  descriptors: {i + 1}/{len(df)}")
    return np.array(P), np.array(D), np.array(T), np.array(M)


def near_duplicate_pairs(df, chunk=256):
    P, D, T, M = describe(df)
    Pi, Di, Mi = P.astype(np.int16), D.astype(np.int16), M.astype(np.int32)
    msum = Mi.sum(1)
    n = len(df)
    rows = []
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        hp = (Pi[s:e, None, :] != Pi[None, :, :]).sum(-1)
        hd = (Di[s:e, None, :] != Di[None, :, :]).sum(-1)
        corr = T[s:e] @ T.T
        inter = Mi[s:e] @ Mi.T
        iou = inter / (msum[s:e, None] + msum[None, :] - inter + 1e-9)
        link = ((hp <= PHASH_MAX) & (corr >= PHASH_CORR_MIN)) | (corr >= CORR_MIN) | (
            (corr >= CORR_MASK_MIN) & (iou >= IOU_MIN) & (hp <= PHASH_MASK_MAX))
        ii, jj = np.nonzero(link)
        ii = ii + s
        keep = jj > ii
        for a, b in zip(ii[keep], jj[keep]):
            la, lb = a - s, b
            rule = ("phash" if (hp[la, lb] <= PHASH_MAX and corr[la, lb] >= PHASH_CORR_MIN) else
                    "corr" if corr[la, lb] >= CORR_MIN else "corr+mask")
            rows.append((a, b, int(hp[la, lb]), int(hd[la, lb]),
                         float(corr[la, lb]), float(iou[la, lb]), rule))
    return pd.DataFrame(rows, columns=["i", "j", "phash_dist", "dhash_dist",
                                       "thumb_corr", "mask_iou", "rule"])


# ------------------------------------------------------------------
# group ids
# ------------------------------------------------------------------
def base_group_ids(dev, data_root):
    stem = dev["image_path"].map(lambda p: Path(p).stem)
    gid = pd.Series(index=dev.index, dtype=object)

    bb = dev["dataset"] == "BUS-BRA"
    meta = pd.read_csv(Path(data_root) / "BUSBRA" / "BUSBRA" / "bus_data.csv")
    case_of = dict(zip(meta["ID"], meta["Case"]))
    cases = stem[bb].map(case_of)
    if cases.isna().any():
        raise RuntimeError("Some BUS-BRA images are missing in bus_data.csv")
    prefix = stem[bb].str.extract(r"^bus_(\d{4})-[lrs]$")[0].astype(int)
    if not (prefix.values == cases.astype(int).values).all():
        raise RuntimeError("BUS-BRA Case column does not match the bus_XXXX file prefix")
    gid[bb] = "BUSBRA_" + cases.astype(int).map("{:04d}".format)

    br = dev["dataset"] == "BrEaST"
    code = stem[br].str.extract(r"^(case\d{3})$")[0]
    if code.isna().any():
        raise RuntimeError("Unexpected BrEaST file name")
    gid[br] = "BrEaST_" + code

    bu = dev["dataset"] == "BUSI"
    gid[bu] = "BUSI_img_" + stem[bu].str.replace(r"[ ()]+", "_", regex=True).str.strip("_")
    return gid


def merge_groups(gid, pairs):
    codes, uniq = pd.factorize(gid)
    n = len(uniq)
    a = codes[pairs["i"].values]
    b = codes[pairs["j"].values]
    g = coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n))
    _, comp = connected_components(g, directed=False)
    # name each merged component after its sorted members, prefixed by dataset
    comp_of_row = comp[codes]
    names = {}
    for c in np.unique(comp_of_row):
        members = sorted(set(gid[comp_of_row == c]))
        if len(members) == 1:
            names[c] = members[0]
        else:
            names[c] = "MERGED_" + "+".join(members[:2]) + (f"+{len(members) - 2}more" if len(members) > 2 else "")
    return pd.Series([names[c] for c in comp_of_row], index=gid.index)


# ------------------------------------------------------------------
# split
# ------------------------------------------------------------------
def group_split(dev):
    split = pd.Series(index=dev.index, dtype=object)
    for ds, sub in dev.groupby("dataset"):
        sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SPLIT_SEED)
        for k, (_, te) in enumerate(sgkf.split(sub, sub["binary_label"], sub["group_id"])):
            split.loc[sub.index[te]] = FOLD_TO_SPLIT[k]
    return split


def summary_vs_original(dev):
    rows = []
    for scope, sub in [("ALL", dev)] + list(dev.groupby("dataset")):
        for sp in ["train", "val", "test"]:
            o = sub[sub["original_split"] == sp]
            n = sub[sub["split"] == sp]
            rows.append({
                "scope": scope, "split": sp,
                "n_original": len(o), "n_new": len(n),
                "share_original_pct": 100 * len(o) / len(sub),
                "share_new_pct": 100 * len(n) / len(sub),
                "malignant_original_pct": 100 * o["binary_label"].mean(),
                "malignant_new_pct": 100 * n["binary_label"].mean(),
            })
    s = pd.DataFrame(rows)
    s["share_diff_pp"] = s["share_new_pct"] - s["share_original_pct"]
    s["malignant_diff_pp"] = s["malignant_new_pct"] - s["malignant_original_pct"]
    return s


def overlap_table(df, key):
    sets = {sp: set(df.loc[df["split"] == sp, key]) for sp in ["train", "val", "test"]}
    rows = []
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        rows.append({"key": key, "pair": f"{a}/{b}", "shared": len(sets[a] & sets[b])})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--manifest", default=str(Path(__file__).with_name(MANIFEST_NAME)))
    args = parser.parse_args()

    run_dir = OUT_ROOT / ("run_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    run_dir.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(args.manifest, encoding="utf-8-sig")
    full = raw.copy()
    for col in ["image_path", "mask_path"]:
        full[col] = full[col].apply(lambda p: remap_path(p, args.data_root))
    full["original_split"] = full["split"]

    dev_mask = full["new_protocol_role"] == "development"
    dev = full[dev_mask].copy()
    print(f"Development images: {len(dev)}")

    base = base_group_ids(dev, args.data_root)

    print("Computing near-duplicate links over the development pool ...")
    pairs = near_duplicate_pairs(dev.reset_index(drop=True))
    idx = dev.index.values
    pairs["i"] = idx[pairs["i"].values]
    pairs["j"] = idx[pairs["j"].values]
    same_ds = dev.loc[pairs["i"], "dataset"].values == dev.loc[pairs["j"], "dataset"].values
    cross_pairs = pairs[~same_ds].copy()
    pairs = pairs[same_ds].reset_index(drop=True)

    dev["group_id"] = merge_groups(base, pairs)

    # pair report
    rep = pairs.copy()
    for side, col in [("a", "i"), ("b", "j")]:
        rep[f"dataset_{side}"] = dev.loc[rep[col], "dataset"].values
        rep[f"image_{side}"] = dev.loc[rep[col], "image_path"].map(lambda p: Path(p).name).values
        rep[f"label_{side}"] = dev.loc[rep[col], "class_label"].values
        rep[f"original_split_{side}"] = dev.loc[rep[col], "original_split"].values
        rep[f"base_group_{side}"] = base.loc[rep[col]].values
    rep["same_base_group"] = rep["base_group_a"] == rep["base_group_b"]
    rep["label_conflict"] = rep["label_a"] != rep["label_b"]
    rep["group_id"] = dev.loc[rep["i"], "group_id"].values
    rep = rep.drop(columns=["i", "j"])
    cx = cross_pairs.copy()
    for side, col in [("a", "i"), ("b", "j")]:
        cx[f"dataset_{side}"] = dev.loc[cx[col], "dataset"].values
        cx[f"image_{side}"] = dev.loc[cx[col], "image_path"].map(lambda p: Path(p).name).values
        cx[f"label_{side}"] = dev.loc[cx[col], "class_label"].values
    cx.drop(columns=["i", "j"]).to_csv(run_dir / "cross_dataset_candidates.csv", index=False, encoding="utf-8-sig")
    rep.to_csv(run_dir / "near_duplicate_pairs.csv", index=False, encoding="utf-8-sig")
    conflicts = rep[rep["label_conflict"]]
    conflicts.to_csv(run_dir / "near_duplicate_label_conflicts.csv", index=False, encoding="utf-8-sig")

    dev["split"] = group_split(dev)

    # overlap checks
    ov = overlap_table(dev, "group_id")
    bb = dev[dev["dataset"] == "BUS-BRA"].copy()
    bb["patient"] = bb["image_path"].map(lambda p: Path(p).stem[:8])
    ov += [dict(r, key="BUS-BRA patient (bus_XXXX)") for r in overlap_table(bb, "patient")]
    br = dev[dev["dataset"] == "BrEaST"]
    ov += [dict(r, key="BrEaST case") for r in overlap_table(br, "group_id")]
    linked = set(rep["image_a"]) | set(rep["image_b"])
    ov_df = pd.DataFrame(ov)
    ov_df.to_csv(run_dir / "split_group_overlap.csv", index=False, encoding="utf-8-sig")

    # pair-level leakage check: no linked pair may cross subsets
    split_of = dev["split"]
    cross = int((split_of.loc[pairs["i"]].values != split_of.loc[pairs["j"]].values).sum())

    summ = summary_vs_original(dev)
    summ.to_csv(run_dir / "split_summary_vs_original.csv", index=False, encoding="utf-8-sig")

    full.loc[dev.index, "split"] = dev["split"]
    full.loc[dev.index, "group_id"] = dev["group_id"]
    full.loc[~dev_mask, "group_id"] = "UDIAT_" + full.loc[~dev_mask, "image_path"].map(lambda p: Path(p).stem)
    out = raw.copy()
    out["split"] = full["split"]
    out["group_id"] = full["group_id"]
    out["original_split"] = full["original_split"]
    if not out.loc[~dev_mask].drop(columns=["group_id", "original_split"]).equals(raw.loc[~dev_mask]):
        raise RuntimeError("UDIAT rows changed")
    out.to_csv(run_dir / OUTPUT_MANIFEST_NAME, index=False, encoding="utf-8-sig")

    sizes = dev.groupby("group_id").size()
    report = {
        "stage": "stage17b_patient_level_split",
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source_manifest": args.manifest,
        "split_level": "patient/group",
        "split_seed": SPLIT_SEED,
        "n_folds": N_FOLDS,
        "fold_to_split": "0-13 train, 14-16 val, 17-19 test (per dataset, StratifiedGroupKFold on binary_label)",
        "near_duplicate_rule": {
            "phash_max": PHASH_MAX, "phash_corr_min": PHASH_CORR_MIN, "corr_min": CORR_MIN,
            "corr_mask_min": CORR_MASK_MIN, "iou_min": IOU_MIN, "phash_mask_max": PHASH_MASK_MAX,
        },
        "n_development_images": int(len(dev)),
        "n_groups": int(sizes.size),
        "n_groups_by_dataset": dev.groupby("dataset")["group_id"].nunique().to_dict(),
        "max_group_size": int(sizes.max()),
        "n_linked_pairs": int(len(rep)),
        "n_cross_dataset_candidates_not_merged": int(len(cross_pairs)),
        "n_linked_pairs_by_dataset_pair": rep.groupby(["dataset_a", "dataset_b"]).size().rename(lambda x: x).to_dict()
        if len(rep) else {},
        "n_linked_pairs_new_beyond_base_groups": int((~rep["same_base_group"]).sum()),
        "n_images_in_linked_pairs": len(linked),
        "n_label_conflict_pairs": int(len(conflicts)),
        "label_conflict_images": sorted(set(conflicts["image_a"]) | set(conflicts["image_b"])),
        "linked_pairs_crossing_subsets": cross,
        "shared_groups_between_subsets": ov_df.to_dict(orient="records"),
        "max_abs_share_diff_pp": float(summ["share_diff_pp"].abs().max()),
        "max_abs_malignant_diff_pp": float(summ["malignant_diff_pp"].abs().max()),
        "udiat_rows_unchanged": True,
    }
    report["n_linked_pairs_by_dataset_pair"] = {f"{k[0]}|{k[1]}": int(v) for k, v in
                                               rep.groupby(["dataset_a", "dataset_b"]).size().items()}
    with open(run_dir / "STAGE17B_PATIENT_LEVEL_SPLIT_REPORT.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(summ.round(2).to_string(index=False))
    print(ov_df.to_string(index=False))
    print(f"Linked pairs crossing subsets: {cross}")
    print(f"Label-conflict pairs: {len(conflicts)}")
    print(f"\nOutputs: {run_dir}")
    if cross or ov_df["shared"].sum():
        raise SystemExit("LEAKAGE CHECK FAILED: groups shared between subsets")


if __name__ == "__main__":
    main()
