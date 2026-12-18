# -*- coding: utf-8 -*-
"""
DuoFusion-BUS
Stage 5A - BUS-UCLM manifest (primary locked external test for the Step 5 model)

No model, no prediction, no metric. Reads the colour-coded masks only.

Rules (written in ADIM5_ON_KAYIT.md before this script was run):
- masks are RGB with black background, green = benign lesion, red = malignant lesion
- patient code = file name prefix before "_"
- lesion pixels = green + red pixels; 0 -> normal image, excluded;
  0 < n < 20 -> ambiguous, excluded and listed
- label: any red lesion pixel (>= 20) -> malignant, else green (>= 20) -> benign;
  images containing both colours (if any) -> malignant and listed

Also compares every BUS-UCLM lesion image with the development pool and UDIAT with the
Stage 17B near-duplicate rule (report only).

Outputs: <project-root>/deneyler/stage5a_bus_uclm_manifest_outputs/run_<ts>/
"""

from pathlib import Path
from datetime import datetime
import json
import os
import sys

import numpy as np
import pandas as pd
from PIL import Image

import stage17b_patient_level_split as sp

PROJECT_ROOT = Path(os.environ.get("DUOFUSION_PROJECT_ROOT", r"C:\Users\Alper\Desktop\Alper\Makaleler\ultrasonMeme_v3"))
EXP = PROJECT_ROOT / "deneyler"
OUT_ROOT = EXP / "stage5a_bus_uclm_manifest_outputs"
LATEST = EXP / "LATEST_STAGE5A_BUS_UCLM_MANIFEST.txt"

DATA_ROOT = Path(os.environ.get("DUOFUSION_DATA_ROOT", r"C:\Users\Alper\Desktop\Alper\Makaleler\ultrasonMeme\dataSets"))
UCLM = DATA_ROOT / "BUS-UCLM Breast ultrasound lesion segmentation dataset" / "BUS-UCLM Breast ultrasound lesion segmentation dataset" / "BUS-UCLM"
V2_MANIFEST = Path(os.environ.get(
    "DUOFUSION_V2_MANIFEST",
    r"C:\Users\Alper\Desktop\Alper\Makaleler\ultrasonMeme_v2\repo\stage17b_all_manifest_patient_level.csv"))
MIN_PIXELS = 20


def main():
    run_dir = OUT_ROOT / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=False)

    # ---------------------------------------------------------------- all images
    rows = []
    for mp in sorted((UCLM / "masks").glob("*.png")):
        ip = UCLM / "images" / mp.name
        a = np.asarray(Image.open(mp).convert("RGB")).astype(np.int64)
        green = int(((a[..., 0] == 0) & (a[..., 1] == 255) & (a[..., 2] == 0)).sum())
        red = int(((a[..., 0] == 255) & (a[..., 1] == 0) & (a[..., 2] == 0)).sum())
        other = int(a.shape[0] * a.shape[1] - green - red - ((a == 0).all(-1)).sum())
        n = green + red
        if n == 0:
            status, label = "normal_excluded", ""
        elif n < MIN_PIXELS:
            status, label = "ambiguous_small_excluded", ""
        elif red >= MIN_PIXELS:
            status, label = ("mixed_colours_malignant" if green >= MIN_PIXELS else "lesion"), "malignant"
        elif green >= MIN_PIXELS:
            status, label = "lesion", "benign"
        else:
            status, label = "ambiguous_small_excluded", ""
        rows.append({"image_name": mp.name, "patient_id": mp.stem.split("_")[0], "image_path": str(ip),
                     "mask_path": str(mp), "image_exists": ip.exists(), "green_pixels": green, "red_pixels": red,
                     "other_colour_pixels": other, "status": status, "class_label": label,
                     "width": a.shape[1], "height": a.shape[0]})
    allimg = pd.DataFrame(rows)
    allimg.to_csv(run_dir / "bus_uclm_all_images_audit.csv", index=False, encoding="utf-8-sig")

    les = allimg[allimg["class_label"].isin(["benign", "malignant"])].copy()
    les["dataset"] = "BUS-UCLM"
    les["split"] = "final_external_primary"
    les["new_protocol_role"] = "locked_external_primary"
    les["binary_label"] = (les["class_label"] == "malignant").astype(int)
    les["group_id"] = "UCLM_" + les["patient_id"]
    cols = ["dataset", "split", "new_protocol_role", "class_label", "binary_label", "image_path", "mask_path",
            "patient_id", "group_id", "image_name", "green_pixels", "red_pixels", "width", "height"]
    les = les[cols].reset_index(drop=True)
    les.to_csv(run_dir / "bus_uclm_lesion_manifest.csv", index=False, encoding="utf-8-sig")

    per_patient = les.groupby("patient_id").agg(n_images=("image_name", "size"), n_malignant=("binary_label", "sum")).reset_index()
    per_patient["n_benign"] = per_patient["n_images"] - per_patient["n_malignant"]
    per_patient["patient_class"] = np.where(per_patient["n_malignant"] > 0,
                                            np.where(per_patient["n_benign"] > 0, "both", "malignant"), "benign")
    per_patient.to_csv(run_dir / "bus_uclm_per_patient.csv", index=False, encoding="utf-8-sig")

    # ---------------------------------------------------------------- cross-check
    ref = pd.read_csv(V2_MANIFEST, encoding="utf-8-sig")
    ref = ref[["dataset", "image_path", "mask_path"]].copy()
    ref = ref[ref["image_path"].map(lambda p: Path(p).exists()) & ref["mask_path"].map(lambda p: Path(p).exists())]
    cand = les[["dataset", "image_path", "mask_path"]].copy()
    both = pd.concat([cand, ref], ignore_index=True)
    print(f"[CROSSCHECK] {len(cand)} BUS-UCLM lesion images vs {len(ref)} reference images", flush=True)
    P, D, T, M = sp.describe(both)
    n_c = len(cand)
    Pi, Di, Mi = P.astype(np.int16), D.astype(np.int16), M.astype(np.int32)
    msum = Mi.sum(1)
    hits = []
    for s in range(0, n_c, 64):
        e = min(n_c, s + 64)
        hp = (Pi[s:e, None, :] != Pi[None, n_c:, :]).sum(-1)
        corr = T[s:e] @ T[n_c:].T
        inter = Mi[s:e] @ Mi[n_c:].T
        iou = inter / (msum[s:e, None] + msum[None, n_c:] - inter + 1e-9)
        link = ((hp <= sp.PHASH_MAX) & (corr >= sp.PHASH_CORR_MIN)) | (corr >= sp.CORR_MIN) | (
            (corr >= sp.CORR_MASK_MIN) & (iou >= sp.IOU_MIN) & (hp <= sp.PHASH_MASK_MAX))
        for a, b in zip(*np.nonzero(link)):
            hits.append({"uclm_image": Path(cand.iloc[s + a]["image_path"]).name,
                         "ref_dataset": ref.iloc[b]["dataset"], "ref_image": Path(ref.iloc[b]["image_path"]).name,
                         "phash_dist": int(hp[a, b]), "thumb_corr": float(corr[a, b]), "mask_iou": float(iou[a, b])})
    hits_df = pd.DataFrame(hits, columns=["uclm_image", "ref_dataset", "ref_image", "phash_dist", "thumb_corr", "mask_iou"])
    hits_df.to_csv(run_dir / "bus_uclm_vs_development_and_udiat_near_duplicates.csv", index=False, encoding="utf-8-sig")

    # ---------------------------------------------------------------- report
    status_counts = allimg["status"].value_counts().to_dict()
    report = {
        "stage": "stage5a_bus_uclm_manifest", "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "n_images_total": int(len(allimg)), "status_counts": {k: int(v) for k, v in status_counts.items()},
        "n_lesion_images": int(len(les)), "class_counts": {k: int(v) for k, v in les["class_label"].value_counts().items()},
        "n_patients_all": int(allimg["patient_id"].nunique()), "n_patients_with_lesion_images": int(les["patient_id"].nunique()),
        "patient_class_counts": {k: int(v) for k, v in per_patient["patient_class"].value_counts().items()},
        "images_per_patient": {"min": int(per_patient["n_images"].min()), "median": float(per_patient["n_images"].median()),
                               "max": int(per_patient["n_images"].max())},
        "mixed_colour_images": allimg[allimg["status"] == "mixed_colours_malignant"]["image_name"].tolist(),
        "ambiguous_small_images": allimg[allimg["status"] == "ambiguous_small_excluded"]["image_name"].tolist(),
        "images_with_other_colours": int((allimg["other_colour_pixels"] > 0).sum()),
        "near_duplicate_hits_vs_development_and_udiat": int(len(hits_df)),
        "near_duplicate_rule": {"phash_max": sp.PHASH_MAX, "phash_corr_min": sp.PHASH_CORR_MIN, "corr_min": sp.CORR_MIN,
                                "corr_mask_min": sp.CORR_MASK_MIN, "iou_min": sp.IOU_MIN, "phash_mask_max": sp.PHASH_MASK_MAX},
        "model_or_prediction_used": False,
    }
    (run_dir / "STAGE5A_BUS_UCLM_REPORT.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    LATEST.write_text(str(run_dir), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"[DONE] {run_dir}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
