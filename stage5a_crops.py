# -*- coding: utf-8 -*-
"""
DuoFusion-BUS
Stage 5A-2 - context crops (delta = 0.60) and BUS-UCLM views. Deterministic preprocessing only.

- development pool and UDIAT: whole_224 and roi_224 come from the v2 Stage 17C run (read only);
  this stage adds ctx_224 (same square / clip / pad / 224 rules, margin 0.60).
- BUS-UCLM: whole_224, roi_224 (margin 0.20) and ctx_224 (margin 0.60), built with the Stage 17C functions.
- Parity check: roi crops regenerated here (margin 0.20) must be pixel-identical to the stored 17C crops
  (all UDIAT, a fixed sample of development images).
No model, no prediction, no metric.
"""

from pathlib import Path
from datetime import datetime
import json
import os
import sys

import numpy as np
import pandas as pd
from PIL import Image

import stage17c_roi_crop_qc as c17

PROJECT_ROOT = Path(os.environ.get("DUOFUSION_PROJECT_ROOT", r"C:\Users\Alper\Desktop\Alper\Makaleler\ultrasonMeme_v3"))
EXP = PROJECT_ROOT / "deneyler"
OUT_ROOT = EXP / "stage5a_crops_outputs"
LATEST = EXP / "LATEST_STAGE5A_CROPS.txt"
V2_17C = Path(os.environ.get(
    "DUOFUSION_V2_17C", r"C:\Users\Alper\Desktop\Alper\Makaleler\ultrasonMeme_v2\deneyler\stage17c_roi_crop_qc_outputs\run_20261214_220639"))
UCLM_MANIFEST_RUN = Path((EXP / "LATEST_STAGE5A_BUS_UCLM_MANIFEST.txt").read_text(encoding="utf-8").strip())

CTX_MARGIN = 0.60
ROI_MARGIN = 0.20
SIZE = 224


def crop_view(img, mask_arr, margin):
    w, h = img.size
    bbox, n_pos = c17.get_mask_bbox(mask_arr, threshold=c17.MASK_THRESHOLD, min_pixels=c17.EMPTY_MASK_MIN_PIXELS)
    if bbox is None:
        return c17.resize_square_with_padding(img, size=SIZE), "empty_mask_whole_fallback"
    eb = c17.expand_bbox(bbox, w, h, margin_ratio=margin, make_square=c17.MAKE_SQUARE_CROP)
    return c17.resize_square_with_padding(c17.crop_by_bbox(img, eb), size=SIZE), "mask_roi"


def stem(row, idx):
    return f"{idx:05d}_{Path(str(row['image_path'])).stem}".replace(" ", "_").replace("(", "").replace(")", "")


def add_ctx(df, out_dir, tag):
    paths, status = [], []
    d = out_dir / "ctx" / tag
    d.mkdir(parents=True, exist_ok=True)
    for i, (_, r) in enumerate(df.iterrows()):
        p = d / f"{stem(r, i)}_ctx224.png"
        img = c17.load_image_rgb(r["image_path"])
        mask = c17.load_mask_array(r["mask_path"], target_size=img.size)
        out, st = crop_view(img, mask, CTX_MARGIN)
        out.save(p)
        paths.append(str(p))
        status.append(st)
        if (i + 1) % 500 == 0:
            print(f"  {tag}: {i + 1}/{len(df)}", flush=True)
    df = df.copy()
    df["ctx_224_path"] = paths
    df["ctx_status"] = status
    return df


def parity(df, n_sample, seed=7):
    sub = df if len(df) <= n_sample else df.sample(n=n_sample, random_state=seed)
    bad = 0
    for _, r in sub.iterrows():
        img = c17.load_image_rgb(r["image_path"])
        mask = c17.load_mask_array(r["mask_path"], target_size=img.size)
        new, _ = crop_view(img, mask, ROI_MARGIN)
        old = Image.open(r["roi_224_path"]).convert("RGB")
        if not np.array_equal(np.asarray(new), np.asarray(old)):
            bad += 1
        whole_new = c17.resize_square_with_padding(img, size=SIZE)
        if not np.array_equal(np.asarray(whole_new), np.asarray(Image.open(r["whole_224_path"]).convert("RGB"))):
            bad += 1
    return int(len(sub)), int(bad)


def main():
    run_dir = OUT_ROOT / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    (run_dir / "manifests").mkdir(parents=True, exist_ok=False)

    dev = pd.read_csv(V2_17C / "manifests" / "stage17c_development_roi_manifest.csv", encoding="utf-8-sig")
    ud = pd.read_csv(V2_17C / "manifests" / "stage17c_locked_external_udiat_roi_manifest.csv", encoding="utf-8-sig")
    uc = pd.read_csv(UCLM_MANIFEST_RUN / "bus_uclm_lesion_manifest.csv", encoding="utf-8-sig")
    print(f"dev {len(dev)}, udiat {len(ud)}, uclm {len(uc)}", flush=True)

    # BUS-UCLM whole / roi / ctx
    wd, rd_ = run_dir / "uclm_whole", run_dir / "uclm_roi"
    wd.mkdir(); rd_.mkdir()
    wp, rp, st = [], [], []
    for i, (_, r) in enumerate(uc.iterrows()):
        img = c17.load_image_rgb(r["image_path"])
        mask = c17.load_mask_array(r["mask_path"], target_size=img.size)
        w = c17.resize_square_with_padding(img, size=SIZE)
        ro, s = crop_view(img, mask, ROI_MARGIN)
        p1, p2 = wd / f"{stem(r, i)}_whole224.png", rd_ / f"{stem(r, i)}_roi224.png"
        w.save(p1); ro.save(p2)
        wp.append(str(p1)); rp.append(str(p2)); st.append(s)
    uc["whole_224_path"], uc["roi_224_path"], uc["roi_status"] = wp, rp, st
    uc = add_ctx(uc, run_dir, "bus_uclm")
    ud = add_ctx(ud, run_dir, "udiat")
    dev = add_ctx(dev, run_dir, "development")

    # parity of the re-implemented roi/whole crops against the stored 17C crops
    n_ud, bad_ud = parity(ud, 10 ** 9)
    n_dev, bad_dev = parity(dev, 300)
    print(f"[PARITY] UDIAT {n_ud} images, mismatches {bad_ud}; development sample {n_dev}, mismatches {bad_dev}", flush=True)
    if bad_ud or bad_dev:
        raise RuntimeError("Regenerated roi/whole crops differ from the stored 17C crops")

    dev.to_csv(run_dir / "manifests" / "development_manifest_v3.csv", index=False, encoding="utf-8-sig")
    ud.to_csv(run_dir / "manifests" / "udiat_manifest_v3.csv", index=False, encoding="utf-8-sig")
    uc.to_csv(run_dir / "manifests" / "bus_uclm_manifest_v3.csv", index=False, encoding="utf-8-sig")
    report = {"created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "ctx_margin": CTX_MARGIN, "roi_margin": ROI_MARGIN,
              "n_development": len(dev), "n_udiat": len(ud), "n_bus_uclm": len(uc),
              "ctx_fallback_counts": {"development": int((dev["ctx_status"] != "mask_roi").sum()),
                                      "udiat": int((ud["ctx_status"] != "mask_roi").sum()),
                                      "bus_uclm": int((uc["ctx_status"] != "mask_roi").sum())},
              "parity": {"udiat_checked": n_ud, "udiat_mismatch": bad_ud, "dev_checked": n_dev, "dev_mismatch": bad_dev},
              "source_17c_run": str(V2_17C), "bus_uclm_manifest_run": str(UCLM_MANIFEST_RUN),
              "model_or_prediction_used": False}
    (run_dir / "STAGE5A_CROPS_REPORT.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    LATEST.write_text(str(run_dir), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"[DONE] {run_dir}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
