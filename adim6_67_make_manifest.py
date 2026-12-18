# -*- coding: utf-8 -*-
"""
Step 6.7 (optional sensitivity analysis) - development manifest without the label-conflict images.

Removes the 20 images of near-duplicate pairs with conflicting labels (BUSI 18, BUS-BRA 2; Stage 17B report) from the TRAIN and VALIDATION
splits. The internal test set contains none of them (checked). Nothing else changes.
"""
from pathlib import Path
import json
import os
import sys

import pandas as pd

PROJECT_ROOT = Path(os.environ.get("DUOFUSION_PROJECT_ROOT", r"C:\Users\Alper\Desktop\Alper\Makaleler\ultrasonMeme_v3"))
EXP = PROJECT_ROOT / "deneyler"
V2_17B = Path(r"C:\Users\Alper\Desktop\Alper\Makaleler\ultrasonMeme_v2\deneyler\stage17b_patient_level_split_outputs")


def main():
    b = sorted(V2_17B.glob("run_*"))[-1]
    conf = pd.read_csv(b / "near_duplicate_label_conflicts.csv", encoding="utf-8-sig")
    pairs = {(r["dataset_a"], r["image_a"]) for _, r in conf.iterrows()} | {(r["dataset_b"], r["image_b"]) for _, r in conf.iterrows()}
    assert len(pairs) == 20, len(pairs)
    crops = Path((EXP / "LATEST_STAGE5A_CROPS.txt").read_text(encoding="utf-8").strip())
    dev = pd.read_csv(crops / "manifests" / "development_manifest_v3.csv", encoding="utf-8-sig")
    key = list(zip(dev["dataset"], dev["image_path"].map(lambda p: Path(str(p)).name)))
    mask = pd.Series([k in pairs for k in key], index=dev.index)
    assert mask.sum() == 20, f"expected 20 conflict rows in the development manifest, found {int(mask.sum())}"
    assert not (mask & (dev["split"] == "test")).any(), "a conflict image is in the internal test set"
    out = EXP / "adim6_67_data"
    out.mkdir(parents=True, exist_ok=True)
    keep = dev[~mask].copy()
    keep.to_csv(out / "development_manifest_v3_noconflict.csv", index=False, encoding="utf-8-sig")
    info = {"removed": int(mask.sum()), "removed_by_split": dev[mask]["split"].value_counts().to_dict(),
            "removed_by_dataset": dev[mask]["dataset"].value_counts().to_dict(),
            "remaining_by_split": keep["split"].value_counts().to_dict(), "source_17b": str(b), "source_crops": str(crops)}
    (out / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
