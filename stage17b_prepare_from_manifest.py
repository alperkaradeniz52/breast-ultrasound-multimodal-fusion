# -*- coding: utf-8 -*-
"""
DuoFusion-BUS
Stage 17B - Rebuild the locked data-split inputs from the released manifest

The original Stage 17B script built the image-level development split and the
locked UDIAT external manifest on the author's workstation. This helper
recreates the same Stage 17B outputs from `stage17b_all_manifest.csv`, so that
Stage 17C-17H can be run on another machine with exactly the same split.

What it does:
1. Reads stage17b_all_manifest.csv (2,774 development + 163 UDIAT rows).
2. Replaces the original dataset root in image_path / mask_path with a local
   dataset root (--data-root).
3. Writes the development and locked-external manifests and the
   STAGE17B_PROTOCOL_LOCK.json file expected by Stage 17C and Stage 17D.

Usage:
    set DUOFUSION_PROJECT_ROOT=D:\\work\\duofusion          (Windows)
    export DUOFUSION_PROJECT_ROOT=/home/user/duofusion       (Linux/macOS)

    python stage17b_prepare_from_manifest.py --data-root "D:\\data\\breast_us"

The data root must contain the four datasets in the same sub-folder layout as
the original paths, i.e. the part of each path after "...\\ultrasonMeme\\dataSets\\".
Use --check to verify that every image and mask file exists.
For the patient-level re-split use
    --manifest stage17b_all_manifest_patient_level.csv --split-level patient
"""

from pathlib import Path, PureWindowsPath
from datetime import datetime
import argparse
import json
import os

import pandas as pd


ORIGINAL_DATA_ROOT = r"C:\Users\Alper\Desktop\Alper\Makaleler\ultrasonMeme\dataSets"

PROJECT_ROOT = Path(os.environ.get(
    "DUOFUSION_PROJECT_ROOT",
    r"C:\Users\Alper\Desktop\Alper\Makaleler\ultrasonMeme",
))
EXPERIMENTS_ROOT = PROJECT_ROOT / "deneyler"
STAGE17B_ROOT = EXPERIMENTS_ROOT / "stage17b_new_protocol_manifest_outputs"
LATEST_STAGE17B_TXT = EXPERIMENTS_ROOT / "LATEST_STAGE17B_NEW_PROTOCOL_MANIFEST.txt"

MANIFEST_NAME = "stage17b_all_manifest.csv"


def remap_path(original, data_root):
    """Map an original Windows dataset path to the local data root."""
    if not isinstance(original, str) or not original.strip():
        return original

    original_parts = PureWindowsPath(original).parts
    root_parts = PureWindowsPath(ORIGINAL_DATA_ROOT).parts
    lowered = [p.lower() for p in original_parts[: len(root_parts)]]

    if lowered != [p.lower() for p in root_parts]:
        return original

    relative = original_parts[len(root_parts):]
    return str(Path(data_root).joinpath(*relative))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", required=True, help="Local folder that replaces ...\\ultrasonMeme\\dataSets")
    parser.add_argument("--manifest", default=str(Path(__file__).with_name(MANIFEST_NAME)))
    parser.add_argument("--check", action="store_true", help="Check that all image and mask files exist")
    parser.add_argument("--split-level", default="image", choices=["image", "patient"],
                        help="Recorded in STAGE17B_PROTOCOL_LOCK.json: 'image' for the released split, "
                             "'patient' for stage17b_all_manifest_patient_level.csv")
    args = parser.parse_args()

    df = pd.read_csv(args.manifest, encoding="utf-8-sig")

    for col in ["image_path", "mask_path"]:
        df[col] = df[col].apply(lambda p: remap_path(p, args.data_root))

    dev_df = df[df["new_protocol_role"] == "development"].reset_index(drop=True)
    ext_df = df[df["new_protocol_role"] == "locked_external"].reset_index(drop=True)

    if set(ext_df["dataset"].unique()) != {"UDIAT"}:
        raise RuntimeError("The locked external manifest must contain UDIAT only.")

    if "UDIAT" in set(dev_df["dataset"].unique()):
        raise RuntimeError("UDIAT must not appear in the development manifest.")

    print(f"Development rows     : {len(dev_df)}")
    print(dev_df.groupby(["dataset", "split"]).size().to_string())
    print(f"Locked external rows : {len(ext_df)}")

    if args.check:
        missing = []
        for col in ["image_path", "mask_path"]:
            for p in df[col].dropna().astype(str):
                if p and not Path(p).exists():
                    missing.append(p)
        if missing:
            print(f"[WARN] {len(missing)} files were not found. First ones:")
            for p in missing[:10]:
                print("   ", p)
        else:
            print("[OK] All image and mask files were found.")

    run_dir = STAGE17B_ROOT / ("run_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    run_dir.mkdir(parents=True, exist_ok=True)

    dev_path = run_dir / "stage17b_development_manifest.csv"
    ext_path = run_dir / "stage17b_locked_external_udiat_manifest.csv"
    dev_df.to_csv(dev_path, index=False, encoding="utf-8-sig")
    ext_df.to_csv(ext_path, index=False, encoding="utf-8-sig")

    lock = {
        "stage": "stage17b_new_protocol_manifest",
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source": f"rebuilt from {Path(args.manifest).name}",
        "development_datasets": ["BUSI", "BUS-BRA", "BrEaST"],
        "locked_external_dataset": ["UDIAT"],
        "split_level": args.split_level,
        "external_used_for_training": False,
        "external_used_for_model_selection": False,
        "external_used_for_threshold_selection": False,
        "new_development_manifest": str(dev_path),
        "new_locked_external_manifest": str(ext_path),
    }

    with open(run_dir / "STAGE17B_PROTOCOL_LOCK.json", "w", encoding="utf-8") as f:
        json.dump(lock, f, indent=2, ensure_ascii=False)

    LATEST_STAGE17B_TXT.parent.mkdir(parents=True, exist_ok=True)
    LATEST_STAGE17B_TXT.write_text(str(run_dir), encoding="utf-8")

    print(f"\nStage 17B outputs written to: {run_dir}")


if __name__ == "__main__":
    main()
