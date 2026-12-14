# -*- coding: utf-8 -*-
"""
DuoFusion-BUS
Stage 17C - ROI Crop Generation and Quality Control

Amaç:
- Stage 17B yeni protokol manifestlerini okur.
- Development: BUSI + BUS-BRA + BrEaST
- Locked external: UDIAT
- Her örnek için:
    1) whole image 224x224 üretir
    2) mask varsa ROI crop 224x224 üretir
    3) mask yoksa ROI için whole-image fallback kullanır
- Bu aşama model eğitmez.
- UDIAT model seçimi, hiperparametre veya threshold seçimi için kullanılmaz.
- Elektrik kesilirse kaldığı yerden devam eder.

Çıktılar:
- stage17c_development_roi_manifest.csv
- stage17c_locked_external_udiat_roi_manifest.csv
- stage17c_all_roi_manifest.csv
- STAGE17C_ROI_QC_REPORT.json
- QC örnek görselleri

Çalıştırma:
C:\\Users\\Alper\\anaconda3\\envs\\gleamdr\\python.exe ".\\deneyler\\stage17c_roi_crop_qc.py"
"""

from pathlib import Path
import os
from datetime import datetime
import json
import traceback
import warnings
import math
import random

import numpy as np
import pandas as pd
from PIL import Image, ImageOps, ImageDraw, ImageFont

warnings.filterwarnings("ignore")


# ============================================================
# 1. PATH / AYARLAR
# ============================================================

# Set the DUOFUSION_PROJECT_ROOT environment variable to run the pipeline on another machine.
PROJECT_ROOT = Path(os.environ.get("DUOFUSION_PROJECT_ROOT", r"C:\Users\Alper\Desktop\Alper\Makaleler\ultrasonMeme"))
EXPERIMENTS_ROOT = PROJECT_ROOT / "deneyler"

STAGE17B_ROOT = EXPERIMENTS_ROOT / "stage17b_new_protocol_manifest_outputs"
LATEST_STAGE17B_TXT = EXPERIMENTS_ROOT / "LATEST_STAGE17B_NEW_PROTOCOL_MANIFEST.txt"

OUT_ROOT = EXPERIMENTS_ROOT / "stage17c_roi_crop_qc_outputs"
LATEST_STAGE17C_TXT = EXPERIMENTS_ROOT / "LATEST_STAGE17C_ROI_CROP_QC.txt"

# Elektrik kesintisi için False bırakıyoruz.
# Daha önce yarım kalan run varsa devam eder.
START_NEW_RUN = False

RANDOM_SEED = 42

OUTPUT_SIZE = 224
ROI_MARGIN_RATIO = 0.20
MAKE_SQUARE_CROP = True

MASK_THRESHOLD = 10
EMPTY_MASK_MIN_PIXELS = 20

SAVE_FORMAT = "PNG"

QC_SAMPLES_PER_GROUP = 4
QC_MAX_IMAGES = 80


# ============================================================
# 2. GENEL FONKSİYONLAR
# ============================================================

def header(text):
    print("\n" + "=" * 100)
    print(text)
    print("=" * 100, flush=True)


def ensure_dirs(*dirs):
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)


def now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def write_json(path: Path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def read_json(path: Path, default=None):
    p = Path(path)
    if p.exists():
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    return default


def init_run_dir():
    ensure_dirs(OUT_ROOT)

    if (not START_NEW_RUN) and LATEST_STAGE17C_TXT.exists():
        old = Path(LATEST_STAGE17C_TXT.read_text(encoding="utf-8").strip())
        if old.exists():
            print(f"[RESUME] Mevcut Stage 17C run kullanılacak: {old}")
            return old

    run_dir = OUT_ROOT / ("run_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    ensure_dirs(run_dir)

    LATEST_STAGE17C_TXT.write_text(str(run_dir), encoding="utf-8")

    print(f"[NEW RUN] Yeni Stage 17C run oluşturuldu: {run_dir}")

    return run_dir


def find_latest_stage17b_run():
    if LATEST_STAGE17B_TXT.exists():
        p = Path(LATEST_STAGE17B_TXT.read_text(encoding="utf-8").strip())
        if p.exists():
            return p

    runs = sorted([p for p in STAGE17B_ROOT.glob("run_*") if p.is_dir()])

    if not runs:
        raise FileNotFoundError("Stage 17B run bulunamadı.")

    return runs[-1]


def safe_int(x, default=0):
    try:
        return int(x)
    except Exception:
        return default


def path_exists(x):
    if pd.isna(x):
        return False
    s = str(x).strip()
    if s == "":
        return False
    return Path(s).exists()


def clean_name(x):
    s = str(x).strip().replace("\\", "_").replace("/", "_").replace(":", "")
    s = "".join(c if c.isalnum() or c in ["_", "-", "."] else "_" for c in s)
    return s


def make_output_stem(row, idx):
    dataset = clean_name(row.get("dataset", "dataset"))
    split = clean_name(row.get("split", "split"))
    label = clean_name(row.get("class_label", "class"))
    src = Path(str(row.get("image_path", f"image_{idx}"))).stem
    src = clean_name(src)

    return f"{idx:06d}_{dataset}_{split}_{label}_{src}"


# ============================================================
# 3. IMAGE / MASK OKUMA
# ============================================================

def load_image_rgb(path):
    img = Image.open(path)
    img = ImageOps.exif_transpose(img)
    img = img.convert("RGB")
    return img


def load_mask_array(path, target_size=None):
    mask = Image.open(path)
    mask = ImageOps.exif_transpose(mask)
    mask = mask.convert("L")

    if target_size is not None and mask.size != target_size:
        mask = mask.resize(target_size, Image.NEAREST)

    arr = np.array(mask)

    return arr


def resize_square_with_padding(img, size=224, fill=0):
    """
    Aspect ratio bozulmadan kareye pad eder.
    """
    img = img.convert("RGB")

    w, h = img.size

    if w == 0 or h == 0:
        raise ValueError("Invalid image size.")

    scale = size / max(w, h)
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))

    img_resized = img.resize((nw, nh), Image.BILINEAR)

    canvas = Image.new("RGB", (size, size), (fill, fill, fill))
    left = (size - nw) // 2
    top = (size - nh) // 2
    canvas.paste(img_resized, (left, top))

    return canvas


def get_mask_bbox(mask_arr, threshold=10, min_pixels=20):
    """
    Mask > threshold alanından bbox çıkarır.
    Return:
        bbox = (x1, y1, x2, y2)
        n_pixels
    x2/y2 exclusive değildir, crop için +1 ile kullanılacak.
    """

    if mask_arr is None:
        return None, 0

    binary = mask_arr > threshold
    ys, xs = np.where(binary)

    n_pixels = int(len(xs))

    if n_pixels < min_pixels:
        return None, n_pixels

    x1 = int(xs.min())
    x2 = int(xs.max())
    y1 = int(ys.min())
    y2 = int(ys.max())

    return (x1, y1, x2, y2), n_pixels


def expand_bbox(bbox, image_w, image_h, margin_ratio=0.20, make_square=True):
    x1, y1, x2, y2 = bbox

    bw = max(1, x2 - x1 + 1)
    bh = max(1, y2 - y1 + 1)

    mx = int(round(bw * margin_ratio))
    my = int(round(bh * margin_ratio))

    x1 = x1 - mx
    x2 = x2 + mx
    y1 = y1 - my
    y2 = y2 + my

    if make_square:
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0

        side = max(x2 - x1 + 1, y2 - y1 + 1)

        x1 = int(round(cx - side / 2.0))
        x2 = int(round(cx + side / 2.0))
        y1 = int(round(cy - side / 2.0))
        y2 = int(round(cy + side / 2.0))

    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(image_w - 1, x2)
    y2 = min(image_h - 1, y2)

    if x2 <= x1:
        x1 = 0
        x2 = image_w - 1

    if y2 <= y1:
        y1 = 0
        y2 = image_h - 1

    return (int(x1), int(y1), int(x2), int(y2))


def crop_by_bbox(img, bbox):
    x1, y1, x2, y2 = bbox
    return img.crop((x1, y1, x2 + 1, y2 + 1))


def bbox_area_fraction(bbox, image_w, image_h):
    if bbox is None:
        return 1.0

    x1, y1, x2, y2 = bbox
    area = max(1, (x2 - x1 + 1) * (y2 - y1 + 1))
    total = max(1, image_w * image_h)

    return float(area / total)


# ============================================================
# 4. MANIFEST OKUMA
# ============================================================

def load_stage17b_manifests(stage17b_run):
    lock_path = stage17b_run / "STAGE17B_PROTOCOL_LOCK.json"

    if not lock_path.exists():
        raise FileNotFoundError(f"STAGE17B_PROTOCOL_LOCK.json bulunamadı: {lock_path}")

    lock = read_json(lock_path)

    dev_path = Path(lock["new_development_manifest"])
    ext_path = Path(lock["new_locked_external_manifest"])

    if not dev_path.exists():
        raise FileNotFoundError(f"Development manifest bulunamadı: {dev_path}")

    if not ext_path.exists():
        raise FileNotFoundError(f"External manifest bulunamadı: {ext_path}")

    dev_df = pd.read_csv(dev_path)
    ext_df = pd.read_csv(ext_path)

    return lock, dev_df, ext_df, dev_path, ext_path


# ============================================================
# 5. CROP ÜRETİMİ
# ============================================================

def process_one_row(row, idx, role, output_dirs):
    """
    role:
        development
        locked_external
    """

    image_path = Path(str(row["image_path"]))
    mask_path_raw = str(row.get("mask_path", "")).strip()

    stem = make_output_stem(row, idx)

    dataset = clean_name(row.get("dataset", "dataset"))
    split = clean_name(row.get("split", "split"))
    label = clean_name(row.get("class_label", "class"))

    whole_dir = output_dirs["whole"] / role / dataset / split / label
    roi_dir = output_dirs["roi"] / role / dataset / split / label

    ensure_dirs(whole_dir, roi_dir)

    whole_path = whole_dir / f"{stem}_whole224.png"
    roi_path = roi_dir / f"{stem}_roi224.png"

    # Elektrik kesintisi / resume:
    # Eğer ikisi de varsa tekrar işlem yapma.
    if whole_path.exists() and roi_path.exists():
        return {
            **row.to_dict(),
            "role": role,
            "whole_224_path": str(whole_path),
            "roi_224_path": str(roi_path),
            "crop_status": "skipped_existing",
            "roi_status": "existing",
            "bbox_x1": np.nan,
            "bbox_y1": np.nan,
            "bbox_x2": np.nan,
            "bbox_y2": np.nan,
            "mask_positive_pixels": np.nan,
            "roi_area_fraction": np.nan,
            "original_width": np.nan,
            "original_height": np.nan,
            "error": "",
        }

    try:
        if not image_path.exists():
            raise FileNotFoundError(f"Image bulunamadı: {image_path}")

        img = load_image_rgb(image_path)
        w, h = img.size

        whole_img = resize_square_with_padding(img, size=OUTPUT_SIZE)
        whole_img.save(whole_path)

        mask_exists = mask_path_raw != "" and Path(mask_path_raw).exists()

        bbox = None
        expanded_bbox = None
        n_pos = 0
        roi_status = ""

        if mask_exists:
            mask_arr = load_mask_array(mask_path_raw, target_size=img.size)
            bbox, n_pos = get_mask_bbox(
                mask_arr,
                threshold=MASK_THRESHOLD,
                min_pixels=EMPTY_MASK_MIN_PIXELS,
            )

            if bbox is None:
                roi_crop = img
                expanded_bbox = (0, 0, w - 1, h - 1)
                roi_status = "empty_mask_whole_fallback"
            else:
                expanded_bbox = expand_bbox(
                    bbox=bbox,
                    image_w=w,
                    image_h=h,
                    margin_ratio=ROI_MARGIN_RATIO,
                    make_square=MAKE_SQUARE_CROP,
                )
                roi_crop = crop_by_bbox(img, expanded_bbox)
                roi_status = "mask_roi"
        else:
            roi_crop = img
            expanded_bbox = (0, 0, w - 1, h - 1)
            roi_status = "no_mask_whole_fallback"

        roi_img = resize_square_with_padding(roi_crop, size=OUTPUT_SIZE)
        roi_img.save(roi_path)

        area_frac = bbox_area_fraction(expanded_bbox, w, h)

        return {
            **row.to_dict(),
            "role": role,
            "whole_224_path": str(whole_path),
            "roi_224_path": str(roi_path),
            "crop_status": "ok",
            "roi_status": roi_status,
            "bbox_x1": int(expanded_bbox[0]),
            "bbox_y1": int(expanded_bbox[1]),
            "bbox_x2": int(expanded_bbox[2]),
            "bbox_y2": int(expanded_bbox[3]),
            "mask_positive_pixels": int(n_pos),
            "roi_area_fraction": float(area_frac),
            "original_width": int(w),
            "original_height": int(h),
            "error": "",
        }

    except Exception as e:
        return {
            **row.to_dict(),
            "role": role,
            "whole_224_path": str(whole_path),
            "roi_224_path": str(roi_path),
            "crop_status": "error",
            "roi_status": "error",
            "bbox_x1": np.nan,
            "bbox_y1": np.nan,
            "bbox_x2": np.nan,
            "bbox_y2": np.nan,
            "mask_positive_pixels": np.nan,
            "roi_area_fraction": np.nan,
            "original_width": np.nan,
            "original_height": np.nan,
            "error": str(e),
        }


def process_manifest(df, role, output_dirs, progress_path, existing_result_path=None):
    """
    Manifesti işler.
    Eğer yarım kaldıysa mevcut result csv okunur ve tamamlananlar atlanır.
    """

    df = df.copy().reset_index(drop=True)

    existing_rows = []
    done_keys = set()

    if existing_result_path is not None and Path(existing_result_path).exists():
        try:
            old = pd.read_csv(existing_result_path)
            if "image_path" in old.columns and "crop_status" in old.columns:
                ok_old = old[old["crop_status"].isin(["ok", "skipped_existing"])].copy()
                done_keys = set(ok_old["image_path"].astype(str).tolist())
                existing_rows = old.to_dict("records")
                print(f"[RESUME] {role}: önceki sonuçtan tamamlanan örnek sayısı: {len(done_keys)}")
        except Exception:
            existing_rows = []
            done_keys = set()

    rows = []
    rows.extend(existing_rows)

    total = len(df)

    for i, row in df.iterrows():
        image_key = str(row["image_path"])

        if image_key in done_keys:
            continue

        out_row = process_one_row(row, idx=i, role=role, output_dirs=output_dirs)
        rows.append(out_row)

        if (i + 1) % 50 == 0 or (i + 1) == total:
            temp_df = pd.DataFrame(rows)
            temp_df.to_csv(progress_path, index=False, encoding="utf-8-sig")
            print(f"[{role}] {i + 1}/{total} işlendi. Son durum: {out_row['crop_status']} | {out_row['roi_status']}", flush=True)

    result_df = pd.DataFrame(rows)

    # Duplicate varsa sonuncuyu tut
    if "image_path" in result_df.columns:
        result_df = result_df.drop_duplicates(subset=["image_path", "role"], keep="last").reset_index(drop=True)

    return result_df


# ============================================================
# 6. QC GÖRSELLERİ
# ============================================================

def draw_bbox_on_resized_original(image_path, bbox, size=224):
    img = load_image_rgb(image_path)
    w, h = img.size

    # Orijinali kare padding ile resize etmek yerine bbox çizimini doğrudan img üzerinde yapıp sonra pad ediyoruz.
    draw = ImageDraw.Draw(img)

    if bbox is not None and not any(pd.isna(x) for x in bbox):
        x1, y1, x2, y2 = [int(x) for x in bbox]
        draw.rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=max(2, int(min(w, h) * 0.005)))

    return resize_square_with_padding(img, size=size)


def make_qc_contact_sheet(manifest_df, out_path, title):
    df = manifest_df.copy()

    df = df[df["crop_status"].isin(["ok", "skipped_existing"])].copy()

    if df.empty:
        return None

    random.seed(RANDOM_SEED)

    sampled = []

    group_cols = ["role", "dataset", "split", "class_label"]

    for _, g in df.groupby(group_cols):
        records = g.to_dict("records")
        random.shuffle(records)
        sampled.extend(records[:QC_SAMPLES_PER_GROUP])

    sampled = sampled[:QC_MAX_IMAGES]

    if not sampled:
        return None

    cell_w = 224 * 2
    cell_h = 224 + 44
    n_cols = 2
    n_rows = math.ceil(len(sampled) / n_cols)

    sheet_w = n_cols * cell_w
    sheet_h = n_rows * cell_h + 60

    sheet = Image.new("RGB", (sheet_w, sheet_h), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)

    draw.text((10, 10), title, fill=(0, 0, 0))

    for idx, r in enumerate(sampled):
        row = idx // n_cols
        col = idx % n_cols

        x0 = col * cell_w
        y0 = 60 + row * cell_h

        bbox = (
            r.get("bbox_x1", np.nan),
            r.get("bbox_y1", np.nan),
            r.get("bbox_x2", np.nan),
            r.get("bbox_y2", np.nan),
        )

        try:
            original_panel = draw_bbox_on_resized_original(r["image_path"], bbox, size=224)
        except Exception:
            original_panel = Image.new("RGB", (224, 224), (40, 40, 40))

        try:
            roi_panel = Image.open(r["roi_224_path"]).convert("RGB")
        except Exception:
            roi_panel = Image.new("RGB", (224, 224), (80, 80, 80))

        sheet.paste(original_panel, (x0, y0))
        sheet.paste(roi_panel, (x0 + 224, y0))

        label = f"{r.get('dataset')} | {r.get('split')} | {r.get('class_label')} | {r.get('roi_status')}"
        draw.text((x0 + 5, y0 + 228), label[:70], fill=(0, 0, 0))

    sheet.save(out_path)

    return str(out_path)


# ============================================================
# 7. SUMMARY
# ============================================================

def summarize_roi(df):
    if df.empty:
        return {}

    summary = {}

    summary["n_total"] = int(len(df))
    summary["n_ok"] = int((df["crop_status"].isin(["ok", "skipped_existing"])).sum())
    summary["n_error"] = int((df["crop_status"] == "error").sum())

    if "roi_status" in df.columns:
        summary["roi_status_counts"] = df["roi_status"].value_counts(dropna=False).to_dict()

    if "dataset" in df.columns:
        summary["dataset_counts"] = df["dataset"].value_counts(dropna=False).to_dict()

    if "class_label" in df.columns:
        summary["class_counts"] = df["class_label"].value_counts(dropna=False).to_dict()

    if "roi_area_fraction" in df.columns:
        vals = pd.to_numeric(df["roi_area_fraction"], errors="coerce").dropna()

        if len(vals) > 0:
            summary["roi_area_fraction"] = {
                "mean": float(vals.mean()),
                "std": float(vals.std()),
                "min": float(vals.min()),
                "p05": float(vals.quantile(0.05)),
                "median": float(vals.median()),
                "p95": float(vals.quantile(0.95)),
                "max": float(vals.max()),
            }

    return summary


def make_summary_table(df):
    if df.empty:
        return pd.DataFrame()

    cols = ["role", "dataset", "split", "class_label", "roi_status"]

    available = [c for c in cols if c in df.columns]

    return (
        df.groupby(available)
        .size()
        .reset_index(name="count")
        .sort_values(available)
        .reset_index(drop=True)
    )


# ============================================================
# 8. ANA PROGRAM
# ============================================================

def main():
    run_dir = init_run_dir()

    table_dir = run_dir / "tables"
    manifest_dir = run_dir / "manifests"
    crop_dir = run_dir / "crops"
    qc_dir = run_dir / "qc"

    whole_dir = crop_dir / "whole_224"
    roi_dir = crop_dir / "roi_224"

    ensure_dirs(table_dir, manifest_dir, crop_dir, qc_dir, whole_dir, roi_dir)

    header("DuoFusion-BUS Stage 17C - ROI Crop Generation and QC")

    stage17b_run = find_latest_stage17b_run()

    print(f"PROJECT_ROOT : {PROJECT_ROOT}")
    print(f"RUN_DIR      : {run_dir}")
    print(f"Stage17B run : {stage17b_run}")
    print(f"OUTPUT_SIZE  : {OUTPUT_SIZE}")
    print(f"ROI_MARGIN   : {ROI_MARGIN_RATIO}")
    print(f"RESUME       : enabled")

    lock, dev_df, ext_df, dev_manifest_path, ext_manifest_path = load_stage17b_manifests(stage17b_run)

    print("\nLoaded manifests:")
    print(f"Development: {dev_manifest_path} | n={len(dev_df)}")
    print(f"External   : {ext_manifest_path} | n={len(ext_df)}")

    # Protokol güvenlik kontrolü
    locked_external = lock.get("locked_external_dataset", [])

    if "UDIAT" not in locked_external:
        raise RuntimeError("Stage17B lock içinde UDIAT locked external görünmüyor. Devam edilmedi.")

    if lock.get("external_used_for_model_selection", None) is not False:
        raise RuntimeError("Protocol violation: external_used_for_model_selection false değil.")

    write_json(
        run_dir / "run_config.json",
        {
            "stage": "stage17c_roi_crop_qc",
            "created_at": now_str(),
            "stage17b_run": str(stage17b_run),
            "development_manifest": str(dev_manifest_path),
            "locked_external_manifest": str(ext_manifest_path),
            "output_size": OUTPUT_SIZE,
            "roi_margin_ratio": ROI_MARGIN_RATIO,
            "make_square_crop": MAKE_SQUARE_CROP,
            "mask_threshold": MASK_THRESHOLD,
            "empty_mask_min_pixels": EMPTY_MASK_MIN_PIXELS,
            "important_rule": (
                "This stage creates deterministic image crops only. "
                "UDIAT remains locked external and is not used for model, hyperparameter, or threshold selection."
            ),
        },
    )

    output_dirs = {
        "whole": whole_dir,
        "roi": roi_dir,
    }

    header("1) Development ROI/whole crop üretimi")
    dev_progress_path = manifest_dir / "stage17c_development_roi_manifest_progress.csv"
    dev_final_path = manifest_dir / "stage17c_development_roi_manifest.csv"

    dev_roi_df = process_manifest(
        df=dev_df,
        role="development",
        output_dirs=output_dirs,
        progress_path=dev_progress_path,
        existing_result_path=dev_final_path if dev_final_path.exists() else dev_progress_path,
    )

    dev_roi_df.to_csv(dev_final_path, index=False, encoding="utf-8-sig")

    header("2) UDIAT locked external ROI/whole crop üretimi")
    ext_progress_path = manifest_dir / "stage17c_locked_external_udiat_roi_manifest_progress.csv"
    ext_final_path = manifest_dir / "stage17c_locked_external_udiat_roi_manifest.csv"

    ext_roi_df = process_manifest(
        df=ext_df,
        role="locked_external",
        output_dirs=output_dirs,
        progress_path=ext_progress_path,
        existing_result_path=ext_final_path if ext_final_path.exists() else ext_progress_path,
    )

    ext_roi_df.to_csv(ext_final_path, index=False, encoding="utf-8-sig")

    header("3) Birleşik ROI manifest")
    all_roi_df = pd.concat([dev_roi_df, ext_roi_df], ignore_index=True)

    all_roi_path = manifest_dir / "stage17c_all_roi_manifest.csv"
    all_roi_df.to_csv(all_roi_path, index=False, encoding="utf-8-sig")

    header("4) Özet tablolar")
    dev_summary = make_summary_table(dev_roi_df)
    ext_summary = make_summary_table(ext_roi_df)
    all_summary = make_summary_table(all_roi_df)

    dev_summary_path = table_dir / "stage17c_development_roi_summary.csv"
    ext_summary_path = table_dir / "stage17c_locked_external_udiat_roi_summary.csv"
    all_summary_path = table_dir / "stage17c_all_roi_summary.csv"

    dev_summary.to_csv(dev_summary_path, index=False, encoding="utf-8-sig")
    ext_summary.to_csv(ext_summary_path, index=False, encoding="utf-8-sig")
    all_summary.to_csv(all_summary_path, index=False, encoding="utf-8-sig")

    print("\nDevelopment ROI summary:")
    print(dev_summary.to_string(index=False) if not dev_summary.empty else "Boş")

    print("\nUDIAT ROI summary:")
    print(ext_summary.to_string(index=False) if not ext_summary.empty else "Boş")

    header("5) QC contact sheet üretimi")
    dev_qc_path = qc_dir / "stage17c_qc_development_contact_sheet.png"
    ext_qc_path = qc_dir / "stage17c_qc_udiat_contact_sheet.png"
    all_qc_path = qc_dir / "stage17c_qc_all_contact_sheet.png"

    dev_qc = make_qc_contact_sheet(dev_roi_df, dev_qc_path, "Stage 17C QC - Development ROI crops")
    ext_qc = make_qc_contact_sheet(ext_roi_df, ext_qc_path, "Stage 17C QC - UDIAT locked external ROI crops")
    all_qc = make_qc_contact_sheet(all_roi_df, all_qc_path, "Stage 17C QC - All ROI crops")

    print(f"Development QC: {dev_qc}")
    print(f"UDIAT QC      : {ext_qc}")
    print(f"All QC        : {all_qc}")

    header("6) Final rapor")
    report = {
        "stage": "stage17c_roi_crop_qc",
        "created_at": now_str(),
        "stage17b_run": str(stage17b_run),
        "run_dir": str(run_dir),
        "development": summarize_roi(dev_roi_df),
        "locked_external_udiat": summarize_roi(ext_roi_df),
        "all": summarize_roi(all_roi_df),
        "outputs": {
            "development_roi_manifest": str(dev_final_path),
            "locked_external_udiat_roi_manifest": str(ext_final_path),
            "all_roi_manifest": str(all_roi_path),
            "development_roi_summary": str(dev_summary_path),
            "locked_external_udiat_roi_summary": str(ext_summary_path),
            "all_roi_summary": str(all_summary_path),
            "development_qc_contact_sheet": str(dev_qc_path),
            "udiat_qc_contact_sheet": str(ext_qc_path),
            "all_qc_contact_sheet": str(all_qc_path),
        },
        "important_rule": (
            "UDIAT was processed only to create deterministic crops for future locked external evaluation. "
            "No model selection, hyperparameter selection, architecture selection, or threshold selection is performed here."
        ),
    }

    report_path = run_dir / "STAGE17C_ROI_QC_REPORT.json"
    write_json(report_path, report)

    readme = [
        "DuoFusion-BUS Stage 17C - ROI Crop Generation and QC",
        "=" * 100,
        "",
        f"Run dir: {run_dir}",
        "",
        "This stage does not train a model.",
        "It creates whole-image and ROI crops from Stage 17B manifests.",
        "",
        "New protocol reminder:",
        "- Development: BUSI + BUS-BRA + BrEaST",
        "- Locked blind external: UDIAT",
        "- UDIAT is not used for model/hyperparameter/threshold selection.",
        "",
        "Main outputs:",
        f"- {dev_final_path}",
        f"- {ext_final_path}",
        f"- {all_roi_path}",
        f"- {report_path}",
        f"- {dev_qc_path}",
        f"- {ext_qc_path}",
    ]

    (run_dir / "README_STAGE17C.txt").write_text("\n".join(readme), encoding="utf-8")

    complete_flag = run_dir / "RUN_COMPLETED.flag"
    complete_flag.write_text(f"completed_at={now_str()}\n", encoding="utf-8")

    header("STAGE 17C TAMAMLANDI")

    print(f"Tüm çıktılar burada:\n{run_dir}")

    print("\nBana özellikle şu dosyaları gönderin:")
    print("1) STAGE17C_ROI_QC_REPORT.json")
    print("2) manifests/stage17c_development_roi_manifest.csv")
    print("3) manifests/stage17c_locked_external_udiat_roi_manifest.csv")
    print("4) tables/stage17c_development_roi_summary.csv")
    print("5) tables/stage17c_locked_external_udiat_roi_summary.csv")
    print("6) qc/stage17c_qc_development_contact_sheet.png")
    print("7) qc/stage17c_qc_udiat_contact_sheet.png")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("\n[STAGE17C HATA]")
        print(str(e))
        print(traceback.format_exc())
        raise