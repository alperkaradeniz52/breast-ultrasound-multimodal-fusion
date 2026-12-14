# -*- coding: utf-8 -*-
"""
DuoFusion-BUS
Stage 17D - Experiment Plan Lock

Amaç:
- Stage 17B ve Stage 17C çıktılarını okuyarak yeni deney planını kilitler.
- Bu aşama model eğitmez.
- Bu aşama UDIAT üzerinde performans ölçmez.
- Ama hangi modellerin hangi sırayla çalıştırılacağını, hangi metrikle seçileceğini,
  hangi inputların kullanılacağını ve final UDIAT değerlendirmesinin ne zaman yapılacağını yazar.

Neden gerekli?
- UDIAT yeni locked blind external testtir.
- UDIAT üzerinde başarıyı gördükten sonra model/hyperparameter/threshold değiştirmek protokol ihlalidir.
- Bu nedenle tüm model aileleri ve seçim kuralları UDIAT sonucu görülmeden kilitlenmelidir.

Çalıştırma:
C:\\Users\\Alper\\anaconda3\\envs\\gleamdr\\python.exe ".\\deneyler\\stage17d_experiment_plan_lock.py"
"""

from pathlib import Path
import os
from datetime import datetime
import json
import traceback
import warnings

import pandas as pd

warnings.filterwarnings("ignore")


# ============================================================
# 1. PATH AYARLARI
# ============================================================

# Set the DUOFUSION_PROJECT_ROOT environment variable to run the pipeline on another machine.
PROJECT_ROOT = Path(os.environ.get("DUOFUSION_PROJECT_ROOT", r"C:\Users\Alper\Desktop\Alper\Makaleler\ultrasonMeme"))
EXPERIMENTS_ROOT = PROJECT_ROOT / "deneyler"

STAGE17B_ROOT = EXPERIMENTS_ROOT / "stage17b_new_protocol_manifest_outputs"
LATEST_STAGE17B_TXT = EXPERIMENTS_ROOT / "LATEST_STAGE17B_NEW_PROTOCOL_MANIFEST.txt"

STAGE17C_ROOT = EXPERIMENTS_ROOT / "stage17c_roi_crop_qc_outputs"
LATEST_STAGE17C_TXT = EXPERIMENTS_ROOT / "LATEST_STAGE17C_ROI_CROP_QC.txt"

OUT_ROOT = EXPERIMENTS_ROOT / "stage17d_experiment_plan_lock_outputs"
LATEST_STAGE17D_TXT = EXPERIMENTS_ROOT / "LATEST_STAGE17D_EXPERIMENT_PLAN_LOCK.txt"

START_NEW_RUN = True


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


def read_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def find_latest_run(latest_txt: Path, root: Path, required_file: str):
    if latest_txt.exists():
        p = Path(latest_txt.read_text(encoding="utf-8").strip())
        if p.exists() and (p / required_file).exists():
            return p

    runs = sorted([p for p in root.glob("run_*") if p.is_dir()])

    for r in reversed(runs):
        if (r / required_file).exists():
            return r

    raise FileNotFoundError(f"Uygun run bulunamadı: {root} / {required_file}")


def init_run_dir():
    ensure_dirs(OUT_ROOT)

    run_dir = OUT_ROOT / ("run_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    ensure_dirs(run_dir)

    LATEST_STAGE17D_TXT.write_text(str(run_dir), encoding="utf-8")

    print(f"[NEW RUN] Stage 17D run oluşturuldu: {run_dir}")

    return run_dir


def check_file_exists(path, name):
    p = Path(path)

    if not p.exists():
        raise FileNotFoundError(f"{name} bulunamadı: {p}")

    return p


def count_manifest(df, name):
    result = {
        "name": name,
        "n_total": int(len(df)),
    }

    if "dataset" in df.columns:
        result["dataset_counts"] = df["dataset"].value_counts(dropna=False).to_dict()

    if "split" in df.columns:
        result["split_counts"] = df["split"].value_counts(dropna=False).to_dict()

    if "class_label" in df.columns:
        result["class_counts"] = df["class_label"].value_counts(dropna=False).to_dict()

    if "roi_status" in df.columns:
        result["roi_status_counts"] = df["roi_status"].value_counts(dropna=False).to_dict()

    if "crop_status" in df.columns:
        result["crop_status_counts"] = df["crop_status"].value_counts(dropna=False).to_dict()

    return result


# ============================================================
# 3. ANA PLAN
# ============================================================

def build_experiment_plan(stage17b_lock, stage17c_report):
    """
    UDIAT sonucu görülmeden kilitlenecek plan.
    """

    plan = {
        "plan_name": "ROI-PEFT-DuoFusion-BUS locked experimental plan",
        "created_at": now_str(),
        "core_rule": (
            "UDIAT is locked as the final blind external dataset. "
            "No model architecture, hyperparameter, threshold, or selection decision will be made using UDIAT."
        ),
        "protocol": {
            "development_datasets": ["BUSI", "BUS-BRA", "BrEaST"],
            "locked_external_dataset": ["UDIAT"],
            "development_manifest": stage17b_lock.get("new_development_manifest"),
            "locked_external_manifest": stage17b_lock.get("new_locked_external_manifest"),
            "development_roi_manifest": stage17c_report.get("outputs", {}).get("development_roi_manifest"),
            "locked_external_udiat_roi_manifest": stage17c_report.get("outputs", {}).get("locked_external_udiat_roi_manifest"),
            "external_used_for_model_selection": False,
            "external_used_for_hyperparameter_selection": False,
            "external_used_for_threshold_selection": False,
        },
        "data_views": [
            {
                "name": "whole_224",
                "description": "Whole ultrasound image resized/padded to 224x224.",
                "manifest_column": "whole_224_path",
                "allowed_for_development": True,
                "allowed_for_locked_external_final_evaluation": True,
            },
            {
                "name": "roi_224",
                "description": "Mask-derived lesion ROI crop resized/padded to 224x224.",
                "manifest_column": "roi_224_path",
                "allowed_for_development": True,
                "allowed_for_locked_external_final_evaluation": True,
            }
        ],
        "development_only_selection_metric": {
            "primary_selection_score": (
                "0.40 * validation_AUC + "
                "0.30 * validation_balanced_accuracy + "
                "0.20 * validation_F1 + "
                "0.10 * validation_MCC"
            ),
            "primary_metric": "validation_AUC",
            "secondary_metrics": [
                "validation_balanced_accuracy",
                "validation_sensitivity",
                "validation_specificity",
                "validation_F1",
                "validation_MCC",
                "validation_ECE",
                "development_test_AUC",
                "development_test_balanced_accuracy"
            ],
            "threshold_rule": (
                "Threshold is selected only on the development validation split by maximizing balanced accuracy "
                "with a minimum sensitivity guard when possible. The selected threshold is then applied unchanged "
                "to development test and later to UDIAT final external evaluation."
            )
        },
        "pre_specified_experiment_sequence": [
            {
                "stage": "17E",
                "name": "development_only_cnn_baselines",
                "purpose": "Establish fair CNN baselines on the new protocol before foundation/PEFT models.",
                "uses_udiat_metrics": False,
                "input_views": ["whole_224", "roi_224"],
                "models": [
                    {
                        "config_name": "ResNet50_ImageNet",
                        "architecture": "torchvision.models.resnet50",
                        "pretraining": "ImageNet",
                        "training_regime": "full fine-tuning",
                        "lr": 3e-4,
                        "weight_decay": 1e-4,
                        "label_smoothing": 0.03,
                        "batch_size": "auto",
                        "epochs": 40,
                        "early_stopping_patience": 8,
                        "seeds": [0, 1, 2, 3, 4]
                    },
                    {
                        "config_name": "EfficientNetB0_ImageNet",
                        "architecture": "torchvision.models.efficientnet_b0",
                        "pretraining": "ImageNet",
                        "training_regime": "full fine-tuning",
                        "lr": 3e-4,
                        "weight_decay": 1e-4,
                        "label_smoothing": 0.03,
                        "batch_size": "auto",
                        "epochs": 40,
                        "early_stopping_patience": 8,
                        "seeds": [0, 1, 2, 3, 4]
                    },
                    {
                        "config_name": "ConvNeXtTiny_ImageNet",
                        "architecture": "torchvision.models.convnext_tiny",
                        "pretraining": "ImageNet",
                        "training_regime": "full fine-tuning",
                        "lr": 3e-4,
                        "weight_decay": 1e-4,
                        "label_smoothing": 0.03,
                        "batch_size": "auto",
                        "epochs": 40,
                        "early_stopping_patience": 8,
                        "seeds": [0, 1, 2, 3, 4]
                    }
                ],
                "selection_rule": (
                    "CNN baselines are not used to select the proposed method. They define reference performance "
                    "on development validation/test only. UDIAT will remain unused in this stage."
                )
            },
            {
                "stage": "17F",
                "name": "development_only_foundation_frozen_and_peft_search",
                "purpose": "Compare frozen and parameter-efficiently adapted foundation features under the same development protocol.",
                "uses_udiat_metrics": False,
                "input_views": ["roi_224"],
                "models": [
                    {
                        "config_name": "DINOv2_frozen_ROI_MLP",
                        "backbone": "DINOv2 ViT-S/14",
                        "training_regime": "frozen feature extractor + MLP",
                        "selection_space": "MLP hidden dims/dropout only on development validation"
                    },
                    {
                        "config_name": "USFM_frozen_ROI_MLP",
                        "backbone": "USFM BEiT-base",
                        "training_regime": "frozen feature extractor + MLP",
                        "selection_space": "MLP hidden dims/dropout only on development validation"
                    },
                    {
                        "config_name": "DINOv2_USFM_frozen_concat_ROI_MLP",
                        "backbone": "DINOv2 + USFM",
                        "training_regime": "frozen concat features + MLP",
                        "selection_space": "MLP hidden dims/dropout only on development validation"
                    },
                    {
                        "config_name": "DINOv2_ROI_LoRA_or_adapter",
                        "backbone": "DINOv2 ViT-S/14",
                        "training_regime": "parameter-efficient fine-tuning",
                        "selection_space": "LoRA/adapter rank and LR pre-specified before UDIAT evaluation"
                    },
                    {
                        "config_name": "USFM_ROI_LoRA_or_adapter",
                        "backbone": "USFM BEiT-base",
                        "training_regime": "parameter-efficient fine-tuning",
                        "selection_space": "LoRA/adapter rank and LR pre-specified before UDIAT evaluation"
                    }
                ],
                "selection_rule": (
                    "Only development validation score is used for model and hyperparameter selection. "
                    "Development test is report-only. UDIAT is not evaluated in this stage."
                )
            },
            {
                "stage": "17G",
                "name": "locked_proposed_model_finalization",
                "purpose": "Freeze the final proposed model and threshold using development validation only.",
                "uses_udiat_metrics": False,
                "candidate_final_model_family": [
                    "ROI-guided PEFT foundation model",
                    "CNN-foundation late fusion if development validation supports it",
                    "simple late fusion preferred over heavy cross-attention unless development validation clearly supports cross-attention"
                ],
                "finalization_rule": (
                    "The final model, threshold, preprocessing, and ensemble rule must be written to a lock file "
                    "before UDIAT evaluation."
                )
            },
            {
                "stage": "17H",
                "name": "single_locked_udiat_external_evaluation",
                "purpose": "Evaluate all pre-specified locked models on UDIAT once for reporting.",
                "uses_udiat_metrics": True,
                "allowed_outputs": [
                    "AUC",
                    "accuracy",
                    "balanced_accuracy",
                    "sensitivity",
                    "specificity",
                    "precision",
                    "F1",
                    "MCC",
                    "Brier",
                    "ECE",
                    "bootstrap_CI",
                    "paired_bootstrap_comparisons"
                ],
                "forbidden_after_stage": [
                    "No architecture change",
                    "No hyperparameter change",
                    "No threshold change",
                    "No model reselection using UDIAT"
                ]
            }
        ],
        "statistical_analysis_plan": {
            "random_seeds": [0, 1, 2, 3, 4],
            "reporting": [
                "single-seed metrics",
                "mean ± std across seeds",
                "95% CI where applicable",
                "ensemble report-only if pre-specified",
                "paired bootstrap on UDIAT only after all models are locked"
            ],
            "bootstrap_n": 5000,
            "calibration_metrics": ["Brier", "ECE"],
            "comparison_policy": (
                "UDIAT pairwise comparisons are reporting-only. They cannot be used to modify any model."
            )
        },
        "publication_claim_boundaries": {
            "allowed_claims_before_udiat": [
                "A new locked protocol was established.",
                "ROI crops were generated deterministically from masks.",
                "All model choices are based only on development data."
            ],
            "not_allowed_before_udiat": [
                "The proposed model generalizes better to UDIAT.",
                "The proposed model beats CNNs externally.",
                "The proposed model is clinically deployable."
            ],
            "main_scientific_question": (
                "Does ROI-guided parameter-efficient adaptation of ultrasound/foundation models improve external "
                "generalization compared with strong fine-tuned CNN baselines under a locked BUS protocol?"
            )
        }
    }

    return plan


# ============================================================
# 4. ANA PROGRAM
# ============================================================

def main():
    run_dir = init_run_dir()

    header("DuoFusion-BUS Stage 17D - Experiment Plan Lock")

    stage17b_run = find_latest_run(
        latest_txt=LATEST_STAGE17B_TXT,
        root=STAGE17B_ROOT,
        required_file="STAGE17B_PROTOCOL_LOCK.json"
    )

    stage17c_run = find_latest_run(
        latest_txt=LATEST_STAGE17C_TXT,
        root=STAGE17C_ROOT,
        required_file="STAGE17C_ROI_QC_REPORT.json"
    )

    stage17b_lock_path = stage17b_run / "STAGE17B_PROTOCOL_LOCK.json"
    stage17c_report_path = stage17c_run / "STAGE17C_ROI_QC_REPORT.json"

    stage17b_lock = read_json(stage17b_lock_path)
    stage17c_report = read_json(stage17c_report_path)

    print(f"PROJECT_ROOT : {PROJECT_ROOT}")
    print(f"RUN_DIR      : {run_dir}")
    print(f"Stage17B run : {stage17b_run}")
    print(f"Stage17C run : {stage17c_run}")

    # Temel protokol kontrolü
    if stage17b_lock.get("locked_external_dataset") != ["UDIAT"]:
        raise RuntimeError("Stage17B lock içinde locked external UDIAT değil.")

    if stage17b_lock.get("external_used_for_model_selection") is not False:
        raise RuntimeError("Stage17B protocol violation: external_used_for_model_selection false değil.")

    if stage17b_lock.get("external_used_for_threshold_selection") is not False:
        raise RuntimeError("Stage17B protocol violation: external_used_for_threshold_selection false değil.")

    dev_roi_path = check_file_exists(
        stage17c_report["outputs"]["development_roi_manifest"],
        "Stage17C development ROI manifest"
    )

    udiat_roi_path = check_file_exists(
        stage17c_report["outputs"]["locked_external_udiat_roi_manifest"],
        "Stage17C UDIAT ROI manifest"
    )

    dev_roi_df = pd.read_csv(dev_roi_path)
    udiat_roi_df = pd.read_csv(udiat_roi_path)

    print("\nStage17C manifest kontrolleri:")
    print(json.dumps(count_manifest(dev_roi_df, "development_roi"), ensure_ascii=False, indent=2))
    print(json.dumps(count_manifest(udiat_roi_df, "udiat_roi"), ensure_ascii=False, indent=2))

    # Crop kalite kontrolü
    n_dev_error = int((dev_roi_df["crop_status"] == "error").sum())
    n_udiat_error = int((udiat_roi_df["crop_status"] == "error").sum())

    if n_dev_error > 0:
        raise RuntimeError(f"Development crop hatası var: {n_dev_error}")

    if n_udiat_error > 0:
        raise RuntimeError(f"UDIAT crop hatası var: {n_udiat_error}")

    plan = build_experiment_plan(stage17b_lock, stage17c_report)

    plan["verified_inputs"] = {
        "stage17b_lock_path": str(stage17b_lock_path),
        "stage17c_report_path": str(stage17c_report_path),
        "development_roi_manifest": str(dev_roi_path),
        "locked_external_udiat_roi_manifest": str(udiat_roi_path),
        "development_summary": count_manifest(dev_roi_df, "development_roi"),
        "udiat_summary": count_manifest(udiat_roi_df, "udiat_roi"),
    }

    plan_path = run_dir / "STAGE17D_EXPERIMENT_PLAN_LOCK.json"
    write_json(plan_path, plan)

    # İnsan-okunur rapor
    md_lines = []
    md_lines.append("# Stage 17D Experiment Plan Lock")
    md_lines.append("")
    md_lines.append("## Locked protocol")
    md_lines.append("")
    md_lines.append("- Development: BUSI + BUS-BRA + BrEaST")
    md_lines.append("- Locked blind external: UDIAT")
    md_lines.append("- UDIAT will not be used for model, hyperparameter, threshold, or architecture selection.")
    md_lines.append("")
    md_lines.append("## Verified data")
    md_lines.append("")
    md_lines.append(f"- Development ROI manifest: `{dev_roi_path}`")
    md_lines.append(f"- UDIAT ROI manifest: `{udiat_roi_path}`")
    md_lines.append(f"- Development n: {len(dev_roi_df)}")
    md_lines.append(f"- UDIAT n: {len(udiat_roi_df)}")
    md_lines.append("")
    md_lines.append("## Next stages")
    md_lines.append("")
    md_lines.append("1. **Stage 17E:** Development-only CNN baselines, no UDIAT metrics.")
    md_lines.append("2. **Stage 17F:** Development-only frozen/PEFT foundation experiments, no UDIAT metrics.")
    md_lines.append("3. **Stage 17G:** Final model and threshold lock using development validation only.")
    md_lines.append("4. **Stage 17H:** Single locked UDIAT external evaluation.")
    md_lines.append("")
    md_lines.append("## Selection metric")
    md_lines.append("")
    md_lines.append("`0.40*AUC + 0.30*BalancedAccuracy + 0.20*F1 + 0.10*MCC` on development validation.")
    md_lines.append("")
    md_lines.append("## Forbidden after UDIAT evaluation")
    md_lines.append("")
    md_lines.append("- No architecture change")
    md_lines.append("- No hyperparameter change")
    md_lines.append("- No threshold change")
    md_lines.append("- No model reselection")
    md_lines.append("")

    md_path = run_dir / "STAGE17D_EXPERIMENT_PLAN_LOCK.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    readme = [
        "DuoFusion-BUS Stage 17D - Experiment Plan Lock",
        "=" * 100,
        "",
        f"Run dir: {run_dir}",
        "",
        "This stage does not train a model.",
        "This stage does not evaluate UDIAT metrics.",
        "It locks the experimental sequence before UDIAT external evaluation.",
        "",
        "Main outputs:",
        f"- {plan_path}",
        f"- {md_path}",
    ]

    (run_dir / "README_STAGE17D.txt").write_text("\n".join(readme), encoding="utf-8")

    complete_flag = run_dir / "RUN_COMPLETED.flag"
    complete_flag.write_text(f"completed_at={now_str()}\n", encoding="utf-8")

    header("STAGE 17D TAMAMLANDI")

    print(f"Tüm çıktılar burada:\n{run_dir}")
    print("\nBana şu iki dosyayı gönderin:")
    print("1) STAGE17D_EXPERIMENT_PLAN_LOCK.json")
    print("2) STAGE17D_EXPERIMENT_PLAN_LOCK.md")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("\n[STAGE17D HATA]")
        print(str(e))
        print(traceback.format_exc())
        raise