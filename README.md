# Breast ultrasound malignancy classification under leakage-aware, locked external validation

This repository accompanies the article

> **Leakage-aware development and locked external validation of a multi-scale ROI fusion model for breast ultrasound malignancy classification**
> Alper Talha Karadeniz, Kazım Kılıç, Özgür Tonkal, Muammer Türkoğlu, Zafer Cömert (Samsun University, Türkiye)
> Submitted to the *Journal of Medical and Biological Engineering* (2026).

Archived on Zenodo: https://doi.org/10.5281/zenodo.21400296 (all versions)

> **Repository status.** Release v2.0.0 contains the code of the article (group-level split, multi-scale ROI fusion and reviewer experiments). The earlier image-level version is available under tag `v1.1.0` (Zenodo: https://doi.org/10.5281/zenodo.25197273).

---

## 1. Study in brief

Public breast ultrasound datasets contain several images per patient and near-duplicate frames, so image-level splits can inflate internal estimates. The study (i) audits the development data for patient and near-duplicate groups and splits them at group level, (ii) selects a fusion model with a validation rule fixed before any result was seen, (iii) tests the locked model once on a dataset not used before, and (iv) compares it with equal-size homogeneous ensembles and literature-style models trained under the same protocol.

Main findings:

- With the image-level split, the earlier model had an internal test AUC of 0.959. Under the group-level split, the internal AUC fell to 0.924–0.930, while the UDIAT AUC stayed at 0.894–0.902.
- The locked model reached an AUC of 0.939 (patient-level 95% CI 0.883–0.976), a sensitivity of 0.700 and a specificity of 0.954 on BUS-UCLM, and an AUC of 0.902 on UDIAT.
- Neither external set shares exact or near duplicates with the development data.
- The fusion could not be distinguished from a 15-member ConvNeXt-Tiny ensemble or from a DeiT-S + ViT-S network (all Holm-adjusted *p* ≥ 0.58).

## 2. Version 2 (article): protocol and locked model

**Development pool and split.** BUSI (647 images), BUS-BRA (1,875) and BrEaST (252) form the development pool (2,774 images). Groups are BUS-BRA patients, BrEaST cases and BUSI near-duplicate components (perceptual hash, thumbnail correlation and mask IoU). Near-duplicate links merge two BUS-BRA patients, so the 1,064 BUS-BRA patients form 1,063 groups. Each dataset is split with StratifiedGroupKFold into 20 folds (seed 2026): folds 0–13 for training, 14–16 for validation and 17–19 for the internal test. This gives 1,950 / 412 / 412 images with no shared group. BUSI has no patient identifiers, so its groups are visual near-duplicate components rather than verified patients.

**Selection.** Four fusion families (A: whole image + ROI, B: multi-scale ROI, C: gated feature fusion, D: temperature-calibrated late fusion) and single-branch references were ranked on the validation set by S = 0.40·AUC + 0.30·BA + 0.20·F1 + 0.10·MCC. A fusion was accepted only if it exceeded the best single branch by at least 0.005. The rule was written in an internal protocol file before any candidate result was seen. It was not registered on a public platform. The threshold is the value among 181 points between 0.05 and 0.95 with the highest validation BA and sensitivity of at least 0.75.

**Locked model (family B).**

| Branch | Input | Model | Training |
|---|---|---|---|
| R | Lesion crop, δ = 0.20, 224 × 224 | ConvNeXt-Tiny (ImageNet) | Full fine-tuning |
| X | Context crop, δ = 0.60, 224 × 224 | ConvNeXt-Tiny (ImageNet) | Full fine-tuning |
| L | Lesion crop, δ = 0.20, 224 × 224 | DINOv2 ViT-S/14 + LoRA (last 2 blocks, r = 8, α = 16) | LoRA adapters and MLP head |

Branch probabilities are averaged with seed-specific weights (grid step 0.1). The final probability is the mean over five seeds, and the locked threshold is τ = 0.575. The crops are built from the expert lesion masks supplied with the datasets, so the model is an ROI classifier and not an end-to-end system.

**External tests.** BUS-UCLM (264 images, 36 patients) is the primary external test and was evaluated once after locking. UDIAT (163 images) is a secondary external test, because earlier model versions had been evaluated on it. Neither set was used for training, selection, weighting or threshold choice.

**Results of the locked model (τ = 0.575).**

| Set | n (benign/malignant) | AUC | BA | Sensitivity | Specificity |
|---|---|---|---|---|---|
| Validation | 412 (277/135) | 0.950 | 0.880 | 0.800 | 0.960 |
| Internal test | 412 (276/136) | 0.930 | 0.852 | 0.765 | 0.938 |
| BUS-UCLM | 264 (174/90) | 0.939 | 0.827 | 0.700 | 0.954 |
| UDIAT | 163 (109/54) | 0.902 | 0.824 | 0.648 | 1.000 |

**Comparators (AUC: internal test / BUS-UCLM / UDIAT).**

| Model | Members | AUC |
|---|---|---|
| Locked fusion (R + X + L) | 15 | 0.930 / 0.939 / 0.902 |
| 15 × ConvNeXt-Tiny lesion crop | 15 | 0.929 / 0.944 / 0.904 |
| 15 × ConvNeXt-Tiny context crop | 15 | 0.928 / 0.932 / 0.892 |
| 15 × (lesion + context) | 15 | 0.932 / 0.942 / 0.901 |
| DeiT-S + ViT-S feature concatenation | 5 | 0.934 / 0.938 / 0.904 |
| R26 + ViT-S/32 hybrid | 5 | 0.922 / 0.914 / 0.904 |
| DINOv2-LoRA only | 5 | 0.907 / 0.897 / 0.902 |

The full branch ablation, Holm-adjusted DeLong tests, patient-level cluster-bootstrap intervals, computational cost, alternative operating points and the label-conflict sensitivity analysis are reported in the article and its Online Resource 1.

**Environment.** Python 3.11.15, PyTorch 2.11.0 with CUDA 12.8, timm; NVIDIA RTX 5000 Ada (32 GB), Intel Xeon w7-3555.

## 3. Datasets

The datasets are not redistributed here. Download them from the original sources and follow their licenses.

| Dataset | Role | Source | Access |
|---|---|---|---|
| BUSI | Development | https://scholar.cu.edu.eg/?q=afahmy/pages/dataset (doi:10.1016/j.dib.2019.104863) | Public, research use |
| BUS-BRA | Development | https://doi.org/10.5281/zenodo.8231412 (doi:10.1002/mp.16812) | Public (Zenodo) |
| BrEaST (BREAST-LESIONS-USG) | Development | https://www.cancerimagingarchive.net/collection/breast-lesions-usg/ (doi:10.1038/s41597-024-02984-z) | CC BY 4.0 |
| BUS-UCLM | Primary external test (v2) | https://doi.org/10.17632/7fvgj4jsp7.3 (Mendeley Data, Version 3; Vallez et al., Physica Medica 2025, doi:10.1016/j.ejmp.2025.104993) | CC BY 4.0 |
| UDIAT (Dataset B) | External test (v1); secondary external test (v2) | Yap et al., IEEE JBHI 2018 (doi:10.1109/JBHI.2017.2731873) | Not openly downloadable; request from the dataset owners |

Only the benign and malignant classes are used. The BUSI *normal* class and the 419 BUS-UCLM images without a lesion are excluded (264 BUS-UCLM lesion images from 36 patients remain).

Place the datasets under one data root with the following layout (this is the layout recorded in the split manifest):

```
<data-root>/
├── busi/Dataset_BUSI_with_GT/{benign,malignant}/            images + *_mask.png
├── BUSBRA/BUSBRA/Images/  and  BUSBRA/BUSBRA/Masks/
├── BREAST-LESIONS/BrEaST-Lesions_USG-images_and_masks-Dec-15-2023/BrEaST-Lesions_USG-images_and_masks/   case*.png + case*_tumor.png
├── udiat/UDIAT_Dataset_B/UDIAT_Dataset_B/{original,GT}/
└── BUS-UCLM Breast ultrasound lesion segmentation dataset/BUS-UCLM Breast ultrasound lesion segmentation dataset/BUS-UCLM/
```

## 4. Code

### 4.1 Scripts

| Step | Scripts | Purpose |
|---|---|---|
| 1–4 | `stage17b_patient_level_split.py` | Leakage audit (patient codes, case codes, near-duplicate groups) and group-level split (StratifiedGroupKFold, 20 folds, seed 2026) |
| 1–4 | `stage17b_prepare_from_manifest.py`, `stage17c_roi_crop_qc.py` | Rebuild inputs from the manifest; whole-image and lesion-crop views (224 × 224) with a visual QC report |
| 1–4 | `stage17d_*` … `stage17g_*` | Plan lock, CNN baselines, frozen DINOv2 baselines, DINOv2-LoRA, late-fusion search and model lock (development data only) |
| 1–4 | `stage17h_single_locked_udiat_external_evaluation.py` | UDIAT evaluation of the locked model (reads the architecture and view from the lock file) |
| 1–4 | `stage17j_revision_reporting.py`, `stage17k_revision_package.py` | Leakage tables, comparison with the image-level model, reporting package |
| 5 | `stage5a_bus_uclm_manifest.py`, `stage5a_crops.py` | BUS-UCLM audit and manifest; context crops (δ = 0.60) for all sets |
| 5 | `stage5b_context_cnn_baselines.py` | ResNet50, EfficientNet-B0 and ConvNeXt-Tiny on the context crop |
| 5 | `stage5c_candidates.py`, `stage5d_gated_fusion.py` | Candidate families A–D (late fusion, gated feature fusion, temperature-calibrated fusion) |
| 5 | `stage5e_select_and_lock.py` | Pre-specified validation rule, five-seed ensemble and threshold lock |
| 5 | `stage5f_external_evaluation.py`, `stage5g_reporting_package.py` | Single evaluation on BUS-UCLM (primary) and UDIAT (secondary), patient-level bootstrap, ablation, figures and tables |
| 6 | `adim6_61_group_bootstrap_holm.py` | Group-level paired bootstrap and Holm–Bonferroni correction |
| 6 | `adim6_62_alt_thresholds.py` | Exploratory operating points (sensitivity ≥ 0.90 and ≥ 0.95, chosen on validation) |
| 6 | `adim6_63_cross_dataset_duplicates.py` | Exact and near-duplicate audit across the five datasets |
| 6 | `adim6_64_compute_cost.py` | Parameters, MACs and latency |
| 6 | `adim6_extra_seeds_convnext.py`, `adim6_65_homogeneous_ensembles.py` | Extra ConvNeXt-Tiny seeds (5–14) and equal-size homogeneous ensembles |
| 6 | `adim6_lit_models.py`, `adim6_literature_models.py`, `adim6_66_literature_eval.py` | DeiT-S + ViT-S feature concatenation and R26 + ViT-S/32 hybrid under the same protocol |
| 6 | `adim6_67_*.py` | Sensitivity analysis without the label-conflict images |
| 6 | `adim6_common.py`, `adim6_package.py` | Shared utilities and results package |
| – | `tools/run_step1_4_pipeline.py`, `tools/run_step5_pipeline.py`, `tools/run_step6_pipeline.py` | Resumable runners with the stop rules used in the study |
| – | `protocols/STEP5_PRESPECIFICATION_tr.md`, `protocols/STEP6_PRESPECIFICATION_tr.md` | Internal protocol files with the candidate families, selection rule and comparator settings, written before training (in Turkish) |

### 4.2 Installation

```bash
git clone https://github.com/alperkaradeniz52/breast-ultrasound-multimodal-fusion.git
cd breast-ultrasound-multimodal-fusion
pip install -r requirements.txt
```

The experiments used Python 3.11.15, PyTorch 2.11.0 with CUDA 12.8 and an NVIDIA RTX 5000 Ada GPU (32 GB). The scripts require a CUDA GPU. ImageNet weights (torchvision, timm) and DINOv2 (`facebookresearch/dinov2`, `dinov2_vits14`, via `torch.hub`) are downloaded on first use.

### 4.3 Usage

Set the project root (outputs) and the data root (datasets, layout as in Section 3):

```bash
export DUOFUSION_PROJECT_ROOT=/path/to/project     # Windows: set DUOFUSION_PROJECT_ROOT=D:\project
export DUOFUSION_DATA_ROOT=/path/to/data-root
```

Run the steps in order. Each script finds the latest run of the previous script automatically.

```bash
# Steps 1-4: leakage audit, group-level split and retraining
python stage17b_patient_level_split.py --data-root $DUOFUSION_DATA_ROOT
python stage17c_roi_crop_qc.py
python stage17d_experiment_plan_lock.py
python stage17e_development_only_cnn_baselines.py
python stage17f_a_development_only_frozen_foundation_baselines.py
python stage17f_b_development_only_dinov2_lora.py
python stage17f_c_development_only_late_fusion.py
python stage17g_final_model_lock.py
python stage17h_single_locked_udiat_external_evaluation.py
python stage17j_revision_reporting.py
python stage17k_revision_package.py

# Step 5: multi-scale ROI fusion, selection and locked external evaluation
python stage5a_bus_uclm_manifest.py
python stage5a_crops.py
python stage5b_context_cnn_baselines.py
python stage5c_candidates.py
python stage5d_gated_fusion.py
python stage5e_select_and_lock.py
python stage5f_external_evaluation.py      # run once, after locking
python stage5g_reporting_package.py

# Step 6: additional analyses
python adim6_61_group_bootstrap_holm.py
python adim6_62_alt_thresholds.py
python adim6_63_cross_dataset_duplicates.py
python adim6_64_compute_cost.py
python adim6_extra_seeds_convnext.py
python adim6_65_homogeneous_ensembles.py
python adim6_literature_models.py
python adim6_66_literature_eval.py
python adim6_67_make_manifest.py
python adim6_67_convnext.py
python adim6_67_lora.py
python adim6_67_analysis.py
python adim6_package.py
```

Step 5 reads the group-level manifest written in Step 1. Point `DUOFUSION_V2_MANIFEST` to `stage17b_all_manifest_patient_level.csv` if it is not in the default location. Outputs are written to `<project-root>/deneyler/<stage>_outputs/run_<timestamp>/`. All hyperparameters are defined at the top of each script.

### 4.4 Earlier version

The earlier version of the study fused a ResNet50 whole-image branch, a DINOv2-LoRA branch (last 4 blocks, r = 16) and a frozen DINOv2 MLP branch (τ = 0.555) and was developed with an image-level split. In that split, 384 BUS-BRA patients had images in two development subsets, so its development estimates are optimistic. Its code is available under tag `v1.1.0`.

### 4.5 Model weights

Trained model weights are not included in this repository. They are available from the author on reasonable request.

## 5. Citation

If you use this code, please cite the article (citation details will be added after publication) and the archived software (all versions: https://doi.org/10.5281/zenodo.21400296):

> Karadeniz, A.T., Kılıç, K., Tonkal, Ö., Türkoğlu, M., Cömert, Z.: Leakage-aware development and locked external validation of a multi-scale ROI fusion model for breast ultrasound malignancy classification. Submitted to the Journal of Medical and Biological Engineering (2026).
>
> Karadeniz, A.T.: DuoFusion-BUS (software), v1.1.0. Zenodo (2026). https://doi.org/10.5281/zenodo.25197273

## 6. Contact

Alper Talha Karadeniz — Department of Software Engineering, Samsun University, Türkiye — alper.karadeniz@samsun.edu.tr
