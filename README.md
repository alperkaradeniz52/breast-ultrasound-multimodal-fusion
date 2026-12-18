# Breast ultrasound malignancy classification under leakage-aware, locked external validation

This repository accompanies the article

> **Leakage-aware development and locked external validation of a multi-scale ROI fusion model for breast ultrasound malignancy classification**
> Alper Talha Karadeniz, Kazım Kılıç, Özgür Tonkal, Muammer Türkoğlu, Zafer Cömert (Samsun University, Türkiye)
> Submitted to the *Journal of Medical and Biological Engineering* (2026).

Archived on Zenodo: https://doi.org/10.5281/zenodo.21400296 (all versions)

> **Repository status.** The code currently in this repository is the earlier version of the study (v1.x, Stages 17B–17H, image-level split; see Section 4). The code of the group-level split, the multi-scale ROI fusion model and the additional reviewer experiments (v2) will be added in release v2.0.0. Until then, Section 2 documents the v2 protocol and results reported in the article.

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
└── udiat/UDIAT_Dataset_B/UDIAT_Dataset_B/{original,GT}/
```

## 4. Version 1 (earlier, image-level split)

The scripts in this repository implement the earlier version of the study. That version fused a ResNet50 whole-image branch, a DINOv2-LoRA branch (last 4 blocks, r = 16, α = 32) and a frozen DINOv2 MLP branch (τ = 0.555), and it was developed with an **image-level split**. Its development validation and development-test results are optimistic because of patient-level leakage (Section 4.5). It is kept for transparency and corresponds to Zenodo v1.1.0 (https://doi.org/10.5281/zenodo.25197273).

### 4.1 Repository content

| File | Purpose |
|---|---|
| `stage17b_all_manifest.csv` | Image-level split used in the paper (dataset, split, role, label, image and mask paths) |
| `stage17b_prepare_from_manifest.py` | Rebuilds the Stage 17B inputs from the manifest on a new machine |
| `stage17c_roi_crop_qc.py` | Builds the whole-image and ROI views (224 × 224) and a visual QC report |
| `stage17d_experiment_plan_lock.py` | Locks the experiment plan before any training |
| `stage17e_development_only_cnn_baselines.py` | Trains ResNet50, EfficientNet-B0 and ConvNeXt-Tiny on both views (development only) |
| `stage17f_a_development_only_frozen_foundation_baselines.py` | Frozen-feature MLP baselines (DINOv2; optional USFM and DINOv2+USFM) |
| `stage17f_b_development_only_dinov2_lora.py` | DINOv2 ViT-S/14 + LoRA training on the ROI view |
| `stage17f_c_development_only_late_fusion.py` | Pair and triple late-fusion search on development validation |
| `stage17g_final_model_lock.py` | Selects the final fusion, builds the five-seed ensemble and locks the threshold |
| `stage17h_single_locked_udiat_external_evaluation.py` | Single locked evaluation on UDIAT, bootstrap confidence intervals |
| `requirements.txt` | Python dependencies |

All hyperparameters are defined at the top of each script. Stage 17C reads UDIAT only for deterministic preprocessing and QC. No script before Stage 17H produces UDIAT predictions or computes a UDIAT metric.

### 4.2 Installation

```bash
git clone https://github.com/alperkaradeniz52/breast-ultrasound-multimodal-fusion.git
cd breast-ultrasound-multimodal-fusion
pip install -r requirements.txt
```

The experiments used Python 3.11.15, PyTorch 2.11.0 with CUDA 12.8 and an NVIDIA RTX 5000 Ada GPU (32 GB). The scripts require a CUDA GPU. ImageNet CNN weights (torchvision) and DINOv2 (`facebookresearch/dinov2`, `dinov2_vits14`, via `torch.hub`) are downloaded on first use.

The optional USFM baseline in Stage 17F-A needs a USFM checkpoint (`USFM_latest.pth`) under `<project-root>/external_models/`. USFM is not part of the final model.

### 4.3 Usage

Choose a project root for all outputs and set it as an environment variable. Every script reads it.

```bash
# Linux / macOS
export DUOFUSION_PROJECT_ROOT=/path/to/duofusion_project
# Windows (cmd)
set DUOFUSION_PROJECT_ROOT=D:\duofusion_project
```

Run the stages in order. Each stage finds the latest run of the previous stage automatically and can resume after an interruption.

```bash
python stage17b_prepare_from_manifest.py --data-root /path/to/data-root --check
python stage17c_roi_crop_qc.py
python stage17d_experiment_plan_lock.py
python stage17e_development_only_cnn_baselines.py
python stage17f_a_development_only_frozen_foundation_baselines.py
python stage17f_b_development_only_dinov2_lora.py
python stage17f_c_development_only_late_fusion.py
python stage17g_final_model_lock.py
python stage17h_single_locked_udiat_external_evaluation.py   # run once, at the very end
```

Outputs are written to `<project-root>/deneyler/<stage>_outputs/run_<timestamp>/`. Stage 17G writes `STAGE17G_FINAL_MODEL_LOCK.json`, which holds the selected components, the seed-specific fusion weights and the locked threshold. Stage 17H writes the per-sample UDIAT ensemble probabilities, the per-seed results and the bootstrap confidence intervals as CSV files. The ROC, precision–recall, calibration, operating-point and decision-curve analyses in the paper were computed from these per-sample probabilities.

### 4.4 Methodological details

- **Preprocessing.** Images are converted to RGB, resized with bilinear interpolation so that the longer side is 224 px and zero-padded to 224 × 224. Masks are binarized at gray level 10. The lesion bounding box is enlarged by 20% of its width and height on each side, made square around its centre and clipped to the image borders before the same resizing.
- **Augmentation (CNN and LoRA branches).** Horizontal flip (p = 0.5), rotation up to ±8°, affine translation up to 3%, scaling 0.95–1.05 and colour jitter (brightness 0.08, contrast 0.12, saturation 0.02). No augmentation at validation or test time.
- **Training.** AdamW with cosine annealing. CNN: learning rate 3 × 10⁻⁴, weight decay 1 × 10⁻⁴, up to 40 epochs, patience 8. LoRA: learning rate 1 × 10⁻⁴, up to 40 epochs, patience 8. Frozen MLP: learning rate 5 × 10⁻⁴, weight decay 3 × 10⁻⁴, dropout 0.45, up to 80 epochs, patience 12. Class imbalance is handled with a WeightedRandomSampler and a class-weighted cross-entropy loss with label smoothing 0.03.
- **Model selection score.** S = 0.40·AUC + 0.30·BA + 0.20·F1 + 0.10·MCC on the development validation set.
- **Fusion.** The three best candidates of each family enter the fusion search. Triple-fusion weights are searched on a 0.1 grid that sums to 1.
- **Threshold.** 181 thresholds between 0.05 and 0.95 are scanned on the development validation set. The threshold with the highest balanced accuracy among those with sensitivity ≥ 0.75 is selected (τ = 0.555).
- **External evaluation.** 2,000 bootstrap resamples with replacement (seed 20260713). Resamples with a single class are discarded, and 95% intervals are the 2.5th and 97.5th percentiles. ECE uses 15 equal-width bins.

### 4.5 Known limitation of the released split

The development split is at the image level. BUS-BRA file names carry a patient code (`bus_XXXX-l/-r`), and 384 BUS-BRA patients have images in two different development subsets (172 train/validation, 167 train/development-test, 45 validation/development-test). Development validation and development-test results are therefore optimistic. The UDIAT external estimate is not affected, because UDIAT shares no patients with the development pool. This limitation is addressed in version 2 (Section 2), which uses a group-level split and retrains all models.

### 4.6 Model weights

Trained model weights are not included in this repository. They are available from the author on reasonable request.

## 5. Citation

If you use this code, please cite the article (citation details will be added after publication) and the archived software (all versions: https://doi.org/10.5281/zenodo.21400296):

> Karadeniz, A.T., Kılıç, K., Tonkal, Ö., Türkoğlu, M., Cömert, Z.: Leakage-aware development and locked external validation of a multi-scale ROI fusion model for breast ultrasound malignancy classification. Submitted to the Journal of Medical and Biological Engineering (2026).
>
> Karadeniz, A.T.: DuoFusion-BUS (software), v1.1.0. Zenodo (2026). https://doi.org/10.5281/zenodo.25197273

## 6. Contact

Alper Talha Karadeniz — Department of Software Engineering, Samsun University, Türkiye — alper.karadeniz@samsun.edu.tr
