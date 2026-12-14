# DuoFusion-BUS

**A CNN–LoRA–foundation model late-fusion ensemble for breast ultrasound malignancy classification under locked external validation**

This repository contains the code of the study *"DuoFusion-BUS: a CNN–LoRA–foundation model late-fusion ensemble for breast ultrasound malignancy classification under locked external validation"* (A. T. Karadeniz, Samsun University).

Archived on Zenodo: https://doi.org/10.5281/zenodo.21400296 (all versions; v1.1.0: https://doi.org/10.5281/zenodo.25197273)

---

## 1. Overview

DuoFusion-BUS classifies breast ultrasound lesions as benign or malignant. It fuses three branches:

| Branch | Input view | Model | Training |
|---|---|---|---|
| A | Whole image, 224 × 224 | ResNet50 (ImageNet-pretrained) | Full fine-tuning |
| B | Lesion ROI, 224 × 224 | DINOv2 ViT-S/14 + LoRA (qkv and proj of the last 4 blocks, r = 16, α = 32) | LoRA adapters and MLP head (384–384–128–2) |
| C | Lesion ROI, 224 × 224 | Frozen DINOv2 ViT-S/14 class token (384-d) + MLP (384–768–256–2) | MLP only |

For each seed (0–4), the three malignancy probabilities are combined with seed-specific weights. The final probability is the mean over the five seeds, and the decision threshold is τ = 0.555.

**Locked protocol.** BUSI, BUS-BRA and BrEaST form the development pool (2,774 images: 1,941 train, 416 validation, 417 development-test). UDIAT (163 images) is the locked external test set. The architecture, preprocessing, fusion weights and threshold are fixed on development data only. UDIAT images and masks pass through the same deterministic cropping as the development images in Stage 17C, which also writes a small visual QC sheet of ROI crops. No script before Stage 17H produces UDIAT predictions or computes a UDIAT metric. UDIAT performance is measured once, in Stage 17H.

**Important.** The ROI view is built from the ground-truth lesion masks supplied with the datasets. The pipeline therefore assumes a pre-segmented lesion and is not an end-to-end automatic system.

## 2. Datasets

The datasets are not redistributed here. Download them from the original sources and follow their licenses.

| Dataset | Role | Source | Access |
|---|---|---|---|
| BUSI | Development | https://scholar.cu.edu.eg/?q=afahmy/pages/dataset (doi:10.1016/j.dib.2019.104863) | Public, research use |
| BUS-BRA | Development | https://doi.org/10.5281/zenodo.8231412 (doi:10.1002/mp.16812) | Public (Zenodo) |
| BrEaST (BREAST-LESIONS-USG) | Development | https://www.cancerimagingarchive.net/collection/breast-lesions-usg/ (doi:10.1038/s41597-024-02984-z) | CC BY 4.0 |
| UDIAT (Dataset B) | Locked external test | Yap et al., IEEE JBHI 2018 (doi:10.1109/JBHI.2017.2731873) | Not openly downloadable; request from the dataset owners |

Only the benign and malignant classes are used. The BUSI *normal* class is excluded.

Place the datasets under one data root with the following layout (this is the layout recorded in the split manifest):

```
<data-root>/
├── busi/Dataset_BUSI_with_GT/{benign,malignant}/            images + *_mask.png
├── BUSBRA/BUSBRA/Images/  and  BUSBRA/BUSBRA/Masks/
├── BREAST-LESIONS/BrEaST-Lesions_USG-images_and_masks-Dec-15-2023/BrEaST-Lesions_USG-images_and_masks/   case*.png + case*_tumor.png
└── udiat/UDIAT_Dataset_B/UDIAT_Dataset_B/{original,GT}/
```

## 3. Repository content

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

## 4. Installation

```bash
git clone https://github.com/alperkaradeniz52/breast-ultrasound-multimodal-fusion.git
cd breast-ultrasound-multimodal-fusion
pip install -r requirements.txt
```

The experiments used Python 3.12, PyTorch 2.7.0 with CUDA 12.8 and an NVIDIA RTX 5000 Ada GPU (32 GB). The scripts require a CUDA GPU. ImageNet CNN weights (torchvision) and DINOv2 (`facebookresearch/dinov2`, `dinov2_vits14`, via `torch.hub`) are downloaded on first use.

The optional USFM baseline in Stage 17F-A needs a USFM checkpoint (`USFM_latest.pth`) under `<project-root>/external_models/`. USFM is not part of the final model.

## 5. Usage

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

## 6. Methodological details

- **Preprocessing.** Images are converted to RGB, resized with bilinear interpolation so that the longer side is 224 px and zero-padded to 224 × 224. Masks are binarized at gray level 10. The lesion bounding box is enlarged by 20% of its width and height on each side, made square around its centre and clipped to the image borders before the same resizing.
- **Augmentation (CNN and LoRA branches).** Horizontal flip (p = 0.5), rotation up to ±8°, affine translation up to 3%, scaling 0.95–1.05 and colour jitter (brightness 0.08, contrast 0.12, saturation 0.02). No augmentation at validation or test time.
- **Training.** AdamW with cosine annealing. CNN: learning rate 3 × 10⁻⁴, weight decay 1 × 10⁻⁴, up to 40 epochs, patience 8. LoRA: learning rate 1 × 10⁻⁴, up to 40 epochs, patience 8. Frozen MLP: learning rate 5 × 10⁻⁴, weight decay 3 × 10⁻⁴, dropout 0.45, up to 80 epochs, patience 12. Class imbalance is handled with a WeightedRandomSampler and a class-weighted cross-entropy loss with label smoothing 0.03.
- **Model selection score.** S = 0.40·AUC + 0.30·BA + 0.20·F1 + 0.10·MCC on the development validation set.
- **Fusion.** The three best candidates of each family enter the fusion search. Triple-fusion weights are searched on a 0.1 grid that sums to 1.
- **Threshold.** 181 thresholds between 0.05 and 0.95 are scanned on the development validation set. The threshold with the highest balanced accuracy among those with sensitivity ≥ 0.75 is selected (τ = 0.555).
- **External evaluation.** 2,000 bootstrap resamples with replacement (seed 20260713). Resamples with a single class are discarded, and 95% intervals are the 2.5th and 97.5th percentiles. ECE uses 15 equal-width bins.

## 7. Known limitation of the released split

The development split is at the image level. BUS-BRA file names carry a patient code (`bus_XXXX-l/-r`), and 384 BUS-BRA patients have images in two different development subsets (172 train/validation, 167 train/development-test, 45 validation/development-test). Development validation and development-test results are therefore optimistic. The UDIAT external estimate is not affected, because UDIAT shares no patients with the development pool. A patient-level re-split with retraining is planned.

## 8. Model weights

Trained model weights are not included in this repository. They are available from the author on reasonable request.

## 9. Citation

If you use this code, please cite the article (citation details will be added after publication) and the archived software:

> Karadeniz, A.T.: DuoFusion-BUS (software), v1.1.0. Zenodo (2026). https://doi.org/10.5281/zenodo.25197273

## 10. Contact

Alper Talha Karadeniz — Department of Software Engineering, Samsun University, Türkiye — alper.karadeniz@samsun.edu.tr
