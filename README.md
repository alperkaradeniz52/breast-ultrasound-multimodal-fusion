# DuoFusion-BUS Locked Ensemble

A Convolutional Neural Network (CNN)–Low-Rank Adaptation (LoRA)–Foundation late fusion model for breast ultrasound malignancy classification under locked external validation.

---

## 1. Description

This repository contains the source code for **DuoFusion-BUS**, a three-branch, five-seed late fusion ensemble for benign–malignant classification of breast ultrasound (BUS) images. The model combines:

1. A **ResNet50** whole-image CNN branch,
2. A **DINOv2 (ViT-S/14) + LoRA** branch operating on a mask-guided region of interest (ROI), and
3. A **frozen DINOv2 ROI + MLP** branch.

All design decisions (architecture, hyperparameters, preprocessing, fusion weights, and the decision threshold τ = 0.555) are **locked on the development pool** before the model is evaluated **once** on the UDIAT external test set. The repository provides the full pipeline for preprocessing, ROI generation, model training, late fusion, evaluation, and figure/plot generation.

## 2. Dataset Information

This study uses four publicly available third-party breast ultrasound datasets. **No new data were generated.** The datasets are **not redistributed** in this repository; download them from the original sources below and follow their individual license terms.

| Dataset | Role | Source (DOI / URL) | License / Access |
|---|---|---|---|
| **BUSI** | Development | https://scholar.cu.edu.eg/?q=afahmy/pages/dataset — DOI: 10.1016/j.dib.2019.104863 | Public, research use |
| **BUS-BRA** | Development | https://doi.org/10.5281/zenodo.8231412 — article DOI: 10.1002/mp.16812 | Public (Zenodo); cite the source paper; distributed by PEB/COPPE-UFRJ |
| **BrEaST (BREAST-LESIONS-USG)** | Development | https://www.cancerimagingarchive.net/collection/breast-lesions-usg/ — DOI: 10.1038/s41597-024-02984-z | CC-BY 4.0 |
| **UDIAT (Dataset B)** | Locked external test | Yap et al. 2017 — DOI: 10.1109/JBHI.2017.2731873 | Not openly downloadable; obtained from the dataset owners upon request |

Expected local layout after download (adjust paths in the config as needed):

```
data/
  BUSI/     {benign,malignant}/  images + *_mask.png
  BUS-BRA/  images + masks
  BrEaST/   images + masks
  UDIAT/    images + GT/ (ground-truth masks)
```

Only **benign** and **malignant** classes are used (the BUSI *normal* class is excluded).

## 3. Code Information

```
.
├── README.md
├── requirements.txt
├── config/               # dataset paths, split seeds, hyperparameters
├── src/
│   ├── preprocessing.py  # whole-image + mask-guided ROI generation (δ = 0.10 margin, 224×224)
│   ├── datasets.py       # data loading, splits, augmentation
│   ├── models/
│   │   ├── resnet_branch.py
│   │   ├── dinov2_lora_branch.py
│   │   └── dinov2_frozen_mlp_branch.py
│   ├── train.py          # per-branch, per-seed training
│   ├── fusion.py         # seed-specific late-fusion weight search + ensembling
│   ├── evaluate.py       # metrics, bootstrap CIs, locked external test
│   ├── ablation.py       # component-level and seed-level ablation
│   └── plots.py          # ROC, PR, calibration, confusion matrix, DCA figures
└── results/              # generated metrics and figures
```

> **Note:** Adapt the file/folder names above to match your actual repository structure before submission.

## 4. Usage Instructions

```bash
# 1. Clone and enter the repository
git clone https://github.com/alperkaradeniz52/breast-ultrasound-multimodal-fusion.git
cd breast-ultrasound-multimodal-fusion

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download the datasets (see Section 2) and set their paths in config/

# 4. Preprocess (whole-image + ROI views)
python src/preprocessing.py --config config/default.yaml

# 5. Train all branches for seeds 0-4
python src/train.py --config config/default.yaml

# 6. Determine fusion weights and build the locked ensemble (threshold τ = 0.555)
python src/fusion.py --config config/default.yaml

# 7. Evaluate on development sets and the locked UDIAT external test
python src/evaluate.py --config config/default.yaml

# 8. Reproduce ablation studies and figures
python src/ablation.py --config config/default.yaml
python src/plots.py --config config/default.yaml
```

## 5. Requirements

- Python 3.12 (as used in the paper; adjust if you rerun on another version)
- PyTorch (with CUDA for GPU training)
- torchvision
- timm  (DINOv2 ViT-S/14 backbone)
- peft  (LoRA adaptation)
- scikit-learn
- numpy, pandas
- matplotlib
- pillow, opencv-python

Install with `pip install -r requirements.txt`. Fixed random seeds (0–4) are used for reproducibility.

> **Computing environment used in the paper:** operating system Windows 11; GPU NVIDIA RTX 5000 Ada Generation (32 GB GDDR6 ECC VRAM); 32 GB system RAM; developed in Visual Studio Code with Python 3.12; PyTorch 2.7.0 with CUDA 12.8.

## 6. Methodology

1. **Preprocessing / ROI generation.** Two views per image: (a) whole image resized to 224×224; (b) mask-guided ROI from the ground-truth lesion mask, expanded by δ = 0.10, squared, and resized to 224×224. ImageNet normalization; training-time augmentation (horizontal flip, small rotation, brightness/contrast jitter) applied only during training.
2. **Branches.** ResNet50 (whole image); DINOv2 ViT-S/14 with LoRA on the last 4 blocks (r = 16) on the ROI; frozen DINOv2 features + MLP (768–256–2) on the ROI.
3. **Training.** AdamW, class-weighted cross-entropy with label smoothing (ε = 0.03) and WeightedRandomSampler to address class imbalance.
4. **Model selection.** Composite score S = 0.40·AUC + 0.30·BA + 0.20·F1 + 0.10·MCC on the development-validation set.
5. **Late fusion.** Seed-specific weighted average of the three branch probabilities (0.1-step search, weights sum to 1); final ensemble = mean over 5 seeds.
6. **Locking.** Architecture, preprocessing, fusion weights, and threshold (τ = 0.555) frozen on development data; UDIAT evaluated once.
7. **Evaluation.** AUC, accuracy, balanced accuracy, sensitivity, specificity, precision, F1, MCC, Brier, log-loss, ECE; 95% CIs via stratified bootstrap (2,000 resamples); operating-point and decision-curve analysis for reporting only.

## 7. Citation

If you use this code, please cite:

> Karadeniz, A. T. (2025). DuoFusion-BUS Locked Ensemble: A Convolutional Neural Network (CNN)–Low-Rank Adaptation (LoRA)–Foundation Late Fusion Model for Breast Ultrasound Malignancy Classification Under Locked External Validation. *PeerJ Computer Science* (under review).

Code archive: DOI 10.5281/zenodo.21400297

Please also cite the original dataset papers (BUSI, BUS-BRA, BrEaST, UDIAT) listed in Section 2.

## 8. License

[Specify a license, e.g., MIT for the code.] The third-party datasets are **not** covered by this license and remain subject to the terms of their respective owners (see Section 2).
