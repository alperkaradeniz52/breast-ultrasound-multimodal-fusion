# -*- coding: utf-8 -*-
"""
Step 6.6 - literature-style comparison models (timm, ImageNet pre-trained). Definitions are fixed in ADIM6_ON_KAYIT.md.

DeiTViTConcat : DeiT-Small + ViT-Small feature-level concatenation (Al-Tam et al., Diagnostics 2026, adapted: Small backbones,
                end-to-end fine-tuning with the project's recipe, ROI input) with the head Linear(768,1024)-BN-ReLU-Dropout(0.5)-Linear(1024,2).
HybridR26ViT  : timm vit_small_r26_s32_224 (ResNet-26 stem + ViT-S), 2-class head. A CNN-ViT hybrid reference model, NOT CTMF-Net.
The data pipeline normalises with ImageNet statistics for every model; Renorm converts to each backbone's own pre-training statistics.
"""

import os

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")   # public weights; the stored Hugging Face token of this PC has expired
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import torch
import torch.nn as nn
import timm

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
DEIT = "deit_small_patch16_224.fb_in1k"
VIT = "vit_small_patch16_224.augreg_in21k_ft_in1k"
HYB = "vit_small_r26_s32_224.augreg_in21k_ft_in1k"
LIT_MODELS = ("deit_vit_concat", "vit_r26_hybrid")


class Renorm(nn.Module):
    def __init__(self, mean_out, std_out):
        super().__init__()
        mi = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
        si = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
        mo = torch.tensor(mean_out).view(1, 3, 1, 1)
        so = torch.tensor(std_out).view(1, 3, 1, 1)
        self.register_buffer("scale", si / so)
        self.register_buffer("shift", (mi - mo) / so)

    def forward(self, x):
        return x * self.scale + self.shift


class DeiTViTConcat(nn.Module):
    def __init__(self, pretrained=True, head_dropout=0.5):
        super().__init__()
        self.deit = timm.create_model(DEIT, pretrained=pretrained, num_classes=0)
        self.vit = timm.create_model(VIT, pretrained=pretrained, num_classes=0)
        self.r1 = Renorm(self.deit.pretrained_cfg["mean"], self.deit.pretrained_cfg["std"])
        self.r2 = Renorm(self.vit.pretrained_cfg["mean"], self.vit.pretrained_cfg["std"])
        d = self.deit.num_features + self.vit.num_features
        self.head = nn.Sequential(nn.Linear(d, 1024), nn.BatchNorm1d(1024), nn.ReLU(inplace=True), nn.Dropout(head_dropout), nn.Linear(1024, 2))

    def forward(self, x):
        return self.head(torch.cat([self.deit(self.r1(x)), self.vit(self.r2(x))], dim=1))


class HybridR26ViT(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        self.net = timm.create_model(HYB, pretrained=pretrained, num_classes=2)
        self.r = Renorm(self.net.pretrained_cfg["mean"], self.net.pretrained_cfg["std"])

    def forward(self, x):
        return self.net(self.r(x))


def build_lit_model(name, pretrained=True):
    if name == "deit_vit_concat":
        return DeiTViTConcat(pretrained=pretrained)
    if name == "vit_r26_hybrid":
        return HybridR26ViT(pretrained=pretrained)
    raise ValueError(name)
