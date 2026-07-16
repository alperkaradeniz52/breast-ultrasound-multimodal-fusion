# DuoFusion-BUS Locked Ensemble

## Overview
Bu çalışma, meme ultrasonu benign–malign sınıflandırması için CNN, DINOv2-LoRA ve frozen DINOv2 özelliklerini birleştiren kilitli geç füzyon ensemble modelinin kodlarını içerir.

## Datasets
BUSI, BUS-BRA ve BrEaST geliştirme havuzu olarak kullanılmıştır.
UDIAT yalnızca kilitli dış test seti olarak kullanılmıştır.
Veri setleri telif/lisans nedeniyle bu depoda paylaşılmamaktadır.

## Protocol
Model mimarisi, hiperparametreler, füzyon ağırlıkları ve karar eşiği UDIAT dış testinden önce kilitlenmiştir.

## Main scripts
01_create_protocol_manifest.py
02_roi_preprocessing_qc.py
03_lock_experiment_plan.py
04_cnn_baselines.py
05_frozen_foundation_baselines.py
06_dinov2_lora.py
07_late_fusion_ablation.py
08_final_model_lock.py
09_locked_udiat_external_test.py
10_generate_figures_and_tables.py

## Reproducibility
Kodlar resume/checkpoint desteklidir.
Elektrik kesintisi veya eğitim durması durumunda tamamlanan aşamalar tekrar çalıştırılmaz.

## Citation
Makale kabul edildiğinde buraya DOI ve BibTeX bilgisi eklenecektir.
