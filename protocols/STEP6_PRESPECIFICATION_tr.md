# Adım 6 ön kayıt (6.5 ve 6.6 eğitimlerinden önce yazıldı)

Yazım zamanı: 2026-12-15. Bu dosya `DuoFusion_BUS_Adim6_hakem_duzeltmeleri_plani.md` içindeki belirsiz noktaları kesinleştirir. Kilitli model (5E `run_20261215_171808`) ve BUS-UCLM/UDIAT dışında hiçbir karar bu işlerden etkilenmez. Yeni eşikler yalnızca doğrulama kümesinde seçilir.

## 6.5 Üye sayısı eşitlenmiş homojen topluluk
- Yeni eğitimler: ConvNeXt-Tiny × {roi_224, ctx_224} × seed 5–14 (20 koşu). Betik: Stage 5B/17E kopyası; hiperparametreler 17E'nin ConvNeXt-Tiny yapılandırmasıyla birebir aynı (lr 3e-4, ağırlık sönümü 1e-4, etiket yumuşatma 0,03, 40 epoch, sabır 8, toplu işlem 24, sınıf ağırlıklı çapraz entropi + WeightedRandomSampler, aynı artırma). Seed 0–4 mevcut v2 (roi) ve 5B (ctx) eğitimleridir.
- Topluluklar (15 üye): (a) 15 × ConvNeXt ROI (olasılık ortalaması), (b) 15 × ConvNeXt bağlam, (c) 15 × (ROI + bağlam; her seed için ağırlık, 17F-C ikili ızgarası (adım 0,05) ve kuralıyla yalnızca doğrulamada seçilir; seed 0–4 için Adım 5'in "RX" ablasyonundaki ağırlıklar).
- Eşik: 17G kuralı (181 nokta 0,05–0,95, duyarlılık ≥ 0,75 içinde en yüksek BA), 15 üyenin ortalama olasılığı üzerinde, doğrulamada.
- Karşılaştırma: kilitli üçlü füzyonla (15 model: 5 ROI + 5 bağlam + 5 LoRA); AUC, BA, duyarlılık, özgüllük; DeLong + Holm (üç karşılaştırma); iç test için grup düzeyi, BUS-UCLM için hasta düzeyi, UDIAT için görüntü düzeyi bootstrap AUC fark aralığı (2000, tohum 20260713).

## 6.6 Aynı protokolde literatür modelleri (eğitimden önce yazıldı, 2026-12-16)

### Kod erişilebilirliği (web araştırması, 2026-12-16)
- CTMF-Net (CNN ve transformer çok aşamalı füzyon ağı): resmi kod deposu bulunamadı; yalnızca özet düzeyinde tanım var (iki dal, her aşama sonrası özellik etkileşim modülü). Ayrıntılı mimari olmadığından sadık yeniden uygulama yapılmayacak.
- Al-Tam vd., Diagnostics 2026, 16(4):622: kod bağlantısı ve kod beyanı yok. Yöntem (makale metninden): DeiT ve ViT-Base/16 (in21k) omurgalarının özellik düzeyinde birleştirilmesi (concatenation), omurgalar dondurulmuş, eğitilebilir baş: yoğun 1024, batch normalization, dropout 0,5, çıkış katmanı; tam görüntü girdisi (ROI yok); AdamW, öğrenme oranı 1e-4, ağırlık sönümü 4e-5.
- Wang L. (2026) kıyaslaması: tek bir makale olarak doğrulanamadı; olası aday Diagnostics 2026, 16(10):1537; kod bağlantısı görünmedi. Kullanılmayacak.

### Seçilen iki model (kod yok → makale tanımına sadık yeniden uygulama; sapmalar açık)
1. **DeiT-S + ViT-S özellik birleştirmeli ağ (Al-Tam tarzı).** timm `deit_small_patch16_224.fb_in1k` ve `vit_small_patch16_224.augreg_in21k_ft_in1k` omurgaları (ImageNet ön eğitimli, sınıflandırma katmanı yok); [DeiT özelliği 384 ; ViT özelliği 384] birleştirilir (768); baş: Linear(768,1024) – BatchNorm1d – ReLU – Dropout(0,5) – Linear(1024,2). Sapmalar: (i) makalede Base boyutlu ViT ve dondurulmuş omurga, burada Small boyutlar ve projenin eğitim tarifiyle uçtan uca ince ayar (diğer tüm modellerle aynı protokol); (ii) makalede etkinleştirme işlevi belirtilmemiş, ReLU varsayıldı; (iii) girdi tam görüntü yerine ROI (δ = 0,20).
2. **CNN–ViT hibrit referans modeli.** timm `vit_small_r26_s32_224.augreg_in21k_ft_in1k` (ResNet-26 gövdesi + ViT-S, ImageNet ön eğitimli), timm başlığı 2 sınıfa değiştirilmiş. CTMF-Net yeniden uygulaması DEĞİLDİR; "CNN–ViT hibrit referans model" olarak adlandırılacak.

### Protokol (tüm modeller için)
- Aynı bölme (hasta/grup düzeyi), girdi roi_224 (δ = 0,20, 224×224), 17E veri hattı: aynı artırma (yatay çevirme, ±8° dönme, %3 öteleme, 0,95–1,05 ölçek, renk oynatma), WeightedRandomSampler + sınıf ağırlıklı çapraz entropi, etiket yumuşatma 0,03, AdamW, kosinüs çizelgesi (eta_min = lr/100), en fazla 40 epoch, sabır 8, toplu işlem 32, ağırlık sönümü 1e-4, AMP. Girdi ImageNet istatistikleriyle normalleştirilir ve modelin kendi ön eğitim istatistiklerine (ViT-S ve hibrit: ort. 0,5, ss 0,5) ağın ilk katmanında dönüştürülür.
- Seed 0–4. Öğrenme oranı ızgarası (önceden sabit): {1e-4, 3e-5} her model için; seçim yalnızca doğrulamada, beş seed ortalama S (0,40 AUC + 0,30 BA + 0,20 F1 + 0,10 MCC) ile; eşitlikte doğrulama AUC.
- Topluluk ve eşik: seçilen lr için beş seed'in olasılık ortalaması; eşik 17G kuralıyla doğrulamada.
- Değerlendirme: iç test, BUS-UCLM, UDIAT (yalnızca puanlama; hiçbir seçimde kullanılmaz); kilitli füzyonla karşılaştırma: AUC, BA, duyarlılık, özgüllük; DeLong + Holm (iki karşılaştırma); iç test için grup, BUS-UCLM için hasta, UDIAT için görüntü düzeyi paired bootstrap AUC farkı (2000, tohum 20260713). Doğrulamada herhangi bir seed × yapılandırma AUC < 0,70 ise durulur ve rapor edilir.
- Çıkarım denetimi: dış verilere dokunmadan önce çıkarım kodu geliştirme doğrulama kümesinde kayıtlı tahminlerle karşılaştırılır.
