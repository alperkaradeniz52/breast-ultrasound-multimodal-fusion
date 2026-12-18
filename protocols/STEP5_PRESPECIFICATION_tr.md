# Adım 5 ön kayıt (hiçbir B/C/D sonucu ve hiçbir BUS-UCLM tahmini görülmeden yazıldı)

Yazım zamanı: 2026-12-15. Bu dosya `DuoFusion_BUS_Adim5_yeni_fuzyon_plani.md` içindeki belirsiz noktaları kesinleştirir. Sonradan değiştirilmez; değişiklik gerekirse yeni sürüm ve gerekçe ayrıca günlüğe yazılır.

## Dallar ve görünümler
- Görünümler: **W** = whole_224, **R** = roi_224 (δ = 0,20, 17C), **X** = ctx_224 (δ = 0,60; aynı kare yapma, kırpma, dolgu ve 224 yeniden boyutlandırma kuralı, 17C fonksiyonlarıyla).
- Dal kayıt defteri (hepsi 5 seed, doğrulama ve iç test olasılıkları kayıtlı): CNN[aile][görünüm] (ResNet50, EfficientNet-B0, ConvNeXt-Tiny × W, R; X yeni), LoRA (17F-B'nin 3 yapılandırması), FROZEN (17F-A'nın 6 yapılandırması). Eğitilmiş v2 modelleri aynen kullanılır, yeniden eğitilmez.
- Dal başarı ölçütü: 17F-C'deki gibi seed bazında `final_val_selection_score_tuned` (S, dalın kendi doğrulama eşiğinde) ve beş seed ortalaması.

## Adaylar
- **E (mevcut)**: 17F-C'nin 45 adayı, v2 sonuçlarıyla (yeniden hesaplanmaz, yalnızca havuza girer).
- **T (tek dallar)**: kayıt defterindeki her model. Aile başına en iyi tek dal ve genel en iyi tek dal (S ortalamasına göre) raporlanır.
- **A (görüş çeşitlilikli füzyon)**: en az bir W dalı ve en az bir ROI-görünümlü dal (R, LoRA veya FROZEN). Dal kümeleri: W = ResNet50/EfficientNet-B0/ConvNeXt-Tiny whole (3), R = aynı üç mimari roi (3), L = LoRA (3), F = FROZEN'ın doğrulama S'ine göre en iyi 3'ü. Adaylar: W+R ikilileri (9), W+L (9), W+F (9), W+L+F üçlüleri (27) = 54. Ağırlık ızgarası ve eşik kuralı 17F-C ile aynı (ikili adım 0,05; üçlü adım 0,10; eşik 0,05–0,95 arası 181 nokta, duyarlılık ≥ 0,75 içinde en yüksek BA).
- **B (çok ölçekli ROI)**: X dalı = 17E ile aynı hiperparametrelerle bağlam kırpması üzerinde eğitilmiş 3 CNN ailesi × 5 seed. Tek dal olarak havuza girer. Füzyon adayları: R(fi)+X(fj) ikilileri (9) ve R(fi)+X(fj)+L* üçlüleri (L* = doğrulama S'ine göre en iyi LoRA; 9) = 18 aday (17F-C kuralları).
- **C (kapılı çok görünümlü füzyon)**: omurgalar dondurulmuş (17E, 17F-B ve B eğitimlerinin seed'e karşılık gelen en iyi kontrol noktaları), gömme çıkarımı bir kez yapılır (artırımsız). Gömme → doğrusal(256) ; kapı g = softmax(W·[z₁;z₂;z₃]); h = Σ gₖ zₖ; MLP 256–128–2. Varyantlar: **C2** = {W-CNN*, LoRA*}, **C3** = {W-CNN*, LoRA*, X-CNN*}; yıldızlı dallar = kendi grubunda doğrulama S'i en iyi aile/yapılandırma. Izgara: dropout {0,3; 0,5} × öğrenme oranı {1e-3; 3e-4}, en fazla 60 epoch, sabır 10, AdamW, ağırlık sönümü 1e-4, sınıf ağırlıklı çapraz entropi, etiket yumuşatma 0,03 (17E ile aynı), erken durdurma S'e göre. Her varyant için ızgaradan beş-seed ortalaması S'i en yüksek ayar seçilir (varyant başına bir C adayı); 8 ayarın hepsi raporlanır. Kapı ağırlıkları her örnek için kaydedilir.
- **D (kalibreli geç füzyon)**: E'nin 45 aday yapısı (v2'deki top-3 CNN/LoRA/FROZEN listeleri aynen), her dalın olasılığı seed bazında doğrulama kümesinde tek parametreli sıcaklık ölçeklemesiyle kalibre edilir (logit(p)/T, T ∈ [0,25; 5], doğrulama NLL'sini minimize eden T), sonra 17F-C kuralıyla birleştirilir. Kalibrasyon yalnızca doğrulamada öğrenilir.

## Seçim kuralı
1. Tüm füzyon adayları (E, A, B, C*, D) için beş-seed ortalama S hesaplanır. En iyi füzyon adayı F* = en yüksek S (eşitlikte doğrulama AUC). En iyi tek dal T* = tüm tek dallar arasında en yüksek S.
2. S(F*) − S(T*) ≥ 0,005 ise F* kilitlenir, değilse T*.
3. Kilit (yeni 17G): seçilen modelin seed bazında ağırlıkları/kalibrasyon/kapı parametreleri; beş seed olasılık ortalaması topluluk olasılığı; topluluk eşiği 17G ile aynı kuralla (181 nokta, duyarlılık ≥ 0,75 içinde en yüksek BA) doğrulamada.
4. İç test yalnızca raporlama: kilitli model, T* ve F* (farklıysa) arasında DeLong ve bootstrap.
5. Kilit sonrası tek değerlendirme: BUS-UCLM (birincil; hasta düzeyi küme bootstrap + görüntü düzeyi bootstrap, 2000, tohum 20260713) ve UDIAT (ikincil, daha önce iki kez kullanılmış; karara girmez). Sonuç ne çıkarsa çıksın değişiklik yok.

## UDIAT ve BUS-UCLM kuralları
- BUS-UCLM ve UDIAT hiçbir eğitim, ızgara, kalibrasyon, kapı, ağırlık veya eşik kararına girmez. İkisi için de kırpmalar (W, R, X) kilitten önce üretilebilir, ama hiçbir tahmin üretilmez ve hiçbir metrik hesaplanmaz.

## BUS-UCLM etiket ve manifest kuralı (maske renkleri tek başına incelendikten sonra, hiçbir model çıktısı olmadan yazıldı)
- Maskeler RGB'dir ve yalnızca üç renk içerir: siyah (0,0,0) arka plan, yeşil (0,255,0) benign, kırmızı (255,0,0) malign lezyon.
- Hasta kodu = dosya adının `_` öncesi dört harfli öneki (ör. `ALWI_000.png` → `ALWI`); 38 önek.
- Lezyon pikseli sayısı = yeşil + kırmızı piksel. Sayı 0 ise görüntü normaldir ve dışlanır. 0 < sayı < 20 ise (17C `EMPTY_MASK_MIN_PIXELS`) belirsiz sayılıp dışlanır ve listelenir.
- Sınıf: görüntüde herhangi bir kırmızı lezyon pikseli (≥ 20) varsa malign; yoksa ve yeşil (≥ 20) varsa benign. Hem yeşil hem kırmızı içeren görüntü (varsa) malign sayılır ve ayrıca listelenir.
- ROI kutusu: 17C ile aynı: tüm lezyon piksellerinin (L > 10) birleşiminin sınırlayıcı kutusu, kenar payı δ (R için 0,20, X için 0,60), kareleştirme, görüntü sınırına kırpma, 224 dolgulu yeniden boyutlandırma.
- Birincil analiz birimi: lezyonlu görüntü; küme birimi: hasta.
- BUS-UCLM'nin geliştirme havuzu ve UDIAT ile yakın kopya denetimi kilitten önce yapılır (17B kuralı, yalnızca raporlanır; çakışma çıkarsa görüntüler dışlanmaz, durum raporlanır ve DUR koşulu kontrol edilir).
