# Final Tahmin Aşaması — Araştırma Notları

Tarih: 2026-08-23

## 1. Yarışma kimliği

**TEKNOFEST 2026 Sağlıkta Yapay Zekâ Yarışması**, Üniversite ve Üzeri kategorisi.
Görev: genetik varyantların hastalığa yol açıp açmadığını (Patojenik / Benign) tahmin eden
yapay zekâ modeli geliştirmek.

## 2. Daha önce yazılmış kod var mı?

**Bu depoda yok.** Git geçmişinin tamamı tarandı (`--diff-filter=A`, tüm dallar, stash):
sadece bu oturumda üretilen 16 deney betiği, veri CSV'leri ve `tablo/` tabloları var.
Tahmin (inference) veya submission üreten hiçbir kod yok. `catboost_info/` izi de
bu oturumdaki NaN-desteği testinden kalmış artıktı, silindi.

**Dışarıda var.** Aynı yarışmaya katılan başka bir takımın açık deposu bulundu:

- `cebi101/VARIANT-GNN` — takım **XYRA3**, TEKNOFEST 2026 aynı kategori.
  - Aynı dört panel: MASTER / KANSER / PAH / CFTR
  - Aynı kolon şeması: `AL_`, `CAT_`, `EK_`, `AA_`, `Variant_ID`, `Label`
  - Yaklaşımları: XGBoost %30 + LightGBM %30 + GATv2 GNN %25 + DNN %15, üstte
    LogisticRegression stacking meta-öğrenici
  - Ön işleme: **Medyan imputation → RobustScaler → (yalnız eğitimde) SMOTE**
  - Bölme: `Variant_ID`'ye göre **grup-bilinçli** 80/20 hold-out + StratifiedGroupKFold
  - Eşik: **θ = 0.8415** (hold-out üzerinde kalibre edilmiş)
  - Bildirdikleri: **F1 = 0.8367**, MCC = 0.5112
  - Birincil metrik olarak **F1** belirtiliyor

> ⚠️ Bu bilgiler rakip bir takımın kendi dokümanından; resmî şartname değil.
> Metrik ve submission formatı **resmî şartnameden teyit edilmeli**.

## 3. Bizim yaklaşımımızla farklar

| Konu | XYRA3 | Biz |
|---|---|---|
| Eksik veri | Medyan imputation | **Doldurma yok**, NaN natif |
| Dengesizlik | SMOTE (sentetik örnek) | `scale_pos_weight` / `class_weight` |
| Bölme | Grup-bilinçli (Variant_ID) | Katmanlı (grup gerekmiyor, bkz. §4) |
| Eşik | 0.8415, kalibre | 0.50 sabit ← **düzeltilmeli** |
| Metrik | F1 | MCC ile sıraladık ← **düzeltilmeli** |

## 4. Grup-bilinçli bölme bize gerekli mi? — HAYIR (panel içi)

Kontrol edildi: **hiçbir panelde tekrarlanan `Variant_ID` yok.**

| Panel | Satır | Benzersiz Variant_ID | Tekrar |
|---|---|---|---|
| MASTER | 2931 | 2931 | 0 |
| KANSER | 388 | 388 | 0 |
| PAH | 372 | 372 | 0 |
| CFTR | 111 | 111 | 0 |

Panel içi `StratifiedKFold` doğru; grup-bilinçli bölmeye gerek yok. Mevcut 16 deneyde
sızıntı yok.

**Ama paneller arasında ciddi örtüşme var:**

| Çift | Ortak varyant | Küçük panelin yüzdesi |
|---|---|---|
| MASTER & KANSER | 246 | %63.4 |
| MASTER & PAH | 255 | %68.5 |
| MASTER & CFTR | 77 | %69.4 |
| KANSER & PAH | 0 | — |
| KANSER & CFTR | 0 | — |
| PAH & CFTR | 0 | — |

Etiket uyuşmazlığı **sıfır** — aynı varyant her iki panelde de aynı etikete sahip.

İki sonuç:
1. Alt paneller MASTER'ın yaklaşık üçte ikisi kadar onun içinde. Panelleri birleştirip
   tek model eğitirsek `Variant_ID` bazlı grup-bilinçli bölme **şart olur**.
2. **Fırsat:** CFTR'de yalnız 111 örnek var. MASTER'ın kalan 2854 varyantı ek eğitim
   verisi olarak kullanılabilir (transfer / veri artırma). Panel-özgü sinyali sulandırma
   riski var, denenmeli.

## 5. 🔴 EN KRİTİK BULGU — eğitim ve test dağılımı ters

`tablo1.csv`'deki şartname test boyutları:

| Panel | Eğitim poz% | Test poz% | Kayma | "Hepsine patojenik" test F1 | tablo3 naif→test F1 | tablo3 bilinçli→test F1 |
|---|---|---|---|---|---|---|
| MASTER | %73.3 | %14.3 | **−59.0 puan** | 0.250 | 0.315 | 0.439 |
| KANSER | %69.1 | %16.7 | **−52.4 puan** | 0.286 | 0.548 | 0.591 |
| PAH | %83.3 | %28.6 | **−54.8 puan** | 0.444 | 0.468 | 0.555 |
| CFTR | %81.1 | %16.7 | **−64.4 puan** | 0.286 | 0.647 | 0.839 |

Eğitim setinde varyantların %69–83'ü patojenik; **test setinde yalnızca %14–29'u.**
Bu 52–64 puanlık bir **önsel kayması (prior shift / label shift)**.

Bu, `tablo3`'teki çöküşü tek başına açıklıyor: MASTER'da CV F1 = 0.872 iken
test F1 = 0.315'e düşmüş. Model kötü olduğu için değil — **karar eşiği yanlış
dağılıma göre ayarlandığı için.**

Dikkat: MASTER'da naif test F1 (0.315), "hepsine patojenik de" diyen aptal
taban çizgisinin (0.250) sadece 0.065 üstünde. Yani düzeltilmemiş model neredeyse
hiçbir şey kazandırmıyor.

## 6. Bunun final koda anlamı

Asıl iş modelde değil, **kalibrasyonda**. Yapılması gerekenler:

### (a) Önsel kayması düzeltmesi (prior correction)
Şartname test oranını **bize veriyor** — test etiketlerine bakmak değil bu, meşru bilgi.
Olasılıkları eğitim önselinden test önseline taşımak:

```
odds_test = odds_egitim × [π_test/(1−π_test)] / [π_egitim/(1−π_egitim)]
```

MASTER için çarpan: (0.143/0.857) / (0.733/0.267) = 0.167/2.745 ≈ **0.061**
Yani patojenik olasılıkları ~16 kat aşağı çekmek gerekiyor.

### (b) Eşiği beklenen F1'i maksimize edecek şekilde seçmek
Düzeltilmiş olasılıklar üzerinde, out-of-fold tahminlerle, test önseli varsayımı altında
F1'i maksimize eden eşiği aramak. **Test etiketlerine asla bakmadan.**

### (c) Olasılık kalibrasyonu
Ağaç toplulukları kalibre olmayan olasılık üretir. `CalibratedClassifierCV`
(isotonic veya sigmoid/Platt) ile out-of-fold kalibrasyon, (a) ve (b)'nin
doğru çalışması için ön koşul.

### (d) Metrik değişimi
16 deneyi MCC'ye göre sıraladık; yarışma F1 ölçüyorsa sıralama **F1'e göre**
yeniden yapılmalı. Uyarı: eğitim setinde "hepsine patojenik" F1'i zaten
0.846–0.909 arası — eğitim F1'i yanıltıcı derecede yüksek görünür.
Anlamlı karşılaştırma **test önseline taşınmış** F1 ile yapılmalı.

## 7. Teyit edilmesi gerekenler

1. **Resmî şartname**: birincil metrik gerçekten F1 mi? Makro F1 mi, pozitif sınıf F1'i mi?
2. **Submission formatı**: `Variant_ID,Label` (0/1) mi, olasılık sütunu isteniyor mu?
3. **Test CSV'leri**: `YARISMA_TEST_*.csv` henüz elimizde yok.
4. **Panel başına ayrı model mi**, tek birleşik model mi isteniyor?
