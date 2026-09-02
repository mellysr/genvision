# PDR'dan Sonra Ne Değişti ve Neden — jüri sunumu için

**Takım NOVA (918091) · GenVision · TEKNOFEST 2026 Sağlıkta Yapay Zekâ**
Kaynak rapor: `GenVision_PDR_v2` (Haziran 2026) · Bu belge: 02.09.2026

Jürinin elindeki PDR ile finalde çalıştıracağımız kod bazı noktalarda farklı.
Bu belge her farkı **ölçümle** gerekçelendirir. Farkı biz anlatırsak metodolojik
olgunluk, jüri kendisi bulursa tutarsızlık olur.

---

## 0. Değişmeyen omurga

PDR'ın merkezî tasarım kararı **test-bilinçli eşik seçimi**ydi (§2.5): eşiği
eğitim F1'ine göre değil, şartname Bölüm 3.2'deki Benign-baskın test
kompozisyonuna yansıtılmış F1'e göre seçmek. **Bu karar aynen korundu ve
sistemin merkezinde duruyor.** Kod tarafındaki karşılığı `kansergen_core.py`
içindeki `fp_weight()` + `projected_f1()` + `pick_threshold()` üçlüsüdür.

PDR'ın "olasılık kalibrasyonuna gerek yok, kalibrasyon monotondur" görüşü de
korundu — ayrıca **ölçüldü**: izotonik ve Platt kalibrasyonu dört panelin
dördünde de zarar verdi (CFTR 0.645 → 0.570).

---

## 1. Ön işleme: "%30 üstünü at + medyanla doldur" bırakıldı

**PDR (§2.2):** eksiklik oranı %30'u aşan sütunlar atılır, kalanlar eğitim
medyanıyla doldurulur, her eksik sütun için ikili bayrak üretilir.

**Şimdi:** hiçbir kolon atılmaz, hiçbir hücre doldurulmaz; NaN modele NaN olarak
verilir (LightGBM/XGBoost/CatBoost eksik değeri natif işler).

**Neden — ölçüm:**

| Panel | 351 kolondan filtreden geçen | PDR ön işlemesiyle AUC | Doldurmasız AUC |
|---|---:|---:|---:|
| MASTER | 13 (%3,7) | 0,788 | **0,859** |
| KANSER | 14 (%4,0) | 0,891 | **0,915** |
| PAH | 14 (%4,0) | 0,705 | **0,780** |
| CFTR | 185 (%52,7) | **0,947** | 0,935 |

Örüntü nedenseldir: PDR'ın önde olduğu tek panel, filtrenin veriyi yok etmediği
tek panel olan CFTR'dir. Doğrudan A/B (tahmini test F1): doldurma MASTER'da
0,513→0,410, KANSER'de 0,663→0,546, PAH'ta 0,608→0,527 götürüyor — panel
ortalamasında ≈ **−0,08 F1**.

**Biyolojik gerekçe:** frekans kolonu boşsa bu "veri toplanamadı" değil, "bu
varyant hiçbir popülasyon veritabanında yok" demektir — nadirlik patojenite
işaretidir (ACMG **PM2**). Medyanla doldurmak o satıra "frekansı tipik varyant",
yani *benign* işareti yazar. Komite de aynı yönde uyardı (SC-II): *"0 atamanızı
tavsiye etmem; 0 başka şey, eksik başka şey."*

**Eksiklik bayrağı** da ölçüldü: hiçbir panelde kazanç vermedi, kullanılmıyor.

## 2. Model ailesi: RandomForest ve stacking kapatıldı

**PDR (§3.3):** KANSER, PAH ve CFTR'de RandomForest; MASTER'da stacking.

**Şimdi:** MASTER ve KANSER'de LightGBM+XGBoost+CatBoost olasılık ortalaması;
PAH ve CFTR'de tek LightGBM.

**Neden — ölçüm** (`deney_rf.py`, dürüst iç içe protokol, panel ortalaması):

| Kurulum | Panel ort. dürüst F1 |
|---|---:|
| Mevcut reçete | **0,607** |
| RandomForest | 0,574 |
| RandomForest + `class_weight="balanced"` | 0,562 |
| Mevcut + RF | 0,597 |
| Stacking (lgb+xgb+cat+rf) | **0,542** |

PAH'ta RF çöküyor (0,503 / AUC 0,682 — mevcut 0,627 / 0,780). PDR'ın önerdiği
`class_weight="balanced"` ayarı RF'i dört panelin üçünde daha da bozuyor.
Stacking CFTR'de 0,449'a düşüyor — bu, PDR'ın kendi Tablo 2'siyle tutarlıdır
(orada PAH-Stacking MCC 0,000 çıkmıştı, yani model tek sınıf tahmin ediyordu).

**Dürüstlük notu:** PDR yazıldığında RF ve stacking bizim arama uzayımızda hiç
yoktu; yani o seçim ölçülmüş bir eleme değil, eksik bir aramaydı. Bu boşluk
sonradan kapatıldı ve karar artık ölçüme dayanıyor.

## 3. Tek tip protokol yerine panel başına reçete

**PDR (§2.2, §2.4):** tüm panellere aynı ön işleme ve aynı doğrulama.

**Şimdi:** dört panel dört ayrı reçete (`recete.py`).

**Neden — "kapasite paradoksu" (özgün bulgu):**

| Panel | ham | +AA özellikleri | ensemble+AA | seçim |
|---|---:|---:|---:|---|
| MASTER | 0,500 | 0,513 | **0,522** | ensemble+AA |
| KANSER | 0,656 | 0,654 | **0,664** | ensemble+AA |
| PAH | **0,627** | 0,586 | 0,578 | ham |
| CFTR | **0,616** | 0,574 | 0,556 | ham |

MASTER (n=2931) ve KANSER (AUC 0,91) ek kapasiteden kazanıyor; PAH (zor sinyal)
ve CFTR (n=111) aşırı uyum yapıyor. Hocanın "dört ayrı model" vurgusunun veri
tarafındaki karşılığı budur.

## 4. CFTR'ye MASTER takviyesi (PDR'da yok)

CFTR 111 satırdır. MASTER'dan takviye eklenir; doğrulama katındaki
`Variant_ID`'ler takviye kaynağından **çıkarılır** (ID-temiz protokol).

Ölçüm: kalkansız protokol dürüst F1'i 0,679, kalkanlı 0,624 gösteriyor →
**sızıntının şişirdiği miktar 0,055**. Takviyenin gerçek katkısı F1'de +0,008
ama AUC'yi 0,868 → 0,935 çıkarıyor. Sıralama kazancı gerçek olduğu ve ölçülen
bir zarar bulunmadığı için takviye açık bırakıldı. Ayrıntı: `SIZINTI_KANITI.md`.

## 5. 🔴 Beyan edilen sayılar — CFTR 0,839 iddiası geri çekiliyor

**PDR Tablo 4** panel başına tahmini test F1'i şöyle veriyordu:

| Panel | PDR | Şimdi (dürüst) | Fark |
|---|---:|---:|---:|
| MASTER | 0,439 | **0,522** | +0,083 |
| KANSER | 0,591 | **0,664** | +0,073 |
| PAH | 0,555 | **0,627** | +0,072 |
| CFTR | **0,839** | **0,624** | **−0,215** |
| **Ortalama** | 0,606 | **0,609** | +0,003 |

Panel ortalaması neredeyse aynı, ama **kompozisyon farklı**. Üç panelde daha
iyiyiz; CFTR'de PDR'ın sayısı savunulamaz:

- PDR, n=111'lik bir panelde **özgüllük 1,000 / sıfır yanlış-pozitif** iddia
  ediyor. Bu, 21 benign örnekle ölçülmüş bir değerdir.
- Eşik iyimserliği ölçümü tam bu panelde **+0,097** şişme buldu (eşik, F1'in
  raporlandığı aynı veride seçiliyordu).
- Bağımsız kilitli-%30 holdout CFTR'de 0,637 (±0,134) verdi.

**Sunumda ve finalde beyan edilecek tek sayı: panel ortalaması F1 = 0,609.**
İki bağımsız protokolle desteklenir (iç içe 0,609 · holdout 0,611). Şişik sayı
beyan edip jüri kodu yeniden çalıştırdığında tutmaması, Şartname 7.5 altında
ciddi risktir.

## 6. PDR'ın kendi "açık iş kalemleri" — durum

PDR §4'te üç madde bırakılmıştı:

| PDR'ın maddesi | Durum |
|---|---|
| (i) Özgüllüğü artırmak için örnekleme/ağırlıklandırma | **Ölçüldü, elendi.** SMOTE ve alt-örnekleme dört panelde de zarar verdi; `class_weight` yalnız PAH'ta +0,027 |
| (ii) Eşiğin tek noktaya değil dayanıklı bir aralığa göre seçilmesi | **Yapıldı.** Eşik platosu (`threshold_band`) + `auto` sigortası; koruma katsayıları ±1,5 logit kayması taranarak 1,4/0,7 seçildi |
| (iii) Benign-baskın doğrulama bölmesiyle ampirik teyit | **Yapıldı.** `dogrulama_holdout.py`: %30 kilitli, panel ortalaması 0,611 |

## 7. PDR'da vaat edilip üretilemeyen tek şey: SHAP

PDR §2.6 ve Şekil 4 SHAP TreeExplainer ile kategori düzeyinde katkı analizi
gösteriyordu; üreten kod depoda yoktu. `shap_analiz.py` ile kapatıldı —
`shap` paketi yerine LightGBM/XGBoost/CatBoost'un yerleşik TreeSHAP çıktısı
kullanılıyor (aynı algoritma, ek bağımlılık yok, deterministik).

## 8. SHAP tablosu neden farklı çıkıyor — ölçüldü

PDR Şekil 4: kararı **evrimsel korunmuşluk (`EK_`)** yönlendiriyor —
MASTER %45,5 · KANSER %48,8 · PAH %56,0; yalnız CFTR'de frekans (`AL_`, %67,5)
baskın. Bizim hattımızda (`shap_analiz.py`, yerleşik TreeSHAP) tablo tersine:

| Panel | AL_ | AA_ | EK_ | CAT_ | en etkili 3 kolon |
|---|---:|---:|---:|---:|---|
| MASTER | **%64,9** | %13,9 | %19,4 | %1,9 | EK_7, EK_2, AAX_abs_pi |
| KANSER | **%54,8** | %17,1 | %27,4 | %0,7 | EK_9, EK_7, EK_4 |
| PAH | **%76,2** | %2,4 | %18,8 | %2,7 | EK_7, AL_26, AL_331 |
| CFTR | **%75,9** | %4,4 | %18,1 | %1,6 | EK_7, AA_1, EK_9 |

**Çelişki değil, ön işlemenin sonucu.** PDR'ın "%30 üstü eksik kolonu at"
kuralının grup grup ne bıraktığını ölçtük:

| Panel | AL_ (334) | EK_ (9) | CAT_ (6) | AA_ (2) |
|---|---|---|---|---|
| MASTER | **0/334 (%0)** | 8/9 (%89) | 3/6 (%50) | 2/2 (%100) |
| KANSER | **1/334 (%0)** | 8/9 (%89) | 3/6 (%50) | 2/2 (%100) |
| PAH | **1/334 (%0)** | 8/9 (%89) | 3/6 (%50) | 2/2 (%100) |
| CFTR | 171/334 (%51) | 8/9 (%89) | 4/6 (%67) | 2/2 (%100) |

PDR'ın modeli üç panelde `AL_` bloğunu **hiç görmemiş**; geriye neredeyse yalnız
`EK_` kalmış. "Kararı korunmuşluk yönlendiriyor" bulgusu bu yüzden modelin
biyolojik tercihini değil, filtrenin ne bıraktığını yansıtıyor. Filtrenin `AL_`
bloğunun yarısını koruduğu tek panel CFTR'dir — ve PDR'ın `AL_` baskın bulduğu
tek panel de CFTR'dir. Örüntü tesadüf değil.

Doldurmasız hatta `AL_` bloğu (ACMG **PM2** vekili: varyantın hiçbir popülasyon
veritabanında bulunmaması) dört panelde de baskın çıkıyor; `EK_7`
(phyloP100way vertebrate) ise dört panelde de en etkili tekil kolon. İki sinyal
de literatürle uyumlu (REVEL/CADD: korunmuşluk ve frekans en güçlü ayırıcılar).
