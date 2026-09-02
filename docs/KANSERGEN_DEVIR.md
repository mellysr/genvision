# KanserGen — Proje Devir Dokümanı (Claude Code için)

> Bu doküman projeyi yeni bir Claude Code oturumuna taşımak için yazıldı. Buradaki
> her sayı eğitim verisi üzerinde ÖLÇÜLMÜŞTÜR — tahmin değil.
>
> **Sürüm 2 (15.08.2026).** Sürüm 1'in "yapılacaklar" listesindeki altı maddenin
> hepsi ölçüldü. **Üçü sürüm 1'in beklentisini çürüttü.** Ayrıca üretim kodunda
> final günü kesin çökme yaratacak bir hata bulundu. Sürüm 1'de yanlış çıkan her
> yer aşağıda "SÜRÜM 1'DE YANLIŞTI" diye işaretli.

---

## 0. HIZLI BAŞLANGIÇ

TEKNOFEST 2026 Sağlıkta Yapay Zeka (Üniversite ve Üzeri) için genetik varyant
patojenite sınıflandırması. Kullanıcı (Berat) bir üniversite takımında.

**En kritik 4 kural:**
1. **NaN'ı ASLA doldurma.** Eksiklik biyolojik sinyal (ACMG PM2).
2. **SMOTE / sentetik veri KULLANMA.** Her panelde zarar verdiği ölçüldü.
3. **Eşiği eğitim değil TEST dağılımına göre kalibre et** (+0.10 F1).
4. **Her panele aynı boru hattını uygulama.** Ölçüldü: gelişmiş özellikler ve
   ensemble büyük/kolay panellerde kazandırır, küçük/zor panellerde ZARAR verir.
   Dört panel dört ayrı reçete ister (bkz. `recete.py`).

**Sağlık kontrolü:**
```bash
cd ~/kansergen
python3 -c "import pandas as pd; [print(p, pd.read_csv(f'veri/YARISMA_TRAIN_{p}.csv').shape, round(pd.read_csv(f'veri/YARISMA_TRAIN_{p}.csv')['Label'].mean(),2)) for p in ['MASTER','KANSER','PAH','CFTR']]"
# beklenen: MASTER (2931,353) 0.73 | KANSER (388,353) 0.69 | PAH (372,353) 0.83 | CFTR (111,353) 0.81
```

---

## 1. YARIŞMA — HEDEF

Varyantlar **Patojenik** (Label=1) mi **Benign** (Label=0) mi?

**Dört ayrı panel, dört ayrı model** (hoca 10+ kez tekrarladı):
MASTER (genel havuz) · KANSER (kalıtsal kanser) · PAH (fenilketonüri) ·
CFTR (kistik fibrozis).

**Değerlendirme:** patojenik sınıf için F1; dört panelin F1 ortalaması; bu ortalama
toplam puanın %90'ı (kalan %10 sunum). Çıktı **ikili etiket** (0/1), olasılık değil.

**Takvim:** Final Ağustos-Eylül 2026, TEKNOFEST Şanlıurfa 30 Eylül-4 Ekim 2026.

---

## 2. VERİNİN YAPISI

### 2.1. Boyutlar ve dağılım

| Panel | Eğitim n | Patojenik | Benign | Eğitim priorü | **Test priorü** |
|-------|---------:|----------:|-------:|--------------:|----------------:|
| MASTER | 2931 | 2149 | 782 | %73 | **%14** |
| KANSER | 388 | 268 | 120 | %69 | **%17** |
| PAH | 372 | 310 | 62 | %83 | **%29** |
| CFTR | 111 | 90 | 21 | %81 | **%17** |

Test kompozisyonu (şartname 3.2): MASTER 500/3000, KANSER 100/500, PAH 100/250,
CFTR 20/100.

Eğitim patojenik-ağırlıklı, test benign-ağırlıklı. Bu terslik kasıtlı ("Klinik
Stres Testi") ve tüm stratejinin merkezinde.

### 2.2. Kolonlar

`Variant_ID` (modele konmaz), `Label` (hedef), 351 gizli isimli özellik:
`AL_` 334 · `EK_` 9 · `CAT_` 6 · `AA_` 2.

### 2.3. Gizli kolonların çözümü

**AL_ = popülasyon frekansı.**
> **SÜRÜM 1'DE YANLIŞTI:** "334 kolon = popülasyon × metrik × veritabanı; içinde
> allel sayımı ve homozigot sayısı var" deniyordu. Ölçüm: **334 kolonun 333'ü
> [0,1] aralığında ondalık (frekans); tek tamsayı kolon `AL_185` tüm satırlarda
> 264690 (sabit, toplam örneklem).** Blokta sayım/homozigot metriği YOK. Bu yüzden
> sürüm 1'in önerdiği "maks homozigot sayısı" özelliği türetilemez.

Doluluk oranları 7 kümede toplanıyor (105/120/40/24/18/11/10 kolon) — bunlar farklı
veritabanı/popülasyon grupları. Minimum değerler 1e-34 gibi absürt derecede küçük,
yani bunlar ham allel frekansı değil, türetilmiş/dönüştürülmüş büyüklükler.

**Önemli:** AL_ bloğunda *varlık/yokluk* (%66-67 AUC) *büyüklükten* (%54-58 AUC)
çok daha güçlü. Yani ACMG PM2 (yokluk) bu veride BA1/BS1'den (yüksek frekans) baskın.

**CAT_:** CAT_1 = gnomAD popülasyonu (`gnomADe_NFE`...), CAT_2 = AllofUs
popülasyonu, CAT_3/4/5 = arkaik genom genotipi (`G/G`, `./.`), CAT_6 = dizileme
kalite bayrağı (`segdup`, `lcr`).
> **SÜRÜM 1'DE YANLIŞTI:** "CAT_3≈CAT_4≈CAT_5, MASTER'da %87 aynı". Ölçüm:
> MASTER'da **%99.9-100**, diğer üç panelde **%100**. Yani CAT_4 ve CAT_5 tam kopya,
> güvenle atılabilir.

**EK_ = evrimsel korunmuşluk.** Sürüm 1 "muhtemelen GERP/phyloP ama hangisi
bilinemez" diyordu. Değer aralıkları dbNSFP'nin belgelenmiş maksimumlarıyla
**birebir** eşleşiyor:

| Kolon | Aralık | Muhtemel karşılık | Kanıt |
|-------|--------|-------------------|-------|
| EK_1 | 0.856 … **6.170** | GERP++ **NR** (nötr oran, hep pozitif) | maks 6.17 |
| EK_2 | −11.90 … **6.170** | GERP++ **RS** (reddedilen ikame) | maks 6.17, min ≈ −12.3 |
| EK_4/5/6 | 0 … 1 | **phastCons** (olasılık, sınırlı) | [0,1] sınırı |
| EK_7 | −3.32 … **10.003** | **phyloP100way vertebrate** | maks 10.003 |
| EK_8 | −5.72 … **0.756** | **phyloP17way primate** | maks 0.756 |
| EK_3, EK_9 | −11.4…7.0 / −20.0…11.9 | phyloP ailesi, hangisi belirsiz | — |

Üç bağımsız birebir maksimum eşleşmesi (6.17, 10.003, 0.756) tesadüf değil. Rapora
"dbNSFP korunmuşluk skorları; aralık parmak izleriyle eşleştirildi" yazılabilir;
EK_3/EK_9 için "belirsiz" demek gerekir.

Tekil güç (MASTER): EK_7 0.712 > EK_9 0.657 > EK_2 0.650 > EK_3 0.628 > EK_4 0.617.

**AA_1/AA_2 = referans/alternatif amino asit** (tek harf).
Sürüm 1'de atlanmış detaylar:
- `AA_2` içinde **`*` = stop kodon** (nonsense varyant, ACMG **PVS1** — en güçlü
  patojenik kriter). MASTER'da 5 satır.
- İki harfli değerler (`SV`, `TH`, `RI`...) = delins/çoklu kalıntı, her biri 1 satır.
- **Sinonim (AA_1==AA_2) varyant HİÇ YOK** — veri seti sadece missense/nonsense.

---

## 3. EKSİK DEĞERLER — EN KRİTİK BULGU (değişmedi)

Boşluk rastgele değil, patojeniğe kayıyor. En boş satırların (<%15 dolu) patojenik
oranı: MASTER %82, KANSER %84, PAH %93, CFTR %100 (panel genelleri %69-83).
Bir varyant hiçbir veritabanında yoksa nadirdir; nadirlik patojenite işaretidir
(**ACMG PM2**).

Sadece eksiklik maskesiyle kurulan model bile ayırt edici: AUC MASTER 0.79 /
KANSER 0.88 / PAH 0.75 / CFTR 0.87.

%30 eksik-filtre + medyan doldurma vs ham NaN (tahmini test F1): MASTER
0.410→**0.513**, KANSER 0.546→**0.663**, PAH 0.527→**0.608**, CFTR 0.593→**0.615**.

**Yapma:** boş satır silme, 0 atama, SMOTE, imputation.

---

## 4. SINIF DENGESİZLİĞİ (değişmedi)

| Panel | Baseline | Class weight | Undersample | SMOTE |
|-------|---------:|-------------:|------------:|------:|
| MASTER | 0.507 | 0.510 | 0.493 | 0.431 |
| KANSER | 0.645 | 0.637 | 0.629 | 0.605 |
| PAH | 0.590 | **0.617** | 0.580 | 0.460 |
| CFTR | 0.628 | 0.580 | 0.286 | 0.391 |

**SMOTE her panelde zararlı** (−0.05 ila −0.24). Dengesizliği veriyi bozarak değil
EŞİKLE çöz.

---

## 5. KARAR EŞİĞİ — ASIL SKOR KALDIRACI

FP maliyet katsayısı (test/eğitim prior oranı): MASTER 16.5× · KANSER 11.2× ·
PAH 12.5× · CFTR 21.4×. Bu yüzden eğitim F1'i değil, test kompozisyonuna
yansıtılmış F1 maksimize edilir (`fp_weight` + `pick_threshold`).

Naif 0.50 vs kalibre eşik: panel başına ~+0.10 F1.

### 5.1. YENİ: eşik seçimi İYİMSERLİK yaratıyor — ölçün

Tüm raporlarda eşik, F1'in raporlandığı **aynı** OOF tahminleri üzerinde seçiliyor.
Eşik tek serbest parametre ama F1 ona çok duyarlıysa bu ciddi şişme yaratır.

İç içe (nested) protokol: OOF tahminler 5 parçaya bölünür, eşik dört parçada
seçilir, F1 beşincide ölçülür (20 tekrar). `teshis_iyimserlik.py`.

| Panel | ham F1 | +AA F1 | ENS+AA F1 | ham dürüst | +AA dürüst | ENS+AA dürüst |
|-------|-------:|-------:|----------:|-----------:|-----------:|--------------:|
| MASTER | 0.505 | 0.521 | 0.528 | 0.500 | 0.513 | **0.522** |
| KANSER | 0.664 | 0.683 | 0.678 | 0.656 | 0.654 | **0.664** |
| PAH | 0.623 | 0.608 | 0.596 | **0.627** | 0.586 | 0.578 |
| CFTR | 0.645 | 0.647 | 0.628 | **0.616** | 0.574 | 0.556 |

İyimserlik MASTER'da 0.006 (ihmal edilebilir), CFTR'de 0.072'ye kadar çıkıyor.
**Rapora ve sunuma DÜRÜST sütunu yazın.** Ham sütuna bakıp karar vermek KANSER'de
"+AA iyi" dedirtiyor; dürüst sütunda o avantaj yok.

### 5.2. Eşiğin kırılganlığı panele göre çok değişiyor

`teshis_esik.py` ile ölçüldü — eşiği 0.05 kaydırmanın maliyeti:

| Panel | plato genişliği | 0.05 kaymanın maliyeti |
|-------|----------------:|-----------------------:|
| KANSER | ızgaranın %14'ü | 0.010 (sağlam) |
| MASTER | %12 | 0.115 |
| PAH | **%1** | 0.062 (jilet gibi) |
| CFTR (takviyesiz) | **%1**, band genişliği 0.00 | 0.013 |

PAH'ta özellik ekledikçe AUC yükseliyor (0.780→0.803) ama F1 yükselmiyor —
darboğaz model değil, eşik. CFTR'de takviye bu sorunu çözdü (band 0.00 → 0.59-0.97).

### 5.3. Kalibrasyon kayması sigortası — parametreleri ölçüldü

`simulasyon_final.py --karsilastir` ile logit kayması −1.5…+1.5 taranarak
(dört panel ortalaması):

| kayma | fixed | auto | rate |
|------:|------:|-----:|-----:|
| −1.5 | 0.475 | 0.568 | 0.593 |
| −1.0 | 0.543 | 0.576 | 0.593 |
| 0.0 | **0.618** | **0.618** | 0.593 |
| +1.0 | 0.557 | 0.565 | 0.593 |
| +1.5 | 0.533 | 0.553 | 0.593 |

- `rate` kaymadan tamamen bağımsız (düz 0.593) — tasarlandığı gibi.
- `auto` her noktada `fixed`'e eşit veya ondan iyi → **varsayılan doğru seçim**.
- Kırılma noktası: kayma ±0.5 logit'i aşarsa `rate` öne geçer.

Koruma katsayısı taraması:

| HI / LO | kaymasız | en kötü | ortalama |
|---------|---------:|--------:|---------:|
| 1.8 / 0.55 (eski) | 0.618 | 0.553 | 0.578 |
| **1.4 / 0.7 (seçilen)** | 0.617 | 0.571 | 0.583 |
| 1.15 / 0.85 | 0.610 | **0.584** | **0.593** |

Test setinin eğitimden çok farklı davranacağından şüphelenirseniz 1.15/0.85'e
çekin — `predict2.py`'da tek satır.

---

## 6. VARIANT_ID BAĞI (doğrulandı, duruş değişmedi)

Yeniden ölçüldü, sürüm 1'in sayıları **birebir doğrulandı**: KANSER 246, PAH 255,
CFTR 77 ortak = **578, sıfır etiket çelişkisi**. Özellikler aynı DEĞİL (%39-45).

**Yeni bulgu:** alt paneller birbirleriyle **hiç** kesişmiyor (KANSER∩PAH =
KANSER∩CFTR = PAH∩CFTR = 0); örtüşme yalnızca MASTER'la. MASTER'da ID tekrarı yok.

**Karar (değişmedi):** ID-arama ANA sinyal değil, OPSİYONEL sigorta; final günü
test ID'leri örtüşürse açılır. Berat'ın "ID'ye körü körüne güvenme" duruşu doğru.

**Paneller arası olasılık havuzlama KALDIRILDI** (predict2.py'da yok). Gerekçe:
"aynı ID = aynı özellik" varsayıyordu, ölçüm bunu çürüttü.

---

## 7. MODEL SEÇİMİ — SÜRÜM 1'İN KARARI YANLIŞTI

> **SÜRÜM 1'DE YANLIŞTI:** "LGB/XGB/Cat birbirine çok yakın → ensemble mantıklı →
> **panel başına 3'lü boosting ensemble**." Bu her panele uygulanınca ZARAR veriyor.

Ölçüm (tahmini test F1):

| Varyant | MASTER | KANSER | PAH | CFTR | ORT |
|---------|-------:|-------:|----:|-----:|----:|
| lgb ham | 0.505 | 0.664 | **0.623** | **0.645** | 0.609 |
| lgb +AA +sabit | 0.521 | **0.683** | 0.608 | 0.647 | 0.615 |
| ENS ham | 0.513 | 0.660 | 0.599 | 0.624 | 0.599 |
| ENS +AA +sabit | **0.528** | 0.678 | 0.596 | 0.628 | 0.607 |
| ENS +AA +sabit +maske | 0.521 | 0.681 | 0.602 | 0.628 | 0.608 |

**Ensemble yalnızca MASTER'da yardımcı.** KANSER/PAH/CFTR'de zarar veriyor.
Aynı örüntü AA özelliklerinde de var. Yani sorun "hangi model" değil, **kapasite**:
büyük/kolay paneller ek kapasiteden kazanıyor, küçük/zor paneller aşırı uyum yapıyor.

Maske (NaN göstergesi) özellikleri de kazandırmadı — sürüm 1'in "MASTER+PAH'a maske
ekle" reçetesi bu protokolde doğrulanmadı.

---

## 8. SÜRÜM 1'İN "YAPILACAKLAR" LİSTESİ — HEPSİ ÖLÇÜLDÜ

| # | Madde | Sürüm 1 beklentisi | ÖLÇÜM SONUCU |
|---|-------|--------------------|--------------|
| 1 | AA_ → Grantham | "EN UMUT VERİCİ, **PAH'ı kurtarabilir**" | ✗ **ÇÜRÜTÜLDÜ.** PAH, AA'nın zarar verdiği TEK panel (dürüst 0.627→0.586). Kazanç MASTER'da (+0.013). |
| 2 | AL_ özetleme | "sadeleştirme + PAH kazancı" | ✗ Kazanç yok (ort 0.609→0.595). Ama: 334 kolon→46 özellik, kayıp 0.012, koşum 5× hızlı. |
| 3 | EK_ etkileşimleri | — | Ayrı test edilmedi; EK_ blok analizi Bölüm 2.3'te (kolonlar tanımlandı). |
| 4 | Olasılık kalibrasyonu | "eşik sağlamlığı için" | ✗ **ÇÜRÜTÜLDÜ.** İzotonik ve Platt her panelde ZARAR verdi (CFTR 0.645→0.570). |
| 5 | Ensemble + maske reçetesi | "üretime işle" | Kısmen: ensemble sadece MASTER/KANSER'e işlendi, maske hiç işlenmedi (Bölüm 7). |
| 6 | CFTR MASTER takviyesi | "0.60→0.80 sızıntı mı?" | ✓ **EVET, çoğu sızıntıydı.** Aşağıya bak. |

### Madde 6 ayrıntısı — CFTR takviyesi

| protokol | raporlanan | dürüst | AUC |
|----------|-----------:|-------:|----:|
| A) takviye yok | 0.645 | 0.616 | 0.868 |
| B) takviye, ID filtresiz | 0.744 | 0.679 | 0.942 |
| C) takviye, ID-temiz | 0.722 | 0.624 | 0.935 |

Sızıntının şişirdiği: **+0.055**. Takviyenin gerçek F1 katkısı: **+0.008**
(n=111'de sapma ±0.17 — gürültü sınırında).

**AMA:** AUC kazancı temiz protokolde bile büyük (0.868→0.935) ve eşik platosunu
0.00'dan 0.59-0.97'ye genişletti. Sıralama kazancı daha güvenilir sinyal olduğu ve
ölçülen zarar bulunmadığı için takviye **AÇIK** bırakıldı.

---

## 9. ÜRETİM KODUNDA BULUNAN İKİ HATA

### 9.1. `predict.py` final günü KESİN çökerdi (kritik)

`predict.py:119` tanımsız `RATE_GUARD` değişkenini kullanıyordu (tanımlı olan
`GUARD_HI`/`GUARD_LO` idi). Varsayılan `--strateji auto` bu satırı **her koşuda**
değerlendirdiği için script `NameError` ile çökerdi. Final günü tek çalıştırılacak
script buydu.

### 9.2. Sigorta yanlış büyüklükle karşılaştırıyordu

`auto` modu, sabit eşiğin ürettiği pozitif oranı `rate_target` ile
karşılaştırıyordu. Ama `rate_target` F1-optimal *seçim* oranıdır, beklenen
prevalans değil (PAH'ta %49'a karşı %29). Doğrusu: sabit eşiğin test
kompozisyonunda üreteceği **beklenen pozitif oran** (`expected_pos_rate`, artık
eğitimde hesaplanıp artefakta yazılıyor).

---

## 10. DOSYA HARİTASI

```
veri/                     4 CSV (MASTER 2931 / KANSER 388 / PAH 372 / CFTR 111)

kansergen_core.py         çekirdek: load/encode/fp_weight/pick_threshold/bootstrap
aa_ozellik.py             AA_ türevleri: Grantham 20x20, BLOSUM62, hidropati/hacim/
                          polarite/yük farkları, stop-kodon ve delins bayrakları
al_ozellik.py             AL_ blok özeti: maks/log/doluluk, ACMG BA1/BS1 sayaçları,
                          doluluk kümesi (veritabanı vekili) başına özet
recete.py                 PANEL BAŞINA REÇETE + gerekçesi  <-- kararların merkezi

deney.py                  ölçüm koşumu (OOF, çoklu tohum, paralel katlar)
deney_aa.py / deney_al.py / deney_final.py / deney_cftr.py   tekil deneyler
teshis_esik.py            eşik duyarlılığı + izotonik/Platt kalibrasyon
teshis_iyimserlik.py      iç içe protokolle DÜRÜST F1
simulasyon_final.py       final günü simülasyonu + kayma stres testi

train2.py                 eğitim + kalibrasyon -> artefakt   (final günü ÇALIŞMAZ)
predict2.py               final günü tahmin (~3 sn)
artefakt/                 modeller (.joblib) + schema.json + recete.json + oof_*.csv

train.py / predict.py     ESKİ sürüm. predict.py'daki çökme hatası düzeltildi ama
                          artefakt formatı uyumsuz; train2/predict2 kullanın.
```

**Final günü akışı:**
```bash
cd ~/kansergen
# test dosyalarını ./test içine koy (adında MASTER/KANSER/PAH/CFTR geçsin)
python3 predict2.py --test ./test --art ./artefakt --out ./gonderim
# -> gonderim/tahmin_<PANEL>.csv  (Variant_ID, Label=0/1)
```

**Kurulum:** `pip install pandas numpy scikit-learn lightgbm xgboost catboost joblib`

**Performans notu:** LightGBM'i `n_jobs=-1` ile çalıştırmayın. Bu veri küçük
(n<3000); 16 çekirdekte thread senkronizasyonu hesabın önüne geçiyor (tek fit
>60 sn). Paralellik model içinden çıkarılıp kat/tohum düzeyine taşındı
(`INNER_JOBS=2`, `OUTER_JOBS=8`) — MASTER OOF 5+ dakikadan 37 saniyeye indi.

---

## 11. MEVCUT DURUM VE BEKLENTİ

Reçete (`recete.py`):

| Panel | Model | Özellik | Takviye |
|-------|-------|---------|---------|
| MASTER | lgb+xgb+cat | +AA, sabit kolonlar atılmış (313) | — |
| KANSER | lgb+xgb+cat | +AA, sabit kolonlar atılmış (301) | — |
| PAH | lgb | ham (351) | — |
| CFTR | lgb | ham (351) | MASTER (ID-temiz CV) |

Beklenti:

| Panel | AUC | DÜRÜST F1 | (raporlanan) |
|-------|----:|----------:|-------------:|
| MASTER | 0.859 | 0.522 ±0.034 | 0.528 |
| KANSER | **0.917** | **0.681 ±0.093** | 0.690 |
| PAH | 0.780 | 0.627 ±0.081 | 0.623 |
| CFTR | 0.935 | 0.624 ±0.171 | 0.722 |
| **ORTALAMA** | | **0.613** | 0.641 |

**Rapora/sunuma 0.613 yazın, 0.641 değil.**

> 02.09.2026: KANSER'e Optuna ile bulunan lgb hiperparametreleri işlendi
> (0.664 → 0.681). MASTER/PAH/CFTR için aranan parametreler null kontrol
> tabanını aşamadığı için REDDEDİLDİ — bkz. `OLCUM_TABANI.md`.

---

## 11b. ŞARTNAME + SORU-CEVAP DENETİMİ (15.08.2026 — sürüm 2.1)

Şartname v2.0 ve 35 soruluk Soru-Cevap konsolidasyonu okundu. Ayrıntılı analiz:
`FINAL_STRATEJI.md`. Buraya yalnızca dokümanı DEĞİŞTİREN maddeler:

### 11b.1. Variant_ID "tuzağı" — komiteyle çelişkimiz çözüldü
Komite (Q8, Q18): *"Variant_ID global değil, tablo-yereldir; 246 ortak ID bir
tuzaktır, çapraz-join yapmayın."* Bizim ölçümümüz 578 çakışmada sıfır çelişki
buluyordu. Sınandı:
- ID numarası etiketi **kodlamıyor** (AUC 0.44) → "ID'ler etikete göre sıralı
  atanmış" alternatifi elendi.
- Alt panel ID'leri global uzayda **bitişik bloklar**: PAH 2548-3241,
  CFTR 1771-1982 → numaralandırma tek global havuzdan.
- Özelliklerin %39-45 eşleşmesi şartnamedeki **kasıtlı gürültü** ile açıklanır.

**Sonuç:** bağ eğitim içinde gerçek, ama test setinde ID'lerin yeniden atanmış
olması muhtemel — komitenin uyarısı bunu kastediyor olmalı. **Hattımız ID
kullanmıyor**, duruş doğru. Bölüm 6'daki "opsiyonel sigorta" fikri de artık
gereksiz: komite açıkça yasakladı, uygulamayın.

### 11b.2. ACMG frekans kriterleri UYGULANAMAZ (Bölüm 2.3'ü düzeltir)
Doküman "Yüksek frekans→benign (BA1/BS1)" diyordu. Yön doğru ama **mutlak eşikler
kullanılamaz**:
- `AL_` 334 kolonun 333'ü [0,1]; tek tamsayı kolon sabit → blokta **sayım/homozigot
  metriği yok** (Bölüm 8 madde 2'nin "maks homozigot sayısı" önerisi imkânsız).
- 142 kolon yalnızca birkaç benzersiz değer (0/0.5/1) → çok küçük örneklemli alt
  popülasyon veya arkaik genotip.
- "Güvenilir" sürekli alt kümede bile **patojeniklerin %60'ı maks frekans >%5**.
  Gerçek ClinVar 3-4 yıldız patojeniklerde imkânsız → değerler **dönüştürülmüş**.
- BA1 kuralı tek başına %32 kesinlik — taban orandan kötü.

**Kullanılabilir olan:** sıra bilgisi + **varlık/yokluk** (PM2 vekili).
Ölçüldü: varlık/yokluk AUC **0.667** > frekans büyüklüğü **0.631**.
`al_ozellik.py`'daki BA1/BS1 sayaçları bu yüzden anlamsızdır (zaten kazandırmadı).

### 11b.3. Literatür bizim blok yorumlarımızı doğruluyor
PathoPredictor (2026, dbNSFP v5.1, 59.302 varyant) tekil AUC'leri:
korunmuşluk 0.70-0.80 (bizim `EK_` = 0.73 ✓), BLOSUM62 türevleri <0.65
(bizim `AA_` = 0.66 ✓). Ayrıca LightGBM'i en iyi model buluyor — bizim seçimimiz.
Onların 0.93 AUC'si CADD+REVEL içeriyor; bizim veride bunlar **yok** (Q17), yani
0.859'umuz hazır predictor olmadan elde edildi. Sunumda güçlü cümle.

### 11b.4. Eşik yöntemimiz teorik olarak prior düzeltmesine DENK
`fp_weight` ile FP ölçekleme ≡ olasılıkları test priorüne taşıma (dönüşüm monoton
→ aynı karar kuralları). Jüri sorarsa cevap budur.

### 11b.5. UÇTAN UCA HOLDOUT — dürüst tahmin bağımsız olarak doğrulandı
`dogrulama_holdout.py`: %30 kilitli, her şey %70'te sıfırdan.

| Panel | Kilitli %30 | OOF dürüst | fark | sigorta |
|-------|------------:|-----------:|-----:|--------:|
| MASTER | 0.520 | 0.522 | −0.002 | %0 |
| KANSER | 0.678 | 0.681 | −0.003 | %7 |
| PAH | 0.610 | 0.627 | −0.017 | %5 |
| CFTR | 0.637 | 0.624 | +0.013 | **%72** |
| **ORT** | **0.611** | **0.613** | **−0.002** | |

**0.613 iki bağımsız yöntemle desteklendi.** CFTR'de sigortanın %72 devreye
girmesi beklenen davranıştır (n=111 + takviye olasılıkları keskinleştiriyor);
zarar vermiyor, önlüyor.

### 11b.6. ACC prior tahmini — aşağı yanlı, KARAR için kullanmayın
OOF simülasyonunda hata ≤0.006 idi, kilitli veride: MASTER −0.019, KANSER −0.042,
PAH −0.079, CFTR −0.158. Sebep: TPR/FPR kat modellerinden, dağıtılan model daha
keskin. `predict2.py`'da kaba referans olarak duruyor, uyarı eşiği 0.25.

### 11b.7. Yeni elenen fikirler
- **PAH'a MASTER takviyesi:** −0.071 (CFTR'de işe yaramıştı, PAH'ta zarar).
- **Test priorünü tahmin edip eşiği uyarlamak:** F1 kazancı +0.004 → gereksiz.
- **MCC çatışması yok:** F1-eşiğimiz 4 panelin 3'ünde MCC-optimal eşikle aynı.

### 11b.8. Determinizm zorunlu (şartname 7.5)
Jüri kodu yeniden çalıştırıp beyan edilen sonucu isteyebilir. `requirements.txt`
pinlendi. **Denetim yapıldı ve GEÇTİ:** eğitim yolu (takviyeli CFTR dahil) ve
tahmin yolu iki bağımsız koşumda birebir aynı (maks olasılık farkı 0.000e+00;
eşikler MASTER 0.895, KANSER 0.755, PAH 0.935, CFTR 0.850 — ikisinde de).

---

## 12. SIRADAKİ İŞLER (yeni liste)

Ölçümlerin işaret ettiği yerler, öncelik sırasıyla:

1. **MASTER'ı iyileştir — en yüksek kaldıraç.** Dürüst F1 0.522 ile en düşük panel
   ama AUC 0.859 ve en çok verisi olan panel. CFTR'de AUC 0.868→0.935 iyileşmesi
   F1'i 0.643→0.718 yaptı; benzer kazanç MASTER'da panel ortalamasına ~+0.012 katar.
2. **EK_ etkileşim özellikleri** (sürüm 1 madde 3) hâlâ test edilmedi. Artık
   kolonların ne olduğu biliniyor (Bölüm 2.3), hedefli kombinasyon kurulabilir:
   ör. GERP++ RS ile phyloP100way uyuşmazlığı — farklı evrimsel zaman
   ölçeklerindeki çelişkiyi yakalar.
3. **AA_ stop-kodon bayrağı** MASTER'da yalnızca 5 satırda. Test setinde daha
   fazlaysa güçlü sinyal (ACMG PVS1) — final günü `AA_2=='*'` sayısına bakın.
4. **Rapor** — final puanına %0 ama **eleme kapısı** (Q20: şablondaki her soru
   yanıtlanmalı, "zengin" olmalı). Hazır malzeme: ACMG eşlemesi ve BA1/BS1'in
   neden uygulanamadığının ölçülmüş gerekçesi (11b.2), kapasite paradoksu (Bölüm 7),
   eşik iyimserliği ölçümü (Bölüm 5.1), holdout doğrulaması (11b.5).

> **NOT:** Sürüm 2'nin 1. maddesi olan "PAH'a MASTER takviyesi" ölçüldü ve
> **elendi** (−0.071). Bkz. 11b.7.

---

## 13. HOCA'NIN SÖYLEDİKLERİ (referans, değişmedi)

- Her panel için ayrı model (tek birleşik değil).
- Metrik patojenik-odaklı F1; dört panel ortalaması.
- Eğitim %80/20 patojenik/benign, test ~%20/80 (ters).
- "0 atamayın, eksik başka şey 0 başka şey."
- Sentetik veri serbest ama derdimiz verdiğimiz profildeki performans.
- Kolon isimleri gizli; dış veri eklemek zor ama serbest.
- Final günü model hazır olmalı (eğitim değil tahmin).
- Rapor zengin olsun; klinik yorum/açıklanabilirlik puan katar.
- Aynı ID farklı varyant olabilir — doğrulandı.

---

## 14. TAKIM ARKADAŞININ NOTEBOOK'U (`main.ipynb` / `SYZ_Son.ipynb`) — DİKKAT

İyi yanları: K-Fold İÇİNDE imputation + feature selection (sızıntı önleme doğru),
overfitting gap ve Jaccard stability takibi. Ciddi sorunları:
- `USE_SMOTE=True` → ölçülen zarar (−0.05 ila −0.24).
- KNNImputer + BINARY NaN→2 + AL_ kolonlarını silme → boşluk sinyalini yok ediyor.
- `THRESHOLD_METRIC="mcc"` → yarışma F1 ama eşik MCC'ye göre seçiliyor.
- Eşik test priorüne bakmıyor.
- Kaydedilen .pkl modeller bozuk (`n_features_in_=0`).
- Şartnamede olmayan 5. panel "MAR".

**Birleştirme:** sızıntı-önleme titizliği ve Jaccard analizi KORUNSUN; SMOTE
kapatılsın, imputation kaldırılsın, eşik F1+test priorü olsun, AL_ kolonları tutulsun.
