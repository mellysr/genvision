# Varyant Patojenite Sınıflandırması — 4×4 Bit Permütasyon Çalışması

Dört genetik panel (MASTER, KANSER, PAH, CFTR) üzerinde, **eksik veri doldurulmadan**,
öznitelik grupları bit maskeleriyle açılıp kapatılarak dört farklı algoritmanın
karşılaştırıldığı deney.

**Ölçek:** 4 panel × 4 algoritma = 16 betik, her biri 15 bit permütasyonu koşuyor
→ **240 model konfigürasyonu**, ~3.400 `fit()` çağrısı.

---

## 1. Temel tasarım kararı: eksik veri doldurulmaz

Panellerde eksik hücre oranı **%30–57**. Klasik yaklaşım bunları ortalama/medyan ile
doldurmaktır; ancak burada eksikliğin kendisi bilgi taşıyor — bir varyant için
"gnomAD frekansı yok" demek, o varyantın nadir olduğunun işaretidir. Doldurma bu
sinyali silip yapay bir merkez kütlesi yaratır.

Bu yüzden:

- Sayısal kolonlar `NaN` olarak bırakılır.
- Kategorik kolonlar ordinal kodlanır ama `NaN` yine `NaN` kalır (0'a çekilmez).
- Yalnızca **eksik değeri natif destekleyen** algoritmalar kullanılır.

| Algoritma | Eksik veriyi nasıl ele alıyor |
|---|---|
| XGBoost | `missing=np.nan` — her düğümde eksikler için "varsayılan yön" öğrenir |
| LightGBM | `use_missing=True` — aynı mantık, leaf-wise büyümeyle |
| RandomForest | scikit-learn ≥1.4 ağaç bölücüsünde natif NaN desteği |
| Stacking | Tabanlar NaN'ı kaldırır; meta öğrenici sadece olasılık görür |

`LogisticRegression`, `SVM`, `KNN` doldurma gerektirdiği için elenmiştir.

**Sızıntı önlemi:** Kategorik sözlük fold *dışında* değil fold *içinde*, yalnızca
eğitim katlarından öğrenilir. Doğrulama katında görülmemiş kategori `NaN`'a düşer.

---

## 2. 4×4 bit permütasyonu

Kolon isimleri veriyi doğal olarak dört gruba ayırıyor:

| Grup | Bit | Kolon sayısı | İçerik |
|---|---|---|---|
| `AL_*` | bit3 | 334 | Allel frekansı / sayısal skorlar |
| `CAT_*` | bit2 | 6 | Kategorik etiketler (popülasyon, genotip, bölge bayrağı) |
| `EK_*` | bit1 | 9 | Ek / türetilmiş öznitelikler |
| `AA_*` | bit0 | 2 | Amino asit değişimi (referans / alternatif) |

2⁴ = 16 kombinasyon; `0000` boş küme olduğu için atlanır → **15 eğitilebilir permütasyon**.

```
bit indeksi :   3     2     1     0
grup        :  AL    CAT    EK    AA
örnek 1011  : AÇIK  KAPALI AÇIK  AÇIK
```

Amaç kolon düzeyinde öznitelik seçimi değil, **grup düzeyinde ablasyon çalışması**.

---

## 3. Değerlendirme protokolü

- **RepeatedStratifiedKFold** — sınıf oranı her katmanda korunur. Panel küçüldükçe
  tekrar sayısı artar:

  | Panel | Örnek | Poz/Neg | Eksik % | CV şeması |
  |---|---|---|---|---|
  | MASTER | 2931 | 2149/782 (2.75:1) | %55.3 | 5 kat × 1 tekrar |
  | KANSER | 388 | 268/120 (2.23:1) | %57.5 | 5 kat × 3 tekrar |
  | PAH | 372 | 310/62 (5.00:1) | %54.6 | 5 kat × 3 tekrar |
  | CFTR | 111 | 90/21 (4.29:1) | %30.5 | 5 kat × 5 tekrar |

- **Metrikler:** F1, MCC, ROC-AUC, AUPRC. Sıralama MCC'ye göre (dengesiz veride en
  dayanıklı ölçüt). Metrikler katman başına hesaplanıp ortalanır.
- **Karar eşiği: sabit 0.50** (naif eşik). ⚠️ Bunun ciddi bir sonucu var — bkz. §6.
- **Sınıf dengesizliği:** artırma modellerinde `scale_pos_weight = neg/poz`,
  orman ve lojistikte `class_weight="balanced"`.

---

## 4. Sonuçlar

### En iyi MCC matrisi (eşik 0.50)

| Panel | XGBoost | LightGBM | RandomForest | Stacking | Kazanan |
|---|---|---|---|---|---|
| MASTER | 0.530 | **0.539** | 0.498 | 0.532 | LightGBM |
| KANSER | 0.708 | **0.714** | 0.672 | 0.690 | LightGBM |
| PAH | 0.406 | **0.413** | 0.145 | 0.401 | LightGBM |
| CFTR | 0.530 | **0.588** | 0.301 | 0.535 | LightGBM |

### En iyi bit maskesi matrisi

| Panel | XGBoost | LightGBM | RandomForest | Stacking |
|---|---|---|---|---|
| MASTER | 1011 AL+EK+AA | 1111 AL+CAT+EK+AA | 1010 AL+EK | 1111 AL+CAT+EK+AA |
| KANSER | 1111 AL+CAT+EK+AA | 1111 AL+CAT+EK+AA | 0110 CAT+EK | 1111 AL+CAT+EK+AA |
| PAH | 1110 AL+CAT+EK | 1111 AL+CAT+EK+AA | 0011 EK+AA | 1111 AL+CAT+EK+AA |
| CFTR | 1011 AL+EK+AA | 1011 AL+EK+AA | 0001 AA | 1011 AL+EK+AA |

Üç panelde tam set (`1111`) kazanıyor. **CFTR'de `CAT` grubu zarar veriyor** —
üç algoritmanın üçü de `1011`'i seçmiş.

### Panel başına en iyi (MCC'ye göre)

| Panel | Algoritma | Maske | MCC | F1 | ROC-AUC | AUPRC |
|---|---|---|---|---|---|---|
| MASTER | LightGBM | 1111 AL+CAT+EK+AA | 0.539 | 0.881 | 0.845 | 0.922 |
| KANSER | LightGBM | 1111 AL+CAT+EK+AA | 0.714 | 0.912 | 0.912 | 0.942 |
| PAH | LightGBM | 1111 AL+CAT+EK+AA | 0.413 | 0.918 | 0.790 | 0.941 |
| CFTR | LightGBM | 1011 AL+EK+AA | 0.588 | 0.930 | 0.884 | 0.969 |

---

## 5. Önceki çalışmayla (`tablo2.csv`) karşılaştırma

| Panel | Algoritma | tablo2 MCC | Bu çalışma | Fark |
|---|---|---|---|---|
| MASTER | XGBoost | 0.401 | 0.530 | **+0.129** |
| MASTER | LightGBM | 0.412 | 0.539 | **+0.127** |
| MASTER | RandomForest | 0.343 | 0.498 | **+0.155** |
| MASTER | Stacking | 0.396 | 0.532 | **+0.136** |
| KANSER | XGBoost | 0.683 | 0.708 | +0.025 |
| KANSER | LightGBM | 0.663 | 0.714 | +0.051 |
| KANSER | RandomForest | 0.702 | 0.672 | −0.030 |
| KANSER | Stacking | 0.682 | 0.690 | +0.008 |
| PAH | XGBoost | 0.116 | 0.406 | **+0.290** |
| PAH | LightGBM | 0.164 | 0.413 | **+0.249** |
| PAH | RandomForest | 0.204 | 0.145 | −0.059 |
| PAH | Stacking | 0.000 | 0.401 | **+0.401** |
| CFTR | XGBoost | 0.577 | 0.530 | −0.047 |
| CFTR | LightGBM | 0.571 | 0.588 | +0.017 |
| CFTR | RandomForest | 0.718 | 0.301 | **−0.417** ⚠️ |
| CFTR | Stacking | 0.610 | 0.535 | −0.075 |

En büyük kazanç MASTER ve PAH panellerinde. PAH-Stacking `0.000 → 0.401`:
önceki koşuda model 0.50 eşiğinde tek sınıf tahmin ediyormuş.

**Uyarı:** `tablo2` farklı bir ön işleme (doldurmalı) ve farklı fold bölmesiyle
üretilmişti. Ayrıca `tablo1` öznitelik sayısını MASTER 128 / KANSER 118 / PAH 108 /
CFTR 357 diyor, oysa CSV'lerde 351 kolon var — önceki boru hattı panel başına boş
kolonları atmış olmalı. Fark tek başına nedensel kanıt değil, yön göstergesidir.

---

## 6. ⚠️ Bilinen kısıt: sabit 0.50 eşiği RandomForest'a haksızlık ediyor

CFTR-RandomForest `−0.417` düşmüş görünüyor. Sebep model kalitesi değil, eşik.
PAH-RandomForest tablosundan bir satır:

```
1011  AL+EK+AA   F1=0.909   MCC=0.013   ROC-AUC=0.718   AUPRC=0.921
```

F1 yüksek ama MCC sıfır — model **her şeye "patojenik" diyor**. Buna karşılık
ROC-AUC 0.718, yani olasılık *sıralaması* sağlam. RandomForest'in ortalanmış oy
olasılıkları dengesiz veride 0.50'nin üstüne sıkışıyor; `class_weight="balanced"`
bölme kriterini düzeltiyor ama çıktı olasılığını yeniden ölçeklemiyor.

`tablo3.csv` bunu zaten gösteriyor: CFTR-RandomForest için seçilen eşik **0.76**.

Eşikten bağımsız ölçütlerle sıralama tersine dönüyor:

| Panel | En iyi AUPRC | En iyi ROC-AUC |
|---|---|---|
| MASTER | XGBoost 0.926 | Stacking 0.852 |
| KANSER | XGBoost 0.948 | Stacking 0.915 |
| PAH | Stacking 0.947 | Stacking 0.805 |
| CFTR | **RandomForest 0.971** | **RandomForest 0.884** |

CFTR'de RandomForest hem AUPRC hem ROC-AUC'de birinci, MCC'de sonuncu.

> **Sonuç:** "LightGBM her panelde kazandı" bulgusu sabit 0.50 eşiğinin ürünüdür.
> Sağlıklı model seçimi için eşiğin de eğitimden (out-of-fold olasılıklar üzerinde
> MCC maksimize edilerek) öğrenilmesi gerekir — test setine bakarak değil, o sızıntı olur.

**Yapılmadı:** Eşik optimizasyonu ve test seti tahmini. Test CSV'leri (`YARISMA_TEST_*.csv`)
depoda yok; `tablo1` şartname test boyutlarını veriyor (MASTER 500/3000, KANSER 100/500,
PAH 100/250, CFTR 20/100) ama dosyalar mevcut değil.

---

## 7. Proje yapısı

```
├── train_sets/                  Eğitim CSV'leri (4 panel)
├── tablo/                       Önceki çalışmanın tabloları (tablo1/2/3)
├── bit_permutasyon.py           Ortak çekirdek: bit maskeleme, kategorik kodlama,
│                                CV, 4 algoritmalı model kayıt defteri, raporlama
├── panel_ayarlari.py            Panele bağlı CV şeması (algoritmadan bağımsız)
├── <panel>_<algoritma>.py       16 deney betiği
├── tum_16_calistir.py           Hepsini koşar + 4×4 özet üretir (resume destekli)
└── testler/                     16 rapor (.txt) + 16 makine okunur (.json)
    └── ozet_4x4_panel_model.txt 4×4 karşılaştırma özeti
```

16 betik:

```
master_xgboost.py    kanser_xgboost.py      pah_xgboost.py       cftr_xgboost.py
master_lightgbm.py   kanser_lightgbm.py     pah_lightgbm.py      cftr_lightgbm.py
master_randomforest  kanser_randomforest    pah_randomforest     cftr_randomforest
master_stacking.py   kanser_stacking.py     pah_stacking.py      cftr_stacking.py
```

Her betik kendi dosya başlığında panel profilini, algoritmanın çalışma mantığını,
eksik veriyi nasıl işlediğini ve her hiperparametrenin neden o değerde olduğunu açıklar.

**Kapasite eşleştirmesi:** Artırma algoritmalarını adil karşılaştırabilmek için
LightGBM `num_leaves` değerleri XGBoost `max_depth`'ine denk seçildi —
`63 ↔ 6` (MASTER), `15 ↔ 4` (KANSER/PAH), `7 ↔ 3` (CFTR). Aksi hâlde fark
algoritmadan değil kapasiteden gelirdi.

---

## 8. Çalıştırma

```bash
# Tek bir panel-algoritma çifti
python master_lightgbm.py

# Hepsi (16 çift) + 4x4 özet
python tum_16_calistir.py
```

**Devam edebilme (resume):** Her çift bittiğinde `.txt`'nin yanına `.json` yazılır.
Koşu yarıda kesilirse betiği yeniden çalıştırmak yeterli — `.json`'u olan çiftler
diskten okunup atlanır, sadece eksikler hesaplanır. Bir çifti bilerek yeniden koşmak
için ilgili `.json`'u silin.

**Süreler** (bu makinede): ucuz çiftler 30–260 sn, Stacking çiftleri 710–1013 sn.
Toplam ~1.5 saat. Stacking pahalı çünkü bir fit = 3 taban × (3 iç kat + 1 final)
= 12 taban eğitimi; maliyeti tutmak için `cv=3` ve taban `n_estimators=200` kullanıldı.

## 9. Ortam

Python 3.12 · numpy 2.5.1 · pandas 2.3.3 · scikit-learn 1.7.2 · xgboost 3.4.0 · lightgbm 4.7.0

scikit-learn **≥1.4 şart** — RandomForest'in natif NaN desteği o sürümle geldi.
