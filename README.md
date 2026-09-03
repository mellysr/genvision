# genvision

**TEKNOFEST 2026 Sağlıkta Yapay Zekâ Yarışması** — Üniversite ve Üzeri kategorisi.
Görev: genetik varyantların hastalığa yol açıp açmadığını (Patojenik / Benign) tahmin
eden model geliştirmek.

---

## Depo yapısı

```
genvision/
└── data/
    └── sources/
        └── ismail/
            ├── kaynaklar.md
            └── modellerin_denenmesi/          ← 4×4 bit permütasyon çalışması
```

---

## Özet — `data/sources/ismail/modellerin_denenmesi/`

Dört genetik panel (MASTER, KANSER, PAH, CFTR) üzerinde, **eksik veri doldurulmadan**,
öznitelik grupları bit maskeleriyle açılıp kapatılarak dört algoritmanın karşılaştırıldığı
ablasyon deneyi.

**Ölçek:** 4 panel × 4 algoritma = 16 betik × 15 bit permütasyonu → **240 model
konfigürasyonu**, ~3.400 `fit()` çağrısı, ~1.5 saat.

### Temel tasarım kararı

Panellerde eksik hücre oranı **%30–57**. Eksiklik bilgi taşıdığı için (ör. "gnomAD
frekansı yok" = varyant nadir) doldurma yapılmadı; yalnızca eksik değeri **natif
destekleyen** algoritmalar kullanıldı: XGBoost, LightGBM, RandomForest (sklearn ≥1.4),
Stacking. `LogisticRegression` / `SVM` / `KNN` bu yüzden elendi.

### 4×4 bit permütasyonu

Kolonlar dört gruba ayrılıyor — `AL_*` (bit3, 334 kolon), `CAT_*` (bit2, 6),
`EK_*` (bit1, 9), `AA_*` (bit0, 2). 2⁴ = 16 kombinasyondan `0000` atlanır → **15
eğitilebilir permütasyon**. Amaç kolon değil, **grup düzeyinde ablasyon**.

### Sonuçlar — panel başına en iyi (MCC'ye göre)

| Panel | Algoritma | Maske | MCC | F1 | ROC-AUC | AUPRC |
|---|---|---|---|---|---|---|
| MASTER | LightGBM | 1111 AL+CAT+EK+AA | 0.539 | 0.881 | 0.845 | 0.922 |
| KANSER | LightGBM | 1111 AL+CAT+EK+AA | 0.714 | 0.912 | 0.912 | 0.942 |
| PAH | LightGBM | 1111 AL+CAT+EK+AA | 0.413 | 0.918 | 0.790 | 0.941 |
| CFTR | LightGBM | 1011 AL+EK+AA | 0.588 | 0.930 | 0.884 | 0.969 |

Üç panelde tam set (`1111`) kazanıyor. **CFTR'de `CAT` grubu zarar veriyor** — üç
algoritma da `1011`'i seçmiş. Önceki çalışmaya (`tablo2.csv`) göre en büyük kazanç
MASTER (+0.13) ve PAH (+0.25 … +0.40) panellerinde.

### ⚠️ Bilinen kısıt

"LightGBM her panelde kazandı" bulgusu **sabit 0.50 karar eşiğinin ürünü**.
RandomForest'in ortalanmış oy olasılıkları dengesiz veride 0.50'nin üstüne sıkışıyor;
eşikten bağımsız ölçütlerde tablo tersine dönüyor — CFTR'de RandomForest hem AUPRC
(0.971) hem ROC-AUC (0.884) birincisi, MCC'de sonuncu. Sağlıklı model seçimi için
eşiğin de out-of-fold olasılıklardan öğrenilmesi gerekiyor.

**Yapılmadı:** Eşik optimizasyonu ve test seti tahmini — test CSV'leri
(`YARISMA_TEST_*.csv`) depoda mevcut değil.

---

## Detaylı bilgi

Yöntem, hiperparametre gerekçeleri, tam sonuç matrisleri ve çalıştırma talimatları için:

**[`data/sources/ismail/modellerin_denenmesi/README.md`](data/sources/ismail/modellerin_denenmesi/README.md)**

İlgili diğer dosyalar:

| Yol | İçerik |
|---|---|
| [`data/sources/ismail/modellerin_denenmesi/final/notlar/01_arastirma_bulgulari.md`](data/sources/ismail/modellerin_denenmesi/final/notlar/01_arastirma_bulgulari.md) | Final tahmin aşaması araştırma notları |
| [`data/sources/ismail/modellerin_denenmesi/testler/ozet_4x4_panel_model.txt`](data/sources/ismail/modellerin_denenmesi/testler/ozet_4x4_panel_model.txt) | 4×4 karşılaştırma özeti |
| [`data/sources/ismail/modellerin_denenmesi/testler/`](data/sources/ismail/modellerin_denenmesi/testler/) | 16 rapor (`.txt`) + 16 makine okunur sonuç (`.json`) |
| [`data/sources/ismail/modellerin_denenmesi/train_sets/`](data/sources/ismail/modellerin_denenmesi/train_sets/) | Eğitim CSV'leri (4 panel) |
| [`data/sources/ismail/modellerin_denenmesi/tablo/`](data/sources/ismail/modellerin_denenmesi/tablo/) | Önceki çalışmanın tabloları (tablo1/2/3) |

---

## Üretim hattı (final günü çalıştırılacak sistem)

> `uretim-hatti` dalıyla eklendi. Yukarıdaki `modellerin_denenmesi/` bir
> **ablasyon çalışmasıdır**; aşağıdaki hat ise final günü gönderimi üreten
> sistemdir. İkisi aynı eğitim CSV'lerini kullanır (md5 birebir aynı).

```bash
python3 src/predict2.py --test ./test --art ./artefakt --out ./gonderim
```

| Yol | İçerik |
|---|---|
| `src/` | Üretim kodu: `predict2.py` (tahmin), `train2.py` (eğitim), `recete.py` (panel reçeteleri), teşhis scriptleri |
| `artefakt/` | Eğitilmiş 24 model + şema + reçete + OOF olasılıkları |
| `docs/FINAL_STRATEJI.md` | Şartname uyum denetimi, ölçülmüş kararlar, finale kadar yapılacaklar |
| `docs/GITHUB_DENETIMI.md` | Bu deponun eksik/fazla denetimi ve iş listesi |
| `docs/KANSERGEN_DEVIR.md` | Sistemin tam devir dokümanı (her sayı ölçülmüştür) |

**Beyan edilecek skor: panel ortalaması F1 = 0.613** (iç içe protokol; bağımsız
kilitli-%30 holdout 0.611 ile doğrulandı). `modellerin_denenmesi/` tablolarındaki 0.88–0.93
aralığı **eğitim dağılımında, eşik 0.50** ile ölçülmüştür ve yarışma metriği
değildir — ayrıntı: `docs/GITHUB_DENETIMI.md` §2.

**Final günü öncesi:** `python3 src/final_senaryo_testleri.py` → 32/32 geçmeli.
