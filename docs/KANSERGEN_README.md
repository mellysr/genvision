# KanserGen — TEKNOFEST 2026 Sağlıkta Yapay Zeka

Genetik varyant patojenite sınıflandırması. Dört panel (MASTER, KANSER, PAH, CFTR),
dört ayrı model. Metrik: patojenik sınıf F1, dört panel ortalaması.

Ayrıntılı gerekçe ve tüm ölçümler için: **`CLAUDE.md`** (devir dokümanı) ve
**`KanserGen_Teknik_Bulgu_Raporu.md`** (teknik rapor).

---

## Kurulum

```bash
pip install pandas numpy scikit-learn lightgbm xgboost catboost joblib
```

## FİNAL GÜNÜ — tek komut

```bash
cd ~/kansergen
# test dosyalarını ./test içine koyun; dosya adında MASTER/KANSER/PAH/CFTR geçsin
python3 predict2.py --test ./test --art ./artefakt --out ./gonderim
```

Çıktı: `gonderim/tahmin_<PANEL>.csv` → iki kolon, `Variant_ID` ve `Label` (0/1).
Süre ~3 saniye. **Eğitim yapılmaz.**

Eğer bir panelin dosyası yoksa o panel atlanır; kalanlar yine üretilir.

### Strateji seçeneği

```bash
python3 predict2.py --test ./test --art ./artefakt --out ./gonderim --strateji auto
```

- `auto` (varsayılan) — sabit eşiği uygular; ürettiği pozitif oran beklenenin
  1.4 katını aşarsa ya da 0.7 katının altına düşerse oran tabanlı eşiğe döner.
  Kalibrasyon kaymasına karşı sigorta. Ölçümde her noktada `fixed`'e eşit veya
  ondan iyi çıktı.
- `fixed` — yalnızca sabit olasılık eşiği.
- `rate` — yalnızca oran tabanlı eşik. Kaymadan tamamen bağımsız (düz 0.593) ama
  kaymasız durumda 0.025 daha düşük.

Test setinin eğitimden çok farklı davranacağından şüpheleniyorsanız `predict2.py`
içindeki `GUARD_HI, GUARD_LO = 1.4, 0.7` satırını `1.15, 0.85` yapın (azami koruma).

---

## Yeniden eğitim (final günü DEĞİL)

```bash
python3 train2.py --data ./veri --out ./artefakt      # ~4 dakika
```

Üretir: `model_<PANEL>_<model>_seed<k>.joblib`, `schema.json`, `recete.json`,
`oof_<PANEL>.csv`, `egitim_raporu.txt`.

---

## Beklenen skor

| Panel | AUC | Dürüst F1 |
|-------|----:|----------:|
| MASTER | 0.859 | 0.522 ±0.034 |
| KANSER | 0.917 | 0.681 ±0.093 |
| PAH | 0.780 | 0.627 ±0.081 |
| CFTR | 0.935 | 0.624 ±0.171 |
| **ORTALAMA** | | **0.613** |

"Dürüst" = eşik, F1'in ölçüldüğü veriden ayrı bir parçada seçilerek hesaplandı
(iç içe protokol). Eşiği aynı veride seçen naif ölçüm 0.637 verir; **rapora ve
sunuma 0.613 yazın.**

---

## Reçete — panel başına farklı, kasıtlı

| Panel | Model | Özellik | Takviye |
|-------|-------|---------|---------|
| MASTER | LGB+XGB+CatBoost | +AA türevleri, sabit kolonlar atılmış | — |
| KANSER | LGB+XGB+CatBoost | +AA türevleri, sabit kolonlar atılmış | — |
| PAH | LightGBM | ham | — |
| CFTR | LightGBM | ham | MASTER (ID-temiz) |

Ölçüldü: ek özellikler ve model çeşitliliği MASTER/KANSER'de kazandırır,
PAH/CFTR'de **zarar verir**. Gerekçe ve sayılar `recete.py` içinde.

---

## Değişmez kurallar

1. **NaN doldurulmaz.** Eksiklik biyolojik sinyaldir (ACMG PM2).
2. **SMOTE/sentetik veri yok.** Her panelde zarar verdiği ölçüldü.
3. **Eşik test dağılımına göre kalibre edilir** — tek en büyük kaldıraç (+0.10 F1).
4. **Her panele aynı boru hattı uygulanmaz.**

---

## Dosyalar

| Dosya | İş |
|-------|-----|
| `recete.py` | panel başına karar + gerekçe (kararların merkezi) |
| `kansergen_core.py` | yükleme, kodlama, eşik seçimi, bootstrap |
| `aa_ozellik.py` | Grantham/BLOSUM62/kimyasal fark özellikleri |
| `al_ozellik.py` | AL_ blok özeti (ACMG BA1/BS1 sayaçları dahil) |
| `deney.py` | ölçüm koşumu (OOF, çoklu tohum, paralel katlar) |
| `deney_*.py` | tekil deneyler (AA, AL, ensemble, CFTR takviyesi) |
| `teshis_esik.py` | eşik duyarlılığı, izotonik/Platt kalibrasyon |
| `teshis_iyimserlik.py` | iç içe protokolle dürüst F1 |
| `simulasyon_final.py` | final günü simülasyonu + kayma stres testi |
| `train2.py` / `predict2.py` | üretim: eğitim / tahmin |
| `train.py` / `predict.py` | eski sürüm, artefakt formatı uyumsuz |

## Performans notu

LightGBM'i `n_jobs=-1` ile çalıştırmayın. Veri küçük (n<3000); 16 çekirdekte
thread senkronizasyonu hesabın önüne geçiyor (tek fit 60 saniyeyi aşıyordu).
Paralellik kat/tohum düzeyinde (`INNER_JOBS=2`, `OUTER_JOBS=8`) — MASTER OOF
5+ dakikadan 37 saniyeye indi.
