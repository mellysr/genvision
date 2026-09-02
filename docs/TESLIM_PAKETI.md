# Teslim Paketi — final günü ne veriyoruz, "dört model" isteği nasıl karşılanıyor

Tarih: 02.09.2026 · Kaynak: Şartname v2.0 + Soru-Cevap I-II + `artefakt/egitim_raporu.txt`

---

## 1. "Bizden dört model istediler" — karşılığı nedir?

Hoca ve komite (Q1, Q2, Q4, Q10) **dört panel için dört ayrı model** istiyor;
tek birleşik model değil. Bizim karşılığımız birebir budur:

| Panel | Karar fonksiyonu | Özellik sayısı | Kalibre eşik | Diskteki dosya |
|---|---|---:|---:|---:|
| MASTER | LightGBM + XGBoost + CatBoost ortalaması, +AA özellikleri | 313 | 0.895 | 9 |
| KANSER | LightGBM + XGBoost + CatBoost ortalaması, +AA özellikleri | 301 | 0.755 | 9 |
| PAH | Tek LightGBM (ham özellikler) | 351 | 0.935 | 3 |
| CFTR | Tek LightGBM + MASTER takviyesi (ID-temiz) | 351 | 0.850 | 3 |

**Dosya sayısı neden 24?** Her panel modeli üç tohumla (7/21/42) ayrı ayrı
eğitilip olasılıkları ortalanıyor — bu bir **varyans azaltma** tekniğidir,
ayrı model değil. MASTER ve KANSER'de ayrıca üç algoritma ailesi ortalanıyor.

**Jüriye cümlesi:** *"Dört panel, dört ayrı karar fonksiyonu. Her fonksiyonun
içindeki topluluk (ensemble) bir varyans azaltma tekniğidir; panel modelleri
birbirinin eğitim verisini görmez. Tek istisna CFTR'dir: 111 örnekle
sınırlı olduğu için MASTER'dan takviye alır, ve bu takviye doğrulama katındaki
ID'ler çıkarılarak (ID-temiz protokol) yapılır — sızıntılı ve temiz protokolün
farkını ölçüp raporladık: +0.055."*

**Her panele aynı reçete uygulanmadı** — bu bilinçli ve ölçülmüş bir karardır
(kapasite paradoksu): MASTER (n=2931) ve KANSER (AUC 0.91) ek özellik ve model
çeşitliliğinden kazanıyor; PAH (zor sinyal) ve CFTR (n=111) aşırı uyum yapıyor.

---

## 2. Model nasıl çalışıyor — uçtan uca

**Eğitim (final günü ÇALIŞTIRILMAZ, önceden yapıldı):**

```
train2.py --data ./veri --out ./artefakt        (244 sn)
```
Üretir: 24 `.joblib` model · `schema.json` (351 özellik + kategori sözlüğü) ·
`recete.json` (panel başına özellik listesi, eşik, beklenti) ·
`oof_<PANEL>.csv` (out-of-fold olasılıklar — teşhis ve prior tahmini için) ·
`egitim_raporu.txt`.

**Tahmin (final günü çalıştırılan TEK script, ~3 sn):**

```
predict2.py --test ./test --art ./artefakt --out ./gonderim
```

Adımlar:
1. Test CSV'si yerelden bağımsız okunur (`,`/`;` ayraç, BOM, ondalık virgül,
   yeniden adlandırılmış ID kolonu — hepsi ölçülerek desteklendi).
2. Matris **eğitimdeki kolon listesine birebir hizalanır**: eksik kolon NaN olur,
   fazla kolon atılır, sıra korunur. Eksik değer **doldurulmaz** (ACMG PM2 sinyali).
3. Panelin 3–9 modeli olasılık üretir, ortalanır.
4. Panelin **kalibre eşiği** uygulanır (0.50 değil — test priorüne göre seçilmiş).
5. `auto` sigortası: üretilen pozitif oran beklenenin 1.4 katından fazla ya da
   0.7 katından azsa oran tabanlı eşiğe dönülür (kalibrasyon kayması koruması).
6. `tahmin_<PANEL>.csv` yazılır ve **dosyadan geri okunarak denetlenir**.

---

## 3. Teslim edilecekler

| # | Ne | Nerede | Şartname dayanağı |
|---|---|---|---|
| 1 | `tahmin_MASTER.csv`, `tahmin_KANSER.csv`, `tahmin_PAH.csv`, `tahmin_CFTR.csv` — iki kolon: `Variant_ID, Label`; Label yalnız **0/1** (olasılık değil) | `gonderim/` | Q9, Q32 |
| 2 | Kaynak kod (`src/`) + eğitilmiş artefakt (`artefakt/`) — jüri yeniden çalıştırabilir | depo | Şartname 7.5 |
| 3 | `requirements.txt` — sürümler pinli, determinizm için şart | depo | Şartname 7.5 |
| 4 | PDR / rapor — şablondaki **her** soru yanıtlanmış | ayrı | Şartname 7.5, Q20 |
| 5 | Sunum (final puanının %10'u) | ayrı | Şartname 7.4 |

**Beyan edilecek skor: panel ortalaması F1 = 0.613.** İki bağımsız protokolle
doğrulandı (iç içe 0.613, kilitli %30 holdout 0.611).

| Panel | AUC | Dürüst F1 | sapma |
|---|---:|---:|---:|
| MASTER | 0.859 | 0.522 | ±0.034 |
| KANSER | 0.917 | 0.681 | ±0.093 |
| PAH | 0.780 | 0.627 | ±0.081 |
| CFTR | 0.935 | 0.624 | ±0.171 |

Raporlanan (eşiğin aynı veride seçildiği) sayı 0.637'dir; **o yazılmaz** —
aradaki +0.028 ölçülmüş iyimserliktir ve bunu ölçmüş olmak metodolojik olgunluk
göstergesi olarak sunulur.

---

## 4. Jüri "kodunuzu çalıştırın, beyan ettiğiniz sonucu bulun" derse

Şartname 7.5 bu yetkiyi veriyor. Hazırlık:

- **Determinizm ölçüldü:** iki koşum arasında maksimum olasılık farkı **0.000e+00**
  (dört panel, takviyeli CFTR yolu dahil). Eşikler birebir aynı çıkıyor.
- **İnce ayrım — dosya baytı vs tahmin:** CatBoost'un `.joblib` dosyası her
  eğitimde farklı bayt üretiyor (serileştirmeye gömülü meta veri); LightGBM
  dosyaları birebir aynı. Ölçüldü: aynı girdide iki dosyanın **tahminleri
  arasındaki maksimum fark 0.000e+00**. Yani determinizm iddiamız **tahmin
  düzeyindedir**, dosya md5'i düzeyinde değil — jüri md5 karşılaştırırsa bu
  ayrım açıklanmalıdır.
- **Sürümler pinli** (`requirements.txt`), iş parçacığı sayıları sabit
  (`INNER_JOBS=2`, `OUTER_JOBS=8`).
- **Senaryo takımı:** `final_senaryo_testleri.py` → 28/28. Jürinin vereceği CSV
  hangi biçimde gelirse gelsin (ayraç, yerel, kolon sırası, eksik kolon,
  görülmemiş kategori) gönderim üretilir.
- **Sızıntı sorusu (Q19):** dört katmanlı kanıt hazır — maske-only taban çizgisi,
  ID-temiz protokol farkı (ölçülüp raporlandı), dağılım-bilinçli holdout,
  PAH doğal kontrol grubu.

---

## 5. Açık risk — kapatılması gereken tek büyük şey

**PDR ile kod farklı sistemleri anlatıyor.** Finale kaldığımız `GenVision_PDR_v2`
raporu jürinin elinde ve şunu diyor: %30 üstü eksik kolonları at, kalanları
medyanla doldur, panellerin üçünde RandomForest. Teslim edilecek kod ise:
doldurma yok, kolon atma yok, panel başına ayrı reçete, LightGBM merkezli.

Ölçüldü: PDR'ın tarif ettiği ön işleme MASTER'da 351 kolonun 13'ünü bırakıyor
ve AUC'yi 0.859 → 0.788'e düşürüyor. Yani **kod haklı, PDR eski**. Ama bu farkın
sunumda ve raporda **açıkça ve gerekçeli** anlatılması gerekiyor; jüri farkı
kendisi bulursa tutarsızlık, biz anlatırsak "ölçtük ve düzelttik" olur.
