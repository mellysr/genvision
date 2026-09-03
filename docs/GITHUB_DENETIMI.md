# GitHub Deposu Denetimi — `mellysr/genvision`

Tarih: 02.09.2026 · Denetlenen sürüm: `41bff7e` (24.08.2026, son commit)
Karşılaştırıldığı sistem: `~/kansergen` (üretim hattı, 15–16.08.2026 ölçümleri)

---

## 0. Otuz saniyede durum

Depoda **tek bir iş kolu** var: İsmail'in 4×4 bit-permütasyon ablasyon çalışması
(16 betik, 240 model konfigürasyonu, 24.08.2026). Bu çalışma **iyi ve değerli** —
ama depoda **final günü çalıştırılacak sistem yok**.

| | Depoda (`genvision`) | Yerelde (`~/kansergen`) |
|---|---|---|
| Ablasyon / grup analizi | ✅ 240 konfigürasyon | kısmi |
| Eğitilmiş model artefaktı | ❌ yok | ✅ 24 model (18 MB) |
| Tahmin / gönderim scripti | ❌ yok | ✅ `predict2.py` (3 sn) |
| Karar eşiği | ❌ sabit 0.50 | ✅ panel başına kalibre |
| Prior kayması düzeltmesi | ❌ yok | ✅ yöntemin omurgası |
| Dürüst (iç içe) skor ölçümü | ❌ yok | ✅ 0.613, iki protokolle |
| Determinizm kanıtı (Şartname 7.5) | ❌ yok | ✅ fark 0.000 |
| Final günü senaryo testleri | ❌ yok | ✅ 28 senaryo |
| Sürüm pinleri | ❌ yok (README'de metin) | ✅ `requirements.txt` |

**Eğitim CSV'leri iki tarafta birebir aynı** (md5 dört panelde de eşleşiyor) —
yani iki iş kolu aynı veriyi kullanıyor, birleştirilmelerinin önünde veri
engeli yok.

---

## 1. Depoda olan ve KORUNMASI gereken

Bunlar fazlalık değil, kazanım:

1. **Grup düzeyinde ablasyon (4 bit, 15 permütasyon × 16 çift).** Bizim tarafta
   bu ölçekte bir ablasyon yok. `CAT` grubunun CFTR'de zarar verdiği bulgusu
   üç algoritmada birden çıkmış — tesadüf değil, kullanılabilir bir bulgu.
2. **Doldurmama kararının bağımsız teyidi.** İki iş kolu birbirinden habersiz
   aynı sonuca varmış (tablo2 doldurmalı hat → bu çalışma: MASTER +0.13,
   PAH +0.25…+0.40 MCC). Rapor için güçlü bir cümle: *aynı kararı iki ayrı
   ekip iki ayrı protokolle ölçtü.*
3. **Kendi kısıtını kendisi yakalamış olması.** Depo README'si "LightGBM her
   panelde kazandı bulgusu sabit 0.50 eşiğinin ürünüdür" diye açıkça yazıyor.
   Bu, jüri karşısında zayıflık değil olgunluk göstergesidir.
4. **`01_arastirma_bulgulari.md`** — prior kaymasını (−52…−64 puan) bağımsız
   olarak bulmuş ve doğru çözümü (prior düzeltmesi + eşik) tarif etmiş.
   Bizim `FINAL_STRATEJI.md` §3.6 ile aynı yere varıyor.

---

## 2. En kritik bulgu: depodaki F1 sayıları yarışma F1'i DEĞİL

Depo tablosundaki F1'ler eğitim dağılımında, 0.50 eşiğinde ölçülmüş. O dağılımda
varyantların %69–83'ü zaten patojenik. "Her şeye patojenik de" diyen sıfır-zekâ
taban çizgisiyle karşılaştırınca:

| Panel | Eğitim priorü | "Hepsine patojenik" F1 | Depo F1 @0.50 | Fark | Test priorü | Dürüst beklenti (bizim ölçüm) |
|---|---:|---:|---:|---:|---:|---:|
| MASTER | 0.733 | 0.846 | 0.881 | **+0.035** | 0.143 | 0.522 |
| KANSER | 0.691 | 0.817 | 0.912 | +0.095 | 0.167 | 0.664 |
| PAH | 0.833 | **0.909** | 0.918 | **+0.009** | 0.286 | 0.627 |
| CFTR | 0.811 | 0.896 | 0.930 | +0.034 | 0.167 | 0.624 |

PAH'ta model, hiçbir şey öğrenmemiş bir taban çizgisinin **0.009 üstünde**.
Bu, modelin kötü olduğunu göstermez — **metriğin yanlış dağılımda okunduğunu**
gösterir. Depodaki 0.88–0.93 aralığı sunuma veya rapora "beklenen skorumuz"
diye girerse, final günü gelen ~0.52–0.66 karşısında **beyan-sonuç uyuşmazlığı**
doğar; Şartname 7.5 (jüri kodu yeniden çalıştırabilir) altında bu ciddi risktir.

**Yapılacak:** depo README'sindeki tabloların başlığına "eğitim dağılımında,
eşik 0.50 — yarışma metriği DEĞİL" ibaresi; beyan edilecek tek sayı **0.613**.

---

## 2b. ÖLÇÜM: depodaki hat final günü ne alırdı?

`depo_karsilastirma.py` deponun hattını birebir yeniden kuruyor (aynı özellikler,
aynı panel maskeleri, fold-içi ordinal kodlama, doldurma yok, depo betiklerindeki
LightGBM parametreleri) ve **iki hattı aynı terazide** ölçüyor: 5 kat × 3 tohum,
metrik test kompozisyonuna taşınmış patojenik F1.

| Panel | DEPO @0.50 | DEPO eşik kalibre | DEPO AUC | BİZ @0.50 | BİZ kalibre | BİZ AUC |
|---|---:|---:|---:|---:|---:|---:|
| MASTER | 0.430 | 0.519 | 0.849 | 0.403 | 0.522 | 0.859 |
| KANSER | 0.600 | 0.657 | 0.910 | 0.604 | 0.664 | 0.915 |
| PAH | 0.567 | 0.569 | 0.779 | 0.511 | 0.627 | 0.780 |
| CFTR | 0.378 | 0.554 | 0.882 | 0.657 | 0.624 | 0.935 |
| **ORTALAMA** | **0.494** | **0.575** | 0.855 | 0.544 | **0.613** | 0.872 |

**Ayrıştırma — fark nereden geliyor:**

| Aşama | Panel ort. F1 | Katkı |
|---|---:|---:|
| Deponun bugünkü hâli (eşik 0.50) | 0.494 | — |
| Deponun hattı + eşik kalibrasyonu | 0.575 | **+0.081** |
| Bizim üretim hattımız (ölçüm anındaki sürüm) | 0.609 | +0.035 |

Yani depo ile aramızdaki 0.115'lik farkın **%70'i eşik**, %30'u model/reçete.
Eşik bir saatlik iştir; asıl mesele o değil.

**Asıl mesele şu:** yukarıdaki 0.494 bile, *biri oturup eksik tahmin kodunu
yazarsa* alınacak sayıdır. Deponun bugünkü hâli **hiçbir gönderim üretmiyor** —
eğitilmiş model yok, eşik yok, `tahmin_<PANEL>.csv` yazan script yok. Final günü
"depoyu klonla ve çalıştır" senaryosunun karşılığı sıfırdır. `uretim-hatti`
dalı (PR #1) tam olarak bu boşluğu kapatıyor.

**Panel notları:**
- **CFTR** deponun en zayıf noktası: 0.378 → kalibre edilince 0.554, bizde 0.657.
  Sebep, deponun kendi README'sinde yazdığı sabit-eşik sorunu artı CFTR'de
  MASTER takviyesinin (bizde AUC 0.868→0.935) olmaması.
- **PAH** eşikten neredeyse hiç kazanmıyor (0.567→0.569): bu panelde eşik platosu
  dar, kazanç modelin/özelliklerin kendisinden geliyor (bizde 0.627).
- **AUC farkı küçük** (0.855 vs 0.872) — depodaki modeller kötü değil; sıralama
  kalitesi yakın. Fark kararın nasıl verildiğinde.


---

## 3. EKSİKLER (öncelik sırasıyla)

### 3.1. 🔴 Final günü çalışacak hat depoda yok
Depo, jüri "kodunuzu çalıştırın" derse **çalıştırılabilir bir gönderim üretmiyor**:
eğitilmiş model yok, eşik yok, `tahmin_<PANEL>.csv` üreten script yok.
→ `predict2.py` + `artefakt/` (18 MB, en büyük dosya 1.4 MB — LFS'siz sığar) +
`train2.py` + `recete.py` + `kansergen_core.py` depoya girmeli.

### 3.2. 🔴 Eşik ve prior düzeltmesi depoda yok
Depo kendi README'sinde "yapılmadı" diyor. Bu tek başına panel ortalamasında
**+0.10 F1** — projedeki en büyük tek kaldıraç. Yerel tarafta ölçülmüş ve
çalışıyor; depoya taşınması gereken şey bu.

### 3.3. 🟠 Dürüst ölçüm protokolü yok
Depoda tüm skorlar tek protokolle, iyimserlik ölçümü olmadan. Eşik/seçim
iyimserliği ölçülmezse rapordaki sayı şişik kalır (bizde CFTR'de +0.097 ölçüldü).
→ `teshis_iyimserlik.py` ve `dogrulama_holdout.py` depoya.

### 3.4. 🟠 Hiperparametre araması yok — **eklendi**
Depo hiperparametreleri elle seçiyor ("kapasite eşleştirmesi" gerekçesiyle;
karşılaştırma için doğru, performans için değil). Bu turda eklendi:
**`optuna_arama.py`** (bkz. §5).

### 3.5. 🟠 Final günü dayanıklılık testi yok — **eklendi**
Test CSV'sinin hangi biçimde geleceği bilinmiyor. Bu turda 28 senaryoluk uçtan
uca takım yazıldı ve **4 çökme bulunup düzeltildi** (bkz. §6).

### 3.6. 🟡 Ortam sabitlenmemiş
README'de sürümler metin olarak yazılı ama `requirements.txt` yok, pin yok.
Jüri yeniden çalıştırırsa aynı sayı çıkmayabilir. → `requirements.txt` depoya.

### 3.7. 🟡 Depo düzeni
- Kod `data/sources/ismail/...` altında yaşıyor; `src/` ve `notebooks/` boş.
  Kod `src/`'ye, veri `data/`'ya taşınmalı.
- `data/sources/{berat,beyza,melike}/` yalnızca `kaynaklar.md` içeriyor —
  ekibin üç üyesinin işi depoda görünmüyor.
- Eğitim CSV'leri iki yerde tekrarlanacak (`train_sets/` + `veri/`) — tek
  konumda kalmalı.
- `.gitignore` senaryo çıktılarını, `__pycache__`, `*.db` ve `senaryo/` dizinini
  kapsamalı (yerelde senaryo çıktıları 65 MB).

### 3.8. 🟡 Sızıntı kanıt dosyası (Q19) hiçbir tarafta toplanmamış
Şartname sızıntı olmadığını **yarışmacının kanıtlamasını** istiyor. Dört katmanlı
malzeme `FINAL_STRATEJI.md` §5.2'de dağınık duruyor; tek dosyaya toplanıp depoya
konmalı.

---

## 4. FAZLALIKLAR / karışıklık yaratanlar

1. **`tablo/tablo1-3.csv`** farklı bir ön işlemeden (doldurmalı) ve farklı fold
   bölmesinden geliyor. Depo README'si bunu dipnotta söylüyor ama tablolar ana
   akışta duruyor ve **çelişkili model önerileri** içeriyor (tablo3: RandomForest;
   yeni çalışma: LightGBM). → `arsiv/` altına taşınıp "eski hat, karşılaştırma
   için" başlığı konmalı.
2. **16 ayrı betik** aynı üç satırı tekrarlıyor. `tum_16_calistir.py` zaten var;
   tek `koş.py --panel X --model Y` yeterdi. Zarar vermiyor, sadece bakım yükü —
   final öncesi dokunulmamalı.
3. **`final/modeller/`, `final/tahminler/`** boş `.gitkeep` klasörleri: içi
   dolmayacaksa kaldırılmalı, dolacaksa §3.1 ile doldurulmalı.
4. **RandomForest sonuçları** sabit 0.50 eşiğiyle sistematik olarak haksız
   ölçülmüş (depo bunu kendisi söylüyor). Eşik öğrenilmeden bu satırlar
   yorumlanmamalı — silinmemeli ama "eşik-bağımlı" damgası konmalı.

---

## 5. Optuna — eklendi (`optuna_arama.py`)

Naif Optuna bu veride **zarar verir**: 60 denemenin en iyisi, aynı bölmede
ölçüldüğü için kendi gürültüsünün tepesini seçer. CFTR'de tek ölçümün sapması
**±0.20**; n=111'de "kazanç" uydurmak çok kolay.

Bu yüzden script üç kuralla çalışır:

1. **Amaç fonksiyonu yarışma metriği**: test kompozisyonuna taşınmış patojenik
   F1, **iç içe eşik protokolüyle** (eşik dışarıda seçilir, F1 görülmemiş
   parçada ölçülür). Ham CV F1'i veya MCC@0.50 değil.
2. **Aday, yalnızca arama skoruna göre seçilir** (arama birincisi) — doğrulamada
   birkaç aday deneyip en iyisini almak yasak. Ölçüldü: smoke koşusunda 3 aday
   arasından en iyisi +0.094 "kazanç" gösteriyordu, eşleştirilmiş bakışta
   kazanç **yoktu**.
3. **Kabul kuralı eşleştirilmiş**: kazanan, aramanın hiç görmediği CV tohumlarıyla
   (101/202/303) ve tam tekrarlı protokolle yeniden ölçülür; kabul için
   *eşleşmiş ortalama fark* eşiği geçmeli **ve** katların ≥%60'ında kazanmalı.
   Geçmezse çıktı "KABUL EDİLMEDİ" der ve mevcut reçete korunur.

```bash
python3 optuna_arama.py --panel hepsi --deneme 60 --kayit optuna_arama.db
```

---

## 6. Final günü dayanıklılık — `final_senaryo_testleri.py`

28 senaryo, her biri final günü yazılacak komutun aynısını alt süreç olarak
koşturur ve gönderim dosyasını yarışma formatına göre denetler.

**Sertleştirmeden ÖNCE bulunan dört çökme** (dördü de `predict2.py`'ı tamamen
durduruyordu — final günü gönderim üretilemezdi):

| # | Senaryo | Eski davranış |
|---|---|---|
| 1 | Ayraç `;` olan CSV (Excel/TR yereli) | `KeyError: 'Variant_ID'` |
| 2 | ID kolonu `variant_id` / `VariantID` | `KeyError: 'Variant_ID'` |
| 3 | Ondalık ayracı virgül (`0,0123`) | `ParserError` — ya da sessizce **343 kolon NaN** |
| 4 | 0 satırlık (yalnız başlık) dosya | `ValueError: non empty` |

Ayrıca iki davranış değişikliği:

- **Panel izolasyonu:** bir panel çökerse diğer üçünün gönderimi yine üretilir.
  Eskiden bir model dosyasının eksikliği **dört panelin gönderimini birden**
  götürüyordu. Script artık çıkış kodu 2 ile ve yüksek sesle biter.
- **Gönderim denetimi:** "Label sadece 0/1 olmalı" artık hatırlatma değil,
  yazılan dosyadan geri okunarak yapılan bir denetim (kolonlar, satır sayısı,
  ID eşleşmesi, 0/1 kısıtı).

Sertleştirme sonrası: **28/28 geçiyor.** Yerel kaydı bozmadığı doğrulandı —
TR yerelli, BOM'lu, kolon sırası karışık ve ID'si yeniden adlandırılmış
dosyalar normal dosyayla **birebir aynı etiketleri** üretiyor.

---

## 7. Yapılacaklar listesi

| # | İş | Kim | Süre | Öncelik |
|---|---|---|---|---|
| 1 | Üretim hattını depoya taşı (`src/`, `artefakt/`, `requirements.txt`) | Beyza/Berat | 1 sa | 🔴 |
| 2 | Depo README'sindeki F1 tablolarına "eğitim dağılımı, eşik 0.50" ibaresi | İsmail | 15 dk | 🔴 |
| 3 | Beyan edilecek tek sayıyı 0.613'te sabitle (rapor + sunum + depo) | ekip | 30 dk | 🔴 |
| 4 | PDR ↔ kod uyumsuzluğunu kapat (PDR: medyan+RF, kod: doldurmasız+panel reçetesi) | ekip | 2 sa | 🔴 |
| 5 | Optuna aramasını 4 panelde koştur, kabul edilenleri reçeteye işle | Berat | koşuyor | 🟠 |
| 6 | Sızıntı kanıt dosyasını (Q19) tek dokümanda topla | Beyza | 1 sa | 🟠 |
| 7 | Ablasyon bulgularını (CAT/CFTR, grup katkıları) rapora ekle | İsmail | 1 sa | 🟠 |
| 8 | `tablo/` → `arsiv/`, boş `.gitkeep` klasörlerini temizle | İsmail | 15 dk | 🟡 |
| 9 | Depo düzeni: kod `src/`'ye, veri tek konuma, `.gitignore` | Beyza | 30 dk | 🟡 |
| 10 | Final günü kontrol listesini depo README'sine koy | Beyza | 15 dk | 🟡 |

---

## 8. Final günü kontrol listesi (güncel)

```bash
cd ~/kansergen
python3 final_senaryo_testleri.py          # sabahtan: 28/28 geçmeli
python3 predict2.py --test ./test --art ./artefakt --out ./gonderim
```

1. Çıkış kodu **0** mı? (2 ise koşum temiz değil — stderr'deki listeye bak.)
2. "GÖNDERİM DENETİMİ" bloğunda dört panel de **TAMAM** mı?
3. Okuma notlarında "ayraç ';'" veya "ondalık virgül düzeltildi" yazıyorsa
   normaldir — dosya TR yerelinden gelmiş demektir, düzeltme uygulandı.
4. Her panelde `strateji=sabit` mi? CFTR'de "oran devreye girdi" **beklenen**
   davranıştır (holdout'ta %72 oranında tetikleniyor), panik yok.
5. Süre 3 saniye civarı mı? (Q34: cevap süresi önemli.)

---

## 9. 02.09.2026 — kurulum turunda yapılanlar (Faz 0–3)

### Faz 0 — final günü çıktı üretmeme riski kapatıldı

| Bulgu | Eski davranış | Şimdi |
|---|---|---|
| `scipy==1.8.0` pini numpy 1.26 ile uyumsuz | Her koşumda uyarı; temiz makinede determinizm iddiası çürüyebilirdi | 1.11.4; determinizm denetimi yeniden koşuldu, dört panelde fark **0.000e+00**; smoke gönderimi bayt bayt aynı |
| Dosya adında panel adı yoksa | **Hiç çıktı üretilmiyordu** | Kolon başına eksiklik profilinden panel çıkarımı (L1 + Macar ataması) — adsız dosyalarda **4/4 doğru** |
| Elle müdahale yolu yok | — | `--panel test1.csv=MASTER` |
| Kolon adı değişirse | Sessizce hepsi NaN, çöp tahmin | Ham dosya kolonlarına bakan denetim, %80 altında yüksek sesle durur |
| Birleşik tek dosya | Desteklenmiyordu | `Panel` kolonlu CSV panellere bölünür |
| Dejenere prior tahmini | "sapma çok büyük" sahte alarmı | "hesaplanamadı — yok sayın" |
| Senaryo takımı | 28 | **32/32** |

### Faz 1 — veri modellemesi: dört fikrin dördü de reddedildi

`kopya_cat`, `sessiz`, `sabit_at`, `ek_etkilesim` — hiçbiri eşleştirilmiş dürüst
protokolde kabul eşiğini geçmedi. Ayrıntı: `faz1_sonuc.json`.

**Yan ürün — ölçüm tabanı (`OLCUM_TABANI.md`):** CFTR'de SIFIR bilgi taşıyan iki
sabit kolon eklemek dürüst F1'i 0.624 → 0.779 çıkarıyor ve eski kabul kuralını
geçiyor. Yedi bilgisiz adayın ikisi kuralı geçti. Kabul kuralına üçüncü koşul
eklendi: **kazanç, o panelin null kontrol tabanını aşmalı.**

### Faz 2 — Optuna: dört kabulden biri hayatta kaldı

| Panel | Kazanç | Panelin null tabanı | Karar |
|---|---:|---|---|
| KANSER | +0.0355 | tohum −0.004…+0.020 | **KABUL** |
| MASTER | +0.0066 | tohum −0.012…+0.004 | RED (panel ort. katkısı +0.0017) |
| PAH | −0.0263 | — | RED |
| CFTR | +0.0436 | kolon ±0.14 | RED |

### Faz 3 — jüri savunması

- `SIZINTI_KANITI.md` (Q19) dört katman **ölçülerek** üretiliyor.
- `shap_analiz.py` PDR Şekil 4'ü yeniden üretiyor; PDR ile farkın nedeni ölçüldü
  (PDR'ın %30 filtresi `AL_` bloğunun 334 kolonundan 0–1'ini bırakıyor).
- `deney_rf.py` taşındı: PDR'ın RandomForest önerisinin elenme kanıtı.
- `PDR_SONRASI_DEGISIKLIKLER.md`: PDR ↔ kod farkının satır satır gerekçesi.
