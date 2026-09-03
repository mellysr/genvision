# KanserGen — Teknik Bulgu ve Strateji Raporu (Sürüm 2)

> **GÜNCELLEME 02.09.2026:** Bu belgedeki panel ortalaması **0.609**, o tarihteki
> reçeteye aittir. KANSER paneline Optuna ile bulunan lgb hiperparametreleri
> işlendikten sonra dürüst panel ortalaması **0.613** oldu (KANSER 0.664 → 0.681;
> diğer üç panel değişmedi). Kilitli %30 holdout 0.611 ile teyit ediyor.
> **Beyan edilecek sayı 0.613'tür.** Ayrıntı: `OLCUM_TABANI.md`,
> `PDR_SONRASI_DEGISIKLIKLER.md`.

**TEKNOFEST 2026 Sağlıkta Yapay Zeka · Üniversite ve Üzeri Seviyesi**
Genetik varyant patojenite sınıflandırması — final hazırlık çalışma dokümanı
Güncelleme: 15.08.2026

> İç çalışma dokümanıdır; teslim edilecek resmî Proje Detay Raporu değildir.
> Rapordaki her sayı eğitim verisi üzerinde ölçülmüştür.
>
> **Sürüm 2'de ne değişti:** Sürüm 1'in "sonraki adımlar" listesindeki beş maddenin
> hepsi ölçüldü ve **üçü sürüm 1'in beklentisini çürüttü**. Ayrıca ölçüm
> protokolüne bir dürüstlük katmanı eklendi (eşik seçim iyimserliği), bu da
> beklenen skoru aşağı çekti. Üretim kodunda final günü çökme yaratacak bir hata
> bulunup düzeltildi.

---

## 0. Yönetici Özeti

Dört genetik panel (MASTER, KANSER, PAH, CFTR) için varyantların patojenik/benign
sınıflandırması yapılır. Metrik patojenik-odaklı F1, dört panelin ortalaması.

**Sürüm 2'nin dört ana bulgusu:**

1. **Tek bir "gelişmiş boru hattı" yanlış bir hedeftir.** Ek özellikler ve model
   çeşitliliği MASTER ve KANSER'de kazandırır, PAH ve CFTR'de **zarar verir**.
   Dört panel dört ayrı reçete ister. (Bölüm 4)
2. **Raporlanan F1'ler iyimserdi.** Eşik, F1'in ölçüldüğü aynı veride seçiliyordu.
   İç içe protokolle ölçülen şişme küçük panellerde 0.03-0.07. Dürüst panel
   ortalaması **0.609** (önceki iyimser tahmin 0.64). (Bölüm 5)
3. **CFTR'ye MASTER takviyesinin eski "0.60→0.80" kazancı büyük ölçüde sızıntıydı.**
   ID-temiz protokolde gerçek F1 katkısı +0.008. Ancak AUC kazancı gerçek
   (0.868→0.935) ve eşik kırılganlığını çözdüğü için takviye korundu. (Bölüm 7)
4. **Üretim kodu final günü çökerdi.** `predict.py` tanımsız bir değişken
   kullanıyordu; varsayılan modda her koşuda `NameError`. (Bölüm 8)

**Beklenen panel-ortalaması test F1: 0.609** (dürüst protokol).

---

## 1. Problemin Yapısı

### 1.1. Veri

| Panel | Eğitim n | Patojenik | Benign | Eğitim priorü | Test priorü |
|-------|---------:|----------:|-------:|--------------:|------------:|
| MASTER | 2931 | 2149 | 782 | %73 | %14 |
| KANSER | 388 | 268 | 120 | %69 | %17 |
| PAH | 372 | 310 | 62 | %83 | %29 |
| CFTR | 111 | 90 | 21 | %81 | %17 |

MASTER dört panelin birleşik havuzu; diğer üçü hastalık-özel alt paneller.

**Yeni yapısal bulgu:** alt paneller birbirleriyle hiç kesişmiyor (KANSER∩PAH =
KANSER∩CFTR = PAH∩CFTR = 0). Örtüşme yalnızca MASTER'ladır: KANSER 246, PAH 255,
CFTR 77 — toplam 578 ortak Variant_ID, **sıfır etiket çelişkisi**. MASTER'da ID
tekrarı yoktur.

### 1.2. Değerlendirme

Patojenik sınıf F1; panel başına ayrı; dört skorun ortalaması toplam puanın %90'ı.
Çıktı ikili etiket. Test seti eğitimle aynı sütun yapısında, etiket gizli.

### 1.3. Neden zor bırakılmış

Şartname bunu "Klinik Stres Testi" olarak adlandırıyor: test seti bilerek
benign-ağırlıklı. Ayrıca sütun isimleri gizlenmiş, genomik adres kaldırılmış,
eksik değer ve gürültü kasıtlı bırakılmış.

---

## 2. Veriyi Anlama — Gizli Sütunların Çözümü

Sütun *isimleri* gizli ama hücre *değerleri* açık. Değerler okunup şartnamedeki
kategori tanımlarıyla ve genetik alan bilgisiyle eşleştirildi.

### 2.1. Blokların ayırt ediciliği (OOF ROC-AUC, LightGBM)

| Blok | İçerik | Kolon | MASTER | KANSER | PAH | CFTR |
|------|--------|------:|-------:|-------:|----:|-----:|
| AL_ | Popülasyon frekansı | 334 | 0.79 | 0.85 | 0.64 | 0.78 |
| EK_ | Evrimsel korunmuşluk | 9 | 0.73 | 0.78 | 0.67 | 0.75 |
| CAT_ | Kategorik meta-veri | 6 | 0.69 | 0.83 | 0.59 | 0.66 |
| AA_ | Amino asit değişimi | 2 | 0.66 | 0.63 | 0.60 | 0.60 |
| Hepsi | — | 351 | 0.85 | 0.91 | 0.78 | 0.83 |

### 2.2. AL_ — sürüm 1'in tanımı düzeltildi

Sürüm 1 bu bloğu "frekans + allel sayımı + homozigot sayısı" olarak tanımlıyordu.
Ölçüm bunu düzeltiyor: **334 kolonun 333'ü [0,1] aralığında ondalık büyüklük;
tek tamsayı kolon (`AL_185`) tüm satırlarda sabit 264690** (toplam örneklem
sayısı). Blokta sayım veya homozigot metriği yoktur.

Doluluk oranları yedi kümede toplanıyor (105/120/40/24/18/11/10 kolon) — bunlar
farklı veritabanı/popülasyon gruplarına karşılık gelir.

**Klinik olarak en önemli gözlem:** blok içinde *varlık/yokluk* bilgisi
(AUC 0.66-0.67) *frekans büyüklüğünden* (AUC 0.54-0.58) çok daha güçlüdür. Yani bu
veri setinde **ACMG PM2 (popülasyonda yokluk) kriteri, BA1/BS1 (yüksek frekans)
kriterlerinden baskındır**.

### 2.3. EK_ — artık "muhtemelen" değil

Sürüm 1 "muhtemelen GERP/phyloP ama hangisi bilinemez" diyordu. Kolonların değer
aralıkları dbNSFP'nin belgelenmiş maksimumlarıyla birebir eşleşiyor:

| Kolon | Gözlenen aralık | Karşılık | Parmak izi |
|-------|-----------------|----------|-----------|
| EK_1 | 0.856 … **6.170** | GERP++ NR (nötr oran) | maks 6.17, hep pozitif |
| EK_2 | −11.90 … **6.170** | GERP++ RS (reddedilen ikame) | maks 6.17, min ≈ −12.3 |
| EK_4, EK_5, EK_6 | 0 … 1 | phastCons (olasılık) | [0,1] sınırı |
| EK_7 | −3.32 … **10.003** | phyloP100way vertebrate | maks 10.003 |
| EK_8 | −5.72 … **0.756** | phyloP17way primate | maks 0.756 |
| EK_3, EK_9 | −11.4…7.0 / −20.0…11.9 | phyloP ailesi | belirsiz |

Üç bağımsız maksimum eşleşmesi (6.17 / 10.003 / 0.756) tesadüf sayılamaz. EK_3 ve
EK_9 için "belirsiz" demek gerekir. Tekil güç sıralaması (MASTER): EK_7 (0.712) >
EK_9 (0.657) > EK_2 (0.650). Yüksek korunmuşluk → patojenik (**ACMG PP3**).

### 2.4. CAT_ ve AA_

CAT_1 = gnomAD popülasyonu, CAT_2 = AllofUs popülasyonu, CAT_3/4/5 = arkaik genom
genotipi, CAT_6 = dizileme kalite bayrağı.
CAT_3/CAT_4/CAT_5 birbirinin kopyasıdır: **MASTER'da %99.9, diğer üç panelde %100
aynı** (sürüm 1 "MASTER'da %87" diyordu). CAT_4 ve CAT_5 güvenle atılabilir.

AA_1/AA_2 = referans/alternatif amino asit. Sürüm 1'de atlanan iki nokta:
- `AA_2` içinde **`*` = stop kodon** bulunuyor (nonsense varyant, **ACMG PVS1** —
  en güçlü patojenik kriter). MASTER'da 5 satır.
- **Sinonim varyant hiç yok** (AA_1 == AA_2 hiçbir satırda). Veri seti yalnızca
  missense/nonsense varyant içeriyor.

### 2.5. Panel farklılıkları — neden PAH en zor

PAH'ta AL_ bloğu yalnızca 0.64 AUC verir (diğerlerinde 0.78-0.85). PAH
varyantlarının frekans bilgisi ya yok ya ayırt etmiyor; tek dayanak korunmuşluk.
Bu yüzden PAH final skorunun en zayıf halkasıdır.

---

## 3. Eksik Değerler — Kritik Bulgu (değişmedi)

Boşluk rastgele değil, patojeniğe kayıyor:

| Panel | Ort. doluluk | En boş satırların patojenik oranı | Panel geneli |
|-------|-------------:|----------------------------------:|-------------:|
| MASTER | %45 | %82 | %73 |
| KANSER | %42 | %84 | %69 |
| PAH | %45 | %93 | %83 |
| CFTR | %70 | %100 | %81 |

Yalnızca eksiklik maskesiyle kurulan model bile ayırt edici (AUC 0.75-0.88). %30
eksik-filtre + medyan doldurma, ham NaN'a göre ~0.10 F1 kaybettirir.

**Yapılmayacaklar:** boş satır silmek, 0 atamak, imputation, SMOTE.

---

## 4. Kapasite Paradoksu — Sürüm 2'nin Ana Bulgusu

Sürüm 1 "panel başına 3'lü boosting ensemble" kararı vermişti. Bu her panele
uygulanınca zarar veriyor:

| Varyant | MASTER | KANSER | PAH | CFTR | ORT |
|---------|-------:|-------:|----:|-----:|----:|
| lgb ham | 0.505 | 0.664 | **0.623** | **0.645** | 0.609 |
| lgb +AA | 0.521 | **0.683** | 0.608 | 0.647 | 0.615 |
| ENS ham | 0.513 | 0.660 | 0.599 | 0.624 | 0.599 |
| ENS +AA | **0.528** | 0.678 | 0.596 | 0.628 | 0.607 |
| ENS +AA +maske | 0.521 | 0.681 | 0.602 | 0.628 | 0.608 |

Aynı örüntü iki bağımsız eksende (özellik zenginleştirme ve model çeşitliliği)
tekrarlanıyor: **MASTER ve KANSER kazanıyor, PAH ve CFTR kaybediyor.**

Bu bir "hangi model daha iyi" sorusu değil, **kapasite** sorusudur. MASTER (n=2931)
ve KANSER (AUC 0.91, kolay ayrılan panel) ek kapasiteyi kullanabiliyor; PAH
(AUC 0.78, zor) ve CFTR (n=111) aşırı uyum yapıyor.

**Sonuç:** dört panel dört ayrı reçete ister. Bu, hocanın "dört ayrı model"
vurgusunun veri tarafındaki karşılığıdır.

### 4.1. Grantham hipotezi çürütüldü

Sürüm 1 madde 1'de AA_ → Grantham dönüşümü "EN UMUT VERİCİ, PAH'ı kurtarabilir"
diye işaretlenmişti. Grantham (1974) 20×20 kimyasal uzaklık matrisi, BLOSUM62,
hidropati/hacim/polarite/yük farkları ve stop-kodon bayrağı türetildi (20 özellik).

Sonuç: **PAH, bu özelliklerin zarar verdiği tek paneldir** (dürüst F1 0.627→0.586).
Kazanç MASTER'dadır (+0.013). Hipotez tersine çıktı.

### 4.2. AL_ özetleme

334 kolon 29 anlamlı özete indirildi (maks/log-maks/doluluk, ACMG BA1-BS1 sayaçları,
veritabanı grubu başına özet). Kazanç yok (ortalama 0.609→0.595).

Yan bulgu: ham AL_ bloğu tamamen özetle değiştirildiğinde toplam özellik 351→46'ya
düşüyor, kayıp yalnızca 0.012 ve koşum 5× hızlanıyor. Sadeleştirme gerekirse
kullanılabilir bir takas.

### 4.3. Olasılık kalibrasyonu çürütüldü

Sürüm 1 madde 4 izotonik/Platt kalibrasyonu öneriyordu. Kat-dışı uygulandığında
**her panelde zarar** verdi:

| Panel | ham | izotonik | Platt |
|-------|----:|---------:|------:|
| MASTER | 0.505 | 0.505 | 0.505 |
| KANSER | 0.664 | 0.653 | 0.662 |
| PAH | 0.623 | 0.615 | 0.615 |
| CFTR | 0.645 | 0.570 | 0.578 |

Sebep: F1 için önemli olan olasılıkların doğruluğu değil sıralaması; kalibrasyon
sıralamayı korurken küçük panellerde gürültü ekliyor.

---

## 5. Ölçüm Dürüstlüğü — Eşik Seçim İyimserliği

### 5.1. Sorun

Sürüm 1'deki tüm F1 değerlerinde eşik, F1'in raporlandığı **aynı** OOF tahminleri
üzerinde seçiliyordu. Eşik tek serbest parametredir, ama F1 ona çok duyarlıysa bu
ciddi şişme yaratır.

### 5.2. Çözüm — iç içe protokol

OOF tahminler 5 parçaya bölünür; eşik dört parçada seçilir, F1 beşincide ölçülür
(20 tekrar). Bu, final gününün birebir taklididir: eşik eğitimden seçilir,
görülmemiş veride uygulanır.

| Panel | Konfigürasyon | Raporlanan | Dürüst | İyimserlik |
|-------|---------------|-----------:|-------:|-----------:|
| MASTER | ENS+AA | 0.528 | 0.522 | +0.006 |
| KANSER | ENS+AA | 0.678 | 0.664 | +0.013 |
| PAH | ham | 0.623 | 0.627 | −0.004 |
| CFTR | ham | 0.645 | 0.616 | +0.029 |
| CFTR | takviyeli | 0.722 | 0.624 | **+0.097** |

**Karar değiştiren örnek:** KANSER'de ham tabloya bakınca "+AA iyi" görünüyor
(0.664→0.683). Dürüst tabloda o avantaj yok (0.656→0.654). Sürüm 2'nin reçetesi
dürüst tabloya göre kuruldu.

### 5.3. Eşik kırılganlığı panele göre çok değişiyor

Eşiği 0.05 kaydırmanın maliyeti:

| Panel | Plato genişliği | 0.05 kaymanın maliyeti |
|-------|----------------:|-----------------------:|
| KANSER | ızgaranın %14'ü | 0.010 |
| MASTER | %12 | 0.115 |
| PAH | %1 | 0.062 |
| CFTR (takviyesiz) | %1, band 0.00 | 0.013 |

PAH'ta özellik eklendikçe AUC yükseliyor (0.780→0.803) ama F1 yükselmiyor.
Darboğaz modelin sıralama gücü değil, eşiğin oturacağı platonun darlığıdır.

---

## 6. Karar Eşiği ve Kalibrasyon Kayması Sigortası

FP maliyet katsayısı (test/eğitim prior oranı): MASTER 16.5× · KANSER 11.2× ·
PAH 12.5× · CFTR 21.4×. Naif 0.50 eşiğe karşı test-bilinçli eşik panel başına
~+0.10 F1 kazandırır. Bu hâlâ tek en büyük kaldıraçtır.

### 6.1. Üç strateji, kayma altında ölçüldü

Olasılıklara −1.5 … +1.5 logit sistematik kayma eklenerek (dört panel ortalaması):

| Kayma | fixed | auto | rate |
|------:|------:|-----:|-----:|
| −1.5 | 0.475 | 0.568 | 0.593 |
| −1.0 | 0.543 | 0.576 | 0.593 |
| −0.5 | 0.578 | 0.580 | 0.593 |
| 0.0 | **0.618** | **0.618** | 0.593 |
| +0.5 | 0.584 | 0.584 | 0.593 |
| +1.0 | 0.557 | 0.565 | 0.593 |
| +1.5 | 0.533 | 0.553 | 0.593 |

- Oran tabanlı eşik kaymadan **tamamen bağımsız** (düz 0.593) — tasarım amacını
  birebir yerine getiriyor.
- `auto` her noktada `fixed`'e eşit veya ondan iyi → varsayılan doğru seçim.
- Kırılma noktası ±0.5 logit: bunun ötesinde oran tabanlı eşik öne geçer.

### 6.2. Koruma katsayıları

| HI / LO | kaymasız | en kötü | ortalama |
|---------|---------:|--------:|---------:|
| 1.8 / 0.55 (sürüm 1) | 0.618 | 0.553 | 0.578 |
| **1.4 / 0.7 (seçilen)** | 0.617 | 0.571 | 0.583 |
| 1.15 / 0.85 | 0.610 | **0.584** | **0.593** |

Seçim gerekçesi: kaymasız durumdan 0.001 ödün verip kuyruk kaybını 0.018 azaltıyor.
Azami koruma isteniyorsa 1.15/0.85 tek satırlık değişiklik.

---

## 7. CFTR'ye MASTER Takviyesi — Sızıntı Denetimi

Sürüm 1'deki iddia: CFTR (n=111) tek başına öğrenemiyor, MASTER satırları eklenince
F1 0.60→0.80. Şüphe: CFTR'nin 77 Variant_ID'si MASTER'da da var.

Üç protokol karşılaştırıldı:

| Protokol | Raporlanan | Dürüst | AUC |
|----------|-----------:|-------:|----:|
| A) takviye yok | 0.645 | 0.616 | 0.868 |
| B) takviye, ID filtresiz | 0.744 | 0.679 | 0.942 |
| C) takviye, doğrulama ID'leri çıkarılmış | 0.722 | 0.624 | 0.935 |

**Sızıntının şişirdiği: +0.055. Takviyenin gerçek F1 katkısı: +0.008**
(n=111'de sapma ±0.17, yani gürültü sınırında). Sürüm 1'in "0.60→0.80" rakamı
B protokolünden geliyordu ve güvenilmezdir.

**Yine de takviye korundu.** Gerekçe: AUC kazancı temiz protokolde bile büyük
(0.868→0.935) ve eşik platosunu 0.00 genişlikten 0.59-0.97'ye çıkararak bu panelin
kırılganlık sorununu çözüyor. Sıralama kazancı F1 tahmininden daha güvenilir bir
sinyaldir ve ölçülen bir zarar yoktur.

---

## 8. Üretim Kodunda Bulunan İki Hata

### 8.1. Final günü kesin çökme (kritik)

`predict.py` tanımsız `RATE_GUARD` değişkenini kullanıyordu; tanımlı olanlar
`GUARD_HI`/`GUARD_LO` idi. Varsayılan `--strateji auto` bu satırı her koşuda
değerlendirdiği için script **NameError ile çökerdi**. Final günü çalıştırılacak
tek script buydu.

### 8.2. Sigorta yanlış büyüklükle karşılaştırıyordu

`auto` modu, sabit eşiğin ürettiği pozitif oranı `rate_target` ile
karşılaştırıyordu. Ancak `rate_target` F1-optimal *seçim* oranıdır, beklenen
prevalans değil (PAH'ta %49'a karşı %29). Doğrusu, sabit eşiğin test
kompozisyonunda üreteceği beklenen pozitif orandır; bu artık eğitimde hesaplanıp
artefakta yazılıyor.

Ayrıca yanlış olduğu sürüm 1'de zaten belgelenen "paneller arası olasılık
havuzlama" kaldırıldı.

---

## 9. Uçtan Uca Strateji (Sürüm 2 Reçetesi)

| Panel | Model | Özellik | Takviye | Eşik |
|-------|-------|---------|---------|-----:|
| MASTER | LGB+XGB+CatBoost | +AA türevleri, sabit kolonlar atılmış (313) | — | 0.90 |
| KANSER | LGB+XGB+CatBoost | +AA türevleri, sabit kolonlar atılmış (301) | — | 0.76 |
| PAH | LightGBM | ham (351) | — | 0.94 |
| CFTR | LightGBM | ham (351) | MASTER (ID-temiz CV) | 0.85 |

Ortak kurallar: NaN doldurulmaz · SMOTE yok · eşik test kompozisyonuna kalibre ·
çoklu tohum · `auto` sigorta (HI 1.4 / LO 0.7).

**Beklenti:**

| Panel | AUC | Dürüst F1 | (raporlanan) |
|-------|----:|----------:|-------------:|
| MASTER | 0.859 | 0.522 ±0.034 | 0.528 |
| KANSER | 0.915 | 0.664 ±0.091 | 0.678 |
| PAH | 0.780 | 0.627 ±0.081 | 0.623 |
| CFTR | 0.935 | 0.624 ±0.171 | 0.722 |
| **ORTALAMA** | | **0.609** | 0.637 |

**Rapora ve sunuma 0.609 yazılmalıdır.**

---

## 9b. Uçtan Uca Holdout Doğrulaması — Beklentinin Bağımsız Teyidi

Bölüm 5'teki iç içe protokol OOF tahminleri üzerinde çalışıyor ve iki kaçağı
kapatmıyor: nihai modeller tüm veriyle eğitiliyor (kat modellerinden daha fazla
veri) ve reçete de tüm veriye bakılarak seçildi. `dogrulama_holdout.py` bu iki
kaçağı da kapatır:

- Her panelin **%30'u kilitlenir**, hiçbir aşamada görülmez.
- OOF, eşik seçimi ve nihai model eğitimi dahil **her şey %70'te sıfırdan** kurulur.
- Kilitli %30, şartnamedeki test kompozisyonuna yeniden örneklenir.
- `predict2.py`'ın karar mantığı (sabit eşik + `auto` sigorta) aynen uygulanır.
- 5 farklı bölünme × 100 örnekleme.

| Panel | Kilitli %30 F1 | sapma | MCC | AUC | OOF dürüst tahmin | fark | sigorta |
|-------|---------------:|------:|----:|----:|------------------:|-----:|--------:|
| MASTER | 0.520 | 0.021 | 0.438 | 0.859 | 0.522 | −0.002 | %0 |
| KANSER | 0.678 | 0.056 | 0.618 | 0.926 | 0.664 | +0.014 | %7 |
| PAH | 0.610 | 0.046 | 0.439 | 0.828 | 0.627 | −0.017 | %5 |
| CFTR | 0.637 | 0.134 | 0.567 | 0.939 | 0.624 | +0.013 | %72 |
| **ORTALAMA** | **0.611** | | | | **0.609** | **+0.002** | |

Tamamen bağımsız bir protokol, OOF tabanlı dürüst tahmini 0.002 farkla doğruluyor.
**Beyan edilecek 0.609 rakamı artık iki ayrı yöntemle desteklenmiştir.**

Bu aynı zamanda Soru-Cevap Q19'un istediği kanıttır: *"rastgele CV yerine
train→test kaymasını taklit eden kurgu — en ikna edici kanıt."*

### 9b.1. Testin ortaya çıkardığı iki uyarı

**(a) ACC prior tahmini gerçek veride aşağı yanlı.** Etiketsiz test setinden sınıf
oranı tahmin eden ACC yöntemi OOF simülasyonunda kusursuzdu (hata ≤0.006), ancak
kilitli veride sistematik sapma gösterdi: MASTER −0.019, KANSER −0.042, PAH −0.079,
CFTR −0.158. Sebep: ACC, TPR/FPR'yi kat modellerinden alır; dağıtılan model tüm
veriyle eğitildiği için daha keskindir ve aynı eşikte daha az pozitif üretir.
Teşhis bu yüzden karar girdisi olmaktan çıkarılıp kaba referansa indirildi.

**(b) CFTR'de sigorta %72 oranında devreye giriyor.** Bu panelde sabit eşik
görülmemiş veriye iyi taşınmıyor (n=111 ve takviyenin olasılıkları keskinleştirmesi).
Sigorta zarar vermiyor, önlüyor (0.637 > OOF beklentisi 0.624). Final günü CFTR'de
"oran devreye girdi" mesajını görmek **beklenen** davranıştır.

---

## 9c. ACMG Frekans Kriterleri Bu Veriye Uygulanamaz

Bölüm 2.2'deki "yüksek frekans → benign (BA1/BS1)" ifadesi yön olarak doğru ama
**mutlak eşikler kullanılamaz.** Ölçümler:

- `AL_` bloğunun 334 kolonundan 333'ü [0,1] aralığında; tek tamsayı kolon sabit.
  Blokta allel sayımı veya homozigot sayısı **yoktur**.
- Kolonların 142'si yalnızca birkaç benzersiz değer taşır (0 / 0.5 / 1) — çok küçük
  örneklemli alt popülasyonlar veya arkaik genotipler. Satır bazında maksimum almak
  bu artefaktların esiri olur.
- Yalnızca sürekli ve güvenilir alt kümede bile **patojenik varyantların %60'ının
  maksimum frekansı %5'in üzerinde** çıkar. ClinVar 3-4 yıldız patojenik missense
  varyantlarda bu biyolojik olarak imkânsızdır → değerler dönüştürülmüştür
  (şartnamenin "tersine mühendisliği engelleme" amacıyla tutarlı).
- BA1 kuralı (maks AF > %5 → benign) tek başına %32 kesinlik verir; taban orandan
  düşüktür.

**Kullanılabilir olan:** sıra bilgisi (ağaç modelleri zaten kullanır) ve
**varlık/yokluk** — ACMG **PM2** vekili. Ölçüldü: varlık/yokluk AUC **0.667**,
frekans büyüklüğü AUC **0.631**. Bu veri setinde PM2, BA1/BS1'den baskındır.

Bu bulgu raporda ve jüri karşısında "veriyi yüzeysel okumadık" kanıtıdır.

---

## 9d. Literatürle Denetim

| Sinyal | Literatürde tek başına AUC | Bizim bloğumuz | Uyum |
|--------|---------------------------:|---------------:|:----:|
| Korunmuşluk (GERP++, phyloP, phastCons) | 0.70 – 0.80 | `EK_` 0.73 | ✓ |
| Amino asit ikame matrisi (BLOSUM62) | < 0.65 | `AA_` 0.66 | ✓ |
| REVEL (meta-predictor) | 0.88 | veride yok | — |
| CADD | 0.84 | veride yok | — |

Kaynak: PathoPredictor (Bahmane ve ark. 2026), 59.302 ClinVar missense varyantı,
dbNSFP v5.1. Aynı çalışma altı algoritma arasında **LightGBM'i birinci** buluyor
(ROC-AUC 0.93), XGBoost ikinci (0.92) — bizim panel-bazlı seçimimizle örtüşüyor.

İki bağımsız AUC eşleşmesi, `EK_` ve `AA_` blok yorumlarımızın doğruluğunun güçlü
kanıtıdır. Ayrıca literatürdeki 0.93, CADD ve REVEL'i öznitelik olarak içerir;
bizim veride bu hazır predictor skorları **yoktur** (Q17). MASTER'daki 0.859'umuz
ham anotasyonlardan, hiçbir meta-predictor olmadan elde edilmiştir.

### 9d.1. Eşik yöntemimizin teorik dayanağı

`fp_weight` ile yanlış-pozitifleri ölçekleyip test F1'ini tahmin etmek,
literatürdeki standart **prior düzeltmesine denktir**: prior düzeltmesi
olasılıkta monoton artan bir dönüşümdür, dolayısıyla iki yöntem aynı karar
kurallarını üretir ve ızgara taramamız bunların tamamını kapsar.

Lipton, Elkan & Naryanaswamy (2014) kalibre olasılıklarda F1-optimal eşiğin
optimal F1'in yarısı olduğunu gösterir. Bizim prior-düzeltilmiş eşiklerimiz bundan
−0.15 ile +0.22 sapar → olasılıklarımız kalibre değildir. Bu bir kusur değildir:
eşiği doğrudan F1 tahminiyle seçtiğimiz için kalibrasyon gerekmez; nitekim
izotonik ve Platt kalibrasyonu denenmiş ve her panelde zarar vermiştir (Bölüm 4.3).

---

## 10. Sonraki Adımlar

1. **Determinizm denetimini tamamla.** Şartname 7.5 jüriye kodu yeniden çalıştırma
   yetkisi verir; beyan edilen sayı birebir çıkmalıdır. Tahmin yolu deterministik
   doğrulandı (fark 0.000); eğitim yolu koşulmalı. Paket sürümleri pinlendi.
2. **MASTER'ı iyileştir — en yüksek kaldıraç.** Dürüst F1 0.522 ile en düşük panel
   ama AUC 0.859 ve en çok verisi olan panel. CFTR'de AUC 0.868→0.935 iyileşmesi
   F1'i 0.643→0.718 yaptı; benzer bir kazanç panel ortalamasına ~+0.012 katar.
3. **EK_ etkileşim özellikleri.** Artık kolonların ne olduğu biliniyor (Bölüm 2.3);
   hedefli kombinasyon kurulabilir — ör. GERP++ RS ile phyloP100way arasındaki
   uyuşmazlık, farklı evrimsel zaman ölçeklerinde korunmuşluk çelişkisini yakalar.
4. **Stop-kodon sinyali.** MASTER'da yalnızca 5 satırda; test setinde daha fazlaysa
   ACMG PVS1 olarak güçlü bir kaldıraç. Final günü test setinde `AA_2 == '*'`
   sayısı kontrol edilmeli.
5. **Rapor ve sunum.** Rapor final puanına %0 katkı verir ama **eleme kapısıdır**;
   şablondaki her soru yanıtlanmalıdır (Q20). Hazır malzeme: ACMG eşlemesi ve
   BA1/BS1'in neden uygulanamadığının ölçülmüş gerekçesi (Bölüm 9c), kapasite
   paradoksu (Bölüm 4), eşik iyimserliği (Bölüm 5), holdout doğrulaması (Bölüm 9b).

> **Elenen madde:** Sürüm 2'nin 1. sırasındaki "PAH'a MASTER takviyesi" ölçüldü ve
> **zarar verdiği** görüldü (dürüst F1 0.627 → 0.556, −0.071). CFTR'de işe
> yaramasının sebebi o panelin n=111 ile veri açlığı çekmesiydi; PAH'ta (n=372,
> hastalığa özgü) MASTER satırları sinyali sulandırıyor.

---

## 11. Kısıtlar ve Dürüstlük Notları

- Tüm F1 değerleri OOF tahminlerdir; gerçek test seti görülmeden kesinlik yoktur.
- **CFTR'de n=111 ve iç içe protokolün sapması ±0.17'dir.** Bu paneldeki her
  karşılaştırma gürültü sınırındadır; CFTR sonuçlarına tek başına dayanılmamalıdır.
- EK_ kolonlarının hangi araca karşılık geldiği aralık parmak izinden çıkarılmıştır;
  EK_1/2/7/8 için kanıt güçlü, EK_3/EK_9 için belirsizdir.
- Panel başına en iyi konfigürasyonun seçilmesi kendi başına bir seçim
  yanlılığı taşır. Bunu hafifleten şey, PAH ve CFTR'deki kaybın iki bağımsız
  eksende (özellik ve model) aynı yönde çıkmasıdır.
- Variant_ID bağının final günü değeri test setine bağlıdır, şu an belirsizdir.
- Model çıktıları klinik tanı/tedavi amaçlı kullanılamaz (şartname Bölüm 10);
  bu bir araştırma/ön-tarama asistanıdır.
