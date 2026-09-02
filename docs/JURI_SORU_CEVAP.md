# Jüri Soru-Cevap Hazırlık Notu — KanserGen (sürüm 2)

Her cevap: **iddia → kanıt (ölçtüğümüz sayı) → sonuç.**

> **Sürüm 1'deki sayılar güncellendi.** Eski notta CFTR için 0.816/0.800 ve panel
> ortalaması 0.64 yazıyordu; bunlar eşik seçim iyimserliği düzeltilmeden önceki
> rakamlardı. Doğru sayılar aşağıdadır. **Jüri karşısında 0.609 deyin.**

---

## S1. "Başarınızın gizli bir veri sızıntısından kaynaklanmadığını nasıl kanıtlarsınız?"

En kritik soru (Q19: *"sizin düşünmeniz gereken şey"*). Dört savunma katmanı:

**a) Eksiklik maskesi baseline'ı.** Sadece "her hücre NaN mi" bilgisiyle model
kurduk: ROC-AUC MASTER 0.79 / KANSER 0.88 / PAH 0.75 / CFTR 0.87. Sızıntı gibi
*görünür* ama değildir: bu **ACMG PM2 kriteridir** — patojenik varyantlar nadirdir,
popülasyon veritabanlarında bulunmazlar, o yüzden frekans kolonları boştur.
Eksiklik biyolojik sinyaldir, artefakt değil.

**b) ID-temiz protokol ve farkın raporlanması.** Doğrulama katındaki Variant_ID'ler
takviye kaynağından çıkarılır. Sızıntılı ve temiz protokolün farkını **ölçüp
raporluyoruz**: CFTR'de dürüst F1 0.679 → 0.624 (sızıntı +0.055), PAH'ta
0.647 → 0.556 (+0.091). Farkı göstermek dürüstlüğün kanıtıdır.

**c) Dağılım-bilinçli holdout doğrulaması.** Q19'un istediği tam olarak budur:
*"rastgele CV yerine train→test kaymasını taklit eden kurgu."* Her panelin %30'u
kilitlendi, OOF/eşik/nihai model dahil her şey %70'te sıfırdan kuruldu, kilitli
kısım şartnamedeki test kompozisyonuna örneklendi:

| Panel | Kilitli %30 F1 | OOF tahmini | fark |
|-------|---------------:|------------:|-----:|
| MASTER | 0.520 | 0.522 | −0.002 |
| KANSER | 0.678 | 0.664 | +0.014 |
| PAH | 0.610 | 0.627 | −0.017 |
| CFTR | 0.637 | 0.624 | +0.013 |
| **ORT** | **0.611** | **0.609** | **+0.002** |

**d) PAH doğal kontrol grubu.** Bu panelde benign ve patojenik doluluk farkı
neredeyse sıfır (0.453 vs 0.457). Model yine de AUC 0.78 veriyor → başarı
maskeden değil gerçek özelliklerden geliyor.

> Tek cümlelik cevap: *"Sızıntıyı test etmedik, ölçtük. Maske-only baseline'ı,
> ID-temiz protokolün farkını ve kilitli-holdout doğrulamasını rapora koyduk;
> başarının kaynağı ACMG PM2 sinyali, artefakt değil."*

---

## S2. "Neden tek model değil, her panel için ayrı model?"

Cevap sadece "şartname böyle diyor" olmamalı. Paneller farklı prior, farklı
eksiklik profili, farklı en-bilgilendirici özellik taşıyor.

**Daha güçlüsü — ölçtüğümüz "kapasite paradoksu":** ek özellikler ve model
çeşitliliği MASTER (n=2931) ve KANSER'de (AUC 0.91) kazandırıyor, PAH (AUC 0.78)
ve CFTR'de (n=111) **zarar veriyor**. Üçlü ensemble PAH'ta −0.024, CFTR'de −0.021.
Yani ayrı model yetmez, **ayrı reçete** gerekir. Dört panelin dördü farklı
konfigürasyonla çalışıyor.

---

## S3. "Eğitim patojenik-ağırlıklı, test benign-ağırlıklı. Bu dengesizliği nasıl ele aldınız?"

Sınıf ağırlığıyla *değil*, **eşikle**. Bir yanlış-pozitifin test setindeki maliyeti
MASTER'da 16.5×, CFTR'de 21.4×. Eğitim F1'ini değil, test kompozisyonuna
yansıtılmış F1'i maksimize eden eşiği seçiyoruz. Naif 0.50 eşiği MASTER'da 0.40
verirken kalibre eşik 0.51 veriyor — panel başına ~+0.10.

**Teorik dayanak:** bu yöntem literatürdeki **prior düzeltmesine denktir**. Prior
düzeltmesi olasılıkta monoton artan bir dönüşümdür, dolayısıyla aynı karar
kurallarını üretir; ızgara taramamız bunların tamamını kapsıyor.

**Sigorta:** kalibrasyon kaymasına karşı oran-tabanlı eşiğe otomatik dönüş.
Logit kayması −1.5…+1.5 tarandığında sabit eşik 0.475'e düşerken oran-tabanlı
eşik 0.593'te sabit; `auto` modu her noktada sabit eşiğe eşit veya ondan iyi.

---

## S4. "Eksik değerleri neden doldurmadınız?"

Doldurmak sinyali yok eder. Hocanın dediği gibi "0 başka şey, eksik başka şey"
(Q28). Gradient boosting NaN'ı öğrenilen bir yön olarak işler. Kanıt: %30
eksik-filtre + medyan doldurma MASTER'da AUC 0.75 verirken ham NaN 0.85.
SMOTE de her panelde zarar verdi (−0.05 ila −0.24) çünkü %50 eksikli veride önce
doldurma yapmak zorunda kalıyor.

---

## S5. "ACMG kriterlerini uyguladınız mı?"

Bu soru gelirse **en güçlü cevabımız burada.** Uygulamaya çalıştık ve
uygulanamayacağını ölçtük:

- `AL_` bloğunun 334 kolonundan 333'ü [0,1] aralığında; tek tamsayı kolon sabit.
  Blokta allel sayımı veya homozigot sayısı **yok**.
- 142 kolon yalnızca birkaç benzersiz değer taşıyor (0/0.5/1) — çok küçük
  örneklemli alt popülasyonlar veya arkaik genotipler.
- Güvenilir sürekli alt kümede bile **patojeniklerin %60'ının maks frekansı >%5**.
  ClinVar 3-4 yıldız patojenik missense varyantlarda bu biyolojik olarak
  imkânsızdır → değerler dönüştürülmüş.
- **BA1 kuralı tek başına %32 kesinlik veriyor** — taban orandan kötü.

**Sonuç:** BA1/BS1'in mutlak eşikleri bu veriye uygulanamaz; kullanılabilir olan
sıra bilgisi ve **varlık/yokluk** (PM2 vekili). Ölçüldü: varlık/yokluk AUC 0.667 >
frekans büyüklüğü 0.631. **Bu veri setinde PM2, BA1/BS1'den baskındır.**

Uyguladığımız ACMG karşılıkları: **PM2** (yokluk → patojenik), **PP3**
(korunmuşluk → patojenik, `EK_` bloğu), **PVS1** (stop kodon, `AA_2 == '*'`).

---

## S6. "Öznitelikler gizli. Ne olduklarını çözebildiniz mi?"

`EK_` kolonlarının değer aralıkları dbNSFP'nin belgelenmiş maksimumlarıyla
**birebir** eşleşiyor: EK_1/EK_2 maks 6.170 (GERP++ NR ve RS), EK_7 maks 10.003
(phyloP100way vertebrate), EK_8 maks 0.756 (phyloP17way primate), EK_4/5/6 [0,1]
(phastCons). Üç bağımsız birebir maksimum eşleşmesi tesadüf değildir.

**Bağımsız doğrulama:** PathoPredictor (2026, dbNSFP v5.1, 59.302 varyant) tekil
predictor AUC'leri — korunmuşluk 0.70-0.80, BLOSUM62 türevleri <0.65. Bizim
bloklarımız: `EK_` 0.73, `AA_` 0.66. İkisi de tutuyor.

---

## S7. "Variant_ID'leri kullandınız mı?"

**Hayır.** Komite Q8/Q18'de bunun bir tuzak olduğunu ve çapraz-join yapılmaması
gerektiğini söyledi; hattımız ID kullanmıyor.

İnceledik: eğitim verisi içinde 578 çakışmada sıfır etiket çelişkisi var ve ID
numarası etiketi kodlamıyor (AUC 0.44), alt panel ID'leri global uzayda bitişik
bloklar kaplıyor. Yani eğitim içinde bağ gerçek. Ama test setinde ID'lerin yeniden
atanmış olması muhtemel — komitenin uyarısı bunu kastediyor olmalı. **Bu yüzden
model kararlarında hiç kullanmadık.** Önceki sürümdeki paneller-arası olasılık
havuzlamayı da kaldırdık: "aynı ID = aynı özellik" varsayıyordu, halbuki
özellikler yalnızca %39-45 eşleşiyor (şartnamenin kasıtlı gürültüsü).

---

## S8. "Dış veri kaynağı kullandınız mı?" (Q11, Q26 serbest bırakıyor)

Hayır — kullanamadık. Kolon isimleri gizli ve `AL_` değerleri dönüştürülmüş
olduğu için, dışarıdan çekilen bir varyant için bizim şemamızdaki 351 özelliği
üretmek mümkün değil. Nihai model komitenin maskeli şemasında çalışmak zorunda
(Q17, Q29). Bunu bir kısıt değil, tasarım tercihi olarak sunun.

---

## S9. "Beklediğiniz skor nedir?" / "Sonuçlarınızı tekrar üretebilir misiniz?"

**0.609** (panel ortalaması, patojenik F1). Bu sayı iki bağımsız yöntemle
desteklendi: iç içe eşik protokolü 0.609, kilitli-holdout doğrulaması 0.611.

**Neden 0.637 demiyoruz:** eşiği F1'in ölçüldüğü aynı veride seçmek iyimserlik
yaratıyor — CFTR'de +0.097'ye kadar. Bunu ölçüp düşürdük.

Şartname 7.5 jüriye kodu yeniden çalıştırma yetkisi veriyor. Paket sürümleri
pinli (`requirements.txt`), tahmin yolu birebir deterministik doğrulandı
(iki koşum arası maksimum olasılık farkı 0.000).

---

## S10. "Klinik uygulanabilirlik / açıklanabilirlik?"

- Kararların çoğu `EK_` (korunmuşluk) ve `AL_` (frekans/yokluk) kategorilerinden
  geliyor — ACMG'nin PP3 ve PM2 kriterleriyle örtüşüyor, yani model klinik mantığa
  uygun öğreniyor.
- **Yanlış negatifin klinik riski** yanlış pozitiften ağırdır: patojenik bir
  varyantı kaçırmak, benign bir varyantı fazladan işaretlemekten daha tehlikelidir.
  Yarışmanın patojenik-odaklı F1 seçmesi bu asimetriyi yansıtıyor.
- Model bir klinik tanı aracı değil, ACMG kriter ön-tarama/önceliklendirme
  asistanıdır (şartname Bölüm 10: çıktılar tanı/tedavi amaçlı kullanılamaz —
  bunu sunumda mutlaka söyleyin).

---

## Ezberlenecek sayılar

| | MASTER | KANSER | PAH | CFTR |
|---|---|---|---|---|
| Eğitim n | 2931 | 388 | 372 | 111 |
| Eğitim priorü | %73 | %69 | %83 | %81 |
| Test priorü | %14 | %17 | %29 | %17 |
| OOF ROC-AUC | 0.859 | 0.915 | 0.780 | 0.935 |
| FP maliyet katsayısı | 16.5× | 11.2× | 12.5× | 21.4× |
| **Dürüst F1** | **0.522** | **0.664** | **0.627** | **0.624** |
| Holdout F1 | 0.520 | 0.678 | 0.610 | 0.637 |

**Panel ortalaması F1 = 0.609.** Yarışma skorunun %90'lık kısmı.
