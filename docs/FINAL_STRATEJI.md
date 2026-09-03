# Finale Hazırlık — Uyum Denetimi, Yöntem Değerlendirmesi ve Birinciliğe Giden Yol

> **GÜNCELLEME 02.09.2026:** Bu belgedeki panel ortalaması **0.609**, o tarihteki
> reçeteye aittir. KANSER paneline Optuna ile bulunan lgb hiperparametreleri
> işlendikten sonra dürüst panel ortalaması **0.613** oldu (KANSER 0.664 → 0.681;
> diğer üç panel değişmedi). Kilitli %30 holdout 0.611 ile teyit ediyor.
> **Beyan edilecek sayı 0.613'tür.** Ayrıntı: `OLCUM_TABANI.md`,
> `PDR_SONRASI_DEGISIKLIKLER.md`.

**TEKNOFEST 2026 Sağlıkta Yapay Zekâ · Üniversite ve Üzeri**
Kaynaklar: Şartname v2.0 (23.03.2026), Soru-Cevap Toplantısı I-II konsolidasyonu,
literatür taraması, kendi ölçümlerimiz. Tarih: 15.08.2026.

---

## 1. Finalde Bizden Tam Olarak Ne İsteniyor

Şartname ve Q&A birlikte okunduğunda finalin kuralları şunlar:

| Kural | Kaynak | Bizim durumumuz |
|-------|--------|-----------------|
| Sıralamayı **patojenik-sınıf F1** belirler | Şartname 7.3, Q1, Q33 | ✅ Tüm optimizasyonumuz bunun üzerine kurulu |
| **MCC gibi ek metrikler devreye girebilir** | Şartname 7.3 | ✅ Ölçüldü: F1-eşiğimiz 4 panelin 3'ünde MCC-optimal eşikle **birebir aynı** |
| Çıktı **sert ikili etiket** (0/1), olasılık değil | Q9, Q32 | ✅ `tahmin_<PANEL>.csv` → `Variant_ID, Label` |
| **Eşiği tamamen yarışmacı belirler**; komite tarama yapmaz | Q9 | ✅ En büyük kaldıracımız burada (+0.10 F1) |
| **4 ayrı panel, 4 ayrı model**; panel test anında bellidir | Q1, Q2, Q4, Q10 | ✅ Panel başına ayrı model **ve ayrı reçete** |
| Final puanı **%90 skor + %10 sunum**; PSR/PDR %0 (sadece eleme kapısı) | Şartname 7.4-7.5 | ⚠️ Rapor kapıyı geçmek için kritik, skora katkısı yok |
| **Modelin cevap süresi finalde önemli** | Q34 | ✅ Uçtan uca **3 saniye**, eğitim yok |
| **Jüri kodu yeniden çalıştırıp beyan edilen sonucu isteyebilir** | Şartname 7.5 | ⚠️ Determinizm denetimi yapılmalı (bkz. §5) |
| Test seti eğitimle **aynı kolon sayısı, sırası, anlamı** | Q22, Q24, Q30 | ✅ Konumsal hizalama + eksik kolon NaN ile tolerans |
| Test kompozisyonu **"yaklaşık"** verilmiş | Şartname 3.2 | ✅ Eşiğimiz prior hatasına dayanıklı (ölçüldü, §4.3) |
| Eksik değerler kasıtlı, testte de benzer; **missing ≠ 0** | Q15, Q23, Q28 | ✅ NaN hiç doldurulmuyor |
| Dış veri / sentetik veri / transfer öğrenme **serbest** | Q3, Q11, Q26, Q29 | ⚠️ Fiilen kullanılamıyor (§3.4) |
| Hazır predictor skorları (CADD/SIFT/REVEL) **veride yok** | Q17 | ✅ Doğrulandı; bu bizim lehimize bir argüman (§3.2) |
| **Variant_ID tablo-yereldir, çapraz-join yapmayın** | Q8, Q18 | ✅ Hattımız ID kullanmıyor (§3.3) |
| Sızıntı olmadığını **yarışmacı kanıtlayacak** | Q19 | ✅ Dört katmanlı kanıt hazır (§5.2) |

---

## 2. En Kritik Uyum Bulgusu: Eski Kod Final Günü Çökerdi

`predict.py` — final günü çalıştırılacak **tek** script — tanımsız bir değişken
kullanıyordu (`RATE_GUARD`; tanımlı olanlar `GUARD_HI`/`GUARD_LO`). Varsayılan
`--strateji auto` bu satırı **her koşuda** değerlendirdiği için script `NameError`
ile çökerdi. Yarışma alanında, süre baskısı altında.

Ayrıca ikinci bir hata: `auto` sigortası, sabit eşiğin ürettiği pozitif oranı
`rate_target` ile karşılaştırıyordu. Ama `rate_target` F1-optimal *seçim* oranıdır,
beklenen prevalans değil (PAH'ta %49'a karşı %29). Bu, sigortayı hiçbir kayma
yokken tetikleyebiliyordu — MASTER'da 447 yerine 806 pozitif üretecek şekilde.

İkisi de düzeltildi; yeni hat `predict2.py`.

---

## 3. Yöntemimiz Ne Kadar Doğru — Literatürle Denetim

### 3.1. Model seçimi: literatürle örtüşüyor

**PathoPredictor** (Bahmane ve ark., *J. Genome Biotechnol. Genet.* 2026) — 59.302
ClinVar missense varyantı, dbNSFP v5.1 anotasyonu, altı algoritma aynı CV altında:
**LightGBM birinci** (ROC-AUC 0.93), XGBoost ikinci (0.92). Bizim panel-bazlı
seçimimiz de LightGBM merkezli. Bağımsız doğrulama.

**AnnotateMissense** (bioRxiv 2026) — 303 öznitelik, 132.714 varyant, XGBoost ile
MCC 0.94 / AUC 0.995. Ancak bu skor **AlphaMissense, ESM ve hazır predictor
skorlarını öznitelik olarak içeriyor**; makalenin kendisi ClinVar ile eğitilmiş
predictor kullanmanın **döngüsellik** yarattığını kabul ediyor. Bizim verimizde bu
skorlar yok (Q17), dolayısıyla karşılaştırma birebir değil.

### 3.2. Blok yorumlarımız literatürle bağımsız olarak doğrulandı

PathoPredictor'ın tekil predictor AUC'leri ile bizim blok AUC'lerimiz:

| Sinyal | Literatürde tek başına AUC | Bizim bloğumuz | Uyum |
|--------|---------------------------:|---------------:|:----:|
| Korunmuşluk (GERP++, phyloP, phastCons) | 0.70 – 0.80 | `EK_` = **0.73** | ✅ |
| Amino asit ikame matrisi (BLOSUM62 türevleri) | **< 0.65** | `AA_` = **0.66** | ✅ |
| REVEL (meta-predictor) | 0.88 | — (veride yok) | — |
| CADD | 0.84 | — (veride yok) | — |

Bu iki bağımsız eşleşme, `EK_` ve `AA_` yorumlarımızın doğru olduğunun güçlü
kanıtıdır. Ayrıca `EK_` kolonlarının değer aralıkları dbNSFP'nin **belgelenmiş
maksimumlarıyla birebir** tutuyor: EK_1/EK_2 maks **6.170** (GERP++ NR ve RS),
EK_7 maks **10.003** (phyloP100way vertebrate), EK_8 maks **0.756**
(phyloP17way primate). Üç bağımsız birebir eşleşme tesadüf değildir.

**Bunun stratejik anlamı:** bizim MASTER AUC'miz 0.859. Literatürde REVEL tek
başına 0.88 alıyor — ama REVEL, ClinVar üzerinde eğitilmiş bir meta-predictor.
Biz **ham anotasyonlardan, hiçbir hazır predictor olmadan** ona yakın bir yere
geliyoruz. Bu, sunumda ve raporda güçlü bir cümledir.

### 3.3. Variant_ID meselesi — komiteyle çelişkimiz çözüldü

Komite Q8/Q18'de "Variant_ID global değil, tablo-yereldir; 246 ortak ID bir
**tuzaktır**" dedi. Bizim ölçümümüz ise 578 çakışmada **sıfır etiket çelişkisi**
buluyordu (şansa 10⁻⁵⁷).

Sınadık ve şunu bulduk:
- ID numarası etiketi **kodlamıyor** (AUC 0.44 — yani "ID'ler etikete göre sıralı
  atanmış" alternatif açıklaması **elendi**).
- Alt panel ID'leri global uzayda **bitişik bloklar** kaplıyor: PAH 2548–3241,
  CFTR 1771–1982. Yani numaralandırma tek bir global havuzdan geliyor.
- Aynı ID'nin özellikleri yalnızca %39–45 eşleşiyor — bu, şartnamenin açıkça
  belirttiği **kasıtlı gürültü** ile açıklanır.

**Sonuç:** eğitim verisi içinde bağ gerçektir, ama test setinde ID'lerin yeniden
atanmış olması muhtemeldir; komitenin "tuzak" uyarısı büyük olasılıkla bunu
kastediyor. **Hattımız ID kullanmıyor** — bu duruş hem güvenli hem de komitenin
talimatına uygun. Yanlış olan eski `predict.py`'daki paneller-arası havuzlamaydı;
kaldırıldı.

### 3.4. Dış veri: serbest ama fiilen kullanılamaz

Q11/Q26 dış veriyi ve ClinVar/gnomAD'den ek benign çekmeyi açıkça serbest bırakıyor.
Ama **kolon isimleri gizli ve değerler dönüştürülmüş** olduğu için, dışarıdan
çekilen bir varyant için bizim şemamızdaki 351 özelliği üretmek mümkün değil.
Nihai model komitenin maskeli şemasında çalışmak zorunda (Q17, Q29).

Bu bir kısıt değil, **tasarım tercihi olarak sunulmalı**. Tek istisna: `EK_`
kolonlarını dbNSFP araçlarıyla eşleştirdiğimiz için, teorik olarak dbNSFP'den
korunmuşluk skorlarıyla ek varyant üretilebilir — ama `AL_` bloğu dönüştürülmüş
olduğu için (§3.5) eşleştirme tamamlanamaz. **Denemeye değmez.**

### 3.5. ACMG frekans kriterleri uygulanamaz — ölçülmüş kısıt

Hem eski raporumuz hem sezgi, `AL_` bloğuna ACMG'nin **BA1 (>%5 → benign)** ve
**BS1 (>%1)** kurallarını uygulamayı öneriyordu. Ölçüm bunu **çürütüyor**:

- `AL_` 334 kolonunun 333'ü [0,1] aralığında; tek tamsayı kolon sabit (264690).
  Yani blokta allel **sayımı** veya **homozigot sayısı** yok — eski raporun
  "maks homozigot sayısı özelliği türetelim" önerisi uygulanamaz.
- Kolonların 142'si yalnızca birkaç benzersiz değer taşıyor (0 / 0.5 / 1) —
  çok küçük örneklemli alt popülasyonlar veya arkaik genotipler.
- "Güvenilir" sürekli alt kümede bile **patojenik varyantların %60'ının maks
  frekansı >%5** çıkıyor. Gerçek ClinVar 3-4 yıldız patojenik varyantlarda bu
  biyolojik olarak imkânsızdır → **değerler dönüştürülmüş** (şartnamenin "tersine
  mühendisliği engelleme" amacıyla tutarlı).
- BA1 kuralı tek başına sınıflandırıcı olarak %32 kesinlik veriyor — taban orandan
  kötü.

**Kullanılabilir olan tek şey:** sıra bilgisi (ağaç modelleri zaten bunu kullanır)
ve **varlık/yokluk** (ACMG **PM2** vekili). Ölçüldü: varlık/yokluk AUC **0.667**,
frekans büyüklüğü AUC **0.631**. PM2 bu veride BA1/BS1'den baskın.

Bu, raporda ve jüri karşısında güçlü bir "veriyi gerçekten anladık" kanıtıdır.

### 3.6. Eşik yöntemimiz teorik olarak sağlam

Yaklaşımımız: eğitimde ölçülen yanlış-pozitifleri `w = (test benign/pat oranı) /
(eğitim benign/pat oranı)` ile ölçekleyip test F1'ini tahmin etmek ve onu
maksimize eden eşiği seçmek.

Literatürdeki standart yaklaşım **prior düzeltmesi**dir: olasılıkları
`p' = pr / (pr + (1-p))` ile test priorüne taşımak. Bu dönüşüm **p'de monoton
artandır**, dolayısıyla `p'` üzerinde eşikleme ile `p` üzerinde eşikleme **aynı
karar kurallarını** üretir. Bizim ızgara taramamız bu kuralların tamamını kapsıyor
→ **yöntemimiz prior düzeltmesine denktir.** Jüri sorarsa cevap budur.

Ek denetim (Lipton, Elkan & Naryanaswamy, *Thresholding Classifiers to Maximize
F1 Score*, 2014): kalibre olasılıklarda F1-optimal eşik, optimal F1'in tam
yarısıdır. Bizim prior-düzeltilmiş eşiklerimiz bu değerden −0.15 ile +0.22 sapıyor
→ olasılıklarımız **kalibre değil**. Bu bir hata değil: eşiği doğrudan F1
tahminiyle seçtiğimiz için kalibrasyon gerekmiyor. Nitekim izotonik/Platt
kalibrasyonu denendi ve **her panelde zarar verdi**.

---

## 4. Ölçülmüş Ama Reddedilmiş Fikirler (zaman kaybını önlemek için)

Bu maddelerin hepsi makul görünüyordu; ölçüm hepsini eledi.

| Fikir | Beklenti | Ölçüm | Karar |
|-------|----------|-------|-------|
| AA_ → Grantham skorları PAH'ı kurtarır | "en umut verici" | PAH **−0.041** (zarar veren tek panel); kazanç MASTER'da +0.013 | Sadece MASTER/KANSER'de kullan |
| AL_ bloğunu özetle | sadeleştirme + PAH kazancı | ortalama 0.609 → **0.595** | Kullanma (sadeleştirme gerekirse ayrı konu) |
| Her panele 3'lü ensemble | "ensemble daha kararlı" | PAH −0.024, CFTR −0.021, KANSER −0.004 | Yalnızca MASTER + KANSER |
| İzotonik/Platt kalibrasyon | eşik sağlamlığı | CFTR 0.645 → **0.570** | Kullanma |
| Eksiklik maskesi özellikleri | MASTER+PAH kazanır | hiçbir panelde kazanç yok | Kullanma |
| CFTR'ye MASTER takviyesi | "0.60 → 0.80" | sızıntı +0.055; gerçek katkı yalnızca +0.008 **ama** AUC 0.868→0.935 ve eşik platosunu 0.00→0.59-0.97 genişletiyor | **Kullan** (sıralama kazancı gerçek) |
| PAH'a MASTER takviyesi | CFTR'de işe yaradı | **−0.071** (zarar) | Kullanma |
| Test priorünü tahmin edip eşiği uyarla | prior "yaklaşık" verilmiş | tahmin hatası ≤0.006 (mükemmel) ama F1 kazancı **+0.004** | Karar için kullanma, **erken uyarı** olarak kullan |

### 4.1. Ortaya çıkan örüntü: kapasite paradoksu

İki bağımsız eksende (ek özellikler ve model çeşitliliği) aynı sonuç çıktı:
**MASTER (n=2931) ve KANSER (AUC 0.91, kolay panel) ek kapasiteden kazanıyor;
PAH (AUC 0.78, zor) ve CFTR (n=111) aşırı uyum yapıyor.**

Bu yüzden "her panele en gelişmiş hattı uygula" yanlış bir hedeftir. Dört panel
dört ayrı reçete ister — hocanın "dört ayrı model" vurgusunun veri tarafındaki
karşılığı budur ve raporda özgün bir bulgu olarak sunulabilir.

### 4.2. Eşik iyimserliği — raporlanan sayılarımız şişikti

Bütün eski F1 değerlerimizde eşik, F1'in raporlandığı **aynı** OOF verisinde
seçiliyordu. İç içe (nested) protokolle ölçtük:

| Panel | Raporlanan | Dürüst | İyimserlik |
|-------|-----------:|-------:|-----------:|
| MASTER | 0.528 | 0.522 | +0.006 |
| KANSER | 0.678 | 0.664 | +0.013 |
| PAH | 0.623 | 0.627 | −0.004 |
| CFTR (takviyeli) | 0.722 | 0.624 | **+0.097** |
| **Ortalama** | **0.637** | **0.609** | +0.028 |

**Rapora ve sunuma 0.609 yazılmalı.** Şişik sayı beyan edip jüri kodu yeniden
çalıştırdığında tutmaması, yeniden-üretilebilirlik maddesi (7.5) altında ciddi
bir risktir.

### 4.3. Eşiğimiz ne kadar dayanıklı

- **Prior hatasına karşı:** gerçek prior varsayımdan %40 aşağı veya %80 yukarı
  saparsa bile uyarlama kazancı yalnızca +0.004 → eşiğimiz dayanıklı.
- **Kalibrasyon kaymasına karşı:** `auto` sigortası her noktada `fixed`'e eşit veya
  ondan iyi. Koruma katsayıları tarandı, 1.4/0.7 seçildi (kaymasız durumdan
  0.001 ödün, kuyruk kaybında 0.018 iyileşme).
- **Metrik değişimine karşı:** F1-eşiğimiz 4 panelin 3'ünde MCC-optimal eşikle
  aynı. Şartname MCC'ye başvurabileceğini söylüyor — güvendeyiz.

---

## 5. Finale Kadar Yapılacaklar (öncelik sırasıyla)

### 5.1. Determinizm denetimi — YAPILDI, geçti

Şartname 7.5: *"Yarışma jürisi, finale kalan takımların kodlarını tekrar
çalıştırmasını ve beyan ettikleri sonuçları bulmalarını isteme yetkisine sahiptir."*

`teshis_determinizm.py` her iki yolu da sınadı (takviyeli CFTR yolu dahil):

| Panel | Maks olasılık farkı | Eşik (koşum 1) | Eşik (koşum 2) |
|-------|--------------------:|---------------:|---------------:|
| MASTER | 0.000e+00 | 0.895 | 0.895 |
| KANSER | 0.000e+00 | 0.755 | 0.755 |
| PAH | 0.000e+00 | 0.935 | 0.935 |
| CFTR | 0.000e+00 | 0.850 | 0.850 |

Tahmin yolu da birebir aynı (fark 0.000e+00). Paket sürümleri `requirements.txt`'e
pinlendi, thread sayıları sabit (`INNER_JOBS=2`, `OUTER_JOBS=8`).
**Jüri kodu yeniden çalıştırırsa beyan ettiğimiz sayı birebir çıkar.**

### 5.1b. Uçtan uca holdout doğrulaması — YAPILDI, dürüst tahmini teyit ediyor

`dogrulama_holdout.py`: her panelin **%30'u kilitlendi** (hiçbir aşamada
görülmedi), OOF/eşik/nihai model dahil **her şey %70'te sıfırdan kuruldu**, kilitli
kısım şartnamedeki test kompozisyonuna örneklendi, `predict2.py`'ın karar mantığı
(sabit eşik + `auto` sigorta) aynen uygulandı. 5 bölünme × 100 örnekleme.

| Panel | Kilitli %30 F1 | sapma | MCC | AUC | OOF dürüst tahmin | fark |
|-------|---------------:|------:|----:|----:|------------------:|-----:|
| MASTER | 0.520 | 0.021 | 0.438 | 0.859 | 0.522 | −0.002 |
| KANSER | 0.678 | 0.056 | 0.618 | 0.926 | 0.664 | +0.014 |
| PAH | 0.610 | 0.046 | 0.439 | 0.828 | 0.627 | −0.017 |
| CFTR | 0.637 | 0.134 | 0.567 | 0.939 | 0.624 | +0.013 |
| **ORTALAMA** | **0.611** | | | | **0.609** | **+0.002** |

Tamamen bağımsız bir protokol, OOF tabanlı dürüst tahminimizi 0.002 farkla
doğruluyor. **Beyan edilecek sayı budur ve iki ayrı yöntemle desteklenmiştir.**

İki uyarı bu testten çıktı:

1. **ACC prior tahmini gerçek veride aşağı yanlı.** OOF simülasyonunda hata
   ≤0.006 idi; kilitli veride MASTER −0.019, KANSER −0.042, PAH −0.079,
   CFTR −0.158. Sebep: ACC, TPR/FPR'yi kat modellerinden alıyor ama dağıtılan
   model tüm veriyle eğitildiği için daha keskin. Bu yüzden teşhis çıktısı
   "karar girdisi" olmaktan çıkarılıp kaba referansa indirildi — aksi hâlde
   final günü sahte alarm verirdi.
2. **CFTR'de sigorta %72 oranında devreye giriyor.** Yani bu panelde sabit eşik
   görülmemiş veriye iyi taşınmıyor (n=111 + takviyenin olasılıkları
   keskinleştirmesi). Sigorta zararı önlüyor (0.637 > OOF 0.624), ama final günü
   CFTR'de "oran devreye girdi" yazısını görmek **beklenen** davranıştır.

### 5.2. Sızıntı kanıt dosyası — jüri bunu isteyecek (Q19)

Elimizde dört katman var, tek dokümana toplanmalı:
1. **Maske-only baseline** — sadece "hücre NaN mi" bilgisiyle AUC 0.75–0.88.
   Sızıntı gibi görünür ama ACMG PM2'dir (patojenik varyantlar nadirdir, popülasyon
   veritabanlarında yoktur).
2. **ID-temiz protokol** — doğrulama katındaki ID'ler takviye kaynağından çıkarılır.
   Sızıntılı ve temiz protokol farkı **ölçülüp raporlanıyor** (CFTR +0.055,
   PAH +0.091). Farkı göstermek dürüstlüğün kanıtıdır.
3. **Dağılım-bilinçli doğrulama** — `dogrulama_holdout.py`: %30 kilitlenir, eşik
   dahil her şey %70'te kurulur, kilitli kısım test kompozisyonuna örneklenir.
   Q19'un istediği "rastgele CV yerine train→test kaymasını taklit eden kurgu"
   tam olarak budur.
4. **PAH doğal kontrol grubu** — bu panelde benign/patojenik doluluk farkı
   neredeyse sıfır, model yine de AUC 0.78 veriyor → başarı maskeden gelmiyor.

### 5.3. MASTER'ı iyileştirmek — en yüksek kaldıraç

MASTER dürüst F1'i 0.522 ile en düşük panelimiz, ama AUC'si 0.859 ve **en çok
verisi olan panel**. CFTR'de AUC 0.868 → 0.935 iyileşmesi F1'i 0.643 → 0.718
yaptı; benzer bir AUC kazancı MASTER'da panel ortalamasına ~+0.012 katar.

Denenmemiş yollar: `EK_` blok etkileşimleri (artık kolonların ne olduğunu
biliyoruz — ör. GERP++ RS ile phyloP100way uyuşmazlığı farklı evrimsel zaman
ölçeklerindeki çelişkiyi yakalar), hiperparametre araması, daha derin ensemble.

### 5.4. Rapor — eleme kapısı, skora katkısı yok ama geçilmezse final yok

Q20: şablondaki **her soru** yanıtlanmalı, "zengin" olmalı. Hazır malzememiz:
- ACMG eşlemesi (PM2 / PP3 / PVS1) ve **BA1/BS1'in neden uygulanamadığının
  ölçülmüş gerekçesi** — bu, veriyi yüzeysel okumadığımızın kanıtı.
- Kategori bazında SHAP/önem yorumu (Q16).
- Kapasite paradoksu bulgusu (§4.1) — özgün.
- Eşik iyimserliği ölçümü (§4.2) — metodolojik olgunluk göstergesi.
- Yanlış negatifin klinik riski (Q6): patojenik bir varyantı kaçırmak, benign bir
  varyantı yanlış işaretlemekten klinik olarak daha ağırdır; F1'in patojenik
  sınıfa odaklanması bu asimetriyi yansıtır.

### 5.5. Final günü kontrol listesi

```bash
cd ~/kansergen
python3 predict2.py --test ./test --art ./artefakt --out ./gonderim
```
1. Çıktıda **tahmini patojenik oranı** şartname beklentisine yakın mı? Uyarı
   çıkarsa test seti beklenenden farklı demektir — `--strateji rate` düşünülmeli.
2. Her panelde **strateji=sabit** mi? "oran devreye girdi" yazıyorsa kalibrasyon
   kayması var demektir; beklenen davranış budur, panik yok.
3. `tahmin_<PANEL>.csv` iki kolon (`Variant_ID`, `Label`) ve Label yalnızca 0/1 mi?
4. Süre 3 saniye civarı mı? (Q34: cevap süresi önemli.)

---

## 6. Gerçekçi Beklenti

Dürüst panel ortalaması **0.609**. Panel bazında:

| Panel | AUC | Dürüst F1 | Not |
|-------|----:|----------:|-----|
| MASTER | 0.859 | 0.522 | Test priorü %14 → F1 tavanı yapısal olarak düşük |
| KANSER | 0.915 | 0.664 | En kolay panel |
| PAH | 0.780 | 0.627 | En zor sinyal ama yüksek test priorü (%29) F1'i kurtarıyor |
| CFTR | 0.935 | 0.624 | n=111 → sapma ±0.171, en oynak panel |

Panel F1'lerinin **nasıl birleştirileceği bilinçli olarak açıklanmadı** (Q7, Q33).
Bu yüzden hiçbir paneli feda etmemek gerekiyor — dört panelde dengeli güçlü olmak,
tek panelde parlamaktan daha güvenli bir stratejidir.

---

## Kaynaklar

- TEKNOFEST 2026 Sağlıkta Yapay Zekâ Yarışması Şartnamesi v2.0 (23.03.2026)
- Soru-Cevap Toplantıları I ve II konsolidasyonu (35 soru)
- Bahmane, Bhattacharya & Kassem (2026). *PathoPredictor: A Machine Learning
  Framework for Predicting Pathogenic Missense Variants in the Human Genome.*
  J. Genome Biotechnol. Genet. 1(1):3. https://www.mdpi.com/3042-8424/1/1/3
- *AnnotateMissense: a genome-wide annotation and benchmarking framework for
  missense pathogenicity prediction.* bioRxiv/arXiv 2605.24520 (2026).
- Ruiz-Alías ve ark. (2026). *Missense variants pathogenicity annotation from
  homologous proteins.* Bioinformatics.
- Lipton, Elkan & Naryanaswamy (2014). *Thresholding Classifiers to Maximize F1
  Score.* arXiv:1402.1892 — kalibre olasılıkta optimal eşik = optimal F1 / 2.
- Saerens, Latinne & Decaestecker (2002). *Adjusting the Outputs of a Classifier
  to New a Priori Probabilities.* Neural Computation — prior kayması düzeltmesi.
- Esuli, Molinari & Sebastiani (2021). *A Critical Reassessment of the
  Saerens-Latinne-Decaestecker Algorithm.* ACM TOIS — SLD'nin kalibre olmayan
  sınıflandırıcılarda bozulduğu uyarısı (bu yüzden ACC tercih edildi).
