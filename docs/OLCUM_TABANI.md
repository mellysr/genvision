# Ölçüm Tabanı — kendi ölçümümüzün gürültüsünü ölçtük

**Tarih:** 02.09.2026 · Üreten scriptler: `null_kontrol.py`, `null_tohum.py`

Bu belge, jüri "iyileştirmelerinizin gerçek olduğunu nereden biliyorsunuz?"
diye sorduğunda verilecek cevaptır. Kısa hâli: **her iyileştirme adayını, hiçbir
bilgi taşımayan sahte adaylarla aynı teraziye koyduk.**

---

## 1. Sorun: eşleştirilmiş karşılaştırma bile yetmiyor

Kabul kuralımız şuydu: bir fikir, iç içe (nested) protokolde **eşleştirilmiş**
ortalama farkı eşiği aşarsa **ve** katların ≥%60'ında kazanırsa kabul edilir.

Bu kural, kat bölünmesinden gelen gürültüyü kontrol eder. **Model tarafındaki
gürültüyü kontrol etmez** — ve bu veri kümesinde asıl tehlike orada.

## 2. Null kontrol 1 — bilgisiz kolonlar (CFTR, n=111)

CFTR panelinin özellik matrisine, **sıfır bilgi taşıyan** kolonlar eklendi:

| Eklenen | Dürüst F1 | Fark | Kazanma | Kural ne dedi? |
|---|---:|---:|---:|---|
| — (taban) | 0,6243 | — | — | — |
| 2 sabit (hep 0) kolon | **0,7785** | **+0,1543** | %73 | **KABUL (!)** |
| 20 sabit kolon | 0,6243 | −0,0000 | %30 | reddeder |
| 20 rastgele kolon (tohum 0) | 0,7289 | +0,1046 | %70 | **KABUL (!)** |
| 20 rastgele kolon (tohum 1) | 0,6215 | −0,0028 | %34 | reddeder |
| 20 rastgele kolon (tohum 2) | 0,6980 | +0,0737 | %51 | reddeder |
| 20 rastgele kolon (tohum 3) | 0,6830 | +0,0587 | %59 | reddeder |
| 20 rastgele kolon (tohum 4) | 0,6598 | +0,0355 | %54 | reddeder |

**Yedi bilgisiz adayın ikisi kabul kuralını geçti.** Gürültü tabanı:
−0,003 … +0,154 (%95 üst sınır **+0,139**).

**Mekanizma:** kolon sayısı değişince LightGBM'in `colsample_bytree` özellik
örneklemesi kayıyor, farklı ağaçlar kuruluyor. CFTR'nin takviyeli yolunda ayrıca
eklenen kolonlar MASTER satırlarında NaN kalıyor ve istemeden bir "hangi veri
kümesindensin" göstergesine dönüşüyor. n=111'de bu kaosun genliği ±0,17'lik
panel sapmasıyla aynı mertebede.

**Sonuç:** CFTR panelinde **±0,14'ün altındaki hiçbir kazanç anlamlı değildir.**
Faz 1'de bu kuralı geçmiş görünen iki fikir (`sessiz` +0,1543 ve `ek_etkilesim`
+0,0797) bu tabanın içinde kaldığı için **reddedildi**. `sessiz` fikrinin sayısı
"2 sabit kolon" nullüyle **birebir aynı** çıktı — çünkü CFTR'de o iki kolon
zaten tamamen sıfırdır, yani deneyin ta kendisiydi.

## 3. Null kontrol 2 — yalnız tohum değişimi (hiperparametre kabulleri için)

Hiperparametre değişikliği kolon sayısını değiştirmez; oradaki doğru null,
**hiçbir şeyi değiştirmeden yalnız model tohumunu** değiştirmektir.

### KANSER (n=388, taban dürüst F1 0,6643 ±0,091)

| Tohum kümesi | Dürüst F1 | Fark | Kazanma | Kural |
|---|---:|---:|---:|---|
| (10,11,12) | 0,6838 | **+0,0195** | %60 | **KABUL (!)** |
| (13,14,15) | 0,6646 | +0,0003 | %36 | reddeder |
| (16,17,18) | 0,6600 | −0,0043 | %45 | reddeder |
| (19,20,21) | 0,6722 | +0,0079 | %51 | reddeder |

Tohum gürültü tabanı: **−0,004 … +0,020**. Dört bilgisiz adayın biri kuralı geçti.

## 4. Kararların yeniden değerlendirilmesi

| Aday | Ölçülen kazanç | O panelin gürültü tabanı | Karar |
|---|---:|---:|---|
| CFTR / `sessiz` | +0,1543 | ±0,14 | **RED** (nullün birebir aynısı) |
| CFTR / `ek_etkilesim` | +0,0797 | ±0,14 | **RED** |
| CFTR / `sabit_at` | +0,0218 | ±0,14 | RED (zaten kural da reddetti) |
| MASTER / `kopya_cat` | +0,0037 | — | RED (kural reddetti) |
| KANSER / Optuna | **+0,0355** | +0,020 | **KABUL** (tabanın ~1,8 katı) |
| MASTER / Optuna | +0,0066 | (bkz. `null_tohum_MASTER.json`) | aşağıda |

## 5. Kalıcı kural (bundan sonrası için)

Bir fikir ancak şu üçünü birden sağlarsa reçeteye girer:

1. Eşleştirilmiş iç içe protokolde ortalama fark > max(0,005; 0,10·sd)
2. Katların ≥ %60'ında kazanç
3. **YENİ:** kazanç, o panelin **null kontrol tabanının üstünde** olmalı —
   bilgisiz kolonlar ve tohum değişimi aynı protokolde ne kadar "kazanç"
   üretiyorsa, gerçek bir fikir onu açık farkla aşmalıdır.

## 6. Bunun rapora ve jüriye söylediği

- Panel ortalaması **0,613** beyanımız değişmiyor; bu belge o sayının etrafındaki
  belirsizliği dürüstçe tarif ediyor (panel sapmaları: MASTER ±0,034, KANSER
  ±0,091, PAH ±0,081, **CFTR ±0,171**).
- CFTR'de küçük iyileştirme iddiaları — kimden gelirse gelsin — ölçülemez.
  PDR'daki **CFTR F1 0,839** iddiasının neden geri çekildiğinin bir gerekçesi de
  budur (bkz. `PDR_SONRASI_DEGISIKLIKLER.md` §5).
- "Ölçtük ve reddettik" listesi, "denedik ve işe yaradı" listesi kadar değerlidir:
  bu projede reddedilen fikir sayısı kabul edilenden fazladır ve hepsi kayıtlıdır.
