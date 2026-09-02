# Sızıntı Kanıtı — dört katman (Q19)

Bu dosyayı `sizinti_kaniti.py` üretir; her sayı koşum anında ölçülür.
Üretim tarihi: 02.09.2026 16:57

## Katman 1 — "Maske-only" taban çizgisi: yüksek AUC sızıntı değil, ACMG PM2

Hiçbir DEĞER kullanmadan, yalnızca "bu hücre boş mu" bilgisiyle model kurulduğunda:

| Panel | Maske-only AUC | Doluluk (patojenik) | Doluluk (benign) | Fark |
|---|---:|---:|---:|---:|
| MASTER | 0.805 | 0.397 | 0.586 | +0.189 |
| KANSER | 0.895 | 0.315 | 0.671 | +0.356 |
| PAH | 0.696 | 0.453 | 0.457 | +0.003 |
| CFTR | 0.837 | 0.691 | 0.717 | +0.026 |

Bu, veri sızıntısı değil **biyolojik sinyaldir**: patojenik varyantlar nadirdir,
popülasyon veritabanlarında görülmezler, bu yüzden frekans (`AL_`) kolonları
boştur. ACMG kriteri **PM2** tam olarak budur. Komite eksikliği bilinçli
bırakmıştır (SC-II: *"eksik veri bilinçli bir tercih... 0 atamanızı tavsiye
etmem, 0 başka şey eksik başka şey"*). Bu yüzden boru hattımız eksik değeri
DOLDURMAZ; doldurmak bu sinyali silmek olurdu (ölçüldü: panel ortalamasında
−0.08 F1).

## Katman 2 — ID-temiz protokol: sızıntıyı ölçtük ve çıkardık

CFTR paneli 111 satırdır ve MASTER'dan takviye alır. Takviye kaynağında
doğrulama katındaki `Variant_ID`'ler bulunursa kazanç sahte olur. Üç protokol:

| Protokol | Dürüst F1 | AUC |
|---|---:|---:|
| A) Takviye yok | 0.616 | 0.868 |
| B) Takviye var, ID filtresi YOK (sızıntılı) | 0.679 | 0.942 |
| C) Takviye var, doğrulama ID'leri çıkarılmış (temiz) | 0.624 | 0.935 |

- **Sızıntının şişirdiği miktar (B−C): +0.055**
- **Takviyenin gerçek katkısı (C−A): +0.008**

Üretimde **C** kullanılır. Farkı gizlemiyor, ölçüp raporluyoruz.

## Katman 3 — Dağılım-bilinçli holdout

`dogrulama_holdout.py`: her panelin %30'u kilitlenir ve hiçbir aşamada
görülmez; OOF, eşik ve nihai model dahil **her şey %70'te sıfırdan** kurulur;
kilitli kısım şartnamedeki test kompozisyonuna örneklenir. Bu, rastgele CV
yerine eğitim→test kaymasını taklit eden kurgudur.

Ölçülen: panel ortalaması **0.611**, OOF tabanlı dürüst tahmin **0.609** —
iki bağımsız protokol 0.002 farkla aynı sayıyı veriyor.

## Katman 4 — PAH doğal kontrol grubu

Eğer başarımız "boşluk deseni etiketi ele veriyor"dan gelseydi, doluluk farkının
sıfıra yakın olduğu bir panelde model çökerdi. PAH tam olarak o paneldir:

- Sınıflar arası doluluk farkı: **+0.003**
- Maske-only AUC: **0.696**
- Tam model AUC: **0.780**

Model bu panelde de ayırt ediyor; demek ki sinyal maskeden değil, değerlerden
geliyor.

## Ek: kullanılmayan sızıntı yolları

- **Variant_ID hiçbir modelde özellik değildir.** Komite (SC-II): *"aynı ID
  numarası olabilir ama farklı varyantlar"*. Ölçtük: ID numarası etiketi
  kodlamıyor (AUC 0.44).
- **Paneller arası olasılık havuzlama kaldırıldı** (eski `predict.py`'da vardı):
  "aynı ID = aynı özellik vektörü" varsayımı ölçümle çürütüldü (%39–45 eşleşme).
- **Dış veri kullanılmıyor** — serbest olmasına rağmen (Q&A), kolon isimleri
  gizli ve değerler dönüştürülmüş olduğu için eşleme yapılamaz.
