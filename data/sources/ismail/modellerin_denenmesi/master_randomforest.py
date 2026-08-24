# -*- coding: utf-8 -*-
"""
master_randomforest.py
======================
MASTER paneli  x  RandomForest  ->  4x4 bit permütasyon deneyi (16 kombinasyon).

PANEL PROFİLİ
-------------
  2931 örnek | 2149 patojenik / 782 benign (2.75:1) | ~%55 eksik hücre

ALGORİTMA: RandomForest (Rastgele Orman)
-----------------------------------------
  Mantık: Artırmanın (boosting) TERSİ bir topluluk stratejisi.
    1. Torbalama (bagging): Her ağaç, eğitim setinden yerine koymalı çekilen
       bir bootstrap örneklemiyle eğitilir.
    2. Rastgele altuzay: Her BÖLMEDE sadece sqrt(p) kolon aday olur.
    3. Ağaçlar BAĞIMSIZ eğitilir, sonunda olasılıkları ortalanır.

  Artırmada ağaçlar birbirinin hatasını kovalar (yanlılığı düşürür, varyansı
  artırabilir); ormanda ağaçlar bağımsızdır (varyansı ortalamayla düşürür).
  tablo2'de KANSER ve CFTR panellerinde en iyi MCC'yi almasının sebebi bu.

  Eksik veri: scikit-learn >= 1.4 ile ağaç bölücüsü NaN'ı NATİF destekliyor
  (ortamda 1.7.2 kurulu, doğrulandı). Bölme sırasında eksikler tek blok hâlinde
  sola ya da sağa gönderilir; hangisi daha iyiyse eğitimde seçilir.
  DOLDURMA YOK.

  Dengesizlik: `class_weight="balanced"` — sınıf ağırlıkları n/(2*n_sinif)
  formülüyle otomatik hesaplanır, artırmadaki scale_pos_weight ile aynı oranı
  üretir.

PARAMETRE GEREKÇESİ
-------------------
  n_estimators=500   : Ormanda ağaç sayısı aşırı öğrenmeye yol açmaz, sadece
                       varyansı düşürür; 500 iyi bir doyma noktası.
  max_depth=None     : Ağaçlar sonuna kadar büyür — ormanın klasik kullanımı;
                       varyans zaten ortalama ile bastırılıyor.
  min_samples_leaf=2 : Tek örneklik yaprakları engelleyerek gürültüye tam
                       uyumu hafifçe kısıtlar.
  max_features="sqrt": sqrt(351) ~ 19 kolon/bölme. AL grubundaki korelasyonlu
                       skorların her ağaçta tekrar tekrar seçilmesini önler.

ÇIKTI
-----
  testler/master_randomforest_sonuclar.txt
"""

from bit_permutasyon import DeneyAyari, deneyi_yurut
from panel_ayarlari import PANELLER, rapor_yolu

PANEL = PANELLER["MASTER"]
MODEL_ADI = "RandomForest"

AYAR = DeneyAyari(
    veri_adi=PANEL.ad,
    csv_yolu=PANEL.csv_yolu,
    cikti_yolu=rapor_yolu(PANEL.ad, MODEL_ADI),
    n_katman=PANEL.n_katman,      # 5
    n_tekrar=PANEL.n_tekrar,      # 1
    tohum=42,
    model_adi=MODEL_ADI,
    model_parametreleri=dict(
        n_estimators=500,
        max_depth=None,
        min_samples_leaf=2,
        max_features="sqrt",
    ),
)

if __name__ == "__main__":
    deneyi_yurut(AYAR)
