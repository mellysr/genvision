# -*- coding: utf-8 -*-
"""
pah_randomforest.py
===================
PAH paneli  x  RandomForest  ->  4x4 bit permütasyon deneyi (16 kombinasyon).

PANEL PROFİLİ
-------------
  372 örnek | 310 patojenik / 62 benign (5.00:1) | ~%55 eksik hücre
  tablo3'te PAH için SEÇİLEN MODEL RandomForest'tı (test MCC 0.337),
  tablo2'de de panelin en iyi CV MCC'sini (0.204) bu algoritma almıştı.

ALGORİTMA: RandomForest (Rastgele Orman)
-----------------------------------------
  Mantık:
    1. Torbalama (bagging): her ağaç yerine koymalı bootstrap örneklemiyle eğitilir
    2. Rastgele altuzay: her bölmede sadece sqrt(p) kolon aday olur
    3. Ağaçlar BAĞIMSIZ eğitilir, olasılıkları ortalanır

  Bu panelde ormanın öne çıkmasının sebebi: artırma, 62 negatifin oluşturduğu
  zayıf sinyali kovalarken gürültüyü de ezberliyor. Orman ise bağımsız
  ağaçların ortalamasıyla varyansı doğrudan bastırıyor.

  Eksik veri: scikit-learn >= 1.4 ağaç bölücüsünde NaN NATİF destekleniyor
  (ortamda 1.7.2). DOLDURMA YOK.

  Dengesizlik: `class_weight="balanced"` -> ağırlık n/(2*n_sinif) formülüyle
  hesaplanır; 5:1 oranı bu panelde telafi edilmezse MCC çöker.

PARAMETRE GEREKÇESİ
-------------------
  n_estimators=500   : Ağaç sayısı aşırı öğrenme riski taşımaz, varyansı düşürür.
  min_samples_leaf=2 : Tek örneklik yaprak yasağı — 62 negatifle kritik.
  max_features="sqrt": sqrt(351) ~ 19 kolon/bölme.
  max_depth=None     : Derinlik serbest; varyans ortalamayla bastırılıyor.

CV: 5 kat x 3 TEKRAR.

ÇIKTI
-----
  testler/pah_randomforest_sonuclar.txt
"""

from bit_permutasyon import DeneyAyari, deneyi_yurut
from panel_ayarlari import PANELLER, rapor_yolu

PANEL = PANELLER["PAH"]
MODEL_ADI = "RandomForest"

AYAR = DeneyAyari(
    veri_adi=PANEL.ad,
    csv_yolu=PANEL.csv_yolu,
    cikti_yolu=rapor_yolu(PANEL.ad, MODEL_ADI),
    n_katman=PANEL.n_katman,      # 5
    n_tekrar=PANEL.n_tekrar,      # 3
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
