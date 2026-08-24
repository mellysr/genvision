# -*- coding: utf-8 -*-
"""
kanser_randomforest.py
======================
KANSER paneli  x  RandomForest  ->  4x4 bit permütasyon deneyi (16 kombinasyon).

PANEL PROFİLİ
-------------
  388 örnek | 268 patojenik / 120 benign (2.23:1) | ~%57 eksik hücre
  tablo3'te KANSER için SEÇİLEN MODEL RandomForest'tı (test MCC 0.506),
  tablo2'de de panelin en iyi CV MCC'sini (0.702) bu algoritma almıştı.
  Yani bu dosya, önceki çalışmanın "kazananını" yeniden sınıyor.

ALGORİTMA: RandomForest (Rastgele Orman)
-----------------------------------------
  Mantık: Artırmanın tersi bir topluluk stratejisi.
    1. Torbalama (bagging): her ağaç yerine koymalı bootstrap örneklemiyle eğitilir
    2. Rastgele altuzay: her bölmede sadece sqrt(p) kolon aday olur
    3. Ağaçlar BAĞIMSIZ eğitilir, olasılıkları ortalanır

  Küçük ve gürültülü veride artırmaya üstünlüğünün sebebi: artırma hataları
  kovalarken gürültüyü de kovalayabilir; orman bağımsız ağaçları ortalayarak
  varyansı doğrudan düşürür. 388 örnekte bu fark ölçülebilir hâle geliyor.

  Eksik veri: scikit-learn >= 1.4 ağaç bölücüsünde NaN NATİF destekleniyor
  (ortamda 1.7.2). Eksikler bölmede tek blok hâlinde sola veya sağa gönderilir,
  hangisi daha iyiyse eğitimde seçilir. DOLDURMA YOK.

  Dengesizlik: `class_weight="balanced"`.

PARAMETRE GEREKÇESİ
-------------------
  n_estimators=500   : Orman için ağaç sayısı aşırı öğrenme riski taşımaz,
                       sadece varyansı düşürür.
  min_samples_leaf=2 : Tek örneklik yaprak yasağı — 388 örnekte ezber freni.
  max_features="sqrt": sqrt(351) ~ 19 kolon/bölme; korelasyonlu AL kolonlarının
                       her ağaçta tekrar seçilmesini engeller.
  max_depth=None     : Derinlik serbest; varyans zaten ortalamayla bastırılıyor.

CV: 5 kat x 3 TEKRAR.

ÇIKTI
-----
  testler/kanser_randomforest_sonuclar.txt
"""

from bit_permutasyon import DeneyAyari, deneyi_yurut
from panel_ayarlari import PANELLER, rapor_yolu

PANEL = PANELLER["KANSER"]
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
