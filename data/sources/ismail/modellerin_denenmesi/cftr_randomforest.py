# -*- coding: utf-8 -*-
"""
cftr_randomforest.py
====================
CFTR paneli  x  RandomForest  ->  4x4 bit permütasyon deneyi (16 kombinasyon).

PANEL PROFİLİ
-------------
  111 örnek | 90 patojenik / 21 benign (4.29:1) | ~%30 eksik hücre
  tablo3'te CFTR için SEÇİLEN MODEL RandomForest'tı ve tüm paneller içindeki
  EN İYİ test sonucunu vermişti (test MCC 0.827, özgüllük 1.00).
  tablo2'de de CV MCC 0.718 ile panelin zirvesindeydi.
  Yani bu dosya, önceki çalışmanın en güçlü sonucunu yeniden sınıyor.

ALGORİTMA: RandomForest (Rastgele Orman)
-----------------------------------------
  Mantık:
    1. Torbalama (bagging): her ağaç yerine koymalı bootstrap örneklemiyle eğitilir
    2. Rastgele altuzay: her bölmede sadece sqrt(p) kolon aday olur
    3. Ağaçlar BAĞIMSIZ eğitilir, olasılıkları ortalanır

  111 örnekte ormanın artırmayı geçmesi beklenen bir sonuç: artırma bu kadar
  az veriyle artık hatayı kovalarken doğrudan gürültüyü modelliyor. Ormanın
  bootstrap + rastgele altuzay ikilisi ise varyansı ortalamayla bastırıyor ve
  p >> n rejiminde daha dayanıklı davranıyor.

  Eksik veri: scikit-learn >= 1.4 ağaç bölücüsünde NaN NATİF destekleniyor
  (ortamda 1.7.2). DOLDURMA YOK.

  Dengesizlik: `class_weight="balanced"`.

PARAMETRE GEREKÇESİ
-------------------
  n_estimators=500   : Ağaç sayısı ezber riski taşımaz; küçük veride çok ağaç
                       ortalamayı daha da kararlı yapar.
  min_samples_leaf=1 : Diğer panellerde 2 kullanıyoruz; burada 21 negatifle
                       yaprak kısıtı fazla agresif olur ve negatif sınıf hiç
                       ayrışamazdı. Ormanın kendi ortalaması zaten fren görevi
                       görüyor.
  max_features="sqrt": sqrt(351) ~ 19 kolon/bölme; p >> n için kritik.
  max_depth=None     : Derinlik serbest.

CV: 5 kat x 5 TEKRAR (25 fit/maske).

ÇIKTI
-----
  testler/cftr_randomforest_sonuclar.txt
"""

from bit_permutasyon import DeneyAyari, deneyi_yurut
from panel_ayarlari import PANELLER, rapor_yolu

PANEL = PANELLER["CFTR"]
MODEL_ADI = "RandomForest"

AYAR = DeneyAyari(
    veri_adi=PANEL.ad,
    csv_yolu=PANEL.csv_yolu,
    cikti_yolu=rapor_yolu(PANEL.ad, MODEL_ADI),
    n_katman=PANEL.n_katman,      # 5
    n_tekrar=PANEL.n_tekrar,      # 5
    tohum=42,
    model_adi=MODEL_ADI,
    model_parametreleri=dict(
        n_estimators=500,
        max_depth=None,
        min_samples_leaf=1,       # 21 negatif -> yaprak kısıtı gevşetildi
        max_features="sqrt",
    ),
)

if __name__ == "__main__":
    deneyi_yurut(AYAR)
