# -*- coding: utf-8 -*-
"""
master_xgboost.py
=================
MASTER paneli  x  XGBoost  ->  4x4 bit permütasyon deneyi (16 kombinasyon).

PANEL PROFİLİ
-------------
  2931 örnek | 2149 patojenik / 782 benign (2.75:1) | ~%55 eksik hücre
  Elimizdeki en büyük panel; model kapasitesini en rahat açabildiğimiz yer.

ALGORİTMA: XGBoost (Extreme Gradient Boosting)
----------------------------------------------
  Mantık: Ağaçlar SIRAYLA eklenir, her yeni ağaç önceki topluluğun ARTIK
  hatasını (gradyanını) hedefler. İkinci dereceden (Newton) yaklaşım ve
  L1/L2 düzenlileştirme ile bölme kazancı hesaplanır.

  Eksik veri: `missing=np.nan`. Her düğümde eksik örnekler için bir
  "varsayılan yön" öğrenilir — NaN'lar kaybı en çok azaltan dala gider.
  Bu yüzden DOLDURMA (imputation) yapılmıyor; eksiklik bilgi olarak kalıyor.

  Dengesizlik: `scale_pos_weight = negatif/pozitif`, her katmanda yeniden
  hesaplanıyor (katmanlar arası oran birebir aynı olmayabiliyor).

PARAMETRE GEREKÇESİ
-------------------
  n_estimators=500, learning_rate=0.05 : Düşük öğrenme oranı + çok ağaç,
      artırmada standart varyans-düşürücü ikili.
  max_depth=6        : 2931 örnek daha derin etkileşimleri taşıyabiliyor
                       (küçük panellerde 3-4'e iniyoruz).
  colsample_bytree=0.7 : AL grubu 334 korelasyonlu kolon içeriyor; her ağacın
                       farklı alt küme görmesi tek kolonun baskınlığını kırıyor.
  tree_method="hist" : Histogram tabanlı bölme — bu boyutta exact'e göre
                       belirgin şekilde hızlı ve NaN yönetimiyle uyumlu.

ÇIKTI
-----
  testler/master_xgboost_sonuclar.txt
"""

from bit_permutasyon import DeneyAyari, deneyi_yurut
from panel_ayarlari import PANELLER, rapor_yolu

PANEL = PANELLER["MASTER"]
MODEL_ADI = "XGBoost"

AYAR = DeneyAyari(
    veri_adi=PANEL.ad,
    csv_yolu=PANEL.csv_yolu,
    cikti_yolu=rapor_yolu(PANEL.ad, MODEL_ADI),
    n_katman=PANEL.n_katman,      # 5
    n_tekrar=PANEL.n_tekrar,      # 1 -> büyük panelde tek geçiş yeterli
    tohum=42,
    model_adi=MODEL_ADI,
    model_parametreleri=dict(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=6,
        min_child_weight=1.0,
        subsample=0.9,
        colsample_bytree=0.7,
        reg_lambda=1.0,
    ),
)

if __name__ == "__main__":
    deneyi_yurut(AYAR)
