# -*- coding: utf-8 -*-
"""
master_lightgbm.py
==================
MASTER paneli  x  LightGBM  ->  4x4 bit permütasyon deneyi (16 kombinasyon).

PANEL PROFİLİ
-------------
  2931 örnek | 2149 patojenik / 782 benign (2.75:1) | ~%55 eksik hücre

ALGORİTMA: LightGBM (Light Gradient Boosting Machine)
------------------------------------------------------
  Mantık: XGBoost ile aynı gradyan artırma temeli, iki farkla —
    1. YAPRAK ÖNCELİKLİ büyüme (leaf-wise): Seviye seviye değil, kaybı en çok
       azaltan yaprak bölünür. Aynı yaprak sayısında daha düşük kayıp verir
       ama aşırı öğrenmeye daha yatkındır; bu yüzden `num_leaves` asıl
       kapasite düğmesidir (`max_depth` değil).
    2. EFB + GOSS: Birbirini dışlayan seyrek kolonlar demetlenir, küçük
       gradyanlı örnekler alt örneklenir. 334 kolonluk AL grubunda hız kazancı
       buradan geliyor.

  Eksik veri: `use_missing=True` (varsayılan). XGBoost'takiyle aynı
  "varsayılan yön" mantığı — DOLDURMA YOK.

  Dengesizlik: `scale_pos_weight = negatif/pozitif`.

PARAMETRE GEREKÇESİ
-------------------
  num_leaves=63      : 2^6'ya karşılık gelir, yani master_xgboost.py'deki
                       max_depth=6 ile kabaca eşdeğer kapasite. İki algoritmayı
                       adil karşılaştırabilmek için bilinçli eşleştirildi.
  min_child_samples=20 : Yaprak-öncelikli büyümenin 20'den az örneklik dar
                       yapraklar üretmesini engelliyor (ezber freni).
  colsample_bytree=0.7 : XGBoost dosyasıyla aynı; kolon çeşitlendirmesi.

ÇIKTI
-----
  testler/master_lightgbm_sonuclar.txt
"""

from bit_permutasyon import DeneyAyari, deneyi_yurut
from panel_ayarlari import PANELLER, rapor_yolu

PANEL = PANELLER["MASTER"]
MODEL_ADI = "LightGBM"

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
        learning_rate=0.05,
        num_leaves=63,            # ~ max_depth=6 kapasitesi
        min_child_samples=20,
        subsample=0.9,
        subsample_freq=1,         # subsample'in etkin olması için şart
        colsample_bytree=0.7,
        reg_lambda=1.0,
    ),
)

if __name__ == "__main__":
    deneyi_yurut(AYAR)
