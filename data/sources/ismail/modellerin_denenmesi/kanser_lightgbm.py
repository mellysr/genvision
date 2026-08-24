# -*- coding: utf-8 -*-
"""
kanser_lightgbm.py
==================
KANSER paneli  x  LightGBM  ->  4x4 bit permütasyon deneyi (16 kombinasyon).

PANEL PROFİLİ
-------------
  388 örnek | 268 patojenik / 120 benign (2.23:1) | ~%57 eksik hücre

ALGORİTMA: LightGBM (Light Gradient Boosting Machine)
------------------------------------------------------
  Mantık: Gradyan artırma, ama YAPRAK ÖNCELİKLİ (leaf-wise) büyüme ile —
  seviye seviye değil, kaybı en çok azaltan yaprak bölünür. Aynı yaprak
  sayısında daha düşük eğitim kaybı verir; karşılığında aşırı öğrenmeye
  daha yatkındır. Bu yüzden küçük panelde `num_leaves` asıl frendir.
  Ek olarak EFB (seyrek kolonları demetleme) ve GOSS (küçük gradyanlı
  örnekleri alt örnekleme) hız kazandırır.

  Eksik veri: `use_missing=True` (varsayılan) -> "varsayılan yön" mantığı.
  DOLDURMA YOK.

  Dengesizlik: `scale_pos_weight = negatif/pozitif`.

PARAMETRE GEREKÇESİ (küçük panel -> kapasite kısıtlı)
-----------------------------------------------------
  num_leaves=15        : 2^4'e denk gelir, yani kanser_xgboost.py'deki
                         max_depth=4 ile kabaca eşdeğer kapasite. İki artırma
                         algoritmasını adil karşılaştırmak için eşleştirildi.
  min_child_samples=10 : Yaprak-öncelikli büyümenin çok dar yaprak üretmesini
                         engeller — 388 örnekte kritik.
  reg_lambda=2.0       : L2 cezası artırıldı.
  colsample_bytree=0.6 : Kolon çeşitlendirmesi.

CV: 5 kat x 3 TEKRAR (küçük veride varyans düşürme).

ÇIKTI
-----
  testler/kanser_lightgbm_sonuclar.txt
"""

from bit_permutasyon import DeneyAyari, deneyi_yurut
from panel_ayarlari import PANELLER, rapor_yolu

PANEL = PANELLER["KANSER"]
MODEL_ADI = "LightGBM"

AYAR = DeneyAyari(
    veri_adi=PANEL.ad,
    csv_yolu=PANEL.csv_yolu,
    cikti_yolu=rapor_yolu(PANEL.ad, MODEL_ADI),
    n_katman=PANEL.n_katman,      # 5
    n_tekrar=PANEL.n_tekrar,      # 3
    tohum=42,
    model_adi=MODEL_ADI,
    model_parametreleri=dict(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=15,            # ~ max_depth=4 kapasitesi
        min_child_samples=10,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.6,
        reg_lambda=2.0,
    ),
)

if __name__ == "__main__":
    deneyi_yurut(AYAR)
