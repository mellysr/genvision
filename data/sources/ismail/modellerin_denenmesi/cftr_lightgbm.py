# -*- coding: utf-8 -*-
"""
cftr_lightgbm.py
================
CFTR paneli  x  LightGBM  ->  4x4 bit permütasyon deneyi (16 kombinasyon).

PANEL PROFİLİ
-------------
  111 örnek | 90 patojenik / 21 benign (4.29:1) | ~%30 eksik hücre
  EN KÜÇÜK panel; p >> n rejimi (351 öznitelik / 111 örnek).

ALGORİTMA: LightGBM (Light Gradient Boosting Machine)
------------------------------------------------------
  Mantık: Gradyan artırma + YAPRAK ÖNCELİKLİ (leaf-wise) büyüme. Kaybı en çok
  azaltan yaprak bölünür. Bu strateji aşırı öğrenmeye yatkındır ve 111 örnekte
  risk zirvededir — bu yüzden `num_leaves` panellerin en düşük değerine
  (7 = 2^3) çekildi ve `min_child_samples` 5'e indirildi.

  Not: min_child_samples'ı düşürmek normalde ezberi ARTIRIR; ama 111 örnekte
  varsayılan 20 ile hiçbir bölme gerçekleşemez ve model sabit tahmin üretirdi.
  Yani buradaki değer bir gevşetme değil, modelin çalışabilmesi için zorunluluk.

  Eksik veri: `use_missing=True` (varsayılan). DOLDURMA YOK.

  Dengesizlik: `scale_pos_weight = negatif/pozitif` ~ 0.23.

PARAMETRE GEREKÇESİ
-------------------
  num_leaves=7         : 2^3'e denk; cftr_xgboost.py'deki max_depth=3 ile
                         eşdeğer kapasite (adil karşılaştırma için eşleştirildi).
  n_estimators=200     : Kapasite kısıtı.
  reg_lambda=3.0       : En yüksek L2 cezası.
  colsample_bytree=0.5 : p >> n için agresif kolon örneklemesi.

CV: 5 kat x 5 TEKRAR (25 fit/maske).

ÇIKTI
-----
  testler/cftr_lightgbm_sonuclar.txt
"""

from bit_permutasyon import DeneyAyari, deneyi_yurut
from panel_ayarlari import PANELLER, rapor_yolu

PANEL = PANELLER["CFTR"]
MODEL_ADI = "LightGBM"

AYAR = DeneyAyari(
    veri_adi=PANEL.ad,
    csv_yolu=PANEL.csv_yolu,
    cikti_yolu=rapor_yolu(PANEL.ad, MODEL_ADI),
    n_katman=PANEL.n_katman,      # 5
    n_tekrar=PANEL.n_tekrar,      # 5
    tohum=42,
    model_adi=MODEL_ADI,
    model_parametreleri=dict(
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=7,             # ~ max_depth=3 kapasitesi
        min_child_samples=5,      # 111 örnekte bölmenin gerçekleşebilmesi için
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.5,
        reg_lambda=3.0,
    ),
)

if __name__ == "__main__":
    deneyi_yurut(AYAR)
