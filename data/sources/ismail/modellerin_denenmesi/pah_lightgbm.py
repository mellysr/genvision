# -*- coding: utf-8 -*-
"""
pah_lightgbm.py
===============
PAH paneli  x  LightGBM  ->  4x4 bit permütasyon deneyi (16 kombinasyon).

PANEL PROFİLİ
-------------
  372 örnek | 310 patojenik / 62 benign (5.00:1) | ~%55 eksik hücre
  EN DENGESİZ panel; sadece 62 negatif örnek.

ALGORİTMA: LightGBM (Light Gradient Boosting Machine)
------------------------------------------------------
  Mantık: Gradyan artırma + YAPRAK ÖNCELİKLİ (leaf-wise) büyüme. Seviye
  seviye değil, kaybı en çok azaltan yaprak bölünür. Aynı yaprak sayısında
  daha düşük kayıp verir ama aşırı öğrenmeye yatkındır — 62 negatifli bir
  panelde bu risk en yüksek seviyede, o yüzden `num_leaves` düşük tutuldu.
  EFB + GOSS ile seyrek/yüksek boyutlu veride hız kazandırır.

  Eksik veri: `use_missing=True` (varsayılan). DOLDURMA YOK.

  Dengesizlik: `scale_pos_weight = negatif/pozitif` ~ 0.20.
  Bu olmadan model 0.50 eşiğinde her şeye "patojenik" der; F1 yüksek görünür,
  MCC sıfıra çöker.

PARAMETRE GEREKÇESİ
-------------------
  num_leaves=15        : 2^4'e denk; pah_xgboost.py'deki max_depth=4 ile
                         eşdeğer kapasite (adil karşılaştırma için eşleştirildi).
  min_child_samples=10 : Azınlık sınıfından dar yaprak üretimini engeller.
  reg_lambda=2.0, colsample_bytree=0.6 : Düzenlileştirme ve kolon çeşitlendirme.

CV: 5 kat x 3 TEKRAR, katmanlı bölme (kat başına ~12 negatif garanti).

ÇIKTI
-----
  testler/pah_lightgbm_sonuclar.txt
"""

from bit_permutasyon import DeneyAyari, deneyi_yurut
from panel_ayarlari import PANELLER, rapor_yolu

PANEL = PANELLER["PAH"]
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
