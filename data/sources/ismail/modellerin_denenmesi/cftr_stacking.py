# -*- coding: utf-8 -*-
"""
cftr_stacking.py
================
CFTR paneli  x  Stacking  ->  4x4 bit permütasyon deneyi (16 kombinasyon).

PANEL PROFİLİ
-------------
  111 örnek | 90 patojenik / 21 benign (4.29:1) | ~%30 eksik hücre

ALGORİTMA: Stacking (Yığınlanmış Genelleme / Stacked Generalization)
---------------------------------------------------------------------
  Mantık:
    1. Taban öğreniciler: XGBoost + LightGBM + RandomForest
       (iki artırma + bir torbalama; tabanların FARKLI hatalar yapması şart)
    2. Her taban İÇ çapraz doğrulamayla out-of-fold olasılık üretir
       (sızıntı engeli: tabanın kendi eğitim verisindeki tahmini iyimserdir)
    3. Meta öğrenici (LogisticRegression) 3 sütunluk bu olasılık matrisinden
       hangi tabana ne kadar güveneceğini öğrenir

  Eksik veri: Tabanlar NaN'ı kendileri kaldırıyor, meta öğrenici sadece
  olasılık görüyor. DOLDURMA YOK.

  Dengesizlik: Tabanlarda scale_pos_weight / class_weight, meta öğrenicide
  `class_weight="balanced"`.

BU PANELDE ÖZEL DİKKAT
----------------------
  Yığınlamanın en zayıf olduğu yer burası. Meta öğrenici 111 satır x 3 sütunluk
  bir tabloyla eğitiliyor; üstelik iç CV (cv=3) her tabanın eğitim setini
  ~74 örneğe düşürüyor. tablo2'de CFTR-Stacking (0.610) tek başına
  RandomForest'ın (0.718) belirgin şekilde gerisinde kalmıştı — sebebi bu
  veri kıtlığı. Izgara yine de tam koşuluyor ki karşılaştırma eksiksiz olsun.

MALİYET
-------
  Bir stacking fit'i = 3 taban x (3 iç kat + 1 final) = 12 taban eğitimi.
  5 kat x 5 tekrar x 15 maske; veri küçük olduğu için toplam süre yine de
  MASTER-Stacking'in altında kalıyor.

ÇIKTI
-----
  testler/cftr_stacking_sonuclar.txt
"""

from bit_permutasyon import DeneyAyari, deneyi_yurut
from panel_ayarlari import PANELLER, rapor_yolu

PANEL = PANELLER["CFTR"]
MODEL_ADI = "Stacking"

AYAR = DeneyAyari(
    veri_adi=PANEL.ad,
    csv_yolu=PANEL.csv_yolu,
    cikti_yolu=rapor_yolu(PANEL.ad, MODEL_ADI),
    n_katman=PANEL.n_katman,      # 5
    n_tekrar=PANEL.n_tekrar,      # 5
    tohum=42,
    model_adi=MODEL_ADI,
    model_parametreleri=dict(
        cv=3,
        taban_parametreleri=dict(n_estimators=200),
    ),
)

if __name__ == "__main__":
    deneyi_yurut(AYAR)
