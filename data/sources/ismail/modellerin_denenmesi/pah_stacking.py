# -*- coding: utf-8 -*-
"""
pah_stacking.py
===============
PAH paneli  x  Stacking  ->  4x4 bit permütasyon deneyi (16 kombinasyon).

PANEL PROFİLİ
-------------
  372 örnek | 310 patojenik / 62 benign (5.00:1) | ~%55 eksik hücre

ALGORİTMA: Stacking (Yığınlanmış Genelleme / Stacked Generalization)
---------------------------------------------------------------------
  Mantık:
    1. Taban öğreniciler: XGBoost + LightGBM + RandomForest
       (iki artırma + bir torbalama; tabanların FARKLI hatalar yapması şart)
    2. Her taban İÇ çapraz doğrulamayla out-of-fold olasılık üretir
       (sızıntıyı engellemek için; tabanın kendi eğitim tahmini iyimserdir)
    3. Meta öğrenici (LogisticRegression) bu 3 sütunluk olasılık matrisinden
       hangi tabana ne kadar güveneceğini öğrenir

  Eksik veri: Tabanlar NaN'ı kendileri kaldırıyor, meta öğrenici sadece
  olasılık görüyor. DOLDURMA YOK.

  Dengesizlik: Tabanlarda scale_pos_weight / class_weight, meta öğrenicide
  `class_weight="balanced"`.

BU PANELDE ÖZEL DİKKAT
----------------------
  tablo2'de PAH-Stacking satırı CV MCC = 0.000 ile geliyor. Bu, modelin
  0.50 eşiğinde TEK SINIF tahmin ettiği anlamına gelir (MCC'nin paydası
  sıfırlandığında sklearn 0 döndürür). Sebep büyük olasılıkla meta katmanın
  dengesizlik telafisi olmadan eğitilmesiydi. Burada meta öğreniciye de
  `class_weight="balanced"` verildiği için aynı çöküşün tekrarlanmaması
  bekleniyor — sonuç txt'sinde bu satır özellikle kontrol edilmeli.

MALİYET
-------
  Bir stacking fit'i = 3 taban x (3 iç kat + 1 final) = 12 taban eğitimi.
  5 kat x 3 tekrar x 15 maske; cv=3 ve taban n_estimators=200 ile sınırlandı.

ÇIKTI
-----
  testler/pah_stacking_sonuclar.txt
"""

from bit_permutasyon import DeneyAyari, deneyi_yurut
from panel_ayarlari import PANELLER, rapor_yolu

PANEL = PANELLER["PAH"]
MODEL_ADI = "Stacking"

AYAR = DeneyAyari(
    veri_adi=PANEL.ad,
    csv_yolu=PANEL.csv_yolu,
    cikti_yolu=rapor_yolu(PANEL.ad, MODEL_ADI),
    n_katman=PANEL.n_katman,      # 5
    n_tekrar=PANEL.n_tekrar,      # 3
    tohum=42,
    model_adi=MODEL_ADI,
    model_parametreleri=dict(
        cv=3,
        taban_parametreleri=dict(n_estimators=200),
    ),
)

if __name__ == "__main__":
    deneyi_yurut(AYAR)
