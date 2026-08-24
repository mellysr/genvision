# -*- coding: utf-8 -*-
"""
master_stacking.py
==================
MASTER paneli  x  Stacking  ->  4x4 bit permütasyon deneyi (16 kombinasyon).

PANEL PROFİLİ
-------------
  2931 örnek | 2149 patojenik / 782 benign (2.75:1) | ~%55 eksik hücre
  tablo3'te MASTER için SEÇİLEN MODEL Stacking'di (test MCC 0.337).

ALGORİTMA: Stacking (Yığınlanmış Genelleme / Stacked Generalization)
---------------------------------------------------------------------
  Mantık: Farklı tümevarım yanlılıklarına (inductive bias) sahip modelleri
  sabit bir kuralla (ortalama/oylama) değil, ÖĞRENİLMİŞ bir birleştiriciyle
  harmanlar.

    1. Taban öğreniciler: XGBoost + LightGBM + RandomForest
       (iki artırma + bir torbalama; kasten farklı aileler seçildi, çünkü
        yığınlama ancak tabanlar FARKLI hatalar yapıyorsa kazandırır)
    2. Her taban, İÇ çapraz doğrulamayla out-of-fold olasılık üretir.
       İç CV şart: tabanları kendi eğitim verisindeki iyimser tahminleriyle
       meta katmana bağlamak sızıntı olurdu.
    3. Meta öğrenici (LogisticRegression) 3 sütunluk bu olasılık matrisinden
       hangi tabana ne kadar güveneceğini öğrenir.

  Eksik veri: Tabanlar NaN'ı kendileri kaldırıyor; meta öğrenici SADECE
  olasılık görüyor, dolayısıyla NaN'a hiç temas etmiyor. DOLDURMA YOK.
  (LogisticRegression tek başına NaN kaldıramazdı — yığınlama bu sorunu
   yapısal olarak çözüyor.)

  Dengesizlik: Tabanlarda scale_pos_weight / class_weight, meta öğrenicide
  `class_weight="balanced"`.

MALİYET UYARISI
---------------
  Bir stacking fit'i = 3 taban x (3 iç kat + 1 final) = 12 taban eğitimi.
  Dış CV 5 kat x 15 maske ile bu, panelin en pahalı koşusu. Bu yüzden:
    - cv=3 (5 yerine): dış CV zaten varyansı topluyor
    - taban_parametreleri n_estimators=200 (tek başına koşarken 500)
  Bu iki kısıtlama olmadan koşu saatler sürerdi; sonuçlar tek tek koşan
  master_xgboost/lightgbm/randomforest'a göre bir tık düşük çıkabilir.

ÇIKTI
-----
  testler/master_stacking_sonuclar.txt
"""

from bit_permutasyon import DeneyAyari, deneyi_yurut
from panel_ayarlari import PANELLER, rapor_yolu

PANEL = PANELLER["MASTER"]
MODEL_ADI = "Stacking"

AYAR = DeneyAyari(
    veri_adi=PANEL.ad,
    csv_yolu=PANEL.csv_yolu,
    cikti_yolu=rapor_yolu(PANEL.ad, MODEL_ADI),
    n_katman=PANEL.n_katman,      # 5
    n_tekrar=PANEL.n_tekrar,      # 1
    tohum=42,
    model_adi=MODEL_ADI,
    model_parametreleri=dict(
        cv=3,                                     # iç çapraz doğrulama
        # Üç tabana da geçen ORTAK parametre (hepsi n_estimators kabul ediyor).
        taban_parametreleri=dict(n_estimators=200),
    ),
)

if __name__ == "__main__":
    deneyi_yurut(AYAR)
