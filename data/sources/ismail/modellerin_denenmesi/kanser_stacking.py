# -*- coding: utf-8 -*-
"""
kanser_stacking.py
==================
KANSER paneli  x  Stacking  ->  4x4 bit permütasyon deneyi (16 kombinasyon).

PANEL PROFİLİ
-------------
  388 örnek | 268 patojenik / 120 benign (2.23:1) | ~%57 eksik hücre

ALGORİTMA: Stacking (Yığınlanmış Genelleme / Stacked Generalization)
---------------------------------------------------------------------
  Mantık: Farklı tümevarım yanlılığına sahip modelleri sabit bir kuralla
  (ortalama/oylama) değil, ÖĞRENİLMİŞ bir birleştiriciyle harmanlar.

    1. Taban öğreniciler: XGBoost + LightGBM + RandomForest
       (iki artırma + bir torbalama; yığınlama ancak tabanlar FARKLI hatalar
        yaparsa kazandırır, bu yüzden aileler kasten farklı seçildi)
    2. Her taban İÇ çapraz doğrulamayla out-of-fold olasılık üretir.
       İç CV şart: tabanları kendi eğitim verisindeki iyimser tahminleriyle
       meta katmana bağlamak sızıntı olurdu.
    3. Meta öğrenici (LogisticRegression) bu 3 sütunluk olasılık matrisinden
       hangi tabana ne kadar güveneceğini öğrenir.

  Eksik veri: Tabanlar NaN'ı kendileri kaldırıyor; meta öğrenici SADECE
  olasılık görüyor. DOLDURMA YOK. (LogisticRegression tek başına NaN
  kaldıramazdı; yığınlama bunu yapısal olarak çözüyor.)

  Dengesizlik: Tabanlarda scale_pos_weight / class_weight, meta öğrenicide
  `class_weight="balanced"`.

KÜÇÜK PANELDE YIĞINLAMA UYARISI
-------------------------------
  388 örnekte meta öğrenicinin eğitim verisi = 388 satır x 3 sütun. Bu kadar
  az veriyle birleştirme ağırlıklarını öğrenmek kendi başına bir aşırı öğrenme
  riski. tablo2'de KANSER-Stacking (0.682) tek başına RandomForest'ın (0.702)
  gerisinde kalmıştı — muhtemel sebebi bu. Yine de ızgarayı tam koşuyoruz ki
  karşılaştırma eksiksiz olsun.

MALİYET
-------
  Bir stacking fit'i = 3 taban x (3 iç kat + 1 final) = 12 taban eğitimi.
  5 kat x 3 tekrar x 15 maske ile bu panelin en pahalı koşusu; cv=3 ve
  taban n_estimators=200 ile sınırlandırıldı.

ÇIKTI
-----
  testler/kanser_stacking_sonuclar.txt
"""

from bit_permutasyon import DeneyAyari, deneyi_yurut
from panel_ayarlari import PANELLER, rapor_yolu

PANEL = PANELLER["KANSER"]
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
