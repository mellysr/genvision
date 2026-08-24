# -*- coding: utf-8 -*-
"""
cftr_xgboost.py
===============
CFTR paneli  x  XGBoost  ->  4x4 bit permütasyon deneyi (16 kombinasyon).

PANEL PROFİLİ
-------------
  111 örnek | 90 patojenik / 21 benign (4.29:1) | ~%30 eksik hücre
  EN KÜÇÜK panel. 351 öznitelik / 111 örnek = p >> n rejimi (öznitelik sayısı
  örnek sayısının ~3 katı). Eksiklik oranı en düşük olan panel.

ALGORİTMA: XGBoost (Extreme Gradient Boosting)
----------------------------------------------
  Mantık: Ağaçlar sırayla eklenir, her yeni ağaç önceki topluluğun artık
  hatasını (gradyanını) hedefler; Newton yaklaşımı + L2 düzenlileştirme.

  Eksik veri: `missing=np.nan` -> düğümde "varsayılan yön" öğrenilir.
  DOLDURMA YOK.

  Dengesizlik: `scale_pos_weight = negatif/pozitif` ~ 0.23.

PARAMETRE GEREKÇESİ (kapasite bilinçli olarak kısıldı)
------------------------------------------------------
  max_depth=3, n_estimators=200 : 111 örnekte daha büyük bir model 15 maskenin
      HEPSİNDE eğitim verisini ezberler ve maskeler arası fark silinir.
      Deneyin amacı grup karşılaştırması olduğu için kapasiteyi kısmak şart.
  min_child_weight=2   : Tek örneklik yaprak yasağı.
  reg_lambda=3.0       : Panellerin en yüksek L2 cezası.
  colsample_bytree=0.5 : Agresif kolon örneklemesi; p >> n durumunda tek bir
      şanslı kolonun bütün ağaçları domine etmesini azaltır.

CV: 5 kat x 5 TEKRAR (toplam 25 fit/maske). Bu boyutta tek geçişin sonucu
    neredeyse gürültüdür; 5 tekrarın ortalaması farkı görünür kılıyor.

UYARI
-----
  21 negatif örnekle elde edilen mutlak skorların güven aralığı geniştir.
  Tablo "hangi grup kombinasyonu daha umut verici" sorusuna yön gösterir;
  kesin performans iddiası için ayrı test seti gerekir.

ÇIKTI
-----
  testler/cftr_xgboost_sonuclar.txt
"""

from bit_permutasyon import DeneyAyari, deneyi_yurut
from panel_ayarlari import PANELLER, rapor_yolu

PANEL = PANELLER["CFTR"]
MODEL_ADI = "XGBoost"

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
        max_depth=3,
        min_child_weight=2.0,
        subsample=0.8,
        colsample_bytree=0.5,
        reg_lambda=3.0,
    ),
)

if __name__ == "__main__":
    deneyi_yurut(AYAR)
