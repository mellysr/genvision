# -*- coding: utf-8 -*-
"""
pah_xgboost.py
==============
PAH paneli  x  XGBoost  ->  4x4 bit permütasyon deneyi (16 kombinasyon).

PANEL PROFİLİ
-------------
  372 örnek | 310 patojenik / 62 benign (5.00:1) | ~%55 eksik hücre
  EN DENGESİZ panel. Sadece 62 negatif var; 5 kata bölününce kat başına ~12.
  tablo2'de bütün algoritmaların en düşük MCC'lerini aldığı panel bu
  (XGBoost 0.116, Stacking 0.000) — yani asıl zorluk burada.

ALGORİTMA: XGBoost (Extreme Gradient Boosting)
----------------------------------------------
  Mantık: Ağaçlar sırayla eklenir, her yeni ağaç önceki topluluğun artık
  hatasını (gradyanını) hedefler; Newton yaklaşımı + L2 düzenlileştirme.

  Eksik veri: `missing=np.nan` -> düğümde "varsayılan yön" öğrenilir.
  DOLDURMA YOK.

  Dengesizlik: `scale_pos_weight = negatif/pozitif` ~ 0.20. Bu panelde kritik:
  ağırlıksız bir model 0.50 eşiğinde her şeye "patojenik" deyip F1'i 0.91'e
  çıkarır ama MCC'yi 0'a düşürür — tablo2'deki PAH-Stacking satırı (MCC 0.000)
  tam olarak bu tuzağa örnek. Bu yüzden F1'e değil MCC/AUPRC'ye bakıyoruz.

PARAMETRE GEREKÇESİ
-------------------
  max_depth=4          : 62 negatifle derin ağaç birkaç örneği ezberler.
  min_child_weight=3   : Yaprakta asgari ağırlık; azınlık sınıfından tek
                         örneklik yaprak üretilmesini engeller.
  reg_lambda=2.0       : L2 cezası artırıldı.
  colsample_bytree=0.6 : 334 kolonluk AL grubu açıkken her ağacın farklı alt
                         küme görmesi tek kolonun baskınlığını kırıyor.

CV: 5 kat x 3 TEKRAR. Katmanlı bölme burada özellikle kritik — rastgele bölme
    bazı katları neredeyse tek sınıfa indirip MCC'yi tanımsız yapabilirdi.

ÇIKTI
-----
  testler/pah_xgboost_sonuclar.txt
"""

from bit_permutasyon import DeneyAyari, deneyi_yurut
from panel_ayarlari import PANELLER, rapor_yolu

PANEL = PANELLER["PAH"]
MODEL_ADI = "XGBoost"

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
        max_depth=4,
        min_child_weight=3.0,
        subsample=0.8,
        colsample_bytree=0.6,
        reg_lambda=2.0,
    ),
)

if __name__ == "__main__":
    deneyi_yurut(AYAR)
