# -*- coding: utf-8 -*-
"""
kanser_xgboost.py
=================
KANSER paneli  x  XGBoost  ->  4x4 bit permütasyon deneyi (16 kombinasyon).

PANEL PROFİLİ
-------------
  388 örnek | 268 patojenik / 120 benign (2.23:1) | ~%57 eksik hücre
  En yüksek eksiklik oranına sahip panel — doldurmanın bilgiyi en çok
  bozacağı yer, bu yüzden NaN'lar olduğu gibi bırakılıyor.
  Ayrıca p >> n riski var: 351 öznitelik, 388 örnek.

ALGORİTMA: XGBoost (Extreme Gradient Boosting)
----------------------------------------------
  Mantık: Ağaçlar sırayla eklenir, her yeni ağaç önceki topluluğun artık
  hatasını (gradyanını) hedefler; ikinci derece (Newton) yaklaşımı ve
  L2 düzenlileştirme ile bölme kazancı hesaplanır.

  Eksik veri: `missing=np.nan` -> her düğümde eksikler için "varsayılan yön"
  öğrenilir. DOLDURMA YOK.

  Dengesizlik: `scale_pos_weight = negatif/pozitif` (~0.45), her katmanda
  yeniden hesaplanır.

PARAMETRE GEREKÇESİ (küçük panel -> kapasite kısıtlı)
-----------------------------------------------------
  max_depth=4          : MASTER'da 6 kullanıyoruz; 388 örnekte derin ağaç
                         gürültüyü ezberliyor.
  min_child_weight=3   : Yaprakta asgari ağırlık; 1-2 örneklik yaprakları
                         engelleyerek uç değerlere aşırı uyumu kısıtlar.
  reg_lambda=2.0       : L2 cezası MASTER'ın iki katı.
  colsample_bytree=0.6 : Agresif kolon örneklemesi; korelasyonlu AL kolonları
                         arasından şanslı birinin ağaçları domine etmesini önler.
  n_estimators=300     : Daha az ağaç + düşük learning_rate dengesi.

CV: 5 kat x 3 TEKRAR. Tek bir 5-katlı bölme, 388 örnekte hangi örneğin hangi
    kata düştüğüne göre ciddi oynuyor; 3 tekrarın ortalaması maskeler arası
    farkı anlamlı kılıyor.

ÇIKTI
-----
  testler/kanser_xgboost_sonuclar.txt
"""

from bit_permutasyon import DeneyAyari, deneyi_yurut
from panel_ayarlari import PANELLER, rapor_yolu

PANEL = PANELLER["KANSER"]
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
