# -*- coding: utf-8 -*-
"""SHAP analizi — kategori düzeyinde karar katkısı (PDR Şekil 4'ün üreteci).

    python3 shap_analiz.py --art ./artefakt --data ./veri

NEDEN BU SCRIPT VAR: PDR (GenVision_PDR_v2) §2.6 ve Şekil 4, SHAP TreeExplainer
ile kategori düzeyinde (AL_/AA_/EK_/CAT_) katkı analizi vaat ediyor ve jüri bunu
yeniden üretmemizi isteyebilir (Şartname 7.5). Üreten kod yoktu.

NEDEN `shap` PAKETİ KULLANILMIYOR: paket numba'ya bağlı, numba da bu makinede
sistem `coverage` sürümüyle çakışıyor (`coverage.types` yok). Daha sağlamı:
ağaç kütüphanelerinin YERLEŞİK tam-SHAP desteği --

    LightGBM  model.predict(X, pred_contrib=True)
    XGBoost   booster.predict(DMatrix, pred_contribs=True)
    CatBoost  model.get_feature_importance(type='ShapValues')

Üçü de aynı TreeSHAP algoritmasını uygular, yaklaşıklama yoktur ve final günü
ortamına ek bağımlılık sokmaz.

ÇIKTI: artefakt/shap_kategori.json + ekrana tablo. Katkılar |SHAP| ortalaması
olarak alınır ve panel içinde %100'e normalize edilir.
"""
from __future__ import annotations
import argparse, glob, json, os, sys

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import deney
import kansergen_core as core

KATEGORILER = ["AL_", "AA_", "EK_", "CAT_"]
TURETILMIS = ("AAX_", "ALX_", "EKX_", "NA_")


def kategori(kolon: str) -> str:
    """Kolonu biyolojik kategorisine eşler; türetilmiş özellikler kaynağına sayılır."""
    if kolon.startswith("AAX_"):
        return "AA_"
    if kolon.startswith("ALX_"):
        return "AL_"
    if kolon.startswith("EKX_"):
        return "EK_"
    for k in KATEGORILER:
        if kolon.startswith(k):
            return k
    return "diğer"


def shap_degerleri(model, X: pd.DataFrame) -> np.ndarray:
    """Model ailesine göre yerleşik TreeSHAP; (n, p) mutlak katkı döndürür."""
    ad = type(model).__name__
    if ad.startswith("LGBM"):
        k = model.predict(X, pred_contrib=True)          # son sütun: taban değer
        return np.abs(np.asarray(k)[:, :-1])
    if ad.startswith("XGB"):
        import xgboost as xgb
        d = xgb.DMatrix(X, feature_names=list(X.columns))
        k = model.get_booster().predict(d, pred_contribs=True)
        return np.abs(np.asarray(k)[:, :-1])
    if ad.startswith("CatBoost"):
        from catboost import Pool
        k = model.get_feature_importance(Pool(X.astype("float64").values),
                                         type="ShapValues")
        return np.abs(np.asarray(k)[:, :-1])
    raise ValueError(f"SHAP desteklenmiyor: {ad}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--art", default="./artefakt")
    ap.add_argument("--data", default="./veri")
    ap.add_argument("--ornek", type=int, default=800,
                    help="SHAP için satır örneklemesi (büyük panelde hız)")
    a = ap.parse_args()

    schema = core.load_json(os.path.join(a.art, "schema.json"))
    RC = core.load_json(os.path.join(a.art, "recete.json"))
    frames = {p: core.load_panel(os.path.join(a.data, f"YARISMA_TRAIN_{p}.csv"))
              for p in core.PANELS}

    cikti = {}
    print(f"{'panel':8}{'model':10}" + "".join(f"{k:>9}" for k in KATEGORILER) + "   en etkili 3 kolon")
    print("-" * 100)
    for panel in core.PANELS:
        cfg = RC[panel]
        df = frames[panel]
        X = deney.panel_matris(df, schema, aa=cfg["aa"], sabit_at=False)
        for c in cfg["features"]:
            if c not in X.columns:
                X[c] = np.nan
        X = X[cfg["features"]].astype("float64")
        if len(X) > a.ornek:
            X = X.sample(a.ornek, random_state=42)

        panel_katki = {k: 0.0 for k in KATEGORILER + ["diğer"]}
        kolon_katki = pd.Series(0.0, index=X.columns)
        n_model = 0
        for yol in sorted(glob.glob(os.path.join(a.art, f"model_{panel}_*.joblib"))):
            if "_seed7" not in yol:            # tohum başına bir kez yeter
                continue
            m = joblib.load(yol)
            try:
                S = shap_degerleri(m, X)
            except Exception as e:
                print(f"  ({panel} {os.path.basename(yol)}: {e})")
                continue
            ort = S.mean(axis=0)
            kolon_katki += pd.Series(ort, index=X.columns)
            n_model += 1
            for kol, v in zip(X.columns, ort):
                panel_katki[kategori(kol)] += float(v)
            ad = type(m).__name__[:9]
            toplam = sum(panel_katki.values()) or 1.0
            print(f"{panel:8}{ad:10}" +
                  "".join(f"{100*panel_katki[k]/toplam:8.1f}%" for k in KATEGORILER))
            panel_katki = {k: 0.0 for k in KATEGORILER + ["diğer"]}

        if n_model:
            toplam = float(kolon_katki.sum()) or 1.0
            kat = {k: 0.0 for k in KATEGORILER + ["diğer"]}
            for kol, v in kolon_katki.items():
                kat[kategori(kol)] += float(v)
            cikti[panel] = {
                "kategori_yuzde": {k: round(100 * v / toplam, 2) for k, v in kat.items()},
                "en_etkili_kolonlar": [
                    {"kolon": k, "yuzde": round(100 * float(v) / toplam, 3)}
                    for k, v in kolon_katki.sort_values(ascending=False).head(15).items()],
                "n_model": n_model, "n_ornek": int(len(X)),
            }
            ust = ", ".join(k for k in kolon_katki.sort_values(ascending=False).head(3).index)
            print(f"{panel:8}{'ORTALAMA':10}" +
                  "".join(f"{cikti[panel]['kategori_yuzde'][k]:8.1f}%" for k in KATEGORILER) +
                  f"   {ust}")
            print("-" * 100)

    yol = os.path.join(a.art, "shap_kategori.json")
    with open(yol, "w", encoding="utf-8") as f:
        json.dump(cikti, f, indent=2, ensure_ascii=False)
    print(f"\nKaydedildi: {yol}")
    print("PDR Şekil 4 karşılaştırması: PDR MASTER %45,5 / KANSER %48,8 / PAH %56,0 "
          "EK_ baskın, CFTR'de AL_ %67,5 diyor.")


if __name__ == "__main__":
    main()
