"""GitHub deposundaki hat final günü ne üretir? — ölçüm.

    python3 depo_karsilastirma.py

SORU: `mellysr/genvision` main dalındaki çalışma tek başına final günü gönderim
üretse, yarışma metriğinde ne alırdı?

Depodaki hattı BİREBİR yeniden kuruyoruz:
  - özellikler: Variant_ID ve Label dışındaki tüm kolonlar
  - grup maskesi: depo README'sinin panel başına seçtiği maske
      MASTER/KANSER/PAH = 1111 (tüm gruplar) · CFTR = 1011 (CAT atılır)
  - kategorik kodlama: fold İÇİNDE ordinal, görülmemiş kategori NaN
  - eksik veri: doldurma yok
  - model: LightGBM, depo betiklerindeki panel başına parametrelerle
  - sınıf dengesi: scale_pos_weight = negatif/pozitif
  - karar eşiği: 0.50 (deponun kuralı)

Bizim hattımız için `artefakt/oof_<PANEL>.csv` (üretim OOF olasılıkları) okunur.

Her iki taraf için ÜÇ sayı raporlanır:
  1. F1 @0.50          -> deponun kuralı, test kompozisyonuna taşınmış
  2. F1 @kalibre eşik  -> eşik OOF'tan öğrenilirse (iç içe/dürüst protokol)
  3. ROC-AUC           -> eşikten bağımsız sıralama kalitesi

Böylece fark ikiye ayrışır: ne kadarı EŞİK (bir saatlik iş), ne kadarı MODEL.

ADİLLİK NOTU: iki taraf da aynı CV protokolüyle ölçülür (5 kat x 3 tohum).
Depo kendi raporunda RepeatedStratifiedKFold (5x1/3/5) kullanıyor; buradaki
amaç depo sayısını yeniden üretmek değil, iki hattı AYNI terazide tartmak.
"""
from __future__ import annotations
import os, sys

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import deney
import kansergen_core as core
from teshis_iyimserlik import ic_ice_f1

TOHUMLAR = (0, 1, 2)

# Depo betiklerindeki panel başına LightGBM parametreleri (birebir kopya).
DEPO_PARAM = {
    "MASTER": dict(n_estimators=500, learning_rate=0.05, num_leaves=63,
                   min_child_samples=20, subsample=0.9, subsample_freq=1,
                   colsample_bytree=0.7, reg_lambda=1.0),
    "KANSER": dict(n_estimators=300, learning_rate=0.05, num_leaves=15,
                   min_child_samples=10, subsample=0.8, subsample_freq=1,
                   colsample_bytree=0.6, reg_lambda=2.0),
    "PAH":    dict(n_estimators=300, learning_rate=0.05, num_leaves=15,
                   min_child_samples=10, subsample=0.8, subsample_freq=1,
                   colsample_bytree=0.6, reg_lambda=2.0),
    "CFTR":   dict(n_estimators=200, learning_rate=0.05, num_leaves=7,
                   min_child_samples=5, subsample=0.8, subsample_freq=1,
                   colsample_bytree=0.5, reg_lambda=3.0),
}
# Depo README'sinin panel başına seçtiği bit maskesi (CFTR'de CAT grubu atılıyor).
DEPO_MASKE = {"MASTER": ("AL", "CAT", "EK", "AA"), "KANSER": ("AL", "CAT", "EK", "AA"),
              "PAH": ("AL", "CAT", "EK", "AA"), "CFTR": ("AL", "EK", "AA")}


def depo_matrisi(df: pd.DataFrame, panel: str) -> pd.DataFrame:
    """Depo hattının özellik matrisi: ham kolonlar, seçili gruplar, doldurma yok."""
    onekler = tuple(g + "_" for g in DEPO_MASKE[panel])
    kolonlar = [c for c in df.columns
                if c not in (core.ID_COL, core.LABEL_COL) and c.startswith(onekler)]
    return df[kolonlar]


def _fold_ici_kodla(Xtr: pd.DataFrame, Xte: pd.DataFrame):
    """Depodaki kategorik kodlama: sözlük yalnız eğitim katından, NaN korunur."""
    Xtr, Xte = Xtr.copy(), Xte.copy()
    for kolon in Xtr.select_dtypes(include="object").columns:
        sozluk = {v: i for i, v in enumerate(pd.Index(Xtr[kolon].dropna().unique()))}
        Xtr[kolon] = Xtr[kolon].map(sozluk).astype("float64")
        Xte[kolon] = Xte[kolon].map(sozluk).astype("float64")
    return Xtr, Xte


def depo_oof(X: pd.DataFrame, y: np.ndarray, panel: str) -> np.ndarray:
    from joblib import Parallel, delayed
    from lightgbm import LGBMClassifier

    isler = []
    for tohum in TOHUMLAR:
        skf = StratifiedKFold(5, shuffle=True, random_state=tohum)
        for tr, te in skf.split(X, y):
            isler.append((tohum, tr, te))

    def _kat(tohum, tr, te):
        Xtr, Xte = _fold_ici_kodla(X.iloc[tr], X.iloc[te])
        ytr = y[tr]
        neg, poz = int((ytr == 0).sum()), int((ytr == 1).sum())
        m = LGBMClassifier(**DEPO_PARAM[panel], scale_pos_weight=neg / max(poz, 1),
                           random_state=tohum, n_jobs=deney.INNER_JOBS, verbose=-1)
        m.fit(Xtr, ytr)
        return te, m.predict_proba(Xte)[:, 1]

    cikti = Parallel(n_jobs=deney.OUTER_JOBS, backend="loky")(
        delayed(_kat)(t, tr, te) for t, tr, te in isler)
    acc = np.zeros(len(y))
    for te, p in cikti:
        acc[te] += p
    return acc / len(TOHUMLAR)


def uc_sayi(y, p, panel):
    """(F1@0.50, dürüst F1@kalibre eşik, AUC) — hepsi test kompozisyonuna taşınmış."""
    w = core.fp_weight(y, panel)
    f1_sabit = core.projected_f1(y, p, 0.50, w)
    f1_kalibre, _ = ic_ice_f1(y, p, panel)
    return f1_sabit, f1_kalibre, float(roc_auc_score(y, p))


def main():
    frames = deney.load_all()
    satirlar = []
    print("Depo hattı yeniden kuruluyor (5 kat x 3 tohum, panel başına)...\n")
    for panel in core.PANELS:
        df = frames[panel]
        y = df[core.LABEL_COL].to_numpy(int)
        X = depo_matrisi(df, panel)
        p_depo = depo_oof(X, y, panel)
        d_sabit, d_kalibre, d_auc = uc_sayi(y, p_depo, panel)

        oof = pd.read_csv(f"artefakt/oof_{panel}.csv")
        yb, pb = oof["y"].to_numpy(int), oof["p_oof"].to_numpy(float)
        b_sabit, b_kalibre, b_auc = uc_sayi(yb, pb, panel)

        satirlar.append(dict(panel=panel, nfeat=X.shape[1],
                             d_sabit=d_sabit, d_kalibre=d_kalibre, d_auc=d_auc,
                             b_sabit=b_sabit, b_kalibre=b_kalibre, b_auc=b_auc))
        print(f"  {panel:7s} bitti (özellik={X.shape[1]})")

    print("\n" + "=" * 96)
    print("FİNAL GÜNÜ BEKLENEN PATOJENİK F1 — test kompozisyonuna taşınmış")
    print("=" * 96)
    print(f"{'panel':8}{'DEPO @0.50':>12}{'DEPO kalibre':>14}{'DEPO AUC':>10}"
          f"{'BİZ @0.50':>11}{'BİZ kalibre':>13}{'BİZ AUC':>9}")
    print("-" * 96)
    for r in satirlar:
        print(f"{r['panel']:8}{r['d_sabit']:12.3f}{r['d_kalibre']:14.3f}{r['d_auc']:10.3f}"
              f"{r['b_sabit']:11.3f}{r['b_kalibre']:13.3f}{r['b_auc']:9.3f}")
    ort = lambda k: float(np.mean([r[k] for r in satirlar]))
    print("-" * 96)
    print(f"{'ORTALAMA':8}{ort('d_sabit'):12.3f}{ort('d_kalibre'):14.3f}{ort('d_auc'):10.3f}"
          f"{ort('b_sabit'):11.3f}{ort('b_kalibre'):13.3f}{ort('b_auc'):9.3f}")

    print("\nAYRIŞTIRMA")
    print(f"  Deponun bugünkü hâli (eşik 0.50)            : {ort('d_sabit'):.3f}")
    print(f"  Deponun hattı + eşik kalibrasyonu           : {ort('d_kalibre'):.3f}"
          f"   (eşiğin katkısı {ort('d_kalibre')-ort('d_sabit'):+.3f})")
    print(f"  Bizim hattımız (üretim, kalibre)            : {ort('b_kalibre'):.3f}"
          f"   (modelin katkısı {ort('b_kalibre')-ort('d_kalibre'):+.3f})")

    pd.DataFrame(satirlar).to_csv("depo_karsilastirma.csv", index=False)
    print("\nAyrıntı: depo_karsilastirma.csv")


if __name__ == "__main__":
    main()
