"""CLAUDE.md Bölüm 8 madde 6: CFTR'ye MASTER takviyesi gerçek mi, sızıntı mı?

Geçmiş iddia: CFTR (n=111) tek başına öğrenemiyor; MASTER satırları eklenince
F1 0.60 -> 0.80. Şüphe: CFTR ID'lerinin 77'si MASTER'da da var. Eğer doğrulama
katındaki bir varyantın ID'si MASTER üzerinden eğitime sızıyorsa kazanç sahtedir.

Üç protokol karşılaştırılıyor:
  A) takviye yok                        -- referans
  B) takviye var, ID FİLTRESİZ          -- sızıntılı (eski şüpheli sonuç)
  C) takviye var, doğrulama ID'leri MASTER'dan ÇIKARILMIŞ -- temiz

B ile C arasındaki fark = sızıntının şişirdiği miktar.
C ile A arasındaki fark = takviyenin GERÇEK katkısı.
"""
from __future__ import annotations
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

import deney
import kansergen_core as core
from teshis_iyimserlik import ic_ice_f1

warnings.filterwarnings("ignore")

import sys
PANEL = sys.argv[1] if len(sys.argv)>1 else "CFTR"
SEEDS = (0, 1, 2)


def oof_takviyeli(X, y, ids, XM, yM, idM, mod: str, hp: dict | None = None) -> np.ndarray:
    """mod: 'yok' | 'kirli' | 'temiz'   hp: reçetedeki panel hiperparametreleri"""
    from joblib import Parallel, delayed

    X = X.astype("float64")
    XM = XM.astype("float64")
    isler = []
    for seed in SEEDS:
        skf = StratifiedKFold(5, shuffle=True, random_state=seed)
        for tr, va in skf.split(X, y):
            isler.append((seed, tr, va))

    def bir(seed, tr, va):
        Xt, yt = X.iloc[tr], y[tr]
        if mod != "yok":
            if mod == "temiz":
                tut = ~np.isin(idM, ids[va])       # sızıntı kalkanı
            else:
                tut = np.ones(len(idM), bool)      # kalkan YOK
            Xt = pd.concat([Xt, XM[tut]], ignore_index=True)
            yt = np.concatenate([yt, yM[tut]])
        m = deney.make_model("lgb", seed, int((yt == 1).sum()), int((yt == 0).sum()), False,
                             (hp or {}).get("lgb"))
        m.fit(Xt, yt)
        return va, m.predict_proba(X.iloc[va])[:, 1]

    ciktilar = Parallel(n_jobs=deney.OUTER_JOBS)(delayed(bir)(s, tr, va) for s, tr, va in isler)
    acc = np.zeros(len(y))
    for va, p in ciktilar:
        acc[va] += p
    return acc / len(SEEDS)


if __name__ == "__main__":
    frames = deney.load_all()
    schema = core.build_schema(frames)

    df = frames[PANEL]
    y = df[core.LABEL_COL].to_numpy(int)
    ids = df[core.ID_COL].to_numpy()
    X = deney.panel_matris(df, schema)

    dm = frames["MASTER"]
    XM = deney.panel_matris(dm, schema)
    yM = dm[core.LABEL_COL].to_numpy(int)
    idM = dm[core.ID_COL].to_numpy()

    ortak = int(np.isin(ids, idM).sum())
    print(f"CFTR n={len(y)}, MASTER n={len(yM)}, ortak Variant_ID={ortak}\n")

    w = core.fp_weight(y, PANEL)
    print(f"{'protokol':34}{'raporlanan':>11}{'dürüst':>9}{'AUC':>8}")
    print("-" * 62)
    sonuc = {}
    for mod, ad in [("yok", "A) takviye yok"),
                    ("kirli", "B) takviye, ID filtresiz (sızıntılı)"),
                    ("temiz", "C) takviye, ID-temiz")]:
        p = oof_takviyeli(X, y, ids, XM, yM, idM, mod)
        _, f1, _ = core.pick_threshold(y, p, w)
        durust, sd = ic_ice_f1(y, p, PANEL)
        from sklearn.metrics import roc_auc_score
        auc = roc_auc_score(y, p)
        sonuc[mod] = (f1, durust, auc)
        print(f"{ad:34}{f1:11.3f}{durust:9.3f}{auc:8.3f}")

    print()
    print(f"Sızıntının şişirdiği (B-C): {sonuc['kirli'][1]-sonuc['temiz'][1]:+.3f} (dürüst F1)")
    print(f"Takviyenin GERÇEK katkısı (C-A): {sonuc['temiz'][1]-sonuc['yok'][1]:+.3f}")
