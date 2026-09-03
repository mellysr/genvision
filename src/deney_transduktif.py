# -*- coding: utf-8 -*-
"""TRANSDÜKTİF ÖĞRENME — final günü etiketsiz test setini kullanmak işe yarar mı?

    python3 deney_transduktif.py --panel hepsi

FİKİR: Final günü test CSV'si elimize ETİKETSİZ ama ÖZELLİKLERİYLE geliyor.
Şu an onu yalnızca tahmin girdisi olarak kullanıyoruz. Oysa:
  1. Test setinin özellik dağılımı eğitimden farklı (benign-baskın). Modelin o
     dağılımı görmesi kalibrasyonu düzeltebilir.
  2. Yüksek güvenli tahminler sözde-etiket (pseudo-label) olarak eğitime
     eklenirse model test dağılımına uyarlanır.
Komite dış/sentetik veriyi serbest bıraktı; bu, verilen veriden fazlasını bile
gerektirmiyor.

DÜRÜST ÖLÇÜM KURGUSU (sızıntısız):
  - Panel %70/%30 tabakalı bölünür. %30'un ETİKETLERİ HİÇ KULLANILMAZ.
  - %30, şartnamedeki test kompozisyonuna yeniden örneklenir (benign-baskın).
  - Model %70'te eğitilir, sözde-etiketleme kilitli kısmın ÖZELLİKLERİYLE yapılır.
  - Skor, kilitli kısmın gizli etiketleriyle hesaplanır.
Yani final gününün birebir provası: etiket görülmeden uyarlama, sonra ölçüm.

DENENEN İKİ YOL:
  pseudo : en güvenli %q tahmin sözde-etiket olarak eğitime eklenir, model
           yeniden eğitilir.
  kendi  : yalnızca kendine güven eşiği (self-training) yok; test dağılımının
           kendisi eğitime eklenmez -> taban çizgisi.
"""
from __future__ import annotations
import argparse, json, os, sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import deney
import kansergen_core as core
from recete import RECETE
from deney_faz1 import matris

N_BOLUNME = 5
GUVEN_ORANI = 0.20      # her uçtan en güvenli %20


def tek_bolunme(X, y, panel, tohum, kompozisyon=True):
    """(taban AUC, pseudo AUC, taban F1, pseudo F1) — kilitli kısımda ölçülür."""
    r = RECETE[panel]
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=tohum)
    tr, te = next(sss.split(X, y))
    Xtr, ytr = X.iloc[tr], y[tr]
    Xte, yte = X.iloc[te], y[te]

    if kompozisyon:
        # kilitli kısmı şartname kompozisyonuna örnekle (benign-baskın)
        rng = np.random.default_rng(tohum)
        n_pat, n_ben = core.TEST_COMP[panel]
        oran = n_pat / (n_pat + n_ben)
        ip = np.where(yte == 1)[0]; ib = np.where(yte == 0)[0]
        n = min(len(ib) / (1 - oran), len(ip) / oran)
        k_pat, k_ben = int(round(oran * n)), int(round((1 - oran) * n))
        idx = np.concatenate([rng.choice(ip, k_pat, False), rng.choice(ib, k_ben, False)])
        Xte, yte = Xte.iloc[idx], yte[idx]

    kinds, hp = r["kinds"], r.get("hp")

    def egit_tahmin(Xa, ya, Xb):
        ps = []
        for k in kinds:
            for s in deney.SEEDS:
                ps.append(deney._fit_predict(k, s, Xa.astype("float64"), ya,
                                             Xb.astype("float64"), False, (hp or {}).get(k)))
        return np.mean(ps, axis=0)

    p_taban = egit_tahmin(Xtr, ytr, Xte)

    # --- sözde-etiketleme: kilitli kısmın ETİKETİ GÖRÜLMEDEN ---
    k = max(2, int(round(GUVEN_ORANI * len(p_taban))))
    sira = np.argsort(p_taban)
    dusuk, yuksek = sira[:k], sira[-k:]
    X_sozde = pd.concat([Xte.iloc[yuksek], Xte.iloc[dusuk]], axis=0)
    y_sozde = np.concatenate([np.ones(len(yuksek), int), np.zeros(len(dusuk), int)])
    Xa = pd.concat([Xtr, X_sozde], ignore_index=True)
    ya = np.concatenate([ytr, y_sozde])
    p_pseudo = egit_tahmin(Xa, ya, Xte)

    w = core.fp_weight(ytr, panel)
    thr_t, _, _ = core.pick_threshold(ytr, egit_tahmin(Xtr, ytr, Xtr), w)  # kaba eşik
    from sklearn.metrics import f1_score
    f1_t = f1_score(yte, (p_taban >= thr_t).astype(int), zero_division=0)
    f1_p = f1_score(yte, (p_pseudo >= thr_t).astype(int), zero_division=0)
    return (float(roc_auc_score(yte, p_taban)), float(roc_auc_score(yte, p_pseudo)),
            f1_t, f1_p, int(len(yte)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default="hepsi")
    ap.add_argument("--cikti", default="transduktif_sonuc.json")
    ap.add_argument("--bolunme", type=int, default=N_BOLUNME,
                    help="kaç farklı %70/%30 bölünmesi (küçük panellerde artırın)")
    a = ap.parse_args()
    frames = deney.load_all()
    schema = core.build_schema(frames)
    paneller = core.PANELS if a.panel == "hepsi" else [a.panel]

    sonuc = []
    print(f"{'panel':8}{'n_kilitli':>10}{'AUC taban':>11}{'AUC pseudo':>12}{'fark':>9}"
          f"{'F1 taban':>10}{'F1 pseudo':>11}{'fark':>9}")
    print("-" * 82)
    for panel in paneller:
        df = frames[panel]
        y = df[core.LABEL_COL].to_numpy(int)
        X = matris(df, schema, panel, "taban")
        kayit = [tek_bolunme(X, y, panel, t) for t in range(a.bolunme)]
        at, ap_, ft, fp, n = (np.array([k[i] for k in kayit]) for i in range(5))
        print(f"{panel:8}{int(n.mean()):10d}{at.mean():11.4f}{ap_.mean():12.4f}"
              f"{(ap_-at).mean():+9.4f}{ft.mean():10.4f}{fp.mean():11.4f}{(fp-ft).mean():+9.4f}"
              f"   [AUC kazanma %{100*(ap_>at).mean():.0f}, F1 kazanma %{100*(fp>ft).mean():.0f}, "
              f"{a.bolunme} bölünme]")
        sonuc.append(dict(panel=panel, auc_taban=float(at.mean()), auc_pseudo=float(ap_.mean()),
                          auc_fark=float((ap_-at).mean()), auc_kazanma=float((ap_>at).mean()),
                          f1_taban=float(ft.mean()), f1_pseudo=float(fp.mean()),
                          f1_fark=float((fp-ft).mean()), n_kilitli=int(n.mean())))
    json.dump(sonuc, open(a.cikti, "w"), indent=2, ensure_ascii=False)
    print("-" * 82)
    print(f"{'ORTALAMA':8}{'':10}{np.mean([s['auc_taban'] for s in sonuc]):11.4f}"
          f"{np.mean([s['auc_pseudo'] for s in sonuc]):12.4f}"
          f"{np.mean([s['auc_fark'] for s in sonuc]):+9.4f}"
          f"{np.mean([s['f1_taban'] for s in sonuc]):10.4f}"
          f"{np.mean([s['f1_pseudo'] for s in sonuc]):11.4f}"
          f"{np.mean([s['f1_fark'] for s in sonuc]):+9.4f}")


if __name__ == "__main__":
    main()
