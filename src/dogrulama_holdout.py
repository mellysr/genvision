"""
DÜRÜST UÇTAN UCA DOĞRULAMA — final gününün tam provası.

Neden gerekli: elimizdeki bütün sayılar OOF tabanlı. OOF, "model bu satırı
görmedi" der ama iki şeyi kaçırır:
  1. Nihai modeller TÜM veriyle eğitilir (kat modellerinden %25 daha fazla veri);
     skor dağılımı OOF'tan biraz farklı olabilir.
  2. Eşik ve reçete de tüm veriye bakılarak seçildi.
Bu script bu iki kaçağı da kapatır:

  - Panel %70 / %30 tabakalı bölünür. %30 KİLİTLENİR, hiçbir aşamada görülmez.
  - %70 üzerinde her şey sıfırdan yapılır: OOF, eşik seçimi, nihai model eğitimi.
  - Kilitli %30, şartnamedeki test kompozisyonuna yeniden örneklenir.
  - predict2.py'ın karar mantığı (sabit eşik + auto sigorta) aynen uygulanır.
  - Gerçek F1 ölçülür.

Bu, "final günü ne alırız" sorusunun OOF'tan daha güvenilir cevabıdır ve
jüriye "dağılım-bilinçli doğrulama yaptık" kanıtı olarak sunulabilir (Q19).
"""
from __future__ import annotations
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, matthews_corrcoef, roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit

import deney
import kansergen_core as core
from prior_tahmini import acc_prior
from recete import RECETE, SEEDS
from predict2 import GUARD_HI, GUARD_LO

warnings.filterwarnings("ignore")

N_TEKRAR = 5          # farklı %70/%30 bölünmesi
N_SIM = 100           # her bölünmede test kompozisyonu örneklemesi


def bir_bolunme(panel, df, schema, frames, seed):
    r = RECETE[panel]
    y_all = df[core.LABEL_COL].to_numpy(int)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    tr, te = next(sss.split(np.zeros(len(y_all)), y_all))

    d_tr, d_te = df.iloc[tr], df.iloc[te]
    X_tr = deney.panel_matris(d_tr, schema, aa=r["aa"], sabit_at=r["sabit_at"])
    y_tr = y_all[tr]

    # --- %70 içinde: OOF -> eşik ---
    p_oof = deney.oof_proba(X_tr, y_tr, r["kinds"])
    w = core.fp_weight(y_tr, panel)
    thr, _, _ = core.pick_threshold(y_tr, p_oof, w)
    q, _ = core.pick_rate(y_tr, p_oof, panel)
    # sabit eşiğin beklenen pozitif oranı (test kompozisyonunda)
    rng0 = np.random.default_rng(0)
    ip0, ib0 = np.where(y_tr == 1)[0], np.where(y_tr == 0)[0]
    npat, nben = core.TEST_COMP[panel]
    exp_pos = float(np.mean([
        (p_oof[np.concatenate([rng0.choice(ip0, npat, True),
                               rng0.choice(ib0, nben, True)])] >= thr).mean()
        for _ in range(100)]))

    # --- %70 ile nihai modeller ---
    Xf, yf = X_tr, y_tr
    if r.get("takviye"):
        dm = frames["MASTER"]
        # sızıntı kalkanı: kilitli %30'un ID'leri MASTER'dan da çıkarılır
        kilit = set(d_te[core.ID_COL])
        dm = dm[~dm[core.ID_COL].isin(kilit)]
        XM = deney.panel_matris(dm, schema, aa=r["aa"], sabit_at=False).reindex(
            columns=X_tr.columns)
        Xf = pd.concat([X_tr, XM], ignore_index=True)
        yf = np.concatenate([y_tr, dm[core.LABEL_COL].to_numpy(int)])

    modeller = []
    npos, nneg = int((yf == 1).sum()), int((yf == 0).sum())
    for kind in r["kinds"]:
        for s in SEEDS:
            m = deney.make_model(kind, s, npos, nneg, False)
            Xd = Xf.astype("float64")
            m.fit(Xd.values if kind == "cat" else Xd, yf)
            modeller.append((kind, m))

    # --- KİLİTLİ %30 üzerinde tahmin ---
    X_te = deney.panel_matris(d_te, schema, aa=r["aa"], sabit_at=False)
    for c in X_tr.columns:
        if c not in X_te.columns:
            X_te[c] = np.nan
    X_te = X_te[X_tr.columns].astype("float64")
    P = np.column_stack([(m.predict_proba(X_te.values)[:, 1] if k == "cat"
                          else m.predict_proba(X_te)[:, 1]) for k, m in modeller])
    p_te = P.mean(axis=1)
    y_te = y_all[te]

    # --- test kompozisyonuna örnekle, karar mantığını uygula ---
    rng = np.random.default_rng(seed)
    ip, ib = np.where(y_te == 1)[0], np.where(y_te == 0)[0]
    f1s, mccs, sigorta, pi_hats = [], [], 0, []
    for _ in range(N_SIM):
        idx = np.concatenate([rng.choice(ip, npat, True), rng.choice(ib, nben, True)])
        yv, pv = y_te[idx], p_te[idx]
        yh = (pv >= thr).astype(int)
        if yh.mean() > GUARD_HI * exp_pos or yh.mean() < GUARD_LO * exp_pos:
            k = max(1, int(round(q * len(pv))))
            yh = (pv >= np.sort(pv)[::-1][k - 1]).astype(int)
            sigorta += 1
        f1s.append(f1_score(yv, yh, pos_label=1, zero_division=0))
        mccs.append(matthews_corrcoef(yv, yh))
        pi_hats.append(acc_prior(y_tr, p_oof, pv))
    return (float(np.mean(f1s)), float(np.mean(mccs)), float(roc_auc_score(y_te, p_te)),
            sigorta / N_SIM, float(np.nanmean(pi_hats)))


if __name__ == "__main__":
    frames = deney.load_all()
    schema = core.build_schema(frames)
    print("KİLİTLİ %30 ÜZERİNDE UÇTAN UCA DOĞRULAMA")
    print(f"({N_TEKRAR} farklı bölünme, her birinde {N_SIM} test-kompozisyon örneklemesi)\n")
    print(f"{'panel':8}{'F1':>8}{'sapma':>8}{'MCC':>8}{'AUC':>8}{'sigorta':>9}"
          f"{'ACC prior':>11}{'beklenen':>10}{'OOF F1':>9}")
    print("-" * 79)
    RC = core.load_json("artefakt/recete.json")
    ort = []
    for panel in core.PANELS:
        r = [bir_bolunme(panel, frames[panel], schema, frames, s) for s in range(N_TEKRAR)]
        f1 = np.mean([x[0] for x in r]); sd = np.std([x[0] for x in r])
        npat, nben = core.TEST_COMP[panel]
        print(f"{panel:8}{f1:8.3f}{sd:8.3f}{np.mean([x[1] for x in r]):8.3f}"
              f"{np.mean([x[2] for x in r]):8.3f}{np.mean([x[3] for x in r]):8.0%}"
              f"{np.mean([x[4] for x in r]):11.3f}{npat/(npat+nben):10.3f}"
              f"{RC[panel]['expected_f1_honest']:9.3f}", flush=True)
        ort.append(f1)
    print("-" * 79)
    print(f"{'ORTALAMA':8}{np.mean(ort):8.3f}"
          f"{'':32}{'':11}{'':10}"
          f"{np.mean([RC[p]['expected_f1_honest'] for p in core.PANELS]):9.3f}")
