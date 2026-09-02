# -*- coding: utf-8 -*-
"""AUC HEDEFLİ İYİLEŞTİRME DENEYLERİ — sıralamayı yükselt, eşik F1'e çevirsin.

    python3 deney_auc.py --panel hepsi

NEDEN AUC: dürüst F1'in tohum gürültüsü büyük (CFTR ±0.17); küçük ama gerçek bir
model iyileştirmesi o gürültüde kaybolur. AUC eşikten bağımsız ve gürültüsü
düşük (auc_gurultu.py ile ölçüldü). Eşik makinemiz sıralamayı zaten F1'e
çeviriyor — CFTR'de AUC 0.868 -> 0.935 iyileşmesi F1'i 0.643 -> 0.718 yapmıştı.
Yani AUC'yi yükseltmek, F1'i yükseltmenin ÖLÇÜLEBİLİR yoludur.

DENENEN FİKİRLER (hiçbiri daha önce ölçülmedi, ikisi hariç):
  takviye      : MASTER satırlarıyla ID-temiz takviye. CFTR'de açık; KANSER'de
                 HİÇ denenmedi (246 ortak varyant var), PAH'ta F1 ile denenip
                 elenmişti — AUC ile yeniden bakılıyor.
  tohum9       : 3 yerine 9 tohum. Saf varyans azaltma; teorik olarak beklenen
                 başarımı düşürmez, sadece oynaklığı azaltır.
  sira_ort     : ensemble'da olasılık ortalaması yerine SIRA (rank) ortalaması.
                 Farklı ailelerin olasılık ölçekleri farklı; sıra ortalaması
                 ölçek farkından etkilenmez.
  ozellik_secim: kat İÇİNDE önem sıralamasına göre ilk k özellik (sızıntısız).
                 KANSER'de 388 satıra 301 özellik düşüyor.

KARAR: eşleştirilmiş bootstrap (aynı örneklem indeksleri iki modelde de) ile
AUC farkı; kazanç, tohum değişiminin ürettiği AUC aralığını (auc_gurultu.json)
aşmalı.
"""
from __future__ import annotations
import argparse, json, os, sys, time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import deney
import kansergen_core as core
from recete import RECETE
from deney_faz1 import matris
from teshis_iyimserlik import ic_ice_f1

BOOT = 300


def esleşmis_auc(y, pa, pb, tohum=0):
    """Aynı bootstrap örneklemlerinde iki modelin AUC farkı."""
    rng = np.random.default_rng(tohum)
    n = len(y)
    fark, a_all, b_all = [], [], []
    for _ in range(BOOT):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:
            continue
        a = roc_auc_score(y[idx], pa[idx]); b = roc_auc_score(y[idx], pb[idx])
        a_all.append(a); b_all.append(b); fark.append(b - a)
    return np.array(fark), float(np.mean(a_all)), float(np.mean(b_all))


def _sira(p):
    return pd.Series(p).rank(pct=True).to_numpy()


def oof_varyant(X, y, panel, frames, schema, varyant):
    r = RECETE[panel]
    kinds, hp = r["kinds"], r.get("hp")
    ids = frames[panel][core.ID_COL].to_numpy()

    if varyant == "tohum9":
        return deney.oof_proba(X, y, kinds, seeds=tuple(range(9)), hp=hp)

    if varyant == "takviye":
        from deney_cftr import oof_takviyeli
        dm = frames["MASTER"]
        XM = deney.panel_matris(dm, schema, aa=r["aa"], sabit_at=False).reindex(columns=X.columns)
        return oof_takviyeli(X, y, ids, XM, dm[core.LABEL_COL].to_numpy(int),
                             dm[core.ID_COL].to_numpy(), "temiz", hp)

    if varyant == "sira_ort":
        from joblib import Parallel, delayed
        Xf = X.astype("float64")
        isler = []
        for seed in deney.SEEDS:
            skf = StratifiedKFold(deney.N_SPLITS, shuffle=True, random_state=seed)
            for tr, te in skf.split(Xf, y):
                isler.append((seed, tr, te))

        def _kat(seed, tr, te):
            ps = [deney._fit_predict(k, seed, Xf.iloc[tr], y[tr], Xf.iloc[te], False,
                                     (hp or {}).get(k)) for k in kinds]
            return te, np.mean([_sira(p) for p in ps], axis=0)   # SIRA ortalaması

        cikti = Parallel(n_jobs=deney.OUTER_JOBS, backend="loky")(
            delayed(_kat)(s, tr, te) for s, tr, te in isler)
        acc = np.zeros(len(y))
        for te, p in cikti:
            acc[te] += p
        return acc / len(deney.SEEDS)

    if varyant.startswith("ozellik"):
        k_ozellik = int(varyant.split("_")[-1])
        from joblib import Parallel, delayed
        from lightgbm import LGBMClassifier
        Xf = X.astype("float64")
        isler = []
        for seed in deney.SEEDS:
            skf = StratifiedKFold(deney.N_SPLITS, shuffle=True, random_state=seed)
            for tr, te in skf.split(Xf, y):
                isler.append((seed, tr, te))

        def _kat(seed, tr, te):
            # ÖNEM SIRALAMASI KAT İÇİNDE hesaplanır -> sızıntı yok
            sec = LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=31,
                                 random_state=seed, n_jobs=deney.INNER_JOBS, verbose=-1)
            sec.fit(Xf.iloc[tr], y[tr])
            onem = pd.Series(sec.feature_importances_, index=Xf.columns)
            tut = list(onem.sort_values(ascending=False).head(k_ozellik).index)
            ps = [deney._fit_predict(kk, seed, Xf.iloc[tr][tut], y[tr], Xf.iloc[te][tut],
                                     False, (hp or {}).get(kk)) for kk in kinds]
            return te, np.mean(ps, axis=0)

        cikti = Parallel(n_jobs=deney.OUTER_JOBS, backend="loky")(
            delayed(_kat)(s, tr, te) for s, tr, te in isler)
        acc = np.zeros(len(y))
        for te, p in cikti:
            acc[te] += p
        return acc / len(deney.SEEDS)

    raise ValueError(varyant)


VARYANTLAR = ["takviye", "tohum9", "sira_ort", "ozellik_150", "ozellik_50"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default="hepsi")
    ap.add_argument("--cikti", default="auc_deney_sonuc.json")
    a = ap.parse_args()

    frames = deney.load_all()
    schema = core.build_schema(frames)
    try:
        taban_gurultu = {p: v["auc_aralik"] for p, v in
                         json.load(open("auc_gurultu.json")).items()}
    except FileNotFoundError:
        taban_gurultu = {}

    paneller = core.PANELS if a.panel == "hepsi" else [a.panel]
    sonuc = []
    for panel in paneller:
        r = RECETE[panel]
        df = frames[panel]
        y = df[core.LABEL_COL].to_numpy(int)
        X = matris(df, schema, panel, "taban")
        gur = taban_gurultu.get(panel, 0.005)
        print(f"\n{'='*94}\n{panel} (n={len(y)}, özellik={X.shape[1]}, "
              f"reçete={'+'.join(r['kinds'])}) — AUC gürültü tabanı {gur:.4f}\n{'='*94}")

        t0 = time.perf_counter()
        pb = deney.oof_proba(X, y, r["kinds"], hp=r.get("hp")) if not r.get("takviye") \
            else oof_varyant(X, y, panel, frames, schema, "takviye")
        auc_b = float(roc_auc_score(y, pb))
        f1_b, _ = ic_ice_f1(y, pb, panel)
        print(f"  {'taban':14s} AUC={auc_b:.4f}  dürüst F1={f1_b:.4f}   "
              f"[{time.perf_counter()-t0:.0f} sn]")

        for v in VARYANTLAR:
            if v == "takviye" and (r.get("takviye") or panel == "MASTER"):
                print(f"  {v:14s} atlandı ({'zaten açık' if r.get('takviye') else 'kaynak panel'})")
                continue
            if v == "sira_ort" and len(r["kinds"]) == 1:
                print(f"  {v:14s} atlandı (tek model)"); continue
            t0 = time.perf_counter()
            try:
                p = oof_varyant(X, y, panel, frames, schema, v)
            except Exception as e:
                print(f"  {v:14s} HATA: {type(e).__name__}: {e}"); continue
            fark, _, auc_v = esleşmis_auc(y, pb, p)
            kazanma = float((fark > 0).mean())
            f1_v, _ = ic_ice_f1(y, p, panel)
            kabul = (fark.mean() > gur) and (kazanma >= 0.60)
            print(f"  {v:14s} AUC={auc_v:.4f} ({fark.mean():+.4f}, kazanma "
                  f"%{100*kazanma:.0f})  dürüst F1={f1_v:.4f} ({f1_v-f1_b:+.4f})  "
                  f"-> {'KABUL' if kabul else 'kabul edilmedi'}   [{time.perf_counter()-t0:.0f} sn]")
            sonuc.append(dict(panel=panel, varyant=v, auc_taban=auc_b, auc=auc_v,
                              auc_fark=float(fark.mean()), kazanma=kazanma,
                              f1_taban=f1_b, f1=f1_v, gurultu=gur, kabul=bool(kabul)))

    json.dump(sonuc, open(a.cikti, "w"), indent=2, ensure_ascii=False)
    print(f"\n{'='*94}\nÖZET\n{'='*94}")
    print(f"{'panel':8}{'varyant':14}{'AUC taban':>11}{'AUC yeni':>10}{'fark':>9}"
          f"{'kazanma':>9}{'F1 farkı':>10}  karar")
    for s in sonuc:
        print(f"{s['panel']:8}{s['varyant']:14}{s['auc_taban']:11.4f}{s['auc']:10.4f}"
              f"{s['auc_fark']:+9.4f}{100*s['kazanma']:8.0f}%{s['f1']-s['f1_taban']:+10.4f}  "
              f"{'KABUL' if s['kabul'] else 'kabul edilmedi'}")


if __name__ == "__main__":
    main()
