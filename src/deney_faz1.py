# -*- coding: utf-8 -*-
"""FAZ 1 — veri modelleme deneyleri, eşleştirilmiş dürüst protokolle.

    python3 deney_faz1.py                 # dört panel, tüm varyantlar
    python3 deney_faz1.py --panel CFTR

Ölçülen dört fikir (plan Faz 1):
  1. kopya_cat   : birebir aynı CAT kolonlarını düşür.
                   ÖLÇÜLDÜ: CAT_3=CAT_4=CAT_5 (KANSER/PAH/CFTR), CAT_3=CAT_5
                   (MASTER). Komite SC-II'de "CAT_3 ve CAT_4 aynı, birini
                   kullanın" dedi. Kopyalar ağaca aynı bölmeyi 2-3 kez sunuyor.
  2. sessiz      : AA_1==AA_2 (sessiz/sinonim değişim) göstergesini TEK BAŞINA
                   ekle. AA bloğunun tamamı PAH/CFTR'de zarar veriyordu; tek
                   gösterge vermeyebilir. ÖLÇÜLDÜ: bu satırların etiket dağılımı
                   farklı (MASTER %60 patojenik, diğerleri %75).
  3. sabit_at    : sabit (tek değerli) kolonları düş. PAH'ta 91, CFTR'de 70 var;
                   reçetede yalnız MASTER/KANSER'de açık.
  4. ek_etkilesim: EK_ zaman ölçekleri arası çelişki özellikleri (ek_ozellik.py).

KARAR KURALI (optuna_arama.py ile aynı, önceden kayıtlı):
  kazanç, EŞLEŞTİRİLMİŞ iç içe protokolde ortalama farkın eşiği aşması
  (> max(0.005, 0.10·sd)) VE katların >= %60'ında kazanması. Aksi hâlde fikir
  reddedilir; "ortalama biraz yüksek çıktı" yeterli değildir.
"""
from __future__ import annotations
import argparse, json, sys, os, time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import deney
import kansergen_core as core
from recete import RECETE
from aa_ozellik import aa_features
from ek_ozellik import ek_features
from optuna_arama import durust_dagilim


def kopya_cat_kolonlari(df: pd.DataFrame) -> list[str]:
    """Birebir aynı CAT kolonlarından ilki dışındakileri döndürür."""
    kol = [c for c in df.columns if c.startswith("CAT_")]
    at, tutulan = [], []
    for c in kol:
        s = df[c].astype(str)
        if any((s == df[t].astype(str)).all() for t in tutulan):
            at.append(c)
        else:
            tutulan.append(c)
    return at


def matris(df: pd.DataFrame, schema: dict, panel: str, varyant: str) -> pd.DataFrame:
    r = RECETE[panel]
    X = deney.panel_matris(df, schema, aa=r["aa"],
                           sabit_at=(True if varyant == "sabit_at" else r["sabit_at"]))
    if varyant == "kopya_cat":
        at = kopya_cat_kolonlari(df)
        X = X[[c for c in X.columns if c not in at]]
    elif varyant == "sessiz" and not r["aa"]:
        aa = aa_features(df)[["AAX_sessiz", "AAX_stop"]]
        X = pd.concat([X, aa], axis=1)
    elif varyant == "ek_etkilesim":
        X = pd.concat([X, ek_features(df)], axis=1)
    return X


def oof(X, y, panel, frames, schema):
    """train2.py ile AYNI yol: CFTR'de ID-temiz takviye, diğerlerinde düz OOF."""
    r = RECETE[panel]
    if r.get("takviye"):
        from deney_cftr import oof_takviyeli
        dm = frames["MASTER"]
        XM = deney.panel_matris(dm, schema, aa=r["aa"], sabit_at=False)
        XM = XM.reindex(columns=X.columns)
        return oof_takviyeli(X, y, frames[panel][core.ID_COL].to_numpy(), XM,
                             dm[core.LABEL_COL].to_numpy(int),
                             dm[core.ID_COL].to_numpy(), "temiz")
    return deney.oof_proba(X, y, r["kinds"])


VARYANTLAR = ["kopya_cat", "sessiz", "sabit_at", "ek_etkilesim"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default="hepsi")
    ap.add_argument("--cikti", default="faz1_sonuc.json")
    a = ap.parse_args()

    frames = deney.load_all()
    schema = core.build_schema(frames)
    paneller = core.PANELS if a.panel == "hepsi" else [a.panel]
    sonuc = []

    for panel in paneller:
        df, r = frames[panel], RECETE[panel]
        y = df[core.LABEL_COL].to_numpy(int)
        print(f"\n{'='*78}\n{panel} (n={len(y)}, reçete={'+'.join(r['kinds'])}"
              f"{', +AA' if r['aa'] else ''}{', sabit_at' if r['sabit_at'] else ''}"
              f"{', takviye' if r.get('takviye') else ''})\n{'='*78}")

        t0 = time.perf_counter()
        Xb = matris(df, schema, panel, "taban")
        pb = oof(Xb, y, panel, frames, schema)
        tb = durust_dagilim(y, pb, panel, 20)
        print(f"  {'taban':16s} özellik={Xb.shape[1]:4d}  dürüst F1={tb.mean():.4f} "
              f"(±{tb.std():.3f})   [{time.perf_counter()-t0:.0f} sn]")

        for v in VARYANTLAR:
            if v == "sessiz" and r["aa"]:
                print(f"  {v:16s} atlandı (AA bloğu zaten açık)"); continue
            if v == "sabit_at" and r["sabit_at"]:
                print(f"  {v:16s} atlandı (zaten açık)"); continue
            t0 = time.perf_counter()
            X = matris(df, schema, panel, v)
            if X.shape[1] == Xb.shape[1] and list(X.columns) == list(Xb.columns):
                print(f"  {v:16s} atlandı (matris değişmedi)"); continue
            p = oof(X, y, panel, frames, schema)
            t = durust_dagilim(y, p, panel, 20)
            d = t - tb
            kazanma = float((d > 0).mean())
            esik = max(0.005, 0.10 * float(tb.std()))
            kabul = (float(d.mean()) > esik) and (kazanma >= 0.60)
            print(f"  {v:16s} özellik={X.shape[1]:4d}  dürüst F1={t.mean():.4f} "
                  f"(±{t.std():.3f})  fark={d.mean():+.4f}  kazanma=%{100*kazanma:.0f}"
                  f"  -> {'KABUL' if kabul else 'kabul edilmedi'}"
                  f"   [{time.perf_counter()-t0:.0f} sn]")
            sonuc.append({"panel": panel, "varyant": v,
                          "taban_f1": float(tb.mean()), "varyant_f1": float(t.mean()),
                          "fark": float(d.mean()), "kazanma": kazanma,
                          "esik": esik, "kabul": bool(kabul),
                          "n_ozellik_taban": int(Xb.shape[1]), "n_ozellik": int(X.shape[1])})

    with open(a.cikti, "w", encoding="utf-8") as f:
        json.dump(sonuc, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*78}\nÖZET\n{'='*78}")
    print(f"{'panel':8}{'varyant':16}{'taban':>9}{'varyant':>9}{'fark':>9}{'kazanma':>9}  karar")
    for s in sonuc:
        print(f"{s['panel']:8}{s['varyant']:16}{s['taban_f1']:9.4f}{s['varyant_f1']:9.4f}"
              f"{s['fark']:+9.4f}{100*s['kazanma']:8.0f}%  "
              f"{'KABUL' if s['kabul'] else 'kabul edilmedi'}")
    kabul = [s for s in sonuc if s["kabul"]]
    print(f"\nKabul edilen {len(kabul)} fikir:", 
          ", ".join(f"{s['panel']}/{s['varyant']} ({s['fark']:+.4f})" for s in kabul) or "yok")


if __name__ == "__main__":
    main()
