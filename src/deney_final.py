"""CLAUDE.md Bölüm 8 madde 3-5: ensemble, panel-bazlı maske reçetesi, kalibrasyon.

Ek soru (ölçümden doğdu): PAH'ta AUC özellik ekledikçe yükseliyor (0.780->0.803)
ama F1 yükselmiyor. Darboğaz sıralama gücü değil, EŞİK seçimi olabilir. İzotonik
kalibrasyonun bunu düzeltip düzeltmediği ölçülüyor.
"""
import json
import time

import numpy as np

import deney
import kansergen_core as core

VARYANTLAR = {
    "lgb ham (referans)":   {"kinds": ("lgb",)},
    "lgb +AA +sabit":       {"kinds": ("lgb",), "aa": True, "sabit_at": True},
    "ENS ham":              {"kinds": ("lgb", "xgb", "cat")},
    "ENS +AA +sabit":       {"kinds": ("lgb", "xgb", "cat"), "aa": True, "sabit_at": True},
    "ENS +AA +sabit +maske": {"kinds": ("lgb", "xgb", "cat"), "aa": True,
                              "sabit_at": True, "maske": True},
}

if __name__ == "__main__":
    frames = deney.load_all()
    schema = core.build_schema(frames)
    sonuclar = {}
    for ad, v in VARYANTLAR.items():
        t0 = time.time()
        sonuclar[ad] = deney.calistir(v, frames, schema)
        ozet = "  ".join(f"{p}={sonuclar[ad][p]['f1']:.3f}" for p in deney.PANELS)
        print(f"[{time.time()-t0:6.1f}s] {ad:24} {ozet}", flush=True)
    print()
    print(deney.tablo(sonuclar, "Ensemble + maske — tahmini test F1"))
    print()
    for ad, r in sonuclar.items():
        print(f"\n  {ad}")
        for p in deney.PANELS:
            m = r[p]
            print(f"    {p:8} F1={m['f1']:.3f}  GA={m['ci'][0]:.3f}-{m['ci'][1]:.3f}  "
                  f"AUC={m['auc']:.3f}  eşik={m['thr']:.2f}  n={m['nfeat']}")

    # panel başına en iyi varyant
    print("\nPanel başına en iyi:")
    toplam = 0.0
    for p in deney.PANELS:
        en = max(sonuclar, key=lambda a: sonuclar[a][p]["f1"])
        f = sonuclar[en][p]["f1"]
        toplam += f
        print(f"  {p:8} {f:.3f}  <- {en}")
    print(f"  {'ORTALAMA':8} {toplam/len(deney.PANELS):.3f}")

    with open("sonuc_final.json", "w") as f:
        json.dump({k: {p: {kk: (list(vv) if isinstance(vv, tuple) else vv)
                           for kk, vv in m.items()}
                       for p, m in r.items()} for k, r in sonuclar.items()}, f, indent=2)
