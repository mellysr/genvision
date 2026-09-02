"""CLAUDE.md Bölüm 8 madde 1: AA_ -> Grantham/kimyasal türev özelliklerin ölçümü."""
import json
import time

import numpy as np

import deney
import kansergen_core as core

VARYANTLAR = {
    "temel (ham, lgb)":        {"aa": False},
    "+AA türevleri":           {"aa": True},
    "+AA +sabit_at":           {"aa": True, "sabit_at": True},
}

if __name__ == "__main__":
    frames = deney.load_all()
    schema = core.build_schema(frames)
    sonuclar = {}
    for ad, v in VARYANTLAR.items():
        t0 = time.time()
        sonuclar[ad] = deney.calistir(v, frames, schema)
        print(f"[{time.time()-t0:6.1f}s] {ad}", flush=True)
    print()
    print(deney.tablo(sonuclar, "Tahmini test F1 (OOF, test-priorüne kalibre eşik)"))
    print()
    print("Ayrıntı (F1 / %90 GA / AUC / eşik / özellik sayısı):")
    for ad, r in sonuclar.items():
        print(f"\n  {ad}")
        for p in deney.PANELS:
            m = r[p]
            print(f"    {p:8} F1={m['f1']:.3f}  GA={m['ci'][0]:.3f}-{m['ci'][1]:.3f}  "
                  f"AUC={m['auc']:.3f}  eşik={m['thr']:.2f}  n={m['nfeat']}")
    with open("sonuc_aa.json", "w") as f:
        json.dump({k: {p: {kk: (list(vv) if isinstance(vv, tuple) else vv)
                           for kk, vv in m.items()}
                       for p, m in r.items()} for k, r in sonuclar.items()}, f, indent=2)
