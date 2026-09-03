"""CLAUDE.md Bölüm 8 madde 2: AL_ bloğu özetleme ölçümü.

Üç soru:
  1. Özet özellikleri EKLEMEK (334 ham kolon dururken) yardım eder mi?
  2. 334 ham kolonu özetle DEĞİŞTİRMEK ne kaybettirir? (sadeleştirme bedeli)
  3. PAH'ta -- AL_ bloğunun tek başına zayıf olduğu panel -- kazanç var mı?
"""
import json
import time

import deney
import kansergen_core as core

VARYANTLAR = {
    "temel (ham)":        {},
    "+AL özet":           {"al": True},
    "AL özet YERİNE ham": {"al_yerine": True},
    "+AL +AA":            {"al": True, "aa": True},
}

if __name__ == "__main__":
    frames = deney.load_all()
    schema = core.build_schema(frames)
    sonuclar = {}
    for ad, v in VARYANTLAR.items():
        t0 = time.time()
        sonuclar[ad] = deney.calistir(v, frames, schema)
        ozet = "  ".join(f"{p}={sonuclar[ad][p]['f1']:.3f}" for p in deney.PANELS)
        print(f"[{time.time()-t0:6.1f}s] {ad:22} {ozet}", flush=True)
    print()
    print(deney.tablo(sonuclar, "AL_ özetleme — tahmini test F1"))
    print()
    for ad, r in sonuclar.items():
        print(f"\n  {ad}")
        for p in deney.PANELS:
            m = r[p]
            print(f"    {p:8} F1={m['f1']:.3f}  GA={m['ci'][0]:.3f}-{m['ci'][1]:.3f}  "
                  f"AUC={m['auc']:.3f}  eşik={m['thr']:.2f}  n={m['nfeat']}")
    with open("sonuc_al.json", "w") as f:
        json.dump({k: {p: {kk: (list(vv) if isinstance(vv, tuple) else vv)
                           for kk, vv in m.items()}
                       for p, m in r.items()} for k, r in sonuclar.items()}, f, indent=2)
