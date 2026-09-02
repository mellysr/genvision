# -*- coding: utf-8 -*-
"""NULL KONTROL (tohum) — hiçbir şey değiştirmeden, yalnız TOHUM değiştirerek
ölçülen "kazanç" ne kadar?

    python3 null_tohum.py --panel MASTER

NEDEN: Optuna, MASTER'da +0.0066 ve KANSER'de +0.0355 kazanç raporladı ve kabul
kuralını geçti. Ama CFTR'de bilgisiz kolonların +0.15'e varan sahte kazanç
ürettiği ölçüldü (null_kontrol.py). Aynı sorgu hiperparametre değişiklikleri için
de geçerli: model tohumu değiştiğinde tek başına ne kadar "kazanç" görünüyor?

Bu, hiperparametre kabulleri için doğru GÜRÜLTÜ TABANIdır. Gerçek bir kazanç bu
dağılımı aşmalıdır; aşmıyorsa reçete değiştirilmez.
"""
from __future__ import annotations
import argparse, json, sys, os

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import deney
import kansergen_core as core
from recete import RECETE
from optuna_arama import durust_dagilim
from deney_faz1 import matris


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default="MASTER")
    ap.add_argument("--tekrar", type=int, default=4)
    a = ap.parse_args()

    frames = deney.load_all()
    schema = core.build_schema(frames)
    panel, r = a.panel, RECETE[a.panel]
    df = frames[panel]
    y = df[core.LABEL_COL].to_numpy(int)
    X = matris(df, schema, panel, "taban")

    pb = deney.oof_proba(X, y, r["kinds"], seeds=(0, 1, 2))
    tb = durust_dagilim(y, pb, panel, 20)
    print(f"{panel} taban (tohum 0,1,2): dürüst F1={tb.mean():.4f} (±{tb.std():.3f})\n")

    esik = max(0.005, 0.10 * float(tb.std()))
    print(f"{'tohum kümesi':22}{'F1':>9}{'fark':>9}{'kazanma':>9}  kural ne der?  (eşik {esik:.4f})")
    print("-" * 78)
    kayit = []
    for i in range(a.tekrar):
        tohumlar = tuple(10 + 3 * i + k for k in range(3))
        p = deney.oof_proba(X, y, r["kinds"], seeds=tohumlar)
        t = durust_dagilim(y, p, panel, 20)
        d = t - tb
        kz = float((d > 0).mean())
        kural = "KABUL (!)" if (d.mean() > esik and kz >= 0.60) else "reddeder"
        print(f"{str(tohumlar):22}{t.mean():9.4f}{d.mean():+9.4f}{100*kz:8.0f}%  {kural}")
        kayit.append({"tohumlar": tohumlar, "fark": float(d.mean()), "kazanma": kz})

    f = np.array([k["fark"] for k in kayit])
    print("-" * 78)
    print(f"TOHUM GÜRÜLTÜ TABANI: {f.min():+.4f} … {f.max():+.4f}  "
          f"(ort {f.mean():+.4f}, |maks| {np.abs(f).max():.4f})")
    print(f"Kabul kuralını geçen bilgisiz varyant: "
          f"{sum(1 for k in kayit if k['fark'] > esik and k['kazanma'] >= 0.60)}/{len(kayit)}")
    json.dump({"panel": panel, "taban_f1": float(tb.mean()), "taban_sd": float(tb.std()),
               "kayit": kayit}, open(f"null_tohum_{panel}.json", "w"), indent=2)


if __name__ == "__main__":
    main()
