# -*- coding: utf-8 -*-
"""NULL KONTROL — bilgisiz kolonlar ne kadar sahte "kazanç" üretiyor?

    python3 null_kontrol.py --panel CFTR

NEDEN: Faz 1 ölçümünde CFTR paneline `AAX_sessiz` + `AAX_stop` eklenince dürüst
F1 0.624 -> 0.779 (+0.154, katların %73'ünde kazanç) çıktı ve kabul kuralını
GEÇTİ. Ama bu iki kolon CFTR'de TAMAMEN SIFIR — sıfır bilgi taşıyorlar. Demek ki
kazanç bilgiden değil, kolon sayısının değişmesinin `colsample_bytree` özellik
örneklemesini kaydırmasından geliyor: farklı ağaçlar, n=111'de ±0.17 sapma.

Bu script o etkiyi ölçer: bilgisiz kolonlar ekleyip aynı protokolü koşar.
Çıkan dağılım, gerçek bir fikrin aşması gereken GÜRÜLTÜ TABANIDIR.
"""
from __future__ import annotations
import argparse, json, sys, os

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import deney
import kansergen_core as core
from recete import RECETE
from optuna_arama import durust_dagilim
from deney_faz1 import matris, oof


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default="CFTR")
    ap.add_argument("--tekrar", type=int, default=5, help="kaç farklı gürültü tohumu")
    a = ap.parse_args()

    frames = deney.load_all()
    schema = core.build_schema(frames)
    panel = a.panel
    df = frames[panel]
    y = df[core.LABEL_COL].to_numpy(int)

    Xb = matris(df, schema, panel, "taban")
    pb = oof(Xb, y, panel, frames, schema)
    tb = durust_dagilim(y, pb, panel, 20)
    print(f"{panel} taban: dürüst F1={tb.mean():.4f} (±{tb.std():.3f}), "
          f"özellik={Xb.shape[1]}\n")

    kayit = []
    print(f"{'null varyant':22}{'özellik':>8}{'F1':>9}{'fark':>9}{'kazanma':>9}  "
          f"kural ne der?")
    print("-" * 78)
    for n_ek, ad in ((2, "2 sabit kolon"), (20, "20 sabit kolon")):
        X = Xb.copy()
        for i in range(n_ek):
            X[f"NULL_sabit_{i}"] = 0.0
        p = oof(X, y, panel, frames, schema)
        t = durust_dagilim(y, p, panel, 20)
        d = t - tb
        kz = float((d > 0).mean())
        esik = max(0.005, 0.10 * float(tb.std()))
        kural = "KABUL (!)" if (d.mean() > esik and kz >= 0.60) else "reddeder"
        print(f"{ad:22}{X.shape[1]:8d}{t.mean():9.4f}{d.mean():+9.4f}{100*kz:8.0f}%  {kural}")
        kayit.append({"varyant": ad, "fark": float(d.mean()), "kazanma": kz})

    for tohum in range(a.tekrar):
        rng = np.random.default_rng(1000 + tohum)
        X = Xb.copy()
        for i in range(20):
            X[f"NULL_gurultu_{i}"] = rng.normal(size=len(X))
        p = oof(X, y, panel, frames, schema)
        t = durust_dagilim(y, p, panel, 20)
        d = t - tb
        kz = float((d > 0).mean())
        esik = max(0.005, 0.10 * float(tb.std()))
        kural = "KABUL (!)" if (d.mean() > esik and kz >= 0.60) else "reddeder"
        print(f"{'20 rastgele kolon #'+str(tohum):22}{X.shape[1]:8d}{t.mean():9.4f}"
              f"{d.mean():+9.4f}{100*kz:8.0f}%  {kural}")
        kayit.append({"varyant": f"20 rastgele #{tohum}", "fark": float(d.mean()),
                      "kazanma": kz})

    farklar = np.array([k["fark"] for k in kayit])
    print("-" * 78)
    print(f"GÜRÜLTÜ TABANI ({len(kayit)} bilgisiz varyant):")
    print(f"  fark aralığı  : {farklar.min():+.4f} … {farklar.max():+.4f}")
    print(f"  ortalama      : {farklar.mean():+.4f}   std: {farklar.std():.4f}")
    print(f"  %95 üst sınır : {np.percentile(farklar, 95):+.4f}")
    print(f"  kabul kuralını geçen bilgisiz varyant sayısı: "
          f"{sum(1 for k in kayit if k['fark'] > max(0.005, 0.10*tb.std()) and k['kazanma'] >= 0.60)}"
          f"/{len(kayit)}")
    json.dump({"panel": panel, "taban_f1": float(tb.mean()), "taban_sd": float(tb.std()),
               "kayit": kayit}, open(f"null_kontrol_{panel}.json", "w"), indent=2)


if __name__ == "__main__":
    main()
