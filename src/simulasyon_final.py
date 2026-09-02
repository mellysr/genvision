"""Final günü simülasyonu — üretim eşiği + sigorta mantığı dahil.

Neden gerekli: smoke test (test_smoke/) eğitim satırlarını yeniden kullanır,
modeller o satırları görmüştür; oradaki pozitif oranı final gününü temsil etmez.
Dürüst tahmin OOF olasılıklarından gelir: model o satırları eğitimde görmemiştir.

Yapılan: artefakt/oof_<PANEL>.csv içindeki OOF olasılıkları şartnamedeki test
kompozisyonuna (TEST_COMP) yeniden örneklenir, ARTEFAKTTAKİ sabit eşik uygulanır,
predict2.py'daki 'auto' sigorta mantığı aynen çalıştırılır ve gerçek F1 ölçülür.

Bu, "final günü ne alırız" sorusunun elimizdeki en dürüst cevabıdır.
"""
from __future__ import annotations
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

import kansergen_core as core
from predict2 import GUARD_HI, GUARD_LO

N_SIM = 500


def simule_panel(y, p, cfg, panel, strateji="auto", n_sim=N_SIM, seed=0):
    rng = np.random.default_rng(seed)
    n_pat, n_ben = core.TEST_COMP[panel]
    ip, ib = np.where(y == 1)[0], np.where(y == 0)[0]
    thr = cfg["threshold"]
    exp_pos = cfg.get("expected_pos_rate", cfg["rate_target"])
    exp_rate = cfg["rate_target"]

    f1s, sigorta, oranlar = [], 0, []
    for _ in range(n_sim):
        idx = np.concatenate([rng.choice(ip, n_pat, True), rng.choice(ib, n_ben, True)])
        yv, pv = y[idx], p[idx]
        yh = (pv >= thr).astype(int)
        rate_fixed = float(yh.mean())
        if strateji == "rate" or (
            strateji == "auto"
            and (rate_fixed > GUARD_HI * exp_pos or rate_fixed < GUARD_LO * exp_pos)
        ):
            k = max(1, int(round(exp_rate * len(pv))))
            cut = np.sort(pv)[::-1][k - 1]
            yh = (pv >= cut).astype(int)
            sigorta += 1
        f1s.append(f1_score(yv, yh, pos_label=1, zero_division=0))
        oranlar.append(rate_fixed)
    return np.array(f1s), sigorta / n_sim, float(np.mean(oranlar))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--art", default="./artefakt")
    ap.add_argument("--kayma", type=float, default=0.0,
                    help="olasılıklara eklenecek logit kayması (kalibrasyon stres testi)")
    ap.add_argument("--strateji", default="auto", choices=["auto", "fixed", "rate"])
    ap.add_argument("--karsilastir", action="store_true",
                    help="üç stratejiyi kayma taramasıyla karşılaştır")
    args = ap.parse_args()

    RC = core.load_json(f"{args.art}/recete.json")

    if args.karsilastir:
        kaymalar = [-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5]
        print(f"{'kayma':>7}" + "".join(f"{s:>10}" for s in ["fixed", "auto", "rate"]))
        print("-" * 37)
        for k in kaymalar:
            satir = f"{k:>+7.1f}"
            for st in ["fixed", "auto", "rate"]:
                skor = []
                for panel in core.PANELS:
                    d = pd.read_csv(f"{args.art}/oof_{panel}.csv")
                    y, p = d["y"].to_numpy(int), d["p_oof"].to_numpy(float)
                    if k:
                        c = np.clip(p, 1e-6, 1 - 1e-6)
                        p = 1 / (1 + np.exp(-(np.log(c / (1 - c)) + k)))
                    f1s, _, _ = simule_panel(y, p, RC[panel], panel, strateji=st)
                    skor.append(f1s.mean())
                satir += f"{np.mean(skor):>10.3f}"
            print(satir, flush=True)
        return
    print(f"{'panel':8}{'F1 ort':>9}{'F1 medyan':>11}{'%5':>8}{'%95':>8}"
          f"{'sigorta':>10}{'poz oran':>10}")
    print("-" * 64)
    ort = []
    for panel in core.PANELS:
        d = pd.read_csv(f"{args.art}/oof_{panel}.csv")
        y, p = d["y"].to_numpy(int), d["p_oof"].to_numpy(float)
        if args.kayma:
            lg = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
            p = 1 / (1 + np.exp(-(lg + args.kayma)))
        f1s, sig, poz = simule_panel(y, p, RC[panel], panel, strateji=args.strateji)
        ort.append(f1s.mean())
        print(f"{panel:8}{f1s.mean():9.3f}{np.median(f1s):11.3f}"
              f"{np.percentile(f1s,5):8.3f}{np.percentile(f1s,95):8.3f}"
              f"{sig:9.0%}{poz:10.1%}")
    print("-" * 64)
    print(f"{'ORTALAMA':8}{np.mean(ort):9.3f}"
          + (f"   (logit kayması {args.kayma:+.1f})" if args.kayma else ""))


if __name__ == "__main__":
    main()
