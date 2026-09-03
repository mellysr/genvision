"""Eşik seçim iyimserliği: raporlanan F1 ne kadarı gerçek, ne kadarı aşırı-uyum?

Sorun: tüm raporlarda eşik, F1'in RAPORLANDIĞI aynı OOF tahminleri üzerinde
seçiliyor. Eşik tek serbest parametre ama F1 ona çok duyarlıysa (PAH'ta 0.05
kayma 0.062 F1 götürüyor) bu ciddi bir iyimserlik yaratır.

Ölçüm: iç içe (nested) protokol. OOF tahminler K parçaya bölünür; her parça için
eşik DİĞER parçalarda seçilir, F1 o parçada ölçülür. Aradaki fark iyimserliktir.

Bu, final günü gerçekten görülecek F1'e en yakın tahmindir: eşik eğitim
verisinden seçilir, hiç görülmemiş veride uygulanır.
"""
from __future__ import annotations
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

import kansergen_core as core

K = 5
TEKRAR = 20


def ic_ice_f1(y: np.ndarray, p: np.ndarray, panel: str, tekrar: int = TEKRAR) -> tuple[float, float]:
    """Eşik dışarıda seçilip içeride uygulandığında beklenen test F1."""
    w = core.fp_weight(y, panel)
    skor = []
    for r in range(tekrar):
        skf = StratifiedKFold(K, shuffle=True, random_state=r)
        for ic, dis in skf.split(p.reshape(-1, 1), y):
            # eşik 'ic' (büyük parça) üzerinde seçilir
            thr, _, _ = core.pick_threshold(y[ic], p[ic], w)
            # 'dis' (görülmemiş parça) üzerinde uygulanır
            skor.append(core.projected_f1(y[dis], p[dis], thr, w))
    return float(np.mean(skor)), float(np.std(skor))


def rapor(onekler: list[str]):
    print(f"{'panel':8} {'kaynak':14} {'raporlanan':>11} {'iç içe (dürüst)':>16} "
          f"{'iyimserlik':>11} {'sapma':>8}")
    print("-" * 76)
    for panel in core.PANELS:
        for onek in onekler:
            try:
                d = pd.read_csv(f"{onek}_{panel}.csv")
            except FileNotFoundError:
                continue
            y, p = d["y"].to_numpy(int), d["p_oof"].to_numpy(float)
            w = core.fp_weight(y, panel)
            _, rapor_f1, _ = core.pick_threshold(y, p, w)
            ic, sd = ic_ice_f1(y, p, panel)
            print(f"{panel:8} {onek:14} {rapor_f1:11.3f} {ic:16.3f} "
                  f"{rapor_f1-ic:11.3f} {sd:8.3f}")
        print()


if __name__ == "__main__":
    rapor(sys.argv[1:] or ["oof_ham", "oof_aa"])
