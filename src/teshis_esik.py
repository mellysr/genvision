"""Eşik teşhisi: F1'in eşiğe duyarlılığı ve kalibrasyonun etkisi.

Neden yazıldı: özellik eklendikçe PAH'ta AUC yükseliyor (0.780 -> 0.803) ama
tahmini test F1 yükselmiyor. İki olasılık var:
  (a) sıralama iyileşiyor ama seçilen eşik optimumu ıskalıyor (kalibrasyon sorunu),
  (b) F1 eşiğe karşı zaten düz, iyileşme F1'e dönüşemiyor (tavan etkisi).
Bu script ikisini ayırt eder.

Kullanım:  python teshis_esik.py oof_ENS   (oof_ENS_<PANEL>.csv dosyalarını okur)
"""
from __future__ import annotations
import sys

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

import kansergen_core as core


def esik_egrisi(y, p, w, n=99):
    grid = np.linspace(0.01, 0.99, n)
    return grid, np.array([core.projected_f1(y, p, t, w) for t in grid])


def kalibre(y, p, yontem="isotonic", seed=0):
    """Kat-dışı kalibrasyon: kalibratör kendi tahmin ettiği satırda eğitilmez."""
    out = np.zeros_like(p, dtype=float)
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    for tr, te in skf.split(p.reshape(-1, 1), y):
        if yontem == "isotonic":
            m = IsotonicRegression(out_of_bounds="clip")
            m.fit(p[tr], y[tr])
            out[te] = m.predict(p[te])
        else:  # platt
            m = LogisticRegression(C=1e6, max_iter=1000)
            m.fit(p[tr].reshape(-1, 1), y[tr])
            out[te] = m.predict_proba(p[te].reshape(-1, 1))[:, 1]
    return out


def rapor(onek: str):
    print(f"{'panel':8} {'ham F1':>8} {'izotonik':>9} {'platt':>8} {'oran-tabanlı':>13}"
          f" {'plato genişliği':>16} {'optimum keskinliği':>19}")
    print("-" * 90)
    for panel in core.PANELS:
        try:
            d = pd.read_csv(f"{onek}_{panel}.csv")
        except FileNotFoundError:
            print(f"{panel:8} (dosya yok: {onek}_{panel}.csv)")
            continue
        y, p = d["y"].to_numpy(int), d["p_oof"].to_numpy(float)
        w = core.fp_weight(y, panel)

        thr, f1, band = core.pick_threshold(y, p, w)
        _, f1_iso, _ = core.pick_threshold(y, kalibre(y, p, "isotonic"), w)
        _, f1_pla, _ = core.pick_threshold(y, kalibre(y, p, "platt"), w)
        _, f1_rate = core.pick_rate(y, p, panel)

        grid, sc = esik_egrisi(y, p, w)
        # optimumun ne kadar keskin olduğu: en iyi F1'in %98'ini aşan eşik aralığı
        genis = float((sc >= 0.98 * sc.max()).mean())
        # eşik 0.05 kaydırılırsa ne kaybedilir
        i = int(np.argmin(np.abs(grid - thr)))
        j = min(len(grid) - 1, i + int(round(0.05 / (grid[1] - grid[0]))))
        keskin = float(sc[i] - sc[j])

        print(f"{panel:8} {f1:8.3f} {f1_iso:9.3f} {f1_pla:8.3f} {f1_rate:13.3f}"
              f" {band[1]-band[0]:16.2f} {keskin:19.3f}   (plato %{100*genis:.0f})")


if __name__ == "__main__":
    rapor(sys.argv[1] if len(sys.argv) > 1 else "oof_ENS")
