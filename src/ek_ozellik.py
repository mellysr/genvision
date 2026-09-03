# -*- coding: utf-8 -*-
"""EK_ (evrimsel korunmuşluk) bloğu etkileşim özellikleri.

GEREKÇE (KanserGen_Teknik_Bulgu_Raporu ve FINAL_STRATEJI §3.2): EK_ kolonlarının
değer aralıkları dbNSFP'nin belgelenmiş maksimumlarıyla birebir tutuyor —

    EK_1, EK_2  maks 6.170   -> GERP++ NR ve RS
    EK_7        maks 10.003  -> phyloP100way vertebrate
    EK_8        maks 0.756   -> phyloP17way primate

Bunlar FARKLI EVRİMSEL ZAMAN ÖLÇEKLERİdir. Bir bölge omurgalılar boyunca korunmuş
ama primatlarda korunmamışsa (ya da tersi), bu çelişkinin kendisi bilgi taşır —
tek tek skorlarda görünmeyen bir sinyaldir. Ağaç modelleri eksen-hizalı bölme
yaptığı için "A - B" gibi farkları kendiliğinden üretemez; açıkça verilmelidir.

Bu blok ÖLÇÜLMEDEN kullanılmaz: her panelde eşleştirilmiş protokolle sınanır
(deney_faz1.py). Kazanç eşiği aşmazsa kullanılmaz.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Belgelenmiş eşlemeler (yalnız yorum için; kod kolon adlarına göre çalışır)
ZAMAN_OLCEKLERI = {
    "EK_1": "GERP++ NR",
    "EK_2": "GERP++ RS",
    "EK_7": "phyloP100way (omurgalı)",
    "EK_8": "phyloP17way (primat)",
}
# Çelişki sinyali için anlamlı çiftler: farklı zaman ölçeği / farklı yöntem
CIFTLER = [("EK_2", "EK_7"), ("EK_7", "EK_8"), ("EK_2", "EK_8"), ("EK_1", "EK_2")]


def _z(s: pd.Series) -> pd.Series:
    """Kolonu kendi ölçeğinden kurtarır; NaN korunur."""
    sd = s.std(ddof=0)
    return (s - s.mean()) / sd if sd and np.isfinite(sd) and sd > 0 else s * 0.0


def ek_kolonlari(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith("EK_")]


def ek_features(df: pd.DataFrame) -> pd.DataFrame:
    """EK_ bloğundan etkileşim ve blok-özeti özellikleri üretir (önek: EKX_)."""
    kol = ek_kolonlari(df)
    out = pd.DataFrame(index=df.index)
    if not kol:
        return out

    E = df[kol].apply(pd.to_numeric, errors="coerce")
    Z = E.apply(_z)

    # 1) Zaman ölçekleri arası çelişki: z-farkı, mutlak farkı ve İŞARET ÇELİŞKİSİ
    for a, b in CIFTLER:
        if a in E.columns and b in E.columns:
            d = Z[a] - Z[b]
            out[f"EKX_fark_{a}_{b}"] = d
            out[f"EKX_mutlak_{a}_{b}"] = d.abs()
            # biri korunmuş diyor diğeri demiyor -> ters işaret
            out[f"EKX_celiski_{a}_{b}"] = (
                (np.sign(Z[a]) * np.sign(Z[b])) < 0).astype(float)

    # 2) Blok özeti: korunmuşluk sinyalinin genel gücü ve tutarlılığı
    out["EKX_z_ort"] = Z.mean(axis=1)
    out["EKX_z_std"] = Z.std(axis=1)            # ölçekler arası tutarsızlık
    out["EKX_z_maks"] = Z.max(axis=1)
    out["EKX_z_min"] = Z.min(axis=1)
    out["EKX_z_yayilim"] = out["EKX_z_maks"] - out["EKX_z_min"]
    out["EKX_dolu_sayi"] = E.notna().sum(axis=1).astype(float)

    # 3) Kaç ölçek "korunmuş" diyor (z > 0) — oylama
    out["EKX_pozitif_oy"] = (Z > 0).sum(axis=1).astype(float)
    out["EKX_oy_orani"] = out["EKX_pozitif_oy"] / out["EKX_dolu_sayi"].replace(0, np.nan)

    assert len(out) == len(df)
    return out
