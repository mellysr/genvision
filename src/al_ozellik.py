"""
AL_ bloğu özetleme (CLAUDE.md Bölüm 8, madde 2).

ÖLÇÜLEN GERÇEK (dokümandaki varsayımı düzeltir):
AL_ bloğunun 334 kolonundan 333'ü [0,1] aralığında ondalık (frekans); tek tamsayı
kolonu AL_185 tüm satırlarda 264690 (sabit -> toplam örneklem sayısı). Yani blokta
"homozigot sayısı" veya "allel sayımı" gibi tamsayı metrikler YOK; doküman Bölüm 8
madde 2'deki "maks homozigot sayısı" özelliği türetilemez.

Doluluk desenleri kümeleniyor (%36'da 105 kolon, %51'de 84, %56'da 40, %9'da 12 ...);
bu kümeler farklı veritabanı/popülasyon gruplarına karşılık geliyor. "Kaç
veritabanında görülmüş" bilgisi bu kümelerin dolu-sayımıyla elde edilir.

Özet özelliklerin biyolojik gerekçesi: ACMG BA1/BS1 kriterleri popülasyon
frekansının BELİRLİ EŞİKLERİ (%5, %1) aşmasına bakar; PM2 ise hiçbir veritabanında
görülmemeye bakar. Bu ikisi de 334 kolonun tek tek değeri değil, satır düzeyindeki
MAKSİMUM ve DOLULUK istatistikleridir.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

# ACMG frekans eşikleri
BA1 = 0.05   # >%5 -> tek başına benign (stand-alone)
BS1 = 0.01   # >%1 -> güçlü benign kanıt


def al_kolonlari(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith("AL_")]


def doluluk_kumeleri(df: pd.DataFrame, tol: float = 0.02) -> dict[str, list[str]]:
    """AL_ kolonlarını doluluk oranlarına göre gruplar (veritabanı vekili).

    Aynı veritabanından gelen kolonlar aynı satırlarda dolu/boş olur; doluluk
    oranı bu yüzden veritabanı grubunun parmak izidir.
    """
    cols = al_kolonlari(df)
    A = df[cols].apply(pd.to_numeric, errors="coerce")
    dolu = A.notna().mean()
    gruplar: dict[str, list[str]] = {}
    for c in cols:
        d = float(dolu[c])
        for k in gruplar:
            if abs(float(k) - d) <= tol:
                gruplar[k].append(c)
                break
        else:
            gruplar[f"{d:.3f}"] = [c]
    return {k: v for k, v in gruplar.items() if len(v) >= 5}


def al_features(df: pd.DataFrame, gruplar: dict[str, list[str]] | None = None) -> pd.DataFrame:
    """AL_ bloğunun satır düzeyi özeti. Hiç değer yoksa NaN kalır (doldurma yok)."""
    cols = al_kolonlari(df)
    if not cols:
        return pd.DataFrame(index=df.index)
    A = df[cols].apply(pd.to_numeric, errors="coerce")
    # sabit kolonlar (ör. AL_185 = 264690) özeti bozar -> özetten çıkar
    A = A.loc[:, A.nunique(dropna=True) > 1]

    out = pd.DataFrame(index=df.index)
    out["ALX_maks"] = A.max(axis=1)
    out["ALX_ort"] = A.mean(axis=1)
    out["ALX_medyan"] = A.median(axis=1)
    out["ALX_std"] = A.std(axis=1)
    out["ALX_min"] = A.min(axis=1)

    # frekanslar 1e-34 ile 0.9 arasında; ağaçlar monotonik dönüşüme duyarsız ama
    # log ölçek özet istatistiklerin (ort/std) anlamlı olmasını sağlar
    with np.errstate(divide="ignore"):
        L = np.log10(A.where(A > 0))
    out["ALX_log_maks"] = L.max(axis=1)
    out["ALX_log_ort"] = L.mean(axis=1)

    # PM2 vekili: kaç kayıtta görülmüş
    out["ALX_dolu_sayi"] = A.notna().sum(axis=1).astype(float)
    out["ALX_dolu_oran"] = A.notna().mean(axis=1)

    # BA1 / BS1 vekilleri
    out["ALX_ba1_sayi"] = (A > BA1).sum(axis=1).astype(float)
    out["ALX_bs1_sayi"] = (A > BS1).sum(axis=1).astype(float)
    out["ALX_ba1_var"] = (out["ALX_maks"] > BA1).astype(float)
    out["ALX_bs1_var"] = (out["ALX_maks"] > BS1).astype(float)

    # popülasyonlar arası tutarsızlık: bazı popülasyonlarda sık, bazılarında yok
    out["ALX_yayilim"] = out["ALX_maks"] - out["ALX_min"]

    # veritabanı grubu bazında "görüldü mü" — kaç bağımsız kaynakta var
    if gruplar is None:
        gruplar = doluluk_kumeleri(df)
    gorunum = []
    for i, (k, gcols) in enumerate(sorted(gruplar.items())):
        g = [c for c in gcols if c in A.columns]
        if not g:
            continue
        out[f"ALX_grup{i}_maks"] = A[g].max(axis=1)
        out[f"ALX_grup{i}_dolu"] = A[g].notna().sum(axis=1).astype(float)
        gorunum.append(A[g].notna().any(axis=1).astype(float))
    if gorunum:
        out["ALX_kaynak_sayi"] = pd.concat(gorunum, axis=1).sum(axis=1)

    # satırın AL_ bilgisi tamamen yoksa maks/ort zaten NaN; sayımlar 0 kalır ki
    # "hiçbir veritabanında yok" (PM2) bilgisi korunsun.
    return out
