"""
AA_ bloğundan türetilmiş özellikler (CLAUDE.md Bölüm 8, madde 1).

AA_1 = referans amino asit, AA_2 = alternatif amino asit (tek harf kod).
Tek başına AUC ~0.62 ile zayıflar; çünkü ham hâlde model için sadece iki
kategorik etikettir — "R'den W'ye geçiş kimyasal olarak ne kadar radikal"
bilgisini taşımazlar. Aşağıdaki türevler bu bilgiyi açığa çıkarır.

Kaynaklar:
- Grantham R. (1974) Science 185:862-864. Kimyasal uzaklık (bileşim, polarite,
  hacim). Aralık 5 (Leu-Ile) - 215 (Cys-Trp).
- Kyte & Doolittle (1982) hidropati indeksi.
- Zamyatnin (1972) yan zincir hacmi (A^3).
- BLOSUM62 ikame skoru.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

AA20 = "ARNDCQEGHILKMFPSTWYV"

# --------------------------------------------------------------------------
# Grantham (1974) uzaklık matrisi - üst üçgen, satır sırası orijinal makaledeki gibi
# --------------------------------------------------------------------------
_G_ORDER = ["S", "R", "L", "P", "T", "A", "V", "G", "I", "F",
            "Y", "C", "H", "Q", "N", "K", "D", "E", "M", "W"]

_G_ROWS = [
    # S'in kendinden sonraki 19 harfe uzaklığı, sonra R'nin 18, ...
    [110, 145,  74,  58,  99, 124,  56, 142, 155, 144, 112,  89,  68,  46, 121,  65,  80, 135, 177],
    [     102, 103,  71, 112,  96, 125,  97,  97,  77, 180,  29,  43,  86,  26,  96,  54,  91, 101],
    [           98,  92,  96,  32, 138,   5,  22,  36, 198,  99, 113, 153, 107, 172, 138,  15,  61],
    [                38,  27,  68,  42,  95, 114, 110, 169,  77,  76,  91, 103, 108,  93,  87, 147],
    [                     58,  69,  59,  89, 103,  92, 149,  47,  42,  65,  78,  85,  65,  81, 128],
    [                          64,  60,  94, 113, 112, 195,  86,  91, 111, 106, 126, 107,  84, 148],
    [                              109,  29,  50,  55, 192,  84,  96, 133,  97, 152, 121,  21,  88],
    [                                   135, 153, 147, 159,  98,  87,  80, 127,  94,  98, 127, 184],
    [                                         21,  33, 198,  94, 109, 149, 102, 168, 134,  10,  61],
    [                                              22, 205, 100, 116, 158, 102, 177, 140,  28,  40],
    [                                                  194,  83,  99, 143,  85, 160, 122,  36,  37],
    [                                                       174, 154, 139, 202, 154, 170, 196, 215],
    [                                                             24,  68,  32,  81,  40,  87, 115],
    [                                                                  46,  53,  61,  29, 101, 130],
    [                                                                       94,  23,  42, 142, 174],
    [                                                                           101,  56,  95, 110],
    [                                                                                 45, 160, 181],
    [                                                                                     126, 152],
    [                                                                                           67],
]


def _grantham_table() -> dict[tuple[str, str], float]:
    tab: dict[tuple[str, str], float] = {}
    for i, row in enumerate(_G_ROWS):
        a = _G_ORDER[i]
        for j, v in enumerate(row):
            b = _G_ORDER[i + 1 + j]
            tab[(a, b)] = float(v)
            tab[(b, a)] = float(v)
    for a in _G_ORDER:
        tab[(a, a)] = 0.0
    return tab


GRANTHAM = _grantham_table()

# --------------------------------------------------------------------------
# Amino asit skaler özellikleri
# --------------------------------------------------------------------------
# Kyte-Doolittle hidropati
HYDRO = {"A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5, "E": -3.5,
         "G": -0.4, "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8,
         "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2}
# Zamyatnin yan zincir hacmi (A^3)
VOLUME = {"A": 88.6, "R": 173.4, "N": 114.1, "D": 111.1, "C": 108.5, "Q": 143.8,
          "E": 138.4, "G": 60.1, "H": 153.2, "I": 166.7, "L": 166.7, "K": 168.6,
          "M": 162.9, "F": 189.9, "P": 112.7, "S": 89.0, "T": 116.1, "W": 227.8,
          "Y": 193.6, "V": 140.0}
# Grantham polarite bileşeni
POLARITY = {"A": 8.1, "R": 10.5, "N": 11.6, "D": 13.0, "C": 5.5, "Q": 10.5, "E": 12.3,
            "G": 9.0, "H": 10.4, "I": 5.2, "L": 4.9, "K": 11.3, "M": 5.7, "F": 5.2,
            "P": 8.0, "S": 9.2, "T": 8.6, "W": 5.4, "Y": 6.2, "V": 5.9}
# Yük (fizyolojik pH)
CHARGE = {a: 0.0 for a in AA20}
CHARGE.update({"D": -1.0, "E": -1.0, "K": 1.0, "R": 1.0, "H": 0.5})
# İzoelektrik nokta
PI = {"A": 6.00, "R": 10.76, "N": 5.41, "D": 2.77, "C": 5.07, "Q": 5.65, "E": 3.22,
      "G": 5.97, "H": 7.59, "I": 6.02, "L": 5.98, "K": 9.74, "M": 5.74, "F": 5.48,
      "P": 6.30, "S": 5.68, "T": 5.60, "W": 5.89, "Y": 5.66, "V": 5.96}
# Prolin/glisin gibi omurga-kısıtlayıcı özel kalıntılar
SPECIAL = set("PGC")

_B62_ORDER = "ARNDCQEGHILKMFPSTWYV"
_B62 = [
    [4, -1, -2, -2, 0, -1, -1, 0, -2, -1, -1, -1, -1, -2, -1, 1, 0, -3, -2, 0],
    [-1, 5, 0, -2, -3, 1, 0, -2, 0, -3, -2, 2, -1, -3, -2, -1, -1, -3, -2, -3],
    [-2, 0, 6, 1, -3, 0, 0, 0, 1, -3, -3, 0, -2, -3, -2, 1, 0, -4, -2, -3],
    [-2, -2, 1, 6, -3, 0, 2, -1, -1, -3, -4, -1, -3, -3, -1, 0, -1, -4, -3, -3],
    [0, -3, -3, -3, 9, -3, -4, -3, -3, -1, -1, -3, -1, -2, -3, -1, -1, -2, -2, -1],
    [-1, 1, 0, 0, -3, 5, 2, -2, 0, -3, -2, 1, 0, -3, -1, 0, -1, -2, -1, -2],
    [-1, 0, 0, 2, -4, 2, 5, -2, 0, -3, -3, 1, -2, -3, -1, 0, -1, -3, -2, -2],
    [0, -2, 0, -1, -3, -2, -2, 6, -2, -4, -4, -2, -3, -3, -2, 0, -2, -2, -3, -3],
    [-2, 0, 1, -1, -3, 0, 0, -2, 8, -3, -3, -1, -2, -1, -2, -1, -2, -2, 2, -3],
    [-1, -3, -3, -3, -1, -3, -3, -4, -3, 4, 2, -3, 1, 0, -3, -2, -1, -3, -1, 3],
    [-1, -2, -3, -4, -1, -2, -3, -4, -3, 2, 4, -2, 2, 0, -3, -2, -1, -2, -1, 1],
    [-1, 2, 0, -1, -3, 1, 1, -2, -1, -3, -2, 5, -1, -3, -1, 0, -1, -3, -2, -2],
    [-1, -1, -2, -3, -1, 0, -2, -3, -2, 1, 2, -1, 5, 0, -2, -1, -1, -1, -1, 1],
    [-2, -3, -3, -3, -2, -3, -3, -3, -1, 0, 0, -3, 0, 6, -4, -2, -2, 1, 3, -1],
    [-1, -2, -2, -1, -3, -1, -1, -2, -2, -3, -3, -1, -2, -4, 7, -1, -1, -4, -3, -2],
    [1, -1, 1, 0, -1, 0, 0, 0, -1, -2, -2, 0, -1, -2, -1, 4, 1, -3, -2, -2],
    [0, -1, 0, -1, -1, -1, -1, -2, -2, -1, -1, -1, -1, -2, -1, 1, 5, -2, -2, 0],
    [-3, -3, -4, -4, -2, -2, -3, -2, -2, -3, -2, -3, -1, 1, -4, -3, -2, 11, 2, -3],
    [-2, -2, -2, -3, -2, -1, -2, -3, 2, -1, -1, -2, -1, 3, -3, -2, -2, 2, 7, -1],
    [0, -3, -3, -3, -1, -2, -2, -3, -3, 3, 1, -2, 1, -1, -2, -2, 0, -3, -1, 4],
]
BLOSUM62 = {(_B62_ORDER[i], _B62_ORDER[j]): float(_B62[i][j])
            for i in range(20) for j in range(20)}


def _clean(s: pd.Series) -> pd.Series:
    """Tek harfli standart amino asit dışındaki her şeyi NaN'a çevirir.

    Veride '*' (stop kodon) ve 'SV'/'TH' gibi iki harfli (delins) değerler var;
    bunlar skaler tablolara girmez, ayrı bayrak olarak ele alınır.
    """
    v = s.astype("string").str.strip()
    return v.where(v.isin(list(AA20)))


def aa_features(df: pd.DataFrame) -> pd.DataFrame:
    """AA_1/AA_2'den türetilmiş özellik matrisi. Eksik girdi -> NaN (doldurma yok)."""
    n = len(df)
    if "AA_1" not in df.columns or "AA_2" not in df.columns:
        return pd.DataFrame(index=df.index)

    raw1 = df["AA_1"].astype("string").str.strip()
    raw2 = df["AA_2"].astype("string").str.strip()
    a1, a2 = _clean(df["AA_1"]), _clean(df["AA_2"])
    ok = a1.notna() & a2.notna()

    def scal(series: pd.Series, table: dict) -> pd.Series:
        return series.map(table).astype(float)

    out = pd.DataFrame(index=df.index)

    # --- kimyasal uzaklık ---
    g = pd.Series(np.nan, index=df.index, dtype=float)
    if ok.any():
        pairs = list(zip(a1[ok], a2[ok]))
        g.loc[ok] = [GRANTHAM.get(p, np.nan) for p in pairs]
    out["AAX_grantham"] = g

    b = pd.Series(np.nan, index=df.index, dtype=float)
    if ok.any():
        b.loc[ok] = [BLOSUM62.get(p, np.nan) for p in zip(a1[ok], a2[ok])]
    out["AAX_blosum62"] = b

    # --- skaler farklar (yönlü ve mutlak) ---
    for name, table in (("hidropati", HYDRO), ("hacim", VOLUME),
                        ("polarite", POLARITY), ("yuk", CHARGE), ("pi", PI)):
        d = scal(a2, table) - scal(a1, table)
        out[f"AAX_d_{name}"] = d
        out[f"AAX_abs_{name}"] = d.abs()

    # referans kalıntının kendi özellikleri (konum bağlamı vekili)
    out["AAX_ref_hidropati"] = scal(a1, HYDRO)
    out["AAX_ref_hacim"] = scal(a1, VOLUME)

    # --- kategorik bayraklar ---
    # '*' = stop kodon: nonsense varyant, ACMG PVS1 -> güçlü patojenik işaret
    out["AAX_stop"] = (raw2 == "*").astype(float)
    # AA_1 == AA_2: sessiz (sinonim) değişim -> genelde benign
    out["AAX_sessiz"] = (raw1.notna() & (raw1 == raw2)).astype(float)
    # iki harfli kod = delins / çoklu kalıntı değişimi
    out["AAX_delins"] = ((raw1.str.len() > 1) | (raw2.str.len() > 1)).fillna(False).astype(float)
    # prolin/glisin/sistein kazanımı-kaybı: omurga ve disülfit yapısını bozar
    out["AAX_ozel_kayip"] = a1.isin(SPECIAL).astype(float)
    out["AAX_ozel_kazanim"] = a2.isin(SPECIAL).astype(float)
    # yük işareti değişimi (ör. D -> K)
    c1, c2 = scal(a1, CHARGE), scal(a2, CHARGE)
    out["AAX_yuk_ters"] = ((np.sign(c1) * np.sign(c2)) < 0).astype(float)

    # AA_ bilgisi hiç yoksa türev bayraklar da bilgi taşımaz -> NaN bırak
    yok = raw1.isna() & raw2.isna()
    out.loc[yok, :] = np.nan
    assert len(out) == n
    return out
