"""
KanserGen - TEKNOFEST 2026 Sağlıkta Yapay Zeka (Üniversite Seviyesi)
Ortak çekirdek: veri yükleme, kodlama, eşik stratejileri, metrikler.

Tasarım ilkeleri
----------------
1. Eksik değer BİLGİDİR. Doldurma yok, kolon atma yok. LightGBM NaN'ı doğal işler.
   (Hoca da toplantıda "0 atamanızı tavsiye etmem, eksik başka bir şey" dedi.)
2. Eğitim priorü (%73 patojenik) ile test priorü (%14-29 patojenik) FARKLI.
   Eşik bu farka göre seçilir, yoksa F1 ~0.10 puan kaybedilir.
3. Variant_ID paneller arası GLOBAL bir kimliktir (bkz. rapor). Aynı ID = aynı
   varyant = aynı etiket. Bu hem CV'de sızıntı riski hem de test'te avantajdır.
"""
from __future__ import annotations
import json, os
import numpy as np
import pandas as pd

PANELS = ["MASTER", "KANSER", "PAH", "CFTR"]

# Şartname Bölüm 3.2 - test seti yaklaşık kompozisyonu (patojenik, benign)
TEST_COMP = {
    "MASTER": (500, 3000),
    "KANSER": (100, 500),
    "PAH":    (100, 250),
    "CFTR":   (20,  100),
}

ID_COL, LABEL_COL = "Variant_ID", "Label"


# --------------------------------------------------------------------------
# Veri
# --------------------------------------------------------------------------
def load_panel(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if ID_COL not in df.columns:
        raise ValueError(f"{path}: '{ID_COL}' kolonu yok.")
    return df


def build_schema(frames: dict[str, pd.DataFrame]) -> dict:
    """Tüm panellerden ORTAK bir şema çıkarır (özellik listesi + kategori sözlüğü).

    Kategori sözlüğü tüm panellerin birleşiminden kurulur; böylece bir panelde
    görülmeyen bir kategori değeri başka panelde farklı koda düşmez.
    """
    ref = frames[PANELS[0]]
    feats = [c for c in ref.columns if c not in (ID_COL, LABEL_COL)]

    cat_cols, cat_maps = [], {}
    for c in feats:
        s = ref[c]
        is_cat = (s.dtype == object) or str(s.dtype).startswith("str") or isinstance(
            s.dtype, pd.CategoricalDtype
        )
        if is_cat:
            vals = set()
            for df in frames.values():
                if c in df.columns:
                    vals |= set(df[c].dropna().astype(str).unique())
            cat_cols.append(c)
            cat_maps[c] = {v: i for i, v in enumerate(sorted(vals))}
    return {"features": feats, "cat_cols": cat_cols, "cat_maps": cat_maps}


def encode(df: pd.DataFrame, schema: dict) -> pd.DataFrame:
    """Şemaya göre sayısal matris üretir. Eksikler NaN olarak KALIR."""
    cols = {}
    for c in schema["features"]:
        if c not in df.columns:                       # test'te kolon eksikse
            cols[c] = pd.Series(np.nan, index=df.index)
        elif c in schema["cat_cols"]:
            cols[c] = df[c].astype(str).map(schema["cat_maps"][c]).astype(float)
        else:
            cols[c] = pd.to_numeric(df[c], errors="coerce")
    X = pd.concat(cols, axis=1)
    return X[schema["features"]].astype(float)


# --------------------------------------------------------------------------
# Metrikler - test kompozisyonuna yansıtma
# --------------------------------------------------------------------------
def fp_weight(y: np.ndarray, panel: str) -> float:
    """Eğitim setindeki bir yanlış-pozitifin test setinde kaç FP'ye denk geldiği.

    Eğitimde benign/patojenik oranı r_tr, testte r_te ise, eğitim setinde ölçülen
    özgüllüğü test kompozisyonuna taşımak için her FP'yi w = r_te / r_tr ile çarparız.
    """
    n_pat_te, n_ben_te = TEST_COMP[panel]
    r_te = n_ben_te / n_pat_te
    r_tr = (y == 0).sum() / max((y == 1).sum(), 1)
    return float(r_te / r_tr)


def projected_f1(y: np.ndarray, p: np.ndarray, thr: float, w: float) -> float:
    """Eşik thr uygulandığında TEST setinde beklenen patojenik-odaklı F1."""
    yh = (p >= thr).astype(int)
    tp = float(((yh == 1) & (y == 1)).sum())
    fn = float(((yh == 0) & (y == 1)).sum())
    fp = float(((yh == 1) & (y == 0)).sum()) * w
    if tp == 0:
        return 0.0
    return 2 * tp / (2 * tp + fp + fn)


def pick_threshold(y: np.ndarray, p: np.ndarray, w: float,
                   grid: np.ndarray | None = None) -> tuple[float, float, tuple[float, float]]:
    """Beklenen test F1'ini maksimize eden eşik + %95 platosu (sağlamlık bandı)."""
    grid = np.linspace(0.01, 0.99, 197) if grid is None else grid
    scores = np.array([projected_f1(y, p, t, w) for t in grid])
    i = int(scores.argmax())
    best = float(scores[i])
    band = grid[scores >= 0.95 * best]
    return float(grid[i]), best, (float(band.min()), float(band.max()))


def pick_rate(y: np.ndarray, p: np.ndarray, panel: str,
              n_sim: int = 200, seed: int = 0) -> tuple[float, float]:
    """Oran tabanlı eşik: test setinde en yüksek skorlu %q'yu patojenik ilan et.

    Sabit olasılık eşiğinden farkı: model test verisinde sistematik olarak daha
    yüksek/düşük olasılık üretirse (kalibrasyon kayması) sabit eşik bozulur,
    oran tabanlı eşik bozulmaz. Simülasyonla en iyi q bulunur.
    """
    rng = np.random.default_rng(seed)
    n_pat, n_ben = TEST_COMP[panel]
    ip, ib = np.where(y == 1)[0], np.where(y == 0)[0]
    sims = [np.concatenate([rng.choice(ip, n_pat, True), rng.choice(ib, n_ben, True)])
            for _ in range(n_sim)]
    qs = np.linspace(0.02, 0.60, 59)
    best_q, best_f = 0.2, -1.0
    for q in qs:
        acc = []
        for idx in sims:
            pv, yv = p[idx], y[idx]
            k = max(1, int(round(q * len(pv))))
            cut = np.sort(pv)[::-1][k - 1]
            yh = (pv >= cut).astype(int)
            tp = ((yh == 1) & (yv == 1)).sum()
            acc.append(0.0 if tp == 0 else
                       2 * tp / (2 * tp + ((yh == 1) & (yv == 0)).sum()
                                 + ((yh == 0) & (yv == 1)).sum()))
        m = float(np.mean(acc))
        if m > best_f:
            best_q, best_f = float(q), m
    return best_q, best_f


def bootstrap_ci(y: np.ndarray, p: np.ndarray, thr: float, panel: str,
                 n_boot: int = 500, seed: int = 0) -> tuple[float, float]:
    """Test seti boyutunda yeniden örnekleyerek F1'in %90 güven aralığı."""
    rng = np.random.default_rng(seed)
    n_pat, n_ben = TEST_COMP[panel]
    ip, ib = np.where(y == 1)[0], np.where(y == 0)[0]
    out = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(ip, n_pat, True), rng.choice(ib, n_ben, True)])
        out.append(projected_f1(y[idx], p[idx], thr, 1.0))
    return tuple(np.percentile(out, [5, 95]))


# --------------------------------------------------------------------------
# Yardımcılar
# --------------------------------------------------------------------------
def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)
