"""
Tekrarlanabilir deney koşumu: bir özellik/model varyantının panel başına
"tahmini test F1"ini ölçer.

Protokol (CLAUDE.md'deki önceki ölçümlerle karşılaştırılabilir olsun diye aynı):
  1. Tekrarlı StratifiedKFold (n_splits=5) ile OOF olasılık üret; birden çok
     tohumun OOF'u ortalanır (A/B karşılaştırmasında gürültüyü düşürür).
  2. fp_weight ile eğitim FP'lerini test kompozisyonuna ölçekle.
  3. pick_threshold ile beklenen test F1'ini maksimize eden eşiği seç.
  4. O eşikteki projected_f1'i raporla + test boyutunda bootstrap %90 GA.

DÜRÜSTLÜK NOTU: eşik, F1'in raporlandığı OOF tahminlerin üzerinde seçiliyor.
Bu mutlak değerleri bir miktar iyimser yapar; ancak tüm varyantlara aynı şekilde
uygulandığı için varyantlar ARASI karşılaştırma geçerlidir. Karar için
mutlak sayıya değil, varyantlar arası FARKA bakın.
"""
from __future__ import annotations
import argparse
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

import kansergen_core as core
from aa_ozellik import aa_features
from al_ozellik import al_features

warnings.filterwarnings("ignore")

PANELS = core.PANELS
N_SPLITS = 5
SEEDS = (0, 1, 2)

# Paralellik: bu veri küçük (n<3000). LightGBM'i n_jobs=-1 ile çalıştırmak 16
# çekirdekte thread senkronizasyon maliyetini hesabın önüne geçiriyordu (tek fit
# >60 sn). Paralelliği model İÇİNDEN çıkarıp kat/tohum düzeyine taşıyoruz.
INNER_JOBS = 2
OUTER_JOBS = 8


# --------------------------------------------------------------------------
# Veri
# --------------------------------------------------------------------------
def load_all() -> dict[str, pd.DataFrame]:
    return {p: core.load_panel(f"veri/YARISMA_TRAIN_{p}.csv") for p in PANELS}


def panel_matris(df: pd.DataFrame, schema: dict, *, aa: bool = False,
                 al: bool = False, al_yerine: bool = False,
                 maske: bool = False, sabit_at: bool = False) -> pd.DataFrame:
    """Ham paneli özellik matrisine çevirir. NaN her zaman korunur.

    al        : AL_ özet özelliklerini EKLE (334 ham kolon da kalır)
    al_yerine : 334 ham AL_ kolonunu özetle DEĞİŞTİR (sadeleştirme)
    """
    X = core.encode(df, schema)
    if aa:
        X = pd.concat([X, aa_features(df)], axis=1)
    if al or al_yerine:
        alf = al_features(df)
        if al_yerine:
            X = X[[c for c in X.columns if not c.startswith("AL_")]]
        X = pd.concat([X, alf], axis=1)
    if maske:
        base = [c for c in X.columns if not c.startswith(("AAX_", "ALX_"))]
        m = X[base].isna().astype(float)
        m.columns = [f"NA_{c}" for c in base]
        X = pd.concat([X, m, X[base].notna().sum(axis=1).rename("NA_dolu_sayi")], axis=1)
    if sabit_at:
        nun = X.nunique(dropna=True)
        X = X[[c for c in X.columns if nun.get(c, 0) > 1]]
    return X


# --------------------------------------------------------------------------
# Modeller
# --------------------------------------------------------------------------
def make_model(kind: str, seed: int, n_pos: int, n_neg: int, class_weight: bool,
               hp: dict | None = None):
    """hp verilirse o ailenin varsayılanlarının ÜSTÜNE yazar (Optuna sonuçları).

    hp içindeki 'class_weight' anahtarı, fonksiyona geçilen class_weight
    argümanını ezer -- arama sırasında dengeleme de aranan bir parametreydi.
    """
    hp = dict(hp or {})
    if "class_weight" in hp:
        class_weight = bool(hp.pop("class_weight"))
    if kind == "lgb":
        from lightgbm import LGBMClassifier
        varsayilan = dict(
            n_estimators=400, learning_rate=0.05, num_leaves=31,
            min_child_samples=10, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.6, reg_lambda=1.0, random_state=seed,
            n_jobs=INNER_JOBS, verbose=-1,
            class_weight="balanced" if class_weight else None,
        )
        varsayilan.update({k: v for k, v in hp.items()
                           if k in ("n_estimators", "learning_rate", "num_leaves",
                                    "min_child_samples", "subsample", "colsample_bytree",
                                    "reg_lambda", "reg_alpha", "max_depth",
                                    "min_split_gain")})
        return LGBMClassifier(**varsayilan)
    if kind == "xgb":
        from xgboost import XGBClassifier
        return XGBClassifier(
            n_estimators=400, learning_rate=0.05, max_depth=5,
            subsample=0.8, colsample_bytree=0.6, reg_lambda=1.0,
            random_state=seed, n_jobs=INNER_JOBS, eval_metric="logloss",
            tree_method="hist",
            scale_pos_weight=(n_neg / max(n_pos, 1)) if class_weight else 1.0,
        )
    if kind == "cat":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(
            iterations=400, learning_rate=0.05, depth=5, l2_leaf_reg=3.0,
            random_seed=seed, verbose=0, allow_writing_files=False,
            thread_count=INNER_JOBS,
            auto_class_weights="Balanced" if class_weight else None,
        )
    raise ValueError(kind)


def _fit_predict(kind, seed, Xtr, ytr, Xte, class_weight, hp=None):
    n_pos, n_neg = int((ytr == 1).sum()), int((ytr == 0).sum())
    m = make_model(kind, seed, n_pos, n_neg, class_weight, hp)
    if kind == "cat":
        # CatBoost NaN'ı sayısal kolonlarda doğal işler ama pandas nullable
        # tiplerinde tökezliyor; float64'e sabitle.
        m.fit(Xtr.astype("float64").values, ytr)
        return m.predict_proba(Xte.astype("float64").values)[:, 1]
    m.fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1]


def oof_proba(X: pd.DataFrame, y: np.ndarray, kinds: tuple[str, ...],
              seeds=SEEDS, class_weight: bool = False,
              hp: dict | None = None) -> np.ndarray:
    """Tekrarlı CV + model ortalaması ile OOF olasılık.

    Katlar birbirinden bağımsız olduğu için (seed, kat) çiftleri paralel koşulur.
    """
    from joblib import Parallel, delayed

    X = X.astype("float64")
    isler = []
    for seed in seeds:
        skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
        for tr, te in skf.split(X, y):
            isler.append((seed, tr, te))

    def _bir_kat(seed, tr, te):
        Xtr, Xte = X.iloc[tr], X.iloc[te]
        ps = [_fit_predict(k, seed, Xtr, y[tr], Xte, class_weight,
                           (hp or {}).get(k)) for k in kinds]
        return te, np.mean(ps, axis=0)

    ciktilar = Parallel(n_jobs=OUTER_JOBS, backend="loky")(
        delayed(_bir_kat)(s, tr, te) for s, tr, te in isler)

    acc = np.zeros(len(y))
    for te, p in ciktilar:
        acc[te] += p
    return acc / len(seeds)


# --------------------------------------------------------------------------
# Değerlendirme
# --------------------------------------------------------------------------
def degerlendir(y: np.ndarray, p: np.ndarray, panel: str) -> dict:
    from sklearn.metrics import roc_auc_score, average_precision_score
    w = core.fp_weight(y, panel)
    thr, f1, band = core.pick_threshold(y, p, w)
    lo, hi = core.bootstrap_ci(y, p, thr, panel)
    return {
        "f1": f1, "thr": thr, "band": band,
        "auc": float(roc_auc_score(y, p)),
        "ap": float(average_precision_score(y, p)),
        "ci": (float(lo), float(hi)),
    }


def calistir(varyant: dict, frames: dict, schema: dict, paneller=PANELS,
             oof_kaydet: str | None = None) -> dict:
    """Tek bir varyantı tüm panellerde ölç.

    oof_kaydet verilirse OOF olasılıkları `<ön-ek>_<PANEL>.csv` olarak yazılır
    (eşik/kalibrasyon teşhisi bu dosyalar üzerinden yapılır, yeniden eğitim
    gerekmez).
    """
    out = {}
    for panel in paneller:
        df = frames[panel]
        y = df[core.LABEL_COL].to_numpy(int)
        X = panel_matris(df, schema, aa=varyant.get("aa", False),
                         al=varyant.get("al", False),
                         al_yerine=varyant.get("al_yerine", False),
                         maske=varyant.get("maske", False),
                         sabit_at=varyant.get("sabit_at", False))
        p = oof_proba(X, y, varyant.get("kinds", ("lgb",)),
                      class_weight=varyant.get("class_weight", False))
        r = degerlendir(y, p, panel)
        r["nfeat"] = X.shape[1]
        out[panel] = r
        if oof_kaydet:
            pd.DataFrame({core.ID_COL: df[core.ID_COL].values, "y": y, "p_oof": p}
                         ).to_csv(f"{oof_kaydet}_{panel}.csv", index=False)
    return out


def tablo(sonuclar: dict[str, dict], baslik: str = "") -> str:
    """sonuclar: {varyant_adı: {panel: metrik}}"""
    lines = []
    if baslik:
        lines += [baslik, "=" * len(baslik)]
    ad_w = max(len(k) for k in sonuclar) + 2
    lines.append(f"{'varyant':<{ad_w}}" + "".join(f"{p:>10}" for p in PANELS) + f"{'ORT':>10}")
    lines.append("-" * (ad_w + 10 * (len(PANELS) + 1)))
    for ad, r in sonuclar.items():
        vals = [r[p]["f1"] for p in PANELS if p in r]
        row = f"{ad:<{ad_w}}" + "".join(f"{r[p]['f1']:>10.3f}" if p in r else f"{'-':>10}"
                                        for p in PANELS)
        row += f"{np.mean(vals):>10.3f}"
        lines.append(row)
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", nargs="*", default=PANELS)
    ap.add_argument("--aa", action="store_true")
    ap.add_argument("--kinds", default="lgb")
    args = ap.parse_args()

    frames = load_all()
    schema = core.build_schema(frames)
    v = {"aa": args.aa, "kinds": tuple(args.kinds.split(","))}
    r = calistir(v, frames, schema, args.panel)
    for p, m in r.items():
        print(f"{p:8} F1={m['f1']:.3f} (GA {m['ci'][0]:.3f}-{m['ci'][1]:.3f}) "
              f"AUC={m['auc']:.3f} eşik={m['thr']:.2f} n_feat={m['nfeat']}")
