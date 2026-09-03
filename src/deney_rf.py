"""RandomForest ve stacking ölçümü — PDR'daki model ailesi neden reçetede yok?

Gerekçe: PDR (GenVision_PDR_v2) dört panelin üçünde RandomForest, MASTER'da
stacking seçiyor. Bizim reçetemiz yalnızca lgb/xgb/cat arasından seçim yaptı;
RF ve stacking ARAMA UZAYINA HİÇ GİRMEDİ. Bu, ölçülmüş bir eleme değil, eksik
bir arama. Bu script o boşluğu kapatır.

Önemli fark: PDR RF'i medyanla DOLDURULMUŞ veride kullanıyor. Biz NaN'ı
koruyoruz -- scikit-learn 1.4'ten beri RandomForest eksik değeri doğal işliyor,
yani RF'i kendi ön işlememizle sınayabiliyoruz.

Karar ölçütü: raporlanan F1 değil, iç içe protokolle ölçülen DÜRÜST F1
(küçük panellerde raporlanan F1 0.03-0.07 iyimser).

Kullanım:
    python3 deney_rf.py                 # RF karşılaştırması (tüm paneller)
    python3 deney_rf.py --panel CFTR    # tek panel
    python3 deney_rf.py --stack         # stacking de ölç (yavaş, iç içe protokol)
"""
from __future__ import annotations
import argparse, os, sys, time

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import deney
import kansergen_core as core
from recete import RECETE
from teshis_iyimserlik import ic_ice_f1

PANELS = core.PANELS


# --------------------------------------------------------------------------
# RF desteği — deney.py'a DOKUNMADAN
#
# Not: deney.make_model'i monkey-patch etmek işe yaramaz; joblib/loky her işçi
# sürecte deney'i yeniden import ettiği için yama kaybolur. Bu yüzden kendi
# fit/OOF yolumuzu kuruyoruz. Kat bölmesi, tohumlar ve ortalama alma deney.py
# ile BİREBİR aynı -- böylece tek değişen model ailesi olur.
# --------------------------------------------------------------------------
def _fit_predict(kind, seed, Xtr, ytr, Xte, class_weight):
    if kind == "rf":
        from sklearn.ensemble import RandomForestClassifier
        # scikit-learn >= 1.4 ağaçlarda eksik değeri doğal işler: NaN'ı
        # doldurmadan RF kurabiliyoruz (PDR'daki RF medyanla doldurulmuş veride).
        m = RandomForestClassifier(
            n_estimators=500, max_features="sqrt", min_samples_leaf=1,
            random_state=seed, n_jobs=deney.INNER_JOBS,
            class_weight="balanced" if class_weight else None,
        )
        m.fit(Xtr.astype("float64").values, ytr)
        return m.predict_proba(Xte.astype("float64").values)[:, 1]
    return deney._fit_predict(kind, seed, Xtr, ytr, Xte, class_weight)


def oof_proba(X: pd.DataFrame, y: np.ndarray, kinds: tuple[str, ...],
              seeds=(0, 1, 2), class_weight: bool = False) -> np.ndarray:
    """deney.oof_proba'nın rf'i de tanıyan kopyası (aynı bölme, aynı ortalama)."""
    from joblib import Parallel, delayed

    X = X.astype("float64")
    isler = []
    for seed in seeds:
        skf = StratifiedKFold(deney.N_SPLITS, shuffle=True, random_state=seed)
        for tr, te in skf.split(X, y):
            isler.append((seed, tr, te))

    def _bir_kat(seed, tr, te):
        Xtr, Xte = X.iloc[tr], X.iloc[te]
        ps = [_fit_predict(k, seed, Xtr, y[tr], Xte, class_weight) for k in kinds]
        return te, np.mean(ps, axis=0)

    ciktilar = Parallel(n_jobs=deney.OUTER_JOBS, backend="loky")(
        delayed(_bir_kat)(s, tr, te) for s, tr, te in isler)

    acc = np.zeros(len(y))
    for te, p in ciktilar:
        acc[te] += p
    return acc / len(seeds)


# --------------------------------------------------------------------------
# Stacking — İÇ İÇE, sızıntısız
# --------------------------------------------------------------------------
def stack_oof(X: pd.DataFrame, y: np.ndarray, kinds: tuple[str, ...],
              seeds=(0,), class_weight: bool = False) -> np.ndarray:
    """PDR'daki stacking'in sızıntısız kurulumu.

    Her DIŞ kat için: iç 5-katla taban modellerin iç-OOF olasılıkları üretilir,
    LR meta-öğrenici bunlarla eğitilir; taban modeller tüm dış-eğitimde yeniden
    fit edilip dış-test tahmin edilir, LR üstüne uygulanır.

    Meta-öğreniciyi taban modellerin RAPORLADIĞI OOF'la eğitmek (yaygın hata)
    sızıntı yaratır; burada kaçınıldı.
    """
    from sklearn.linear_model import LogisticRegression

    X = X.astype("float64")
    acc = np.zeros(len(y))
    for seed in seeds:
        skf = StratifiedKFold(deney.N_SPLITS, shuffle=True, random_state=seed)
        for tr, te in skf.split(X, y):
            Xtr, ytr, Xte = X.iloc[tr], y[tr], X.iloc[te]

            # iç OOF -> meta eğitim matrisi
            Mtr = np.zeros((len(tr), len(kinds)))
            iskf = StratifiedKFold(deney.N_SPLITS, shuffle=True, random_state=seed)
            for itr, ite in iskf.split(Xtr, ytr):
                for j, k in enumerate(kinds):
                    Mtr[ite, j] = _fit_predict(
                        k, seed, Xtr.iloc[itr], ytr[itr], Xtr.iloc[ite], class_weight)

            # taban modeller tüm dış-eğitimde -> meta test matrisi
            Mte = np.column_stack([
                _fit_predict(k, seed, Xtr, ytr, Xte, class_weight)
                for k in kinds])

            meta = LogisticRegression(max_iter=1000, C=1.0)
            meta.fit(Mtr, ytr)
            acc[te] += meta.predict_proba(Mte)[:, 1]
    return acc / len(seeds)


# --------------------------------------------------------------------------
# Ölçüm
# --------------------------------------------------------------------------
def olc(y: np.ndarray, p: np.ndarray, panel: str) -> dict:
    from sklearn.metrics import roc_auc_score
    w = core.fp_weight(y, panel)
    thr, rapor_f1, band = core.pick_threshold(y, p, w)
    durust, sd = ic_ice_f1(y, p, panel)
    return {"rapor": rapor_f1, "durust": durust, "sd": sd,
            "auc": float(roc_auc_score(y, p)), "thr": thr,
            "band": band[1] - band[0]}


def varyantlar(panel: str, stack: bool) -> dict:
    """Karşılaştırılacak model kümeleri. Özellik kurulumu panelin MEVCUT
    reçetesiyle sabit tutulur; böylece tek değişen model ailesi olur."""
    r = RECETE[panel]
    mevcut = tuple(r["kinds"])
    v = {
        "mevcut": {"kinds": mevcut, "cw": False},
        "rf": {"kinds": ("rf",), "cw": False},
        "rf+cw": {"kinds": ("rf",), "cw": True},
        "mevcut+rf": {"kinds": mevcut + ("rf",), "cw": False},
    }
    if stack:
        v["stack(lgb,xgb,cat,rf)"] = {"kinds": ("lgb", "xgb", "cat", "rf"),
                                      "cw": False, "stack": True}
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", nargs="*", default=list(PANELS))
    ap.add_argument("--stack", action="store_true")
    ap.add_argument("--seeds", type=int, default=3,
                    help="stacking dışı varyantlar için tohum sayısı")
    args = ap.parse_args()

    schema = core.load_json("artefakt/schema.json")
    frames = deney.load_all()
    seeds = deney.SEEDS[:args.seeds]

    print(f"{'panel':8} {'varyant':22} {'rapor':>7} {'DÜRÜST':>8} {'sapma':>7} "
          f"{'AUC':>7} {'eşik':>6} {'plato':>7} {'sn':>6}")
    print("-" * 88)

    ozet = {}
    for panel in args.panel:
        df = frames[panel]
        y = df[core.LABEL_COL].to_numpy(int)
        r = RECETE[panel]
        X = deney.panel_matris(df, schema, aa=r["aa"], sabit_at=r["sabit_at"])

        for ad, cfg in varyantlar(panel, args.stack).items():
            t0 = time.time()
            if cfg.get("stack"):
                p = stack_oof(X, y, cfg["kinds"], seeds=seeds[:1],
                              class_weight=cfg["cw"])
            else:
                p = oof_proba(X, y, cfg["kinds"], seeds=seeds,
                              class_weight=cfg["cw"])
            m = olc(y, p, panel)
            dt = time.time() - t0
            print(f"{panel:8} {ad:22} {m['rapor']:7.3f} {m['durust']:8.3f} "
                  f"{m['sd']:7.3f} {m['auc']:7.3f} {m['thr']:6.2f} "
                  f"{m['band']:7.2f} {dt:6.1f}")
            ozet.setdefault(ad, {})[panel] = m["durust"]
            pd.DataFrame({core.ID_COL: df[core.ID_COL].values, "y": y, "p_oof": p}
                         ).to_csv(f"oof_rf_{ad.replace('+','_').replace('(','_').replace(')','').replace(',','_')}_{panel}.csv",
                                  index=False)
        print()

    print("DÜRÜST F1 ÖZETİ")
    print(f"{'varyant':22}" + "".join(f"{p:>10}" for p in args.panel) + f"{'ORT':>10}")
    print("-" * (22 + 10 * (len(args.panel) + 1)))
    for ad, d in ozet.items():
        vals = [d.get(p, float('nan')) for p in args.panel]
        print(f"{ad:22}" + "".join(f"{v:10.3f}" for v in vals) +
              f"{np.nanmean(vals):10.3f}")


if __name__ == "__main__":
    main()
