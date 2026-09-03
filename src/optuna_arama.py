"""KanserGen - OPTUNA HİPERPARAMETRE ARAMASI (dürüst protokolle).

    python3 optuna_arama.py --panel CFTR --deneme 60
    python3 optuna_arama.py --panel hepsi --deneme 60 --kayit arama.db

NEDEN BU SCRIPT FARKLI
----------------------
Hiperparametre aramasının olağan hâli "CV skorunu maksimize et"tir. Bu projede
o yaklaşım İKİ AYRI iyimserlik üretir ve ikisi de ölçülmüştür:

  1. EŞİK İYİMSERLİĞİ (teshis_iyimserlik.py). F1, eşiğin seçildiği aynı veride
     ölçülürse şişer (CFTR'de +0.097). Bu yüzden amaç fonksiyonu ham F1 değil,
     İÇ İÇE protokolle ölçülen dürüst F1'dir: eşik dışarıda seçilir, F1
     görülmemiş parçada ölçülür.
  2. SEÇİM İYİMSERLİĞİ. 60 denemenin en iyisi, aynı CV bölmesinde ölçüldüğü
     için kendi gürültüsünün tepesini seçer -- n=111 (CFTR) ve n=372 (PAH)
     panellerinde bu tek başına 0.02-0.05 F1 uydurabilir. Bu yüzden arama
     bittiğinde kazanan, HİÇ KULLANILMAMIŞ CV tohumlarıyla yeniden ölçülür
     (`--dogrulama-tohum`). Rapora yazılacak sayı odur.

Yani script "en iyi parametreyi bulur" demez; **kazancın gerçek olup olmadığını
sınar**. Doğrulamada kazanç kaybolursa çıktı açıkça "KABUL EDİLMEDİ" der ve
mevcut reçete korunur. Bu projenin kuralı: ölçülmeyen kazanç kazanç değildir.

METRİK: patojenik-odaklı F1'in TEST kompozisyonuna taşınmış hâli
(core.projected_f1 / fp_weight). Eğitim priorü %69-83, test priorü %14-29;
eğitim F1'ini optimize etmek yanlış hedefi optimize etmektir.

PARALELLİK: LightGBM `n_jobs=-1` bu veride (n<3000, 16 çekirdek) felç ediyor;
paralellik kat düzeyinde (deney.OUTER_JOBS), model içinde INNER_JOBS=2.
Optuna denemeleri SIRAYLA koşar -- katlar zaten paralel.
"""
from __future__ import annotations
import argparse, json, os, sys, time, warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import deney
import kansergen_core as core
from recete import RECETE
from teshis_iyimserlik import ic_ice_f1

warnings.filterwarnings("ignore")

# Arama sırasında maliyeti tutmak için tek tohum; doğrulamada üç ayrı tohum.
ARAMA_TOHUMLARI = (0,)
DOGRULAMA_TOHUMLARI = (101, 202, 303)
# Amaç fonksiyonundaki iç içe protokol tekrar sayısı (tam rapor 20 kullanır;
# arama sırasında 6 yeterli -- sıralama aynı, süre 3 kat kısa).
ARAMA_TEKRAR = 6
DOGRULAMA_TEKRAR = 20


# --------------------------------------------------------------------------
# Parametreli model kurucu (deney.make_model'in aranabilir sürümü)
# --------------------------------------------------------------------------
def model_kur(kind: str, seed: int, n_pos: int, n_neg: int, hp: dict):
    """hp boşsa deney.make_model ile BİREBİR aynı modeli üretir (taban çizgisi)."""
    if not hp:
        return deney.make_model(kind, seed, n_pos, n_neg, hp.get("class_weight", False))
    cw = bool(hp.get("class_weight", False))
    if kind == "lgb":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(
            n_estimators=hp.get("n_estimators", 400),
            learning_rate=hp.get("learning_rate", 0.05),
            num_leaves=hp.get("num_leaves", 31),
            min_child_samples=hp.get("min_child_samples", 10),
            subsample=hp.get("subsample", 0.8),
            subsample_freq=1,
            colsample_bytree=hp.get("colsample_bytree", 0.6),
            reg_lambda=hp.get("reg_lambda", 1.0),
            reg_alpha=hp.get("reg_alpha", 0.0),
            max_depth=hp.get("max_depth", -1),
            min_split_gain=hp.get("min_split_gain", 0.0),
            random_state=seed, n_jobs=deney.INNER_JOBS, verbose=-1,
            class_weight="balanced" if cw else None,
        )
    if kind == "xgb":
        from xgboost import XGBClassifier
        return XGBClassifier(
            n_estimators=hp.get("n_estimators", 400),
            learning_rate=hp.get("learning_rate", 0.05),
            max_depth=hp.get("max_depth", 5),
            subsample=hp.get("subsample", 0.8),
            colsample_bytree=hp.get("colsample_bytree", 0.6),
            reg_lambda=hp.get("reg_lambda", 1.0),
            min_child_weight=hp.get("min_child_weight", 1.0),
            random_state=seed, n_jobs=deney.INNER_JOBS, eval_metric="logloss",
            tree_method="hist",
            scale_pos_weight=(n_neg / max(n_pos, 1)) if cw else 1.0,
        )
    if kind == "cat":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(
            iterations=hp.get("n_estimators", 400),
            learning_rate=hp.get("learning_rate", 0.05),
            depth=hp.get("max_depth", 5),
            l2_leaf_reg=hp.get("reg_lambda", 3.0),
            random_seed=seed, verbose=0, allow_writing_files=False,
            thread_count=deney.INNER_JOBS,
            auto_class_weights="Balanced" if cw else None,
        )
    raise ValueError(kind)


def _fit_predict(kind, seed, Xtr, ytr, Xte, hp):
    n_pos, n_neg = int((ytr == 1).sum()), int((ytr == 0).sum())
    m = model_kur(kind, seed, n_pos, n_neg, hp)
    if kind == "cat":
        m.fit(Xtr.astype("float64").values, ytr)
        return m.predict_proba(Xte.astype("float64").values)[:, 1]
    m.fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1]


def oof_proba(X, y, kinds, hp_kind: str, hp: dict, tohumlar) -> np.ndarray:
    """Reçetedeki tüm aileleri kullanır; yalnızca `hp_kind` ailesine hp uygular."""
    from joblib import Parallel, delayed
    X = X.astype("float64")
    isler = []
    for seed in tohumlar:
        skf = StratifiedKFold(n_splits=deney.N_SPLITS, shuffle=True, random_state=seed)
        for tr, te in skf.split(X, y):
            isler.append((seed, tr, te))

    def _kat(seed, tr, te):
        Xtr, Xte = X.iloc[tr], X.iloc[te]
        ps = [_fit_predict(k, seed, Xtr, y[tr], Xte, hp if k == hp_kind else {})
              for k in kinds]
        return te, np.mean(ps, axis=0)

    cikti = Parallel(n_jobs=deney.OUTER_JOBS, backend="loky")(
        delayed(_kat)(s, tr, te) for s, tr, te in isler)
    acc = np.zeros(len(y))
    for te, p in cikti:
        acc[te] += p
    return acc / len(tohumlar)


# --------------------------------------------------------------------------
# Arama uzayı — panel boyutuna göre daraltılır
# --------------------------------------------------------------------------
def uzay(trial, kind: str, n: int) -> dict:
    """Küçük panelde (n<500) kapasite üst sınırı bilinçli olarak düşük tutulur.

    Gerekçe ölçülmüş: 'kapasite paradoksu' (FINAL_STRATEJI §4.1) -- PAH ve CFTR
    ek kapasiteyle aşırı uyum yapıyor. Arama uzayının bunu bilmesi, aramanın
    zamanını zaten kaybedeceği bölgede harcamasını engeller.
    """
    kucuk = n < 500
    hp = {"class_weight": trial.suggest_categorical("class_weight", [False, True])}
    if kind == "lgb":
        hp |= {
            "n_estimators": trial.suggest_int("n_estimators", 150, 900, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 4, 24 if kucuk else 96),
            "min_child_samples": trial.suggest_int("min_child_samples", 3 if kucuk else 5, 40),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.2, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 50.0, log=True),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
            "min_split_gain": trial.suggest_float("min_split_gain", 0.0, 0.5),
        }
    elif kind == "xgb":
        hp |= {
            "n_estimators": trial.suggest_int("n_estimators", 150, 900, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 4 if kucuk else 8),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.2, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 50.0, log=True),
            "min_child_weight": trial.suggest_float("min_child_weight", 0.5, 10.0),
        }
    else:  # cat
        hp |= {
            "n_estimators": trial.suggest_int("n_estimators", 150, 900, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 4 if kucuk else 8),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 30.0, log=True),
        }
    return hp


# --------------------------------------------------------------------------
def panel_verisi(panel: str, frames: dict, schema: dict):
    cfg = RECETE[panel]
    df = frames[panel]
    y = df[core.LABEL_COL].to_numpy(int)
    X = deney.panel_matris(df, schema, aa=cfg["aa"], sabit_at=cfg["sabit_at"])
    return X, y, tuple(cfg["kinds"])


def durust_f1(y, p, panel, tekrar) -> tuple[float, float]:
    return ic_ice_f1(y, p, panel, tekrar=tekrar)


def durust_dagilim(y, p, panel, tekrar) -> np.ndarray:
    """ic_ice_f1 ile AYNI protokol, ama kat kat skorları döndürür.

    Kat sırası tohumdan türediği için iki farklı olasılık vektörü aynı katlarda
    ölçülür -> EŞLEŞTİRİLMİŞ karşılaştırma yapılabilir. Bu şart: CFTR'de tek
    ölçümün sapması ±0.20; eşleştirmeden bakıldığında 0.09'luk bir "kazanç"
    gürültüden ayırt edilemez, eşleştirildiğinde ayırt edilir.
    """
    w = core.fp_weight(y, panel)
    skor = []
    for r in range(tekrar):
        skf = StratifiedKFold(5, shuffle=True, random_state=r)
        for ic, dis in skf.split(p.reshape(-1, 1), y):
            thr, _, _ = core.pick_threshold(y[ic], p[ic], w)
            skor.append(core.projected_f1(y[dis], p[dis], thr, w))
    return np.array(skor)


def panel_ara(panel: str, kind: str, deneme: int, frames, schema, kayit: str | None):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    X, y, kinds = panel_verisi(panel, frames, schema)
    if kind not in kinds:
        print(f"  NOT: {panel} reçetesinde '{kind}' yok ({kinds}); atlanıyor.")
        return None

    print(f"\n{'='*78}\n{panel} — {kind} araması  (n={len(y)}, özellik={X.shape[1]}, "
          f"reçete={'+'.join(kinds)})\n{'='*78}")

    # --- taban çizgisi: mevcut reçete, arama tohumuyla -----------------------
    t0 = time.perf_counter()
    p_taban = oof_proba(X, y, kinds, kind, {}, ARAMA_TOHUMLARI)
    taban_f1, _ = durust_f1(y, p_taban, panel, ARAMA_TEKRAR)
    sure_bir = time.perf_counter() - t0
    print(f"taban çizgisi (mevcut reçete)  dürüst F1 = {taban_f1:.4f}   "
          f"({sure_bir:.1f} sn/deneme)")
    print(f"tahmini süre: {deneme} deneme x {sure_bir:.1f} sn ≈ "
          f"{deneme*sure_bir/60:.1f} dk\n")

    def amac(trial):
        hp = uzay(trial, kind, len(y))
        p = oof_proba(X, y, kinds, kind, hp, ARAMA_TOHUMLARI)
        f1, _ = durust_f1(y, p, panel, ARAMA_TEKRAR)
        return f1

    calisma = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42, n_startup_trials=10),
        study_name=f"{panel}_{kind}",
        storage=(f"sqlite:///{kayit}" if kayit else None),
        load_if_exists=bool(kayit),
    )
    calisma.optimize(amac, n_trials=deneme, show_progress_bar=False)

    print(f"arama bitti — en iyi (arama tohumunda) F1 = {calisma.best_value:.4f} "
          f"(taban {taban_f1:.4f}, fark {calisma.best_value-taban_f1:+.4f})")

    # --- SEÇİM İYİMSERLİĞİ SINAVI -------------------------------------------
    # KURAL (önceden kayıtlı): aday, YALNIZCA arama skoruna göre seçilir --
    # arama birincisi. Doğrulamada birkaç aday deneyip en iyisini almak, bu kez
    # doğrulama tohumlarında kazanan-laneti üretirdi (CFTR smoke koşusunda
    # 3 aday arasından en iyisi +0.094 "kazanç" gösteriyordu; eşleştirilmiş
    # bakışta kazanç yoktu). Diğer adaylar yalnızca BİLGİ amaçlı yazdırılır.
    print("\nDOĞRULAMA — aramanın kullanmadığı CV tohumları "
          f"{DOGRULAMA_TOHUMLARI}, iç içe tekrar={DOGRULAMA_TEKRAR}")
    siralama = sorted([t for t in calisma.trials if t.value is not None],
                      key=lambda t: t.value, reverse=True)[:3]
    if not siralama:
        print("  hiçbir deneme tamamlanmadı."); return None

    p_t = oof_proba(X, y, kinds, kind, {}, DOGRULAMA_TOHUMLARI)
    taban_dag = durust_dagilim(y, p_t, panel, DOGRULAMA_TEKRAR)
    taban_dog, taban_sd = float(taban_dag.mean()), float(taban_dag.std())
    print(f"  {'taban (mevcut reçete)':34} {taban_dog:.4f}  (±{taban_sd:.3f})")

    satirlar, aday_dag = [], None
    for sira, t in enumerate(siralama):
        hp = dict(t.params)
        p = oof_proba(X, y, kinds, kind, hp, DOGRULAMA_TOHUMLARI)
        dag = durust_dagilim(y, p, panel, DOGRULAMA_TEKRAR)
        d = dag - taban_dag                       # EŞLEŞTİRİLMİŞ fark
        kazanma = float((d > 0).mean())
        etiket = (f"#{t.number} ARAMA BİRİNCİSİ" if sira == 0
                  else f"#{t.number} (bilgi amaçlı)")
        print(f"  {etiket:34} {dag.mean():.4f}  (±{dag.std():.3f})  "
              f"eşleşmiş fark {d.mean():+.4f}  kazanma oranı %{100*kazanma:.0f}")
        satirlar.append({"deneme": t.number, "sira": sira, "arama_f1": t.value,
                         "dogrulama_f1": float(dag.mean()),
                         "eslesmis_fark": float(d.mean()),
                         "kazanma_orani": kazanma, "params": hp,
                         "karar_adayi": sira == 0})
        if sira == 0:
            aday_dag, aday_hp = dag, hp

    d = aday_dag - taban_dag
    kazanc, kazanma = float(d.mean()), float((d > 0).mean())
    # Kabul kuralı: eşleştirilmiş ortalama fark gürültü sınırının üstünde OLACAK
    # ve katların çoğunluğunda kazanacak. Tek başına ortalama yeterli değil --
    # birkaç talihli kat ortalamayı tek başına yukarı çekebiliyor.
    esik = max(0.005, 0.10 * taban_sd)
    kabul = (kazanc > esik) and (kazanma >= 0.60)
    print(f"\n  KARAR: eşleşmiş kazanç {kazanc:+.4f} (eşik {esik:.4f}), "
          f"kazanma oranı %{100*kazanma:.0f} (eşik %60) -> "
          f"{'KABUL — reçete güncellenebilir' if kabul else 'KABUL EDİLMEDİ — mevcut reçete korunur'}")
    en_iyi_dog = float(aday_dag.mean())
    en_iyi_hp = aday_hp if kabul else None

    return {"panel": panel, "kind": kind, "n": int(len(y)),
            "taban_arama_f1": taban_f1, "en_iyi_arama_f1": calisma.best_value,
            "taban_dogrulama_f1": taban_dog, "taban_sd": taban_sd,
            "en_iyi_dogrulama_f1": en_iyi_dog, "kazanc": kazanc,
            "kabul_esigi": esik, "kazanma_orani": kazanma, "kabul": bool(kabul),
            "en_iyi_params": en_iyi_hp, "adaylar": satirlar}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default="hepsi",
                    help="MASTER|KANSER|PAH|CFTR|hepsi")
    ap.add_argument("--kind", default="lgb", choices=["lgb", "xgb", "cat"],
                    help="hangi model ailesi aranacak (diğerleri varsayılanda kalır)")
    ap.add_argument("--deneme", type=int, default=60)
    ap.add_argument("--kayit", default=None, help="optuna sqlite dosyası (devam edilebilir)")
    ap.add_argument("--cikti", default="optuna_sonuc.json")
    a = ap.parse_args()

    frames = deney.load_all()
    schema = core.build_schema(frames)
    paneller = core.PANELS if a.panel == "hepsi" else [a.panel]

    sonuclar = []
    for panel in paneller:
        r = panel_ara(panel, a.kind, a.deneme, frames, schema, a.kayit)
        if r:
            sonuclar.append(r)

    with open(a.cikti, "w", encoding="utf-8") as f:
        json.dump(sonuclar, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*78}\nÖZET (dürüst, doğrulama tohumlarında)\n{'='*78}")
    print(f"{'panel':8}{'aile':6}{'taban':>9}{'aranmış':>10}{'kazanç':>9}  karar")
    for r in sonuclar:
        print(f"{r['panel']:8}{r['kind']:6}{r['taban_dogrulama_f1']:9.4f}"
              f"{r['en_iyi_dogrulama_f1']:10.4f}{r['kazanc']:+9.4f}  "
              f"{'KABUL' if r['kabul'] else 'kabul edilmedi'}")
    print(f"\nAyrıntı: {a.cikti}")


if __name__ == "__main__":
    main()
