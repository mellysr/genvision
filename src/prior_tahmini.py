"""
Final günü test priorünü ETİKETSİZ test setinden tahmin etme (kantifikasyon).

NEDEN GEREKLİ
Bütün eşik kalibrasyonumuz şartname Bölüm 3.2'deki test kompozisyonuna dayanıyor
(MASTER 500/3000 vb.). Ama şartname bu sayıları "yaklaşık" diye veriyor. Gerçek
oran farklıysa eşik kayar ve F1 düşer -- ölçüldü: prior varsayımı %14 iken gerçek
%25 ise MASTER'da kayıp belirgin.

Final günü elimizde ETİKETSİZ test seti olacak. Etiketler olmasa da sınıf ORANI
tahmin edilebilir: bu, literatürde "quantification / prior shift estimation"
problemidir.

YÖNTEM: ACC (Adjusted Classify and Count) -- Forman (2008).
    Bir t eşiğinde modelin test setinde ürettiği pozitif oran:
        p_gozlenen = pi * TPR(t) + (1 - pi) * FPR(t)
    TPR ve FPR eğitim OOF'undan bilinir. Denklem pi için çözülür:
        pi_tahmin = (p_gozlenen - FPR) / (TPR - FPR)
Bu, olasılıkların KALİBRE olmasını gerektirmez -- yalnızca sıralamanın eğitim ve
test arasında benzer davranmasını gerektirir. SLD (Saerens ve ark. 2002) EM
tabanlı alternatiftir ama kalibre olmayan sınıflandırıcılarda bozulur; bizim
olasılıklarımız kalibre değil (ölçüldü), o yüzden ACC tercih edildi.

Sağlamlık için tek bir eşik yerine bir eşik ARALIĞINDA tahmin yapılıp medyan
alınır (TPR-FPR farkının büyük olduğu eşikler daha güvenilirdir).
"""
from __future__ import annotations

import numpy as np

import kansergen_core as core

# TPR-FPR farkı bu değerin altındaysa o eşik tahmin için kullanılmaz
# (payda sıfıra yaklaşınca tahmin patlar).
MIN_AYRIM = 0.20


def tpr_fpr(y: np.ndarray, p: np.ndarray, t: float) -> tuple[float, float]:
    yh = p >= t
    pos, neg = (y == 1), (y == 0)
    tpr = float(yh[pos].mean()) if pos.any() else 0.0
    fpr = float(yh[neg].mean()) if neg.any() else 0.0
    return tpr, fpr


def acc_prior(y_oof: np.ndarray, p_oof: np.ndarray, p_test: np.ndarray,
              esikler: np.ndarray | None = None) -> float:
    """Etiketsiz test olasılıklarından patojenik oranını tahmin eder."""
    if esikler is None:
        esikler = np.linspace(0.05, 0.95, 46)
    tahminler = []
    for t in esikler:
        tpr, fpr = tpr_fpr(y_oof, p_oof, t)
        if tpr - fpr < MIN_AYRIM:
            continue
        pi = (float((p_test >= t).mean()) - fpr) / (tpr - fpr)
        tahminler.append(min(max(pi, 0.0), 1.0))
    if not tahminler:
        return float("nan")
    return float(np.median(tahminler))


def esik_sec_priorla(y_oof: np.ndarray, p_oof: np.ndarray, pi_test: float) -> tuple[float, float]:
    """Verilen test priorüne göre beklenen F1'i maksimize eden eşik.

    core.fp_weight paneldeki SABİT TEST_COMP'u kullanır; burada prior dışarıdan
    geldiği için ağırlık yeniden hesaplanır.
    """
    pi_tr = float((y_oof == 1).mean())
    r_te = (1 - pi_test) / max(pi_test, 1e-9)
    r_tr = (1 - pi_tr) / max(pi_tr, 1e-9)
    w = r_te / r_tr
    return core.pick_threshold(y_oof, p_oof, w)[:2]


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    import pandas as pd
    from sklearn.metrics import f1_score

    print("ACC prior tahmini -- simülasyon denetimi")
    print("Test seti şartnamedeki orandan SAPARSA ne olur?\n")
    print(f"{'panel':8}{'gerçek pi':>10}{'ACC tahmin':>12}{'hata':>8}"
          f"{'F1 (sabit eşik)':>17}{'F1 (uyarlanan)':>16}{'kazanç':>9}")
    print("-" * 80)

    toplam = {"sabit": [], "uyar": []}
    for panel in core.PANELS:
        d = pd.read_csv(f"artefakt/oof_{panel}.csv")
        y = d["y"].to_numpy(int)
        p = d["p_oof"].to_numpy(float)
        n_pat, n_ben = core.TEST_COMP[panel]
        varsayilan = n_pat / (n_pat + n_ben)
        thr_sabit, _ = esik_sec_priorla(y, p, varsayilan)

        for gercek in [varsayilan * 0.6, varsayilan, varsayilan * 1.8]:
            rng = np.random.default_rng(0)
            ip, ib = np.where(y == 1)[0], np.where(y == 0)[0]
            n = n_pat + n_ben
            k = int(round(gercek * n))
            f_s, f_u, tahminler = [], [], []
            for _ in range(120):
                idx = np.concatenate([rng.choice(ip, k, True), rng.choice(ib, n - k, True)])
                yv, pv = y[idx], p[idx]
                pi_hat = acc_prior(y, p, pv)
                tahminler.append(pi_hat)
                thr_u, _ = esik_sec_priorla(y, p, pi_hat)
                f_s.append(f1_score(yv, (pv >= thr_sabit).astype(int), zero_division=0))
                f_u.append(f1_score(yv, (pv >= thr_u).astype(int), zero_division=0))
            th = float(np.mean(tahminler))
            print(f"{panel:8}{gercek:10.3f}{th:12.3f}{th-gercek:+8.3f}"
                  f"{np.mean(f_s):17.3f}{np.mean(f_u):16.3f}{np.mean(f_u)-np.mean(f_s):+9.3f}")
            toplam["sabit"].append(np.mean(f_s))
            toplam["uyar"].append(np.mean(f_u))
        print()
    print(f"{'TÜM SENARYOLAR ORTALAMASI':32}{np.mean(toplam['sabit']):17.3f}"
          f"{np.mean(toplam['uyar']):16.3f}{np.mean(toplam['uyar'])-np.mean(toplam['sabit']):+9.3f}")
