# -*- coding: utf-8 -*-
"""Panel metrik özeti — F1'in yanında MCC ve AUPRC (Şartname 7.3).

    python3 panel_metrikleri.py            # ekrana + artefakt/panel_metrikleri.md

Şartname 7.3: sıralama patojenik-odaklı F1 ile yapılır, ancak "MCC gibi ek
istatistiksel metriklere de başvurulabilecektir". PDR de F1 + MCC + AUPRC
raporluyordu; bizim `egitim_raporu.txt` yalnız F1 ve ROC-AUC veriyordu.

Bu script OOF olasılıklarından (artefakt/oof_<PANEL>.csv) eksik metrikleri
üretir; yeniden eğitim gerekmez. İki eşikte hesaplar:
  - reçetedeki KALİBRE eşik (final günü kullanılan)
  - MCC-optimal eşik (metrik değişirse ne kaybederiz?)
"""
from __future__ import annotations
import os, sys

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, matthews_corrcoef,
                             roc_auc_score, f1_score)


def projected_mcc(y: np.ndarray, p: np.ndarray, thr: float, w: float) -> float:
    """MCC'nin TEST kompozisyonuna taşınmış hâli.

    projected_f1 ile aynı mantık: eğitimde ölçülen benign davranışı, test
    setindeki benign bolluğuna ölçeklenir (FP ve TN, w katsayısıyla çarpılır).
    Eğitim dağılımında hesaplanan MCC yarışma koşulunu temsil etmez -- eğitimde
    benign %17-31, testte %71-86.
    """
    yh = (p >= thr).astype(int)
    tp = float(((yh == 1) & (y == 1)).sum())
    fn = float(((yh == 0) & (y == 1)).sum())
    fp = float(((yh == 1) & (y == 0)).sum()) * w
    tn = float(((yh == 0) & (y == 0)).sum()) * w
    payda = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return float((tp * tn - fp * fn) / payda) if payda > 0 else 0.0

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kansergen_core as core

ART = "./artefakt"


def main():
    RC = core.load_json(os.path.join(ART, "recete.json"))
    satirlar = []
    print(f"{'panel':8}{'eşik':>7}{'F1(test)':>10}{'MCC(t)':>8}{'AUPRC':>8}{'ROC-AUC':>9}"
          f"{'MCC-opt eşik':>14}{'MCC-opt':>10}{'MCC kaybı':>11}")
    print("-" * 84)
    for panel in core.PANELS:
        d = pd.read_csv(os.path.join(ART, f"oof_{panel}.csv"))
        y, p = d["y"].to_numpy(int), d["p_oof"].to_numpy(float)
        w = core.fp_weight(y, panel)
        thr = RC[panel]["threshold"]

        yh = (p >= thr).astype(int)
        f1_test = core.projected_f1(y, p, thr, w)      # test kompozisyonuna taşınmış
        mcc = matthews_corrcoef(y, yh)
        ap = average_precision_score(y, p)
        auc = roc_auc_score(y, p)

        izgara = np.linspace(0.01, 0.99, 197)
        mccs = np.array([matthews_corrcoef(y, (p >= t).astype(int)) for t in izgara])
        t_mcc = float(izgara[int(mccs.argmax())])
        f1_mcc_esikte = core.projected_f1(y, p, t_mcc, w)

        # ASIL KARŞILAŞTIRMA: test kompozisyonuna taşınmış MCC
        pmcc = np.array([projected_mcc(y, p, t, w) for t in izgara])
        t_pmcc = float(izgara[int(pmcc.argmax())])
        mcc_test = projected_mcc(y, p, thr, w)

        satirlar.append(dict(panel=panel, esik=thr, f1_test=f1_test, mcc=mcc,
                             mcc_test=mcc_test, auprc=ap, auc=auc, mcc_esik=t_mcc,
                             pmcc_esik=t_pmcc, pmcc_opt=float(pmcc.max()),
                             mcc_opt=float(mccs.max()),
                             f1_kaybi=f1_test - f1_mcc_esikte))
        print(f"{panel:8}{thr:7.3f}{f1_test:10.3f}{mcc_test:8.3f}{ap:8.3f}{auc:9.3f}"
              f"{t_pmcc:14.3f}{pmcc.max():10.3f}{mcc_test-pmcc.max():+10.3f}")

    ort = {k: float(np.mean([s[k] for s in satirlar]))
           for k in ("f1_test", "mcc", "mcc_test", "auprc", "auc")}
    print("-" * 84)
    print(f"{'ORTALAMA':8}{'':7}{ort['f1_test']:10.3f}{ort['mcc_test']:8.3f}"
          f"{ort['auprc']:8.3f}{ort['auc']:9.3f}")

    with open(os.path.join(ART, "panel_metrikleri.md"), "w", encoding="utf-8") as f:
        f.write("# Panel metrikleri (OOF)\n\n"
                "Şartname 7.3 sıralamayı patojenik-odaklı F1 ile yapar ama MCC gibi\n"
                "ek metriklere başvurabileceğini söyler. Aşağıdaki F1 sütunu test\n"
                "kompozisyonuna taşınmış (projected) değerdir; MCC ve AUPRC eğitim\n"
                "dağılımındaki OOF tahminlerinden hesaplanmıştır.\n\n"
                "| Panel | Kalibre eşik | F1 (test'e taşınmış) | MCC (test'e taşınmış) | "
                "MCC (eğitim dağ.) | AUPRC | ROC-AUC | MCC-optimal eşik | MCC kaybı |\n"
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|\n")
        for s in satirlar:
            f.write(f"| {s['panel']} | {s['esik']:.3f} | {s['f1_test']:.3f} | "
                    f"{s['mcc_test']:.3f} | {s['mcc']:.3f} | {s['auprc']:.3f} | "
                    f"{s['auc']:.3f} | {s['pmcc_esik']:.3f} | "
                    f"{s['mcc_test']-s['pmcc_opt']:+.3f} |\n")
        f.write(f"| **ORTALAMA** | | **{ort['f1_test']:.3f}** | {ort['mcc_test']:.3f} | "
                f"{ort['mcc']:.3f} | {ort['auprc']:.3f} | {ort['auc']:.3f} | | |\n\n")
        f.write("**MCC kaybı** sütunu: şartname sıralamayı MCC'ye çevirirse, F1 için\n"
                "seçtiğimiz eşikle o panelin ulaşılabilir en iyi MCC'si arasındaki fark.\n"
                "Sıfıra yakın değerler iki metriğin çatışmadığını gösterir.\n\n"
                "DİKKAT: MCC de F1 gibi TEST kompozisyonuna taşınarak hesaplanmalıdır.\n"
                "Eğitim dağılımında hesaplanan MCC (ayrı sütun) yarışma koşulunu temsil\n"
                "etmez — eğitimde benign %17-31, testte %71-86'dır.\n")
    print(f"\nYazıldı: {ART}/panel_metrikleri.md")


if __name__ == "__main__":
    main()
