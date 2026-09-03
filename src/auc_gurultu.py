# -*- coding: utf-8 -*-
"""F1 mi AUC mi? — hangi metrikte iyileştirme ÖLÇÜLEBİLİR?

Sorun: tüm arama ve kabul kararlarımız dürüst F1 üzerinden yapıldı. F1 eşik
seçimine aşırı duyarlı (PAH'ta 0.05 kayma 0.062 F1 götürüyor), bu yüzden
gürültüsü yüksek: CFTR'de sapma ±0.171. Böyle bir metrikte küçük gerçek
kazançlar ölçülemez.

Bu script, HİÇBİR ŞEY DEĞİŞTİRMEDEN yalnız tohum değiştirerek iki metriğin
gürültüsünü yan yana koyar. Amaç: arama hedefini gürültüsü düşük olana taşımak.
"""
from __future__ import annotations
import sys, os, json

import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import deney
import kansergen_core as core
from recete import RECETE
from optuna_arama import durust_dagilim
from deney_faz1 import matris, oof

TOHUM_KUMELERI = [(0, 1, 2), (10, 11, 12), (13, 14, 15), (16, 17, 18), (19, 20, 21)]


def main():
    frames = deney.load_all()
    schema = core.build_schema(frames)
    out = {}
    print(f"{'panel':8}{'ölçüm':6}" + "".join(f"{str(t):>16}" for t in TOHUM_KUMELERI)
          + f"{'aralık':>10}")
    print("-" * 110)
    for panel in core.PANELS:
        df = frames[panel]
        y = df[core.LABEL_COL].to_numpy(int)
        X = matris(df, schema, panel, "taban")
        f1s, aucs, aps = [], [], []
        for tohumlar in TOHUM_KUMELERI:
            r = RECETE[panel]
            if r.get("takviye"):
                p = oof(X, y, panel, frames, schema)   # takviyeli yol sabit tohum kullanır
            else:
                p = deney.oof_proba(X, y, r["kinds"], seeds=tohumlar, hp=r.get("hp"))
            f1s.append(float(durust_dagilim(y, p, panel, 20).mean()))
            aucs.append(float(roc_auc_score(y, p)))
            aps.append(float(average_precision_score(y, p)))
        for ad, deger in (("F1", f1s), ("AUC", aucs), ("AUPRC", aps)):
            aralik = max(deger) - min(deger)
            print(f"{panel:8}{ad:6}" + "".join(f"{v:16.4f}" for v in deger)
                  + f"{aralik:10.4f}")
        out[panel] = {"f1": f1s, "auc": aucs, "auprc": aps,
                      "f1_aralik": max(f1s) - min(f1s),
                      "auc_aralik": max(aucs) - min(aucs),
                      "auprc_aralik": max(aps) - min(aps)}
        print("-" * 110)

    print("\nGÜRÜLTÜ KARŞILAŞTIRMASI (tohum değişiminden gelen aralık)")
    print(f"{'panel':8}{'F1 aralığı':>12}{'AUC aralığı':>13}{'AUPRC aralığı':>15}{'F1/AUC oranı':>14}")
    for panel, v in out.items():
        oran = v["f1_aralik"] / max(v["auc_aralik"], 1e-9)
        print(f"{panel:8}{v['f1_aralik']:12.4f}{v['auc_aralik']:13.4f}"
              f"{v['auprc_aralik']:15.4f}{oran:14.1f}x")
    json.dump(out, open("auc_gurultu.json", "w"), indent=2)


if __name__ == "__main__":
    main()
