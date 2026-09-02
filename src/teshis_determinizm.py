"""
Determinizm denetimi — şartname 7.5 gereği.

"Yarışma jürisi, finale kalan takımların kodlarını tekrar çalıştırmasını ve beyan
ettikleri sonuçları bulmalarını isteme yetkisine sahiptir."

Beyan ettiğimiz sayı, kod yeniden çalıştırıldığında birebir çıkmalı. İki risk var:
  1. Model eğitimi tohum sabitlenmesine rağmen thread sayısına duyarlı olabilir
     (LightGBM/XGBoost'ta paralel histogram indirgemesi kayan nokta toplama
     sırasını değiştirir).
  2. OOF üretimi joblib ile paralel koşuyor; kat sonuçlarının birleştirilme sırası
     sabit olmalı.

Bu script ikisini de sınar: aynı girdiyle iki bağımsız koşumun ürettiği
olasılıkların ve eşiklerin birebir aynı olup olmadığını ölçer.

    python3 teshis_determinizm.py            # OOF + eşik tekrarlanabilirliği
    python3 teshis_determinizm.py --tahmin   # kayıtlı artefaktla tahmin tekrarı
"""
from __future__ import annotations
import argparse
import warnings

import numpy as np
import pandas as pd

import deney
import kansergen_core as core
from recete import RECETE

warnings.filterwarnings("ignore")


def oof_tekrar(panel, frames, schema):
    """train2.py'ın kullandığı YOLU birebir tekrarlar (takviye dahil).

    Takviyeli paneller ayrı bir kod yolundan geçtiği için (oof_takviyeli),
    determinizm onların üzerinde de sınanmalı; aksi hâlde üretimde kullanılmayan
    bir yol test edilmiş olur.
    """
    r = RECETE[panel]
    df = frames[panel]
    y = df[core.LABEL_COL].to_numpy(int)
    X = deney.panel_matris(df, schema, aa=r["aa"], sabit_at=r["sabit_at"])
    w = core.fp_weight(y, panel)

    if r.get("takviye"):
        from deney_cftr import oof_takviyeli
        dm = frames["MASTER"]
        XM = deney.panel_matris(dm, schema, aa=r["aa"], sabit_at=False).reindex(
            columns=X.columns)
        yM = dm[core.LABEL_COL].to_numpy(int)
        idM = dm[core.ID_COL].to_numpy()
        ids = df[core.ID_COL].to_numpy()
        kos = lambda: oof_takviyeli(X, y, ids, XM, yM, idM, "temiz")
    else:
        # DİKKAT: hp (Optuna ile kabul edilen panel parametreleri) buraya da
        # geçmeli. Aksi hâlde determinizm denetimi, DAĞITILAN modelden farklı bir
        # modeli sınar -- KANSER'de eşik 0.75 yerine 0.755 çıkıyordu.
        kos = lambda: deney.oof_proba(X, y, r["kinds"], hp=r.get("hp"))

    p1, p2 = kos(), kos()
    t1 = core.pick_threshold(y, p1, w)[0]
    t2 = core.pick_threshold(y, p2, w)[0]
    return float(np.abs(p1 - p2).max()), t1, t2


def tahmin_tekrar(art="./artefakt", test="./test_smoke"):
    import predict2
    schema = core.load_json(f"{art}/schema.json")
    RC = core.load_json(f"{art}/recete.json")
    files = predict2.find_test_files(test)
    out = {}
    for panel, path in files.items():
        d = pd.read_csv(path)
        a = predict2.predict_panel(d, panel, schema, RC[panel], art)
        b = predict2.predict_panel(d, panel, schema, RC[panel], art)
        out[panel] = float(np.abs(a - b).max())
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tahmin", action="store_true")
    args = ap.parse_args()

    if args.tahmin:
        print("Kayıtlı artefaktla tahmin tekrarlanabilirliği")
        print(f"{'panel':8}{'maks olasılık farkı':>22}{'sonuç':>10}")
        print("-" * 40)
        for panel, fark in tahmin_tekrar().items():
            print(f"{panel:8}{fark:22.3e}{'AYNI' if fark == 0 else 'FARKLI':>10}")
    else:
        frames = deney.load_all()
        schema = core.build_schema(frames)
        print("OOF ve eşik tekrarlanabilirliği (aynı girdi, iki bağımsız koşum)")
        print(f"{'panel':8}{'maks olasılık farkı':>22}{'eşik 1':>9}{'eşik 2':>9}{'sonuç':>10}")
        print("-" * 58)
        hepsi_ayni = True
        for panel in core.PANELS:
            fark, t1, t2 = oof_tekrar(panel, frames, schema)
            ayni = (fark == 0.0) and (t1 == t2)
            hepsi_ayni &= ayni
            print(f"{panel:8}{fark:22.3e}{t1:9.3f}{t2:9.3f}"
                  f"{'AYNI' if ayni else 'FARKLI':>10}", flush=True)
        print()
        print("SONUÇ:", "deterministik — jüri tekrarında aynı sayı çıkar." if hepsi_ayni
              else "DETERMİNİSTİK DEĞİL — beyan edilen sayı tekrarda tutmayabilir.")
