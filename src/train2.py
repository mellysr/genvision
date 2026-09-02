"""
KanserGen - eğitim ve kalibrasyon (panel-bazlı reçeteli sürüm).

    python train2.py --data ./veri --out ./artefakt

Eski train.py'den farkları:
  1. Panel başına farklı model ailesi ve özellik seti (bkz. recete.py) --
     ölçümle seçildi, her panele aynı boru hattı uygulanmıyor.
  2. Eşik iyimserliği raporlanıyor: eşiğin aynı veride seçilmesinin yarattığı
     şişme iç içe protokolle ölçülüp artefakta yazılıyor.
  3. Artefakt formatı joblib (LightGBM dışı modelleri de saklayabilmek için).
  4. Panel başına kullanılan özellik listesi saklanıyor -- final günü test
     matrisi birebir aynı kolon sırasıyla kurulsun diye.

FİNAL GÜNÜ BU SCRIPT ÇALIŞTIRILMAZ; sadece predict2.py çalıştırılır.
"""
from __future__ import annotations
import argparse, os, sys, time

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import deney
import kansergen_core as core
from recete import RECETE, SEEDS
from teshis_iyimserlik import ic_ice_f1


def _sim_pos_rate(y, p, thr, panel, n_sim=200, seed=0):
    """Test kompozisyonunda yeniden örnekleyip sabit eşiğin pozitif oranını ölçer."""
    rng = np.random.default_rng(seed)
    n_pat, n_ben = core.TEST_COMP[panel]
    ip, ib = np.where(y == 1)[0], np.where(y == 0)[0]
    out = []
    for _ in range(n_sim):
        idx = np.concatenate([rng.choice(ip, n_pat, True), rng.choice(ib, n_ben, True)])
        out.append(float((p[idx] >= thr).mean()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="./veri")
    ap.add_argument("--out", default="./artefakt")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()

    frames = {p: core.load_panel(os.path.join(args.data, f"YARISMA_TRAIN_{p}.csv"))
              for p in core.PANELS}
    schema = core.build_schema(frames)
    core.save_json(schema, os.path.join(args.out, "schema.json"))
    print(f"Şema: {len(schema['features'])} özellik, "
          f"{len(schema['cat_cols'])} kategorik")

    meta, lines = {}, []
    for panel in core.PANELS:
        r = RECETE[panel]
        df = frames[panel]
        y = df[core.LABEL_COL].to_numpy(int)
        X = deney.panel_matris(df, schema, aa=r["aa"], sabit_at=r["sabit_at"])
        w = core.fp_weight(y, panel)

        # --- OOF: eşik ve beklenti için ---
        if r.get("takviye"):
            # CFTR: MASTER satırlarıyla takviye. Doğrulama katındaki Variant_ID'ler
            # MASTER'dan çıkarılır -- bu kalkan olmadan kazanç sahte çıkıyor
            # (ölçüm: dürüst F1 0.679 -> 0.624, bkz. recete.py).
            from deney_cftr import oof_takviyeli
            dm = frames["MASTER"]
            XM = deney.panel_matris(dm, schema, aa=r["aa"], sabit_at=False)
            XM = XM.reindex(columns=X.columns)
            p = oof_takviyeli(X, y, df[core.ID_COL].to_numpy(), XM,
                              dm[core.LABEL_COL].to_numpy(int),
                              dm[core.ID_COL].to_numpy(), "temiz", r.get("hp"))
        else:
            p = deney.oof_proba(X, y, r["kinds"], hp=r.get("hp"))
        thr, exp_f1, band = core.pick_threshold(y, p, w)
        q, exp_f1_rate = core.pick_rate(y, p, panel)
        lo, hi = core.bootstrap_ci(y, p, thr, panel)
        durust, durust_sd = ic_ice_f1(y, p, panel)

        # Sabit eşiğin TEST kompozisyonunda üreteceği pozitif oran.
        # 'auto' modunun koruması buna göre yapılmalı; rate_target'a göre DEĞİL.
        # (rate_target F1-optimal seçim oranıdır ve beklenen prevalanstan çok daha
        #  yüksek olabilir -- PAH'ta %49'a karşı %29. İkisini karşılaştırmak sigortayı
        #  hiçbir kayma yokken tetikleyebiliyordu.)
        beklenen_pos = float(np.mean(_sim_pos_rate(y, p, thr, panel)))

        meta[panel] = {
            "kinds": list(r["kinds"]), "aa": r["aa"], "sabit_at": r["sabit_at"],
            "hp": r.get("hp"),
            "takviye": bool(r.get("takviye")),
            "transduktif": bool(r.get("transduktif")),
            "features": list(X.columns),
            "threshold": round(float(thr), 3),
            "threshold_band": [round(band[0], 3), round(band[1], 3)],
            "rate_target": round(float(q), 3),
            "expected_pos_rate": round(beklenen_pos, 4),
            "expected_f1_reported": round(float(exp_f1), 4),
            "expected_f1_honest": round(float(durust), 4),
            "expected_f1_honest_sd": round(float(durust_sd), 4),
            "optimism": round(float(exp_f1 - durust), 4),
            "expected_f1_rate": round(float(exp_f1_rate), 4),
            "expected_f1_ci90": [round(float(lo), 4), round(float(hi), 4)],
            "roc_auc_oof": round(float(roc_auc_score(y, p)), 4),
            "pr_auc_oof": round(float(average_precision_score(y, p)), 4),
            "fp_weight": round(float(w), 3),
            "train_prior": round(float(y.mean()), 4),
            "test_prior": round(core.TEST_COMP[panel][0] / sum(core.TEST_COMP[panel]), 4),
            "n_train": int(len(y)), "n_features": int(X.shape[1]),
        }
        pd.DataFrame({core.ID_COL: df[core.ID_COL].values, "y": y, "p_oof": p}).to_csv(
            os.path.join(args.out, f"oof_{panel}.csv"), index=False)

        # --- nihai modeller: tüm veri, çoklu tohum ---
        # Nihai fit'te doğrulama katı yok; CV'deki kalkan yalnızca ölçümü dürüst
        # tutmak içindi. Bu yüzden burada TÜM MASTER satırları kullanılır.
        Xfit, yfit = X, y
        if r.get("takviye"):
            dm = frames["MASTER"]
            XM = deney.panel_matris(dm, schema, aa=r["aa"], sabit_at=False)
            XM = XM.reindex(columns=X.columns)
            Xfit = pd.concat([X, XM], ignore_index=True)
            yfit = np.concatenate([y, dm[core.LABEL_COL].to_numpy(int)])
            print(f"          takviye: +{len(XM)} MASTER satırı "
                  f"(eğitim n={len(yfit)})")
        Xf = Xfit.astype("float64")
        y_fit = yfit
        n_pos, n_neg = int((y_fit == 1).sum()), int((y_fit == 0).sum())
        for kind in r["kinds"]:
            for s in SEEDS:
                m = deney.make_model(kind, s, n_pos, n_neg, False,
                                     (r.get("hp") or {}).get(kind))
                m.fit(Xf.values if kind == "cat" else Xf, y_fit)
                joblib.dump(m, os.path.join(args.out, f"model_{panel}_{kind}_seed{s}.joblib"))

        line = (f"[{panel:7s}] n={len(y):5d} özellik={X.shape[1]:4d} "
                f"model={'+'.join(r['kinds'])}{' +AA' if r['aa'] else ''}\n"
                f"          AUC={meta[panel]['roc_auc_oof']:.4f}  eşik={thr:.2f} "
                f"(band {band[0]:.2f}-{band[1]:.2f})  oran hedefi=%{100*q:.0f}\n"
                f"          beklenen test F1: DÜRÜST={durust:.3f} (±{durust_sd:.3f})  "
                f"[raporlanan {exp_f1:.3f}, iyimserlik {exp_f1-durust:+.3f}]")
        print(line, flush=True); lines.append(line)

    ort_durust = float(np.mean([meta[p]["expected_f1_honest"] for p in core.PANELS]))
    ort_rapor = float(np.mean([meta[p]["expected_f1_reported"] for p in core.PANELS]))
    meta["_meta"] = {"seeds": list(SEEDS),
                     "panel_mean_f1_honest": round(ort_durust, 4),
                     "panel_mean_f1_reported": round(ort_rapor, 4)}
    core.save_json(meta, os.path.join(args.out, "recete.json"))

    tail = (f"\nDÖRT PANEL ORTALAMASI (yarışma skorunun %90'ı):\n"
            f"   DÜRÜST beklenti (eşik dışarıda seçilmiş) -> {ort_durust:.3f}\n"
            f"   raporlanan (eşik aynı veride seçilmiş)   -> {ort_rapor:.3f}\n"
            f"   Rapora/sunuma DÜRÜST olanı yazın.\n"
            f"\nSüre: {time.time()-t0:.0f} sn")
    print(tail)
    with open(os.path.join(args.out, "egitim_raporu.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + tail + "\n")


if __name__ == "__main__":
    main()
