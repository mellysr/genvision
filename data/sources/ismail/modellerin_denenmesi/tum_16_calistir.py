# -*- coding: utf-8 -*-
"""
tum_16_calistir.py
==================
16 dosyanın (4 panel x 4 algoritma) tamamını sırayla çalıştırır ve ek olarak
4x4'lük PANEL x ALGORİTMA karşılaştırma özetini üretir.

Her dosya zaten kendi ayrıntılı raporunu `testler/<panel>_<model>_sonuclar.txt`
içine yazıyor. Bu betik onları tek tek çağırır (ayarları içe aktararak, alt
süreç açmadan) ve sonuçları tek tabloda toplar.

ÖZET RAPORUN İÇERİĞİ
--------------------
  1. 4x4 MCC matrisi  : her panel için hangi algoritma kazandı
  2. 4x4 maske matrisi : her (panel, algoritma) çiftinin en iyi bit permütasyonu
  3. tablo2 ile karşılaştırma : önceki (doldurmalı) çalışmaya göre MCC değişimi
  4. Panel başına nihai öneri  : algoritma + bit maskesi

ÇALIŞMA SIRASI
--------------
  Ucuzdan pahalıya değil, PAHALIDAN ucuza gidiyoruz: MASTER-Stacking en uzun
  koşu ve bir yapılandırma hatası varsa en başta patlaması iyidir. Ucuz
  koşuların sonunda birikmesi, uzun bir koşunun ortasında hata bulup her şeyi
  baştan almaktan daha iyi.

YARIDA KESİLİRSE (resume)
-------------------------
  Her çift bittiğinde .txt'nin yanına makine okunur bir .json da yazılıyor.
  Betiği yeniden çalıştırmak yeterli: json'u olan çiftler diskten okunup
  ATLANIR, sadece eksik olanlar hesaplanır. Yarım kalan çiftin json'u hiç
  yazılmamış olacağı için o çift baştan koşar — kısmi sonuç riski yok.
  Bir çifti bilerek yeniden koşmak isterseniz ilgili .json'u silin.

ÇALIŞTIRMA
----------
    python tum_16_calistir.py
Çıktı: testler/ozet_4x4_panel_model.txt  (+ 16 adet ayrıntılı rapor ve .json)
"""

import importlib
import time

from bit_permutasyon import deneyi_yurut, maske_metni, sonuc_json_oku
from panel_ayarlari import CIKTI_KLASORU

# Panel ve algoritma sırası — özet tablodaki satır/sütun düzenini belirler.
PANELLER = ["MASTER", "KANSER", "PAH", "CFTR"]
ALGORITMALAR = ["XGBoost", "LightGBM", "RandomForest", "Stacking"]

OZET_YOLU = CIKTI_KLASORU / "ozet_4x4_panel_model.txt"

# tablo2.csv'deki önceki (doldurmalı boru hattının) CV MCC degerleri.
# Karşılaştırma için sabit yazıldı; kaynak: tablo/tablo2.csv
TABLO2_MCC = {
    ("MASTER", "XGBoost"): 0.401, ("MASTER", "LightGBM"): 0.412,
    ("MASTER", "RandomForest"): 0.343, ("MASTER", "Stacking"): 0.396,
    ("KANSER", "XGBoost"): 0.683, ("KANSER", "LightGBM"): 0.663,
    ("KANSER", "RandomForest"): 0.702, ("KANSER", "Stacking"): 0.682,
    ("PAH", "XGBoost"): 0.116, ("PAH", "LightGBM"): 0.164,
    ("PAH", "RandomForest"): 0.204, ("PAH", "Stacking"): 0.000,
    ("CFTR", "XGBoost"): 0.577, ("CFTR", "LightGBM"): 0.571,
    ("CFTR", "RandomForest"): 0.718, ("CFTR", "Stacking"): 0.610,
}


def modul_adi(panel: str, algoritma: str) -> str:
    """('MASTER', 'XGBoost') -> 'master_xgboost'"""
    return f"{panel.lower()}_{algoritma.lower()}"


def calisma_sirasi() -> list[tuple[str, str]]:
    """Pahalı koşuları öne alan çalışma sırasını üretir.

    Stacking her panelde en pahalısı (fit başına 12 taban eğitimi), MASTER da
    en büyük panel. Bu yüzden önce MASTER-Stacking, sonra diğer Stacking'ler,
    en sonda ucuz artırma koşuları.
    """
    pahali = [(p, "Stacking") for p in PANELLER]
    ucuz = [(p, a) for p in PANELLER for a in ALGORITMALAR if a != "Stacking"]
    return pahali + ucuz


def ozet_yaz(sonuc_haritasi: dict, meta_haritasi: dict, gecen_sure: dict) -> None:
    """4x4 panel x algoritma karşılaştırma raporunu yazar."""
    cizgi = "=" * 104
    satirlar: list[str] = []
    ekle = satirlar.append

    ekle(cizgi)
    ekle("  4x4 PANEL x ALGORITMA KARSILASTIRMASI")
    ekle("  (her hucre = o ciftin 15 bit permutasyonu icindeki EN IYI sonucu)")
    ekle(cizgi)
    ekle("")
    ekle("EKSIK VERI : Hicbir modelde doldurma (imputation) yapilmadi.")
    ekle("BIT DUZENI : bit3=AL  bit2=CAT  bit1=EK  bit0=AA")
    ekle("OLCUT      : MCC (dengesiz veride en guvenilir tek sayi), esik 0.50")
    ekle("")

    # ---- 1) MCC matrisi --------------------------------------------------------
    ekle("EN IYI MCC MATRISI")
    ekle("-" * 104)
    ekle(f"{'PANEL':<10}" + "".join(f"{a:>16}" for a in ALGORITMALAR) + f"{'KAZANAN':>18}")
    ekle("-" * 104)
    for panel in PANELLER:
        hucreler = []
        en_iyi_alg, en_iyi_mcc = "-", -2.0
        for alg in ALGORITMALAR:
            sonuclar = sonuc_haritasi.get((panel, alg))
            if not sonuclar:
                hucreler.append(f"{'-':>19}")
                continue
            en_iyi = max(sonuclar, key=lambda r: r.mcc)
            hucreler.append(f"{en_iyi.mcc:>16.3f}")
            if en_iyi.mcc > en_iyi_mcc:
                en_iyi_alg, en_iyi_mcc = alg, en_iyi.mcc
        ekle(f"{panel:<10}" + "".join(hucreler) + f"{en_iyi_alg:>18}")
    ekle("")

    # ---- 2) En iyi bit maskesi matrisi ------------------------------------------
    ekle("EN IYI BIT MASKESI MATRISI")
    ekle("-" * 104)
    ekle(f"{'PANEL':<10}" + "".join(f"{a:>19}" for a in ALGORITMALAR))
    ekle("-" * 104)
    for panel in PANELLER:
        hucreler = []
        for alg in ALGORITMALAR:
            sonuclar = sonuc_haritasi.get((panel, alg))
            if not sonuclar:
                hucreler.append(f"{'-':>19}")
                continue
            en_iyi = max(sonuclar, key=lambda r: r.mcc)
            hucreler.append(f"{maske_metni(en_iyi.maske) + ' ' + en_iyi.etiket:>19}")
        ekle(f"{panel:<10}" + "".join(hucreler))
    ekle("")

    # ---- 3) tablo2 ile karsilastirma -------------------------------------------
    ekle("TABLO2 ILE KARSILASTIRMA (onceki doldurmali boru hatti -> bu calisma)")
    ekle("-" * 104)
    ekle(f"{'PANEL':<10}{'ALGORITMA':<16}{'TABLO2 MCC':>12}{'BU CALISMA':>12}"
         f"{'FARK':>10}{'EN IYI MASKE':>19}{'SURE(sn)':>11}")
    ekle("-" * 104)
    for panel in PANELLER:
        for alg in ALGORITMALAR:
            sonuclar = sonuc_haritasi.get((panel, alg))
            if not sonuclar:
                continue
            en_iyi = max(sonuclar, key=lambda r: r.mcc)
            eski = TABLO2_MCC.get((panel, alg), float("nan"))
            fark = en_iyi.mcc - eski
            ekle(f"{panel:<10}{alg:<16}{eski:>12.3f}{en_iyi.mcc:>12.3f}"
                 f"{fark:>+10.3f}"
                 f"{maske_metni(en_iyi.maske) + ' ' + en_iyi.etiket:>19}"
                 f"{gecen_sure.get((panel, alg), 0.0):>11.0f}")
    ekle("")
    ekle("  Not: tablo2 farkli bir on isleme (doldurmali) ve farkli fold bolmesiyle")
    ekle("       uretilmisti; fark tek basina nedensel kanit degil, yon gostergesidir.")
    ekle("")

    # ---- 4) Panel basina nihai oneri -------------------------------------------
    ekle("PANEL BASINA ONERI")
    ekle("-" * 104)
    for panel in PANELLER:
        adaylar = []
        for alg in ALGORITMALAR:
            sonuclar = sonuc_haritasi.get((panel, alg))
            if sonuclar:
                adaylar.append((alg, max(sonuclar, key=lambda r: r.mcc)))
        if not adaylar:
            continue
        alg, en_iyi = max(adaylar, key=lambda ikili: ikili[1].mcc)
        eski_secim = {"MASTER": "Stacking", "KANSER": "RandomForest",
                      "PAH": "RandomForest", "CFTR": "RandomForest"}[panel]
        degisim = "DEGISTI" if alg != eski_secim else "AYNI"
        ekle(f"  {panel:<8} -> {alg:<14} maske {maske_metni(en_iyi.maske)} "
             f"({en_iyi.etiket})  MCC={en_iyi.mcc:.3f}  F1={en_iyi.f1:.3f}  "
             f"AUPRC={en_iyi.auprc:.3f}")
        ekle(f"  {'':<8}    tablo3'teki secim: {eski_secim} -> {degisim}")
    ekle("")
    ekle(cizgi)

    with open(OZET_YOLU, "w", encoding="utf-8") as dosya:
        dosya.write("\n".join(satirlar) + "\n")

    print(f"\n>> 4x4 ozet rapor yazildi: {OZET_YOLU}")


def main() -> None:
    """16 çifti sırayla koşar; TAMAMLANMIŞ olanları atlar (resume).

    Her çift bittiğinde `testler/<panel>_<model>_sonuclar.json` yazılıyor.
    Koşu yarıda kesilirse (oturum kapanması, makinenin uyuması) betiği yeniden
    çalıştırmak yeterli: json'u olan çiftler diskten okunur, sadece eksikler
    hesaplanır. Yarım kalan çiftin json'u hiç yazılmamış olur, o yüzden
    o çift baştan koşar — kısmi/tutarsız sonuç riski yok.
    """
    sonuc_haritasi: dict = {}
    meta_haritasi: dict = {}
    gecen_sure: dict = {}

    sira = calisma_sirasi()
    toplam_baslangic = time.perf_counter()
    atlanan = 0

    for indeks, (panel, alg) in enumerate(sira, start=1):
        ad = modul_adi(panel, alg)

        # Modülü içe aktar -> AYAR nesnesini al.
        # (Alt süreç yerine import: veri okuma ve kütüphane ısınması paylaşılıyor.)
        modul = importlib.import_module(ad)

        # --- Daha önce tamamlanmış mı? -----------------------------------------
        kayitli = sonuc_json_oku(modul.AYAR.cikti_yolu)
        if kayitli is not None:
            sonuclar, meta = kayitli
            sonuc_haritasi[(panel, alg)] = sonuclar
            meta_haritasi[(panel, alg)] = meta
            gecen_sure[(panel, alg)] = sum(s.sure_sn for s in sonuclar)
            atlanan += 1
            print(f"[{indeks}/{len(sira)}]  {ad}.py  -> ATLANDI (kayitli sonuc bulundu)",
                  flush=True)
            continue

        print(f"\n{'=' * 70}")
        print(f"[{indeks}/{len(sira)}]  {ad}.py")
        print(f"{'=' * 70}", flush=True)

        baslangic = time.perf_counter()
        sonuclar, meta = deneyi_yurut(modul.AYAR)
        gecen_sure[(panel, alg)] = time.perf_counter() - baslangic

        sonuc_haritasi[(panel, alg)] = sonuclar
        meta_haritasi[(panel, alg)] = meta

    toplam = time.perf_counter() - toplam_baslangic
    print(f"\nToplam sure: {toplam / 60:.1f} dakika "
          f"({atlanan} cift kayittan okundu, {len(sira) - atlanan} cift kosuldu)")

    ozet_yaz(sonuc_haritasi, meta_haritasi, gecen_sure)


if __name__ == "__main__":
    main()
