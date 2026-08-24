# -*- coding: utf-8 -*-
"""
panel_ayarlari.py
=================
Dört panelin (MASTER / KANSER / PAH / CFTR) VERİYE BAĞLI ayarlarını tek yerde
toplar. Algoritmaya bağlı ayarlar burada DEĞİL, ilgili
`<panel_adi>_<model_adi>.py` dosyasının içindedir.

Bu ayrımın sebebi: çapraz doğrulama şeması panelin BOYUTUNA bağlıdır
(kaç örnek, kaç negatif), kullanılan algoritmaya değil. Aynı paneli dört farklı
algoritmayla karşılaştırırken CV şemasının birebir aynı kalması şart —
aksi hâlde skor farkının algoritmadan mı bölmeden mi geldiği bilinemez.

CV ŞEMASI SEÇİM MANTIĞI
-----------------------
Panel küçüldükçe tek bir 5-katlı bölmenin sonucu şansa daha çok bağlanıyor,
bu yüzden tekrar sayısını artırıyoruz (RepeatedStratifiedKFold):

    MASTER  2931 ornek, 782 negatif  -> 5 kat x 1 tekrar  (=  5 fit)
    PAH      372 ornek,  62 negatif  -> 5 kat x 3 tekrar  (= 15 fit)
    KANSER   388 ornek, 120 negatif  -> 5 kat x 3 tekrar  (= 15 fit)
    CFTR     111 ornek,  21 negatif  -> 5 kat x 5 tekrar  (= 25 fit)

Katman sayısı hepsinde 5: CFTR'de 21 negatif var, 5 kata bölününce kat başına
~4 negatif düşüyor. Daha fazla katman (10 gibi) kat başına 2 negatif bırakıp
MCC'yi anlamsız kılardı; daha az katman (3) ise eğitim setini gereksiz küçültürdü.
"""

from dataclasses import dataclass
from pathlib import Path

# Proje kökü: bu dosya nerede duruyorsa orası. Betikler hangi dizinden
# çağrılırsa çağrılsın yollar bozulmasın diye mutlak yol kullanıyoruz.
KOK = Path(__file__).resolve().parent
EGITIM_KLASORU = KOK / "train_sets"
CIKTI_KLASORU = KOK / "testler"
CIKTI_KLASORU.mkdir(exist_ok=True)


@dataclass(frozen=True)
class PanelProfili:
    """Bir panelin veriye bağlı sabitleri."""

    ad: str                # Rapor başlığında görünen isim: 'MASTER'
    dosya_adi: str         # train_sets altındaki CSV
    n_katman: int          # StratifiedKFold katman sayısı
    n_tekrar: int          # kaç kez tekrarlanacak
    aciklama: str          # panelin tek satırlık profili

    @property
    def csv_yolu(self) -> str:
        return str(EGITIM_KLASORU / self.dosya_adi)


PANELLER: dict[str, PanelProfili] = {
    "MASTER": PanelProfili(
        ad="MASTER",
        dosya_adi="YARISMA_TRAIN_MASTER.csv",
        n_katman=5,
        n_tekrar=1,
        aciklama="2931 ornek, 2149/782 (2.75:1), ~%55 eksik - en buyuk panel",
    ),
    "KANSER": PanelProfili(
        ad="KANSER",
        dosya_adi="YARISMA_TRAIN_KANSER.csv",
        n_katman=5,
        n_tekrar=3,
        aciklama="388 ornek, 268/120 (2.23:1), ~%57 eksik - en yuksek eksiklik",
    ),
    "PAH": PanelProfili(
        ad="PAH",
        dosya_adi="YARISMA_TRAIN_PAH.csv",
        n_katman=5,
        n_tekrar=3,
        aciklama="372 ornek, 310/62 (5.00:1), ~%55 eksik - en dengesiz panel",
    ),
    "CFTR": PanelProfili(
        ad="CFTR",
        dosya_adi="YARISMA_TRAIN_CFTR.csv",
        n_katman=5,
        n_tekrar=5,
        aciklama="111 ornek, 90/21 (4.29:1), ~%30 eksik - en kucuk panel",
    ),
}


def rapor_yolu(panel_adi: str, model_adi: str) -> str:
    """testler/<panel>_<model>_sonuclar.txt yolunu uretir (hepsi kucuk harf)."""
    return str(CIKTI_KLASORU / f"{panel_adi.lower()}_{model_adi.lower()}_sonuclar.txt")
