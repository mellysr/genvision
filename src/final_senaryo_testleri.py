"""KanserGen - FİNAL GÜNÜ SENARYO TEST TAKIMI.

    python3 final_senaryo_testleri.py                 # hepsini koştur
    python3 final_senaryo_testleri.py --sadece id_    # ismi eşleşenleri koştur
    python3 final_senaryo_testleri.py --script predict2.py

NEDEN: final günü `predict2.py` tek sefer, süre baskısı altında, HİÇ GÖRÜLMEMİŞ
bir test CSV'siyle çalışacak. O dosyanın nasıl geleceğini bilmiyoruz: kolon
sırası değişebilir, Excel'den geçip ondalık virgülle gelebilir, ID kolonu
yeniden adlandırılmış olabilir, bir panel eksik olabilir. Bu takım o durumların
her birini SENTETİK olarak üretir, scripti gerçekten koşturur ve çıktının
yarışma formatına uygunluğunu denetler.

Bu bir birim testi değil, UÇTAN UCA dayanıklılık testidir: her senaryo için
`python3 <script> --test <senaryo_dizini> --out <cikti>` alt süreç olarak
koşturulur; yani final günü yazılacak komutun aynısı.

DENETLENENLER (her senaryoda)
  - çıkış kodu (beklenen: 'gecmeli' senaryolarda 0)
  - tahmin_<PANEL>.csv üretildi mi
  - kolonlar tam olarak [Variant_ID, Label] mi
  - Label yalnızca {0,1} mi (olasılık sızmış mı)
  - satır sayısı girdiyle birebir aynı mı
  - Variant_ID kümesi girdiyle birebir aynı mı (sıra dahil)
  - NaN / boş hücre var mı
  - süre

BEKLENTİ TÜRLERİ
  'gecmeli' : çıkış kodu 0 ve tüm gönderimler geçerli
  'kismi'   : çıkış kodu 2 (koşum temiz değil) AMA üretilen gönderimler geçerli
              -- ör. bir panelin test dosyası yoksa diğer üçü yine üretilmeli
  'hata'    : script yüksek sesle durmalı; sessizce yanlış çıktı üretmemeli
"""
from __future__ import annotations
import argparse, os, shutil, subprocess, sys, time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kansergen_core as core

KOK = os.path.dirname(os.path.abspath(__file__))
VERI = os.path.join(KOK, "veri")
CALISMA = os.path.join(KOK, "senaryo")
ID, LBL = core.ID_COL, core.LABEL_COL

# Senaryo başına satır sayısı: şartnamedeki test kompozisyonunun ölçeği.
# Küçük tutuluyor çünkü 28 senaryo x 4 panel koşacak.
ORNEK = {"MASTER": 350, "KANSER": 120, "PAH": 100, "CFTR": 40}


# ==========================================================================
# Temel: eğitim verisinden "test gibi görünen" bir çerçeve üret
# ==========================================================================
def taban_cerceve(panel: str, n: int | None = None, prior: float | None = None,
                  seed: int = 0) -> pd.DataFrame:
    """Eğitim panelinden test kompozisyonunda örnekleme yapar, Label'ı ATAR.

    prior verilmezse şartnamedeki test priorü kullanılır. Etiketler döndürülmez;
    modeller bu satırları eğitimde görmüştür, buradaki amaç skor ölçmek değil
    BORU HATTININ ÇALIŞMASI. Doğruluk ölçümü dogrulama_holdout.py'nin işi.
    """
    df = pd.read_csv(os.path.join(VERI, f"YARISMA_TRAIN_{panel}.csv"))
    y = df[LBL].to_numpy(int)
    n_pat_te, n_ben_te = core.TEST_COMP[panel]
    if prior is None:
        prior = n_pat_te / (n_pat_te + n_ben_te)
    n = n or ORNEK[panel]
    rng = np.random.default_rng(seed)
    ip, ib = np.where(y == 1)[0], np.where(y == 0)[0]
    k_pat = int(round(prior * n))
    idx = np.concatenate([
        rng.choice(ip, k_pat, replace=True),
        rng.choice(ib, n - k_pat, replace=True),
    ])
    rng.shuffle(idx)
    out = df.iloc[idx].drop(columns=[LBL]).reset_index(drop=True)
    # Test setinde ID'lerin yeniden atanmış olması muhtemel (Q8/Q18: ID
    # tablo-yereldir). Benzersiz ve eğitimden bağımsız ID veriyoruz.
    out[ID] = np.arange(1, len(out) + 1)
    return out


def yaz(dizin: str, cerceve: dict[str, pd.DataFrame], **kw) -> None:
    os.makedirs(dizin, exist_ok=True)
    for panel, df in cerceve.items():
        df.to_csv(os.path.join(dizin, f"YARISMA_TEST_{panel}.csv"), index=False, **kw)


# ==========================================================================
# Senaryo tanımları — her biri (dizin, beklenen_girdi) döndürür
# ==========================================================================
def s_normal(d):
    c = {p: taban_cerceve(p) for p in core.PANELS}
    yaz(d, c); return c


def s_kolon_sirasi(d):
    """Test dosyasının kolon SIRASI eğitimden farklı gelirse."""
    rng = np.random.default_rng(1)
    c = {}
    for p in core.PANELS:
        df = taban_cerceve(p)
        kol = list(df.columns); rng.shuffle(kol)
        c[p] = df[kol]
    yaz(d, c); return {p: v for p, v in c.items()}


def s_fazla_kolon(d):
    """Şemada olmayan kolonlar eklenmiş (ör. komitenin eklediği not kolonu)."""
    c = {}
    for p in core.PANELS:
        df = taban_cerceve(p)
        df["BILINMEYEN_1"] = np.random.default_rng(2).normal(size=len(df))
        df["BILINMEYEN_2"] = "serbest metin"
        c[p] = df
    yaz(d, c); return c


def s_eksik_kolon(d):
    """Eğitimde olan 15 özellik kolonu test dosyasında YOK."""
    c = {}
    for p in core.PANELS:
        df = taban_cerceve(p)
        at = [k for k in df.columns if k.startswith("AL_")][:15]
        c[p] = df.drop(columns=at)
    yaz(d, c); return c


def s_label_kolonu_var(d):
    """Test dosyası yanlışlıkla Label kolonuyla gelirse (özellik sanılmamalı)."""
    c = {}
    for p in core.PANELS:
        df = taban_cerceve(p)
        df[LBL] = 0
        c[p] = df
    yaz(d, c); return c


def s_gorulmemis_kategori(d):
    """Kategorik kolonlarda eğitimde HİÇ görülmemiş değerler."""
    c = {}
    for p in core.PANELS:
        df = taban_cerceve(p)
        for k in [k for k in df.columns if k.startswith("CAT_")]:
            df[k] = "GORULMEMIS_" + pd.Series(np.arange(len(df)) % 3).astype(str)
        c[p] = df
    yaz(d, c); return c


def s_tamamen_nan(d):
    """20 kolon tamamen boş (komite o anotasyonu testte vermemiş olabilir)."""
    c = {}
    for p in core.PANELS:
        df = taban_cerceve(p)
        for k in [k for k in df.columns if k.startswith("AL_")][:20]:
            df[k] = np.nan
        c[p] = df
    yaz(d, c); return c


def s_agir_eksiklik(d):
    """Mevcut hücrelerin yarısı daha silinmiş — testte eksiklik daha ağırsa."""
    c = {}
    for p in core.PANELS:
        df = taban_cerceve(p)
        oz = [k for k in df.columns if k != ID]
        rng = np.random.default_rng(3)
        m = rng.random((len(df), len(oz))) < 0.5
        blok = df[oz].mask(m)
        c[p] = pd.concat([df[[ID]], blok], axis=1)
    yaz(d, c); return c


def s_tek_satir(d):
    c = {p: taban_cerceve(p, n=1) for p in core.PANELS}
    yaz(d, c); return c


def s_bos_dosya(d):
    """Yalnızca başlık satırı, 0 kayıt."""
    c = {p: taban_cerceve(p).iloc[0:0] for p in core.PANELS}
    yaz(d, c); return c


def s_id_yok(d):
    """Variant_ID kolonu hiç yok — HATA BEKLENEN (sessizce sıra numarası uydurmak yanlış olur)."""
    c = {p: taban_cerceve(p).drop(columns=[ID]) for p in core.PANELS}
    yaz(d, c); return c


def s_id_farkli_isim(d):
    """ID kolonu 'variant_id' / 'VariantID' gibi gelirse."""
    c = {}
    for i, p in enumerate(core.PANELS):
        df = taban_cerceve(p)
        yeni = ["variant_id", "VariantID", "VARIANT_ID", "Variant ID"][i]
        c[p] = df.rename(columns={ID: yeni})
    yaz(d, c); return c


def s_id_tekrarli(d):
    """Aynı Variant_ID birden çok satırda."""
    c = {}
    for p in core.PANELS:
        df = taban_cerceve(p)
        df[ID] = np.arange(len(df)) // 2 + 1
        c[p] = df
    yaz(d, c); return c


def s_id_metin(d):
    """ID sayısal değil, metin ('VAR_0001')."""
    c = {}
    for p in core.PANELS:
        df = taban_cerceve(p)
        df[ID] = [f"VAR_{i:05d}" for i in range(len(df))]
        c[p] = df
    yaz(d, c); return c


def s_noktali_virgul(d):
    """Excel/TR yerelinde kaydedilmiş CSV: ayraç ';'."""
    c = {p: taban_cerceve(p) for p in core.PANELS}
    yaz(d, c, sep=";"); return c


def s_bom(d):
    """UTF-8 BOM'lu dosya (Windows Excel varsayılanı)."""
    c = {p: taban_cerceve(p) for p in core.PANELS}
    yaz(d, c, encoding="utf-8-sig"); return c


def s_ondalik_virgul(d):
    """Ondalık ayracı virgül ('0,0123') — TR yerelli Excel dışa aktarımı."""
    c = {p: taban_cerceve(p) for p in core.PANELS}
    yaz(d, c, sep=";", decimal=","); return c


def s_dosya_adi_kucuk(d):
    """Dosya adı küçük harf ve farklı kalıpta: 'test_master.csv'."""
    c = {p: taban_cerceve(p) for p in core.PANELS}
    os.makedirs(d, exist_ok=True)
    for p, df in c.items():
        df.to_csv(os.path.join(d, f"test_{p.lower()}.csv"), index=False)
    return c


def s_panel_eksik(d):
    """Yalnızca 3 panel dosyası var — 4. panel sessizce atlanmamalı (rc=2 beklenir)."""
    c = {p: taban_cerceve(p) for p in core.PANELS if p != "PAH"}
    yaz(d, c); return c


def s_ilgisiz_dosya(d):
    """Test dizininde panel adı içermeyen fazladan CSV'ler."""
    c = {p: taban_cerceve(p) for p in core.PANELS}
    yaz(d, c)
    pd.DataFrame({"a": [1, 2]}).to_csv(os.path.join(d, "okubeni.csv"), index=False)
    pd.DataFrame({"a": [1]}).to_csv(os.path.join(d, "ornek_gonderim.csv"), index=False)
    return c


def s_prior_yuksek(d):
    """Test seti beklenenden ÇOK daha patojenik (%50) — sigorta devreye girmeli."""
    c = {p: taban_cerceve(p, prior=0.50, seed=5) for p in core.PANELS}
    yaz(d, c); return c


def s_prior_dusuk(d):
    """Test seti beklenenden çok daha benign (%5)."""
    c = {p: taban_cerceve(p, prior=0.05, seed=6) for p in core.PANELS}
    yaz(d, c); return c


def s_hepsi_pozitif(d):
    """Dejenere durum: test setinin tamamı patojenik."""
    c = {p: taban_cerceve(p, prior=1.0, seed=7) for p in core.PANELS}
    yaz(d, c); return c


def s_hepsi_negatif(d):
    """Dejenere durum: test setinin tamamı benign."""
    c = {p: taban_cerceve(p, prior=0.0, seed=8) for p in core.PANELS}
    yaz(d, c); return c


def s_buyuk_test(d):
    """Şartnamedeki boyutun ~2 katı satır — süre denetimi (Q34)."""
    c = {p: taban_cerceve(p, n=sum(core.TEST_COMP[p]) * 2, seed=9) for p in core.PANELS}
    yaz(d, c); return c


def s_bozuk_sayisal(d):
    """Sayısal kolonlarda metin ve sonsuz değerler."""
    c = {}
    for p in core.PANELS:
        df = taban_cerceve(p)
        ek = [k for k in df.columns if k.startswith("EK_")][:3]
        if ek:
            df[ek[0]] = df[ek[0]].astype(object)
            df.loc[df.index[:5], ek[0]] = "yok"
        if len(ek) > 1:
            df[ek[1]] = np.inf
        c[p] = df
    yaz(d, c); return c


def s_panel_adi_yok(d):
    """Dosya adında panel adı HİÇ geçmiyor (jüri `test1.csv` verirse).

    Eski davranış: ad eşleşmesi hiçbir şey bulamaz -> HİÇ ÇIKTI ÜRETİLMEZ.
    Yeni davranış: kolon başına eksiklik profilinden panel çıkarımı.
    """
    c = {p: taban_cerceve(p) for p in core.PANELS}
    os.makedirs(d, exist_ok=True)
    for ad, (panel, df) in zip("abcd", c.items()):
        df.to_csv(os.path.join(d, f"veri_{ad}.csv"), index=False)
    return c


def s_birlesik_tek_dosya(d):
    """Dört panel tek CSV'de, 'Panel' kolonuyla ayrılmış."""
    c = {p: taban_cerceve(p) for p in core.PANELS}
    os.makedirs(d, exist_ok=True)
    parcalar = [df.assign(Panel=panel) for panel, df in c.items()]
    pd.concat(parcalar, ignore_index=True).to_csv(
        os.path.join(d, "tum_paneller.csv"), index=False)
    return c


def s_kolon_adlari_degismis(d):
    """AL_1 -> AL_001 gibi yeniden adlandırma: SESSİZCE hepsi NaN olmamalı.

    Doğru davranış çökmek değil, YÜKSEK SESLE durmaktır: eksik kolonlar NaN'a
    düşerse tahmin çöp olur ama script bunu fark etmez.
    """
    c = {}
    for p in core.PANELS:
        df = taban_cerceve(p)
        c[p] = df.rename(columns={k: k.replace("AL_", "AL_0") for k in df.columns
                                  if k.startswith("AL_")})
    yaz(d, c); return c


SENARYOLAR = [
    # (ad, kurucu, beklenti)  beklenti: 'gecmeli' | 'hata'
    ("normal",              s_normal,             "gecmeli"),
    ("kolon_sirasi",        s_kolon_sirasi,       "gecmeli"),
    ("fazla_kolon",         s_fazla_kolon,        "gecmeli"),
    ("eksik_kolon",         s_eksik_kolon,        "gecmeli"),
    ("label_kolonu_var",    s_label_kolonu_var,   "gecmeli"),
    ("gorulmemis_kategori", s_gorulmemis_kategori,"gecmeli"),
    ("tamamen_nan_kolon",   s_tamamen_nan,        "gecmeli"),
    ("agir_eksiklik",       s_agir_eksiklik,      "gecmeli"),
    ("tek_satir",           s_tek_satir,          "gecmeli"),
    ("bos_dosya",           s_bos_dosya,          "gecmeli"),
    ("id_kolonu_yok",       s_id_yok,             "hata"),
    ("id_farkli_isim",      s_id_farkli_isim,     "gecmeli"),
    ("id_tekrarli",         s_id_tekrarli,        "gecmeli"),
    ("id_metin",            s_id_metin,           "gecmeli"),
    ("noktali_virgul",      s_noktali_virgul,     "gecmeli"),
    ("bom_utf8",            s_bom,                "gecmeli"),
    ("ondalik_virgul",      s_ondalik_virgul,     "gecmeli"),
    ("dosya_adi_kucuk",     s_dosya_adi_kucuk,    "gecmeli"),
    ("panel_eksik",         s_panel_eksik,        "kismi"),
    ("ilgisiz_dosya",       s_ilgisiz_dosya,      "gecmeli"),
    ("prior_yuksek",        s_prior_yuksek,       "gecmeli"),
    ("prior_dusuk",         s_prior_dusuk,        "gecmeli"),
    ("hepsi_pozitif",       s_hepsi_pozitif,      "gecmeli"),
    ("hepsi_negatif",       s_hepsi_negatif,      "gecmeli"),
    ("buyuk_test",          s_buyuk_test,         "gecmeli"),
    ("bozuk_sayisal",       s_bozuk_sayisal,      "gecmeli"),
    ("panel_adi_yok",       s_panel_adi_yok,      "gecmeli"),
    ("birlesik_tek_dosya",  s_birlesik_tek_dosya, "gecmeli"),
    ("kolon_adlari_degismis", s_kolon_adlari_degismis, "hata"),
]


# ==========================================================================
# Koşum + denetim
# ==========================================================================
def cikti_denetle(cikti_dizin: str, girdi: dict[str, pd.DataFrame],
                  girdi_id: dict[str, list]) -> list[str]:
    """Gönderim dosyalarını yarışma formatına göre denetler; sorun listesi döner."""
    sorun = []
    for panel, df in girdi.items():
        yol = os.path.join(cikti_dizin, f"tahmin_{panel}.csv")
        if not os.path.exists(yol):
            sorun.append(f"{panel}: tahmin dosyası üretilmedi")
            continue
        t = pd.read_csv(yol)
        if list(t.columns) != [ID, LBL]:
            sorun.append(f"{panel}: kolonlar {list(t.columns)} (beklenen [{ID}, {LBL}])")
            continue
        if len(t) != len(df):
            sorun.append(f"{panel}: {len(t)} satır çıktı, girdi {len(df)}")
        if t[LBL].isna().any():
            sorun.append(f"{panel}: Label'da boş hücre var")
        else:
            deger = set(pd.unique(t[LBL]))
            if not deger <= {0, 1}:
                sorun.append(f"{panel}: Label'da 0/1 dışı değer {sorted(deger)[:4]}")
        if t[ID].isna().any():
            sorun.append(f"{panel}: Variant_ID'de boş hücre var")
        bek = girdi_id.get(panel)
        if bek is not None and len(t) == len(bek):
            if list(t[ID].astype(str)) != [str(x) for x in bek]:
                sorun.append(f"{panel}: Variant_ID sırası/değeri girdiyle uyuşmuyor")
    return sorun


def senaryo_kos(ad, kurucu, beklenti, script: str, ayrinti: bool) -> dict:
    dizin = os.path.join(CALISMA, ad)
    cikti = os.path.join(CALISMA, f"cikti_{ad}")
    for yol in (dizin, cikti):
        shutil.rmtree(yol, ignore_errors=True)
    os.makedirs(dizin, exist_ok=True)

    girdi = kurucu(dizin)
    # ID kolonu adı değişmiş olabilir; denetimde kullanmak için ilk kolonu bul
    girdi_id = {}
    for p, df in girdi.items():
        aday = [k for k in df.columns if k.lower().replace(" ", "_") == "variant_id"]
        girdi_id[p] = list(df[aday[0]]) if aday else None

    t0 = time.perf_counter()
    sonuc = subprocess.run(
        [sys.executable, script, "--test", dizin, "--art", os.path.join(KOK, "artefakt"),
         "--out", cikti],
        cwd=KOK, capture_output=True, text=True, timeout=900,
    )
    sure = time.perf_counter() - t0

    sorun = []
    if beklenti == "hata":
        if sonuc.returncode == 0:
            sorun.append("HATA BEKLENİYORDU ama script 0 ile çıktı (sessiz yanlış çıktı riski)")
    elif beklenti == "kismi":
        if sonuc.returncode != 2:
            sorun.append(f"çıkış kodu {sonuc.returncode} (beklenen 2: koşum temiz değil)")
        sorun += cikti_denetle(cikti, girdi, girdi_id)
    else:
        if sonuc.returncode != 0:
            son = (sonuc.stderr.strip().splitlines() or ["(stderr boş)"])[-1]
            sorun.append(f"çıkış kodu {sonuc.returncode}: {son[:160]}")
        else:
            sorun += cikti_denetle(cikti, girdi, girdi_id)

    if ayrinti and (sorun or beklenti == "hata"):
        print("      " + "\n      ".join((sonuc.stdout + sonuc.stderr).strip().splitlines()[-12:]))

    return {"ad": ad, "beklenti": beklenti, "sure": sure, "sorun": sorun,
            "kod": sonuc.returncode, "stdout": sonuc.stdout}


def determinizm_testi(script: str) -> dict:
    """Aynı girdi iki kez koşturulur; çıktı BİREBİR aynı olmalı (Şartname 7.5)."""
    dizin = os.path.join(CALISMA, "determinizm")
    shutil.rmtree(dizin, ignore_errors=True)
    os.makedirs(dizin, exist_ok=True)
    girdi = {p: taban_cerceve(p, seed=11) for p in core.PANELS}
    yaz(dizin, girdi)
    imzalar = []
    for i in (1, 2):
        cikti = os.path.join(CALISMA, f"cikti_determinizm_{i}")
        shutil.rmtree(cikti, ignore_errors=True)
        subprocess.run([sys.executable, script, "--test", dizin,
                        "--art", os.path.join(KOK, "artefakt"), "--out", cikti],
                       cwd=KOK, capture_output=True, text=True, timeout=900)
        imza = {}
        for p in core.PANELS:
            yol = os.path.join(cikti, f"tahmin_{p}.csv")
            imza[p] = open(yol, "rb").read() if os.path.exists(yol) else None
        imzalar.append(imza)
    fark = [p for p in core.PANELS if imzalar[0][p] != imzalar[1][p]]
    return {"ad": "determinizm(2 koşum)", "beklenti": "gecmeli", "sure": 0.0,
            "sorun": ([f"çıktı iki koşumda farklı: {fark}"] if fark else []), "kod": 0,
            "stdout": ""}


def artefakt_eksik_testi(script: str) -> dict:
    """Bir model dosyası eksikse script sessizce eksik ensemble ile devam etmemeli."""
    dizin = os.path.join(CALISMA, "normal")
    if not os.path.isdir(dizin):
        os.makedirs(dizin, exist_ok=True)
        yaz(dizin, {p: taban_cerceve(p) for p in core.PANELS})
    gecici = os.path.join(CALISMA, "artefakt_kirpik")
    shutil.rmtree(gecici, ignore_errors=True)
    shutil.copytree(os.path.join(KOK, "artefakt"), gecici)
    for f in os.listdir(gecici):
        if f.startswith("model_PAH_"):
            os.remove(os.path.join(gecici, f))
    cikti = os.path.join(CALISMA, "cikti_artefakt_eksik")
    shutil.rmtree(cikti, ignore_errors=True)
    s = subprocess.run([sys.executable, script, "--test", dizin, "--art", gecici,
                        "--out", cikti], cwd=KOK, capture_output=True, text=True, timeout=900)
    sorun = []
    if s.returncode == 0:
        sorun.append("PAH modeli yokken script 0 ile çıktı (sessiz eksik gönderim)")
    if os.path.exists(os.path.join(cikti, "tahmin_PAH.csv")):
        sorun.append("model dosyaları silinmişken PAH tahmini üretildi (?)")
    # Kritik: bir panelin çökmesi DİĞER ÜÇ paneli götürmemeli
    yok = [p for p in ("MASTER", "KANSER", "CFTR")
           if not os.path.exists(os.path.join(cikti, f"tahmin_{p}.csv"))]
    if yok:
        sorun.append(f"PAH çöktü diye {yok} panellerinin gönderimi de üretilmedi "
                     f"(panel izolasyonu yok)")
    return {"ad": "artefakt_eksik", "beklenti": "hata", "sure": 0.0, "sorun": sorun,
            "kod": s.returncode, "stdout": s.stdout}


def bozuk_artefakt_testi(script: str) -> dict:
    """Model dosyası bozuksa (yarım yazılmış joblib) sessizce devam edilmemeli."""
    dizin = os.path.join(CALISMA, "normal")
    if not os.path.isdir(dizin):
        os.makedirs(dizin, exist_ok=True)
        yaz(dizin, {p: taban_cerceve(p) for p in core.PANELS})
    gecici = os.path.join(CALISMA, "artefakt_bozuk")
    shutil.rmtree(gecici, ignore_errors=True)
    shutil.copytree(os.path.join(KOK, "artefakt"), gecici)
    for f in os.listdir(gecici):
        if f.startswith("model_PAH_"):
            yol = os.path.join(gecici, f)
            veri = open(yol, "rb").read()
            open(yol, "wb").write(veri[: len(veri) // 3])      # yarım dosya
    cikti = os.path.join(CALISMA, "cikti_artefakt_bozuk")
    shutil.rmtree(cikti, ignore_errors=True)
    s = subprocess.run([sys.executable, script, "--test", dizin, "--art", gecici,
                        "--out", cikti], cwd=KOK, capture_output=True, text=True, timeout=900)
    sorun = []
    if s.returncode == 0:
        sorun.append("bozuk model dosyasıyla script 0 ile çıktı")
    if os.path.exists(os.path.join(cikti, "tahmin_PAH.csv")):
        sorun.append("bozuk modelden PAH tahmini üretildi (?)")
    yok = [p for p in ("MASTER", "KANSER", "CFTR")
           if not os.path.exists(os.path.join(cikti, f"tahmin_{p}.csv"))]
    if yok:
        sorun.append(f"PAH bozuk diye {yok} panelleri de üretilmedi (panel izolasyonu yok)")
    return {"ad": "bozuk_artefakt", "beklenti": "hata", "sure": 0.0, "sorun": sorun,
            "kod": s.returncode, "stdout": s.stdout}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--script", default="predict2.py")
    ap.add_argument("--sadece", default="")
    ap.add_argument("--ayrinti", action="store_true")
    a = ap.parse_args()

    os.makedirs(CALISMA, exist_ok=True)
    secili = [s for s in SENARYOLAR if a.sadece in s[0]]
    print(f"FİNAL SENARYO TESTLERİ — script={a.script}, {len(secili)} senaryo\n")
    print(f"{'senaryo':22}{'beklenti':10}{'süre':>7}  durum")
    print("-" * 92)

    sonuclar = []
    for ad, kurucu, beklenti in secili:
        r = senaryo_kos(ad, kurucu, beklenti, a.script, a.ayrinti)
        sonuclar.append(r)
        durum = "GEÇTİ" if not r["sorun"] else "KALDI"
        print(f"{r['ad']:22}{r['beklenti']:10}{r['sure']:6.1f}s  {durum}")
        for s in r["sorun"]:
            print(f"{'':40}- {s}")

    if not a.sadece:
        for ek in (determinizm_testi(a.script), artefakt_eksik_testi(a.script),
                   bozuk_artefakt_testi(a.script)):
            sonuclar.append(ek)
            durum = "GEÇTİ" if not ek["sorun"] else "KALDI"
            print(f"{ek['ad']:22}{ek['beklenti']:10}{'':7}  {durum}")
            for s in ek["sorun"]:
                print(f"{'':40}- {s}")

    kalan = [r for r in sonuclar if r["sorun"]]
    print("-" * 92)
    print(f"TOPLAM {len(sonuclar)} senaryo · GEÇTİ {len(sonuclar)-len(kalan)} · KALDI {len(kalan)}")
    if kalan:
        print("\nKALAN SENARYOLAR:")
        for r in kalan:
            print(f"  {r['ad']}")
            for s in r["sorun"]:
                print(f"     - {s}")
    return 1 if kalan else 0


if __name__ == "__main__":
    sys.exit(main())
