"""
KanserGen - FİNAL GÜNÜ TAHMİN SCRIPTİ (panel-bazlı reçeteli, sertleştirilmiş sürüm).

    python predict2.py --test ./test --art ./artefakt --out ./gonderim

./test içine yarışma test dosyaları konur; dosya adında MASTER / KANSER / PAH /
CFTR geçmesi yeterli. Eğitim yapılmaz, saniyeler sürer.

Üretilenler (./gonderim):
    tahmin_<PANEL>.csv    ->  Variant_ID, Label   (Label = 0/1 İKİLİ etiket)
    tahmin_HEPSI.csv
    tahmin_kontrol.txt

--strateji:
    auto  (varsayılan) sabit eşiği uygular; ürettiği pozitif oran beklenen bandın
          dışına çıkarsa oran tabanlı eşiğe döner (kalibrasyon kayması sigortası).
    fixed sabit olasılık eşiği
    rate  oran tabanlı eşik

NOT: eski predict.py'daki "paneller arası olasılık havuzlama" burada YOK.
O adım "aynı Variant_ID = aynı özellik vektörü" varsayıyordu; ölçüm bunun yanlış
olduğunu gösterdi (aynı ID'nin özellikleri yalnızca %39-45 eşleşiyor).

--------------------------------------------------------------------------------
SERTLEŞTİRME (final_senaryo_testleri.py ile ÖLÇÜLDÜ — 28 senaryo)
--------------------------------------------------------------------------------
Senaryo takımı, sertleştirmeden önceki sürümde final günü scripti tamamen
durduran DÖRT çökme buldu. Hepsi burada kapatıldı:

  1. Ayraç ';' olan CSV (Excel/TR yereli)      -> KeyError: 'Variant_ID'
  2. ID kolonu 'variant_id' / 'VariantID'      -> KeyError: 'Variant_ID'
  3. Ondalık ayracı virgül ('0,0123')          -> ParserError (ya da SESSİZCE
                                                  tüm sayısal kolonlar NaN)
  4. 0 satırlık (yalnız başlık) dosya          -> ValueError: non empty

Ayrıca davranışsal iki değişiklik:
  5. PANEL İZOLASYONU: bir panel çökerse diğer üçünün gönderimi YİNE ÜRETİLİR.
     Eski sürümde tek panelin hatası dört panelin gönderimini birden götürüyordu
     (ör. bir model dosyası eksikse hiçbir çıktı oluşmuyordu). Script sonunda
     çıkış kodu 2 ile ve yüksek sesle biter — sessiz eksik gönderim yok.
  6. GÖNDERİM DENETİMİ: "Label sadece 0/1 olmalı" artık bir hatırlatma değil,
     yazılan dosya üzerinde çalıştırılan bir DENETİM. Kolon adları, satır
     sayısı, ID eşleşmesi ve 0/1 kısıtı dosyadan geri okunarak sınanır.
"""
from __future__ import annotations
import argparse, glob, io, os, re, sys, traceback

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import deney
from kansergen_core import PANELS, TEST_COMP, ID_COL, LABEL_COL, load_json
from prior_tahmini import acc_prior

# Sabit eşiğin ürettiği pozitif oran, BEKLENEN pozitif oranın bu katları dışına
# çıkarsa 'auto' modu oran tabanlı eşiğe döner.
#
# Değerler taramayla seçildi (simulasyon_final.py --karsilastir; logit kayması
# -1.5..+1.5 taranarak). Dört panel ortalaması:
#     HI/LO        kaymasız   en kötü   ortalama
#     1.80/0.55      0.618     0.553      0.578   (eski: kuyruğu korumuyor)
#     1.40/0.70      0.617     0.571      0.583   <- seçilen
#     1.15/0.85      0.610     0.584      0.593   (azami koruma, tepede -0.008)
# Seçim gerekçesi: kaymasız durumdan yalnızca 0.001 ödün verip kuyruk kaybını
# 0.018 azaltıyor. Test setinin eğitimden çok farklı davranacağından
# şüpheleniliyorsa 1.15/0.85'e çekin -- tek satır.
GUARD_HI, GUARD_LO = 1.4, 0.7

# Ondalık virgül tespiti: kolon virgül->nokta çevrildiğinde BELİRGİN olarak
# daha çok değer sayıya dönüşüyorsa, o kolon TR yerelli sayısaldır.
# (Kalıp eşleştirme yerine "çevir ve say" yöntemi seçildi: kalıp yaklaşımı
#  bilimsel gösterimi -- '8,52e-09' -- kaçırıyordu ve o kolonlar sessizce
#  NaN'a düşüyordu. Ölçüldü: CFTR'de 84 kolon bu yüzden bozuluyordu.)
ONDALIK_ESIK = 0.80


# --------------------------------------------------------------------------
# Sağlam CSV okuma — final günü dosyanın hangi yerelden geleceğini bilmiyoruz
# --------------------------------------------------------------------------
def _ayraci_bul(yol: str) -> str:
    """Başlık satırındaki aday ayraçları sayar; en çok geçeni seçer.

    sep=None + engine='python' ile sniff etmek yerine bunu yapıyoruz: sniffer
    351 kolonluk geniş dosyalarda tırnak/virgül karışımında yanılabiliyor,
    burada başlık satırı zaten ayraç dışında noktalama içermiyor.
    """
    with open(yol, "r", encoding="utf-8-sig", errors="replace") as f:
        basik = f.readline()
    adaylar = {",": basik.count(","), ";": basik.count(";"),
               "\t": basik.count("\t"), "|": basik.count("|")}
    en_iyi = max(adaylar, key=adaylar.get)
    return en_iyi if adaylar[en_iyi] > 0 else ","


def _tr_sayiya_cevir(seri: pd.Series) -> pd.Series:
    """TR yerelli sayı metnini sayıya çevirir. '1.234,56'->1234.56, '8,5e-09'->8.5e-09.

    Nokta yalnızca virgül DE İÇEREN değerlerden silinir (binlik ayracı); virgülsüz
    değerler zaten ABD biçimindedir ve dokunulmaz.
    """
    t = seri.astype(str).str.strip()
    virgullu = t.str.contains(",", na=False)
    t = t.where(~virgullu,
                t.str.replace(".", "", regex=False).str.replace(",", ".", regex=False))
    return pd.to_numeric(t, errors="coerce")


def _ondalik_virgul_duzelt(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """'0,0123' / '8,52e-09' biçimli metin kolonlarını sayısala çevirir.

    NEDEN KRİTİK: core.encode sayısal kolonlarda pd.to_numeric(errors='coerce')
    kullanıyor. Düzeltilmezse TR yerelli bir dosyada 334 AL_ kolonunun tamamı
    SESSİZCE NaN'a düşer -- script çökmez, sadece tahminler çöpe döner. Sessiz
    bozulma, çökmekten daha tehlikelidir.

    Metin (kategorik) kolonlar korunur: onlarda çeviri hiç sayı üretmediği için
    koşul sağlanmaz.
    """
    duzeltilen = 0
    for kolon in df.columns:
        if kolon == ID_COL or df[kolon].dtype != object:
            continue
        ham = df[kolon]
        dolu = int(ham.notna().sum())
        if dolu == 0:
            continue
        dogrudan = int(pd.to_numeric(ham, errors="coerce").notna().sum())
        cevrilmis = _tr_sayiya_cevir(ham)
        kazanc = int(cevrilmis.notna().sum())
        if kazanc > dogrudan and kazanc >= ONDALIK_ESIK * dolu:
            df[kolon] = cevrilmis
            duzeltilen += 1
    return df, duzeltilen


def _id_kolonunu_bul(df: pd.DataFrame) -> str:
    """'Variant_ID' kolonunu ada bakmadan (boşluk/alt çizgi/büyük harf toleranslı) bulur."""
    def sadelestir(ad: str) -> str:
        return re.sub(r"[^a-z0-9]", "", str(ad).lower())

    hedef = sadelestir(ID_COL)
    for kolon in df.columns:
        if sadelestir(kolon) == hedef:
            return kolon
    raise ValueError(
        f"'{ID_COL}' kolonu bulunamadı. Dosyadaki ilk kolonlar: "
        f"{list(df.columns)[:5]}. Gönderim ID kolonu olmadan üretilemez; "
        f"sıra numarası uydurmak yanlış eşleşmeye yol açar.")


def guvenli_oku(yol: str) -> tuple[pd.DataFrame, list[str]]:
    """Test CSV'sini yerelden bağımsız okur. (df, notlar) döndürür."""
    notlar = []
    ayrac = _ayraci_bul(yol)
    if ayrac != ",":
        notlar.append(f"ayraç '{ayrac}' olarak algılandı")
    df = pd.read_csv(yol, sep=ayrac, encoding="utf-8-sig")
    df, n_ond = _ondalik_virgul_duzelt(df)
    if n_ond:
        notlar.append(f"{n_ond} kolonda ondalık virgül düzeltildi")
    id_kolon = _id_kolonunu_bul(df)
    if id_kolon != ID_COL:
        notlar.append(f"ID kolonu '{id_kolon}' -> '{ID_COL}' olarak eşlendi")
        df = df.rename(columns={id_kolon: ID_COL})
    if df[ID_COL].isna().any():
        notlar.append(f"UYARI: {int(df[ID_COL].isna().sum())} satırda Variant_ID boş")
    if df[ID_COL].duplicated().any():
        notlar.append(f"UYARI: {int(df[ID_COL].duplicated().sum())} tekrarlı Variant_ID "
                      f"(çıktıda aynen korunuyor)")
    return df, notlar


def find_test_files(test_dir: str) -> tuple[dict[str, str], list[str]]:
    """Dosya ADINDAN panel eşleştirir. (eslesen, eslesmeyen_dosyalar) döndürür."""
    found, artan = {}, []
    for f in sorted(glob.glob(os.path.join(test_dir, "*.csv"))):
        up = os.path.basename(f).upper()
        # Kendi gönderim dosyalarımızı yanlışlıkla girdi sanmayalım
        if up.startswith("TAHMIN_"):
            continue
        for p in PANELS:
            if p in up and p not in found:
                found[p] = f
                break
        else:
            artan.append(f)
    return found, artan


# --------------------------------------------------------------------------
# İÇERİKTEN PANEL ÇIKARIMI
# --------------------------------------------------------------------------
# Q&A: "test verisi geldiğinde hangi panelden geldiği verilecek". Ama dosyanın
# ADINDA panel adının geçeceği söylenmedi -- jüri `test1.csv` verirse ad
# eşleşmesi hiçbir şey bulamaz ve HİÇ ÇIKTI ÜRETİLMEZ. Bu, final günü için
# kabul edilemez bir tek nokta arızasıdır.
#
# Çözüm: her panelin KOLON BAŞINA EKSİKLİK PROFİLİ bir parmak izidir
# (`artefakt/panel_imza.json`, train2.py üretir). 351 boyutlu bu vektörün
# korelasyonu + satır sayısı yakınlığı ile dosya-panel ataması yapılır.
# Atama Macar algoritmasıyla (linear_sum_assignment) yapılır: her panel bir kez.
def _dosya_imzasi(df: pd.DataFrame, kolonlar: list[str]) -> np.ndarray:
    var = df.columns
    return np.array([float(df[c].isna().mean()) if c in var else 1.0 for c in kolonlar])


def panel_cikar(dosyalar: list[str], imza: dict) -> dict[str, tuple[str, float]]:
    """Adı eşleşmeyen dosyaları içerikten panellere atar. {panel: (yol, ayrışma)}.

    ÖLÇÜM: Pearson korelasyonu YETMİYOR — seviye farkını görmezden geldiği için
    CFTR (%30 eksik) ile PAH (%55 eksik) profillerini ayıramadı ve dört dosyalık
    bir sınavda 2 dosyayı yanlış atadı. L1 (ortalama mutlak fark) seviyeyi de
    gördüğü için 4/4 doğru atıyor. Atama Macar algoritmasıyla yapılır: tek tek
    en yakını seçmek yanlış (KANSER dosyasının tek başına en yakını MASTER'dır);
    global atama bunu düzeltiyor.
    """
    from scipy.optimize import linear_sum_assignment

    paneller = [p for p in PANELS if p in imza]

    # Panel dosyası OLMAYAN dosyaları (okubeni.csv, örnek_gonderim.csv ...) ayıkla:
    # şema kolonlarıyla örtüşmesi %50'nin altındaysa aday değildir. Aksi hâlde
    # Macar ataması onu da bir panele atamak zorunda kalır.
    ref = list(imza[paneller[0]]["kolon_eksik"].keys())
    adaylar, elenen = [], []
    for yol in dosyalar:
        try:
            basiklar = set(pd.read_csv(yol, nrows=0, sep=_ayraci_bul(yol),
                                       encoding="utf-8-sig").columns)
        except Exception:
            basiklar = set()
        ortusme = len(basiklar & set(ref)) / max(len(ref), 1)
        (adaylar if ortusme >= 0.50 else elenen).append((yol, ortusme))
    for yol, o in elenen:
        print(f"  ({os.path.basename(yol)}: şema örtüşmesi %{100*o:.0f} — panel "
              f"dosyası değil, atlandı)")
    dosyalar = [y for y, _ in adaylar]
    if not dosyalar:
        return {}

    D = np.zeros((len(dosyalar), len(paneller)))
    for i, yol in enumerate(dosyalar):
        try:
            df, _ = guvenli_oku(yol)
        except Exception:
            df = pd.read_csv(yol)
        for j, p in enumerate(paneller):
            kolonlar = list(imza[p]["kolon_eksik"].keys())
            v = np.array([float(df[c].isna().mean()) if c in df.columns else 1.0
                          for c in kolonlar])
            u = np.array([imza[p]["kolon_eksik"][c] for c in kolonlar])
            D[i, j] = float(np.abs(v - u).mean())

    sat, sut = linear_sum_assignment(D)
    out = {}
    for i, j in zip(sat, sut):
        # ayrışma payı: atanan panel, bu dosyanın ikinci en yakınından ne kadar iyi
        digerleri = np.delete(D[i], j)
        ikinci = float(digerleri.min()) if len(digerleri) else float("inf")
        pay = (ikinci - D[i, j]) / max(ikinci, 1e-9)
        out[paneller[j]] = (dosyalar[i], float(pay))
    return out


def predict_panel(df: pd.DataFrame, panel: str, schema: dict, cfg: dict,
                  art: str) -> np.ndarray:
    """Reçeteye göre matrisi kurar, kayıtlı tüm modellerin ortalamasını döndürür."""
    X = deney.panel_matris(df, schema, aa=cfg["aa"], sabit_at=False)
    # Eğitimdeki kolon listesine BİREBİR hizala: eksik kolon NaN, fazlası atılır,
    # sıra korunur. (sabit_at eğitimde uygulandıysa liste zaten kısalmıştır.)
    for c in cfg["features"]:
        if c not in X.columns:
            X[c] = np.nan
    X = X[cfg["features"]].astype("float64")

    # DİKKAT: core.encode şemadaki eksik kolonları zaten NaN ile doldurduğu için
    # X.columns her zaman tamdır -- denetim HAM dosyanın kolonlarına bakmalı.
    # (İlk sürümde X.columns'a bakılıyordu ve denetim hiç tetiklenmiyordu.)
    ham_kolonlar = set(df.columns)
    beklenen = [c for c in cfg["features"] if not c.startswith(("AAX_", "ALX_", "NA_"))]
    eksik = [c for c in beklenen if c not in ham_kolonlar]

    # SESSİZ BOZULMA DENETİMİ: kolon ADI değişirse (AL_1 -> AL_001) hat çökmez,
    # tüm kolonlar NaN'a düşer ve tahmin çöp olur. Çökmek yerine sessizce yanlış
    # sonuç üretmek, bu sistemdeki en tehlikeli arıza biçimidir.
    oran = 1.0 - len(eksik) / max(len(beklenen), 1)
    dolu = float(X.notna().to_numpy().mean())
    if oran < 0.80:
        raise ValueError(
            f"{panel}: eğitimdeki {len(beklenen)} ham kolonun yalnızca "
            f"%{100*oran:.0f}'i test dosyasında bulundu ({len(eksik)} kolon eksik). "
            f"Kolon adları değişmiş olabilir. Tahmin üretmek yerine duruyoruz — "
            f"eksik kolonlar NaN'a düşerse çıktı sessizce çöp olur.")
    if oran < 1.0:
        print(f"  UYARI: {panel} için {len(eksik)} kolon test dosyasında yok "
              f"(%{100*oran:.1f} eşleşti), NaN olarak dolduruldu")
    if dolu < 0.05:
        print(f"  UYARI: {panel} matrisinin yalnızca %{100*dolu:.1f}'i dolu — "
              f"beklenen ~%{100*(1-0.55):.0f}. Dosya biçimi kontrol edilmeli.")

    yollar = sorted(glob.glob(os.path.join(art, f"model_{panel}_*.joblib")))
    if not yollar:
        raise FileNotFoundError(f"{panel} için model bulunamadı: {art}")
    bekleniyor = len(cfg["kinds"]) * 3          # 3 tohum (recete._meta.seeds)
    if len(yollar) != bekleniyor:
        print(f"  UYARI: {panel} için {len(yollar)} model dosyası var, "
              f"{bekleniyor} bekleniyordu — ensemble eksik!")
    P = np.zeros((len(df), len(yollar)))
    for i, yol in enumerate(yollar):
        m = joblib.load(yol)
        P[:, i] = (m.predict_proba(X.values)[:, 1] if "_cat_" in os.path.basename(yol)
                   else m.predict_proba(X)[:, 1])
    return P.mean(axis=1)



# --------------------------------------------------------------------------
# TRANSDÜKTİF İYİLEŞTİRME (opsiyonel, panel bazlı)
# --------------------------------------------------------------------------
# Final günü test seti ETİKETSİZ ama ÖZELLİKLERİYLE elimize geliyor; komite dış
# ve sentetik veriyi serbest bıraktı. En güvenli tahminleri sözde-etiket olarak
# eğitime ekleyip modeli test dağılımına uyarlıyoruz.
#
# ÖLÇÜLDÜ (deney_transduktif.py, kilitli %30 test kompozisyonuna örneklenmiş,
# etiketler hiç kullanılmadan):
#     KANSER  AUC 0.9206 -> 0.9246   F1 0.5079 -> 0.5172
#     PAH     AUC 0.8145 -> 0.8289   F1 0.5089 -> 0.5589
#     CFTR    ölçülemedi (kilitli küme kompozisyona indirgenince 7 satır kalıyor)
#
# EŞİK KORUMASI: sözde-etiketli model farklı bir olasılık ÖLÇEĞİ üretir; kalibre
# eşiğimiz eski ölçeğe göre seçilmişti. Bu yüzden yeni olasılıkları doğrudan
# kullanmıyoruz -- yalnızca SIRALAMASINI alıp eski dağılıma kuantil eşlemesiyle
# geri yazıyoruz. Böylece eşiğin seçtiği pozitif SAYISI değişmez, sadece HANGİ
# satırların seçildiği iyileşir. Kalibrasyon riski sıfır.
def transduktif_iyilestir(df, panel, schema, cfg, art, veri_dizin, p, oran=0.20):
    """Sözde-etiketli yeniden eğitimle SIRALAMAYI iyileştirir; ölçeği korur."""
    import deney as _deney
    from recete import SEEDS as _SEEDS

    yol = os.path.join(veri_dizin, f"YARISMA_TRAIN_{panel}.csv")
    if not os.path.exists(yol):
        print(f"  {panel:7s} transdüktif atlandı: {yol} yok")
        return None
    egitim = pd.read_csv(yol)
    y_tr = egitim[LABEL_COL].to_numpy(int)
    X_tr = deney.panel_matris(egitim, schema, aa=cfg["aa"], sabit_at=False)
    for c in cfg["features"]:
        if c not in X_tr.columns:
            X_tr[c] = np.nan
    X_tr = X_tr[cfg["features"]].astype("float64")

    X_te = deney.panel_matris(df, schema, aa=cfg["aa"], sabit_at=False)
    for c in cfg["features"]:
        if c not in X_te.columns:
            X_te[c] = np.nan
    X_te = X_te[cfg["features"]].astype("float64")

    k = int(round(oran * len(p)))
    if k < 2 or len(p) < 10:
        print(f"  {panel:7s} transdüktif atlandı: test seti çok küçük ({len(p)} satır)")
        return None
    sira = np.argsort(p)
    dusuk, yuksek = sira[:k], sira[-k:]
    X_sozde = pd.concat([X_te.iloc[yuksek], X_te.iloc[dusuk]], ignore_index=True)
    y_sozde = np.concatenate([np.ones(len(yuksek), int), np.zeros(len(dusuk), int)])
    Xa = pd.concat([X_tr, X_sozde], ignore_index=True)
    ya = np.concatenate([y_tr, y_sozde])

    hp = (cfg.get("hp") or {})
    tahminler = []
    for kind in cfg["kinds"]:
        for s in _SEEDS:
            m = _deney.make_model(kind, s, int((ya == 1).sum()), int((ya == 0).sum()),
                                  False, hp.get(kind))
            if kind == "cat":
                m.fit(Xa.values, ya)
                tahminler.append(m.predict_proba(X_te.values)[:, 1])
            else:
                m.fit(Xa, ya)
                tahminler.append(m.predict_proba(X_te)[:, 1])
    p_yeni = np.mean(tahminler, axis=0)

    # KUANTİL EŞLEMESİ: yeni sıralama + eski ölçek
    sirali_eski = np.sort(p)
    yeni_sira = np.argsort(np.argsort(p_yeni))
    p_eslenmis = sirali_eski[yeni_sira]
    degisen = int((np.argsort(np.argsort(p)) != yeni_sira).sum())
    print(f"  {panel:7s} transdüktif: {len(X_sozde)} sözde-etiket, "
          f"{degisen}/{len(p)} satırın sırası değişti (ölçek korundu)")
    return p_eslenmis


def gonderim_denetle(yol: str, n_girdi: int, id_girdi: np.ndarray) -> list[str]:
    """Yazılan gönderim dosyasını DOSYADAN GERİ OKUYARAK denetler."""
    sorun = []
    if not os.path.exists(yol):
        return [f"{os.path.basename(yol)} yazılamadı"]
    t = pd.read_csv(yol)
    if list(t.columns) != [ID_COL, LABEL_COL]:
        sorun.append(f"kolonlar {list(t.columns)} (beklenen [{ID_COL}, {LABEL_COL}])")
    if len(t) != n_girdi:
        sorun.append(f"{len(t)} satır (girdi {n_girdi})")
    if LABEL_COL in t.columns:
        if t[LABEL_COL].isna().any():
            sorun.append("Label'da boş hücre var")
        else:
            disari = set(pd.unique(t[LABEL_COL])) - {0, 1}
            if disari:
                sorun.append(f"Label'da 0/1 dışı değer: {sorted(disari)[:3]}")
    if ID_COL in t.columns and len(t) == n_girdi:
        if not np.array_equal(t[ID_COL].astype(str).to_numpy(), id_girdi.astype(str)):
            sorun.append("Variant_ID sırası/değeri girdiyle uyuşmuyor")
    return sorun


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default="./test")
    ap.add_argument("--art", default="./artefakt")
    ap.add_argument("--out", default="./gonderim")
    ap.add_argument("--strateji", default="auto", choices=["auto", "fixed", "rate"])
    ap.add_argument("--panel", action="append", default=[], metavar="DOSYA=PANEL",
                    help="Elle eşleştirme, tekrarlanabilir: --panel test1.csv=MASTER. "
                         "Final günü kaçış yolu; ad eşleşmesini ve içerik çıkarımını ezer.")
    ap.add_argument("--transduktif", default="recete",
                    choices=["recete", "acik", "kapali"],
                    help="test setini sözde-etiketle eğitime katma: reçetedeki "
                         "panel kararına uy (varsayılan), hepsinde aç, hepsinde kapat")
    ap.add_argument("--veri", default="./veri",
                    help="transdüktif mod için eğitim CSV'lerinin dizini")
    ap.add_argument("--cikarim", default="acik", choices=["acik", "kapali"],
                    help="Adı eşleşmeyen dosyaları içerikten panele atama (varsayılan açık)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    schema = load_json(os.path.join(args.art, "schema.json"))
    RC = load_json(os.path.join(args.art, "recete.json"))

    files, artan = find_test_files(args.test)
    if files:
        print("Ad eşleşmesi:", {k: os.path.basename(v) for k, v in files.items()})

    # BİRLEŞİK TEK DOSYA: jüri dört paneli tek CSV'de 'Panel' kolonuyla verirse
    # dosyayı panellere bölüp geçici dosyalara yazarız. Q&A "her panel için ayrı
    # test verisi" diyor; bu yalnızca ucuz bir sigorta.
    for yol in list(artan) + list(files.values()):
        try:
            basiklar = pd.read_csv(yol, nrows=0).columns
        except Exception:
            continue
        panel_kolon = next((c for c in basiklar
                            if str(c).strip().lower() in ("panel", "panel_adi", "panel_name")), None)
        if panel_kolon is None:
            continue
        df_hepsi, _ = guvenli_oku(yol)
        deger = set(df_hepsi[panel_kolon].astype(str).str.upper().unique()) & set(PANELS)
        if len(deger) < 2:
            continue
        print(f"Birleşik dosya algılandı ({os.path.basename(yol)}): "
              f"'{panel_kolon}' kolonuna göre {len(deger)} panele bölünüyor")
        bol_dizin = os.path.join(args.out, "_bolunmus")
        os.makedirs(bol_dizin, exist_ok=True)
        for panel in sorted(deger):
            alt = df_hepsi[df_hepsi[panel_kolon].astype(str).str.upper() == panel]
            alt = alt.drop(columns=[panel_kolon])
            yeni_yol = os.path.join(bol_dizin, f"TEST_{panel}.csv")
            alt.to_csv(yeni_yol, index=False)
            files[panel] = yeni_yol
        if yol in artan:
            artan.remove(yol)
        break

    # 1) İÇERİKTEN ÇIKARIM — adı eşleşmeyen dosyalar için
    eksik_panel = [p for p in PANELS if p not in files]
    if artan and eksik_panel and args.cikarim == "acik":
        try:
            imza = load_json(os.path.join(args.art, "panel_imza.json"))
            imza = {p: v for p, v in imza.items() if p in eksik_panel}
            atama = panel_cikar(artan, imza)
            print("İçerikten çıkarım (dosya adında panel adı yok):")
            for panel, (yol, guven) in sorted(atama.items()):
                etiket = ("güçlü" if guven > 0.20 else
                          ("orta" if guven > 0.05 else "ZAYIF — elle doğrulayın"))
                print(f"  {panel:7s} <- {os.path.basename(yol):28s} "
                      f"ayrışma payı={guven:.3f} ({etiket})")
                files[panel] = yol
            print("  Yanlışsa: --panel <dosya>=<PANEL> ile elle ezin.")
        except FileNotFoundError:
            print("  NOT: panel_imza.json yok, içerikten çıkarım atlandı.")

    # 2) ELLE EZME — her şeyin üstünde
    for esleme in args.panel:
        if "=" not in esleme:
            sys.exit(f"HATA: --panel biçimi DOSYA=PANEL olmalı, gelen: {esleme!r}")
        dosya, panel = esleme.rsplit("=", 1)
        panel = panel.strip().upper()
        if panel not in PANELS:
            sys.exit(f"HATA: bilinmeyen panel {panel!r}. Geçerli: {', '.join(PANELS)}")
        yol = dosya if os.path.isabs(dosya) else os.path.join(args.test, dosya)
        if not os.path.exists(yol):
            yol_alt = dosya
            if not os.path.exists(yol_alt):
                sys.exit(f"HATA: dosya bulunamadı: {dosya}")
            yol = yol_alt
        files[panel] = yol
        print(f"Elle eşleştirme: {panel} <- {os.path.basename(yol)}")

    if not files:
        sys.exit(f"HATA: {args.test} içinde test dosyası bulunamadı ya da hiçbiri "
                 f"panele atanamadı. --panel DOSYA=PANEL ile elle eşleştirin.")

    eksik_panel = [p for p in PANELS if p not in files]
    if eksik_panel:
        print(f"  !! DİKKAT: {', '.join(eksik_panel)} paneli için dosya YOK.")

    lines, all_rows, hatalar, denetim_sorunlari = [], [], [], []
    for panel, path in files.items():
        try:
            df, notlar = guvenli_oku(path)
            for n in notlar:
                print(f"  {panel:7s} okuma notu: {n}")

            cfg = RC[panel]
            if len(df) == 0:
                # 0 satırlık dosya: çökmek yerine boş ama FORMATI DOĞRU gönderim.
                print(f"  {panel:7s} UYARI: dosyada 0 satır var, boş gönderim yazılıyor")
                out = pd.DataFrame({ID_COL: pd.Series(dtype=df[ID_COL].dtype),
                                    LABEL_COL: pd.Series(dtype=int)})
                out.to_csv(os.path.join(args.out, f"tahmin_{panel}.csv"), index=False)
                all_rows.append(out.assign(Panel=panel))
                lines.append(f"[{panel:7s}] n=0  (boş test dosyası)")
                continue

            p = predict_panel(df, panel, schema, cfg, args.art)
            print(f"  {panel:7s} {len(df):5d} satır  ort.olasılık={p.mean():.3f}  "
                  f"model={'+'.join(cfg['kinds'])}{' +AA' if cfg['aa'] else ''}")

            trans_ac = (args.transduktif == "acik" or
                        (args.transduktif == "recete" and cfg.get("transduktif")))
            if trans_ac:
                try:
                    p_yeni = transduktif_iyilestir(df, panel, schema, cfg, args.art,
                                                   args.veri, p)
                    if p_yeni is not None:
                        p = p_yeni
                except Exception as e:
                    # Final günü: transdüktif adım çökerse SESSİZCE taban tahminle
                    # devam et. Bu adım bir iyileştirme, bir bağımlılık değil.
                    print(f"  {panel:7s} transdüktif BAŞARISIZ ({type(e).__name__}: {e}), "
                          f"taban tahmin kullanılıyor", file=sys.stderr)

            thr = cfg["threshold"]
            # Sigorta, sabit eşiğin BEKLENEN pozitif oranıyla karşılaştırılır.
            # rate_target (F1-optimal seçim oranı) bambaşka bir büyüklüktür; onunla
            # karşılaştırmak sigortayı hiçbir kayma yokken tetikliyordu.
            exp_pos = cfg.get("expected_pos_rate", cfg["rate_target"])
            exp_rate = cfg["rate_target"]
            yh = (p >= thr).astype(int)
            rate_fixed = float(yh.mean())
            mode = "sabit"

            # TEŞHİS: etiketsiz test setinden patojenik oranını tahmin et (ACC).
            #
            # DİKKAT -- bu sayı OLDUĞU GİBİ okunmamalı, sistematik olarak DÜŞÜK çıkar.
            # OOF simülasyonunda tahmin hatası <=0.006 idi; ama dogrulama_holdout.py ile
            # gerçekten görülmemiş veride ölçüldüğünde belirgin bir aşağı yanlılık çıktı:
            #     MASTER -0.019 | KANSER -0.042 | PAH -0.079 | CFTR -0.158
            # Sebep: ACC, TPR/FPR'yi OOF (kat) modellerinden alıyor; dağıtılan model tüm
            # veriyle eğitildiği için daha keskin, aynı eşikte daha az pozitif üretiyor.
            # Bu yüzden sayı bir KARAR girdisi değil, kabaca bir referanstır ve yalnızca
            # aşırı sapmada (>0.25) dikkat çekilir. Eşiği buna göre uyarlamak zaten
            # kazandırmıyordu (+0.004).
            try:
                oof = pd.read_csv(os.path.join(args.art, f"oof_{panel}.csv"))
                pi_ham = acc_prior(oof["y"].to_numpy(int), oof["p_oof"].to_numpy(float), p)
                pi_bek = cfg["test_prior"]
                # DEJENERE DURUM: tahmin tam 0 ya da 1'e yapışırsa ACC kestirimi
                # çökmüştür (ör. model bu satırları eğitimde görmüşse olasılıklar
                # aşırı keskindir). Böyle bir sayıyı "sapma çok büyük" diye
                # raporlamak final günü sahte alarm üretir -- ölçüldü, smoke
                # testinde PAH ve CFTR'de tam olarak bu oluyordu.
                if (not np.isfinite(pi_ham)) or pi_ham <= 1e-6 or pi_ham >= 1 - 1e-6:
                    print(f"           kaba prior tahmini=dejenere (hesaplanamadı) — "
                          f"YOK SAYIN; şartname beklentisi {pi_bek:.3f}")
                else:
                    uyari = ("  <-- sapma çok büyük, test seti beklenenden farklı olabilir"
                             if abs(pi_ham - pi_bek) > 0.25 else "")
                    print(f"           kaba prior tahmini={pi_ham:.3f} (aşağı yanlı; "
                          f"şartname beklentisi {pi_bek:.3f}){uyari}")
            except FileNotFoundError:
                pass

            if args.strateji == "rate" or (
                args.strateji == "auto"
                and (rate_fixed > GUARD_HI * exp_pos or rate_fixed < GUARD_LO * exp_pos)
            ):
                k = max(1, int(round(exp_rate * len(p))))
                cut = np.sort(p)[::-1][k - 1]
                yh = (p >= cut).astype(int)
                mode = (f"oran (%{100*exp_rate:.0f}) — sabit eşik %{100*rate_fixed:.0f} "
                        f"pozitif verdi, beklenen %{100*exp_pos:.0f} idi")

            out = pd.DataFrame({ID_COL: df[ID_COL].values, LABEL_COL: yh.astype(int)})
            yol_cikti = os.path.join(args.out, f"tahmin_{panel}.csv")
            out.to_csv(yol_cikti, index=False)
            all_rows.append(out.assign(Panel=panel))

            sorun = gonderim_denetle(yol_cikti, len(df), df[ID_COL].to_numpy())
            if sorun:
                denetim_sorunlari.append((panel, sorun))

            beklenen = TEST_COMP[panel][0] / sum(TEST_COMP[panel])
            line = (f"[{panel:7s}] n={len(out):5d}  patojenik={int(yh.sum()):5d} "
                    f"(%{100*yh.mean():.1f})  şartname beklentisi ~%{100*beklenen:.0f}\n"
                    f"          strateji={mode}\n"
                    f"          dürüst beklenen F1={cfg['expected_f1_honest']:.3f}")
            print(line); lines.append(line)

        except Exception as e:
            # PANEL İZOLASYONU: bu panel gitti, diğerleri gitmesin.
            hatalar.append((panel, f"{type(e).__name__}: {e}"))
            print(f"  !! {panel} BAŞARISIZ: {type(e).__name__}: {e}", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)

    if all_rows:
        pd.concat(all_rows, ignore_index=True).to_csv(
            os.path.join(args.out, "tahmin_HEPSI.csv"), index=False)
    with open(os.path.join(args.out, "tahmin_kontrol.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
        if hatalar:
            f.write("\nBAŞARISIZ PANELLER\n")
            for panel, m in hatalar:
                f.write(f"  {panel}: {m}\n")

    print("\nGÖNDERİM DENETİMİ")
    print("-" * 60)
    for panel in PANELS:
        yol = os.path.join(args.out, f"tahmin_{panel}.csv")
        if any(panel == p for p, _ in hatalar):
            print(f"  {panel:7s} BAŞARISIZ")
        elif not os.path.exists(yol):
            print(f"  {panel:7s} dosya yok (test girdisi verilmemiş)")
        else:
            s = [x for p, x in denetim_sorunlari if p == panel]
            print(f"  {panel:7s} TAMAM" if not s else f"  {panel:7s} SORUN: {s[0]}")

    print(f"\nBitti. Gönderim dosyaları: {os.path.abspath(args.out)}")

    if hatalar or denetim_sorunlari or eksik_panel:
        print("\n!! BU KOŞUM TEMİZ DEĞİL:", file=sys.stderr)
        for panel, m in hatalar:
            print(f"   {panel}: {m}", file=sys.stderr)
        for panel, s in denetim_sorunlari:
            print(f"   {panel}: {'; '.join(s)}", file=sys.stderr)
        for panel in eksik_panel:
            print(f"   {panel}: test dosyası bulunamadı", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
