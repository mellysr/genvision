# -*- coding: utf-8 -*-
"""
bit_permutasyon.py
==================
ORTAK ÇEKİRDEK MODÜL — 4 bitlik öznitelik-grubu permütasyon deneyinin tüm mantığı
burada tanımlıdır. Her panel (MASTER / KANSER / PAH / CFTR) için yazılmış
`model_<veri_ismi>.py` dosyaları bu modülü içe aktarıp yalnızca kendi
yapılandırmalarını verir. Böylece algoritma tek yerde durur, kopya kod olmaz.

--------------------------------------------------------------------------------
1) TEMEL TASARIM KARARI: EKSİK VERİ DOLDURULMAZ (imputation YOK)
--------------------------------------------------------------------------------
Veri setlerinde ortalama %30-57 arası eksik hücre var. Klasik yaklaşım bunları
ortalama/medyan ile doldurmaktır; ancak burada eksiklik BİLGİ TAŞIYOR
(ör. bir varyant için "gnomAD frekansı yok" demek, o varyantın nadir olduğunun
işaretidir). Doldurma bu sinyali silip yapay bir merkez kütlesi yaratır.

Bu yüzden:
  * Sayısal kolonlar NaN olarak BIRAKILIR.
  * Kategorik kolonlar ordinal kodlanır ama NaN yine NaN kalır (0'a çekilmez).
  * Model olarak, eksik değeri NATİF destekleyen gradyan artırmalı ağaç
    (XGBoost / LightGBM) kullanılır. Bu ailedeki algoritmalar her düğümde
    "default direction" (varsayılan yön) öğrenir: NaN örnekler eğitim sırasında
    kaybı en çok azaltan dala yönlendirilir. Yani eksiklik, doldurulmak yerine
    öğrenilen bir karar hâline gelir.

--------------------------------------------------------------------------------
2) 4x4 = 16 BİT PERMÜTASYONU
--------------------------------------------------------------------------------
Kolon isimleri veriyi doğal olarak 4 gruba ayırıyor:
    AL_*  -> allel frekansı / sayısal skorlar (334 kolon)
    CAT_* -> kategorik etiketler (popülasyon, genotip, bölge bayrağı) (6 kolon)
    EK_*  -> ek / türetilmiş öznitelikler (9 kolon)
    AA_*  -> amino asit değişimi (referans / alternatif) (2 kolon)

Her gruba bir bit atanır. 4 bit -> 2^4 = 16 permütasyon (4x4'lük ızgara):

    bit indeksi :   3     2     1     0
    grup        :  AL    CAT    EK    AA
    örnek 1011  : AÇIK  KAPALI AÇIK  AÇIK

`0000` maskesi hiçbir öznitelik bırakmadığı için atlanır -> 15 geçerli koşu.
Amaç: hangi grup kombinasyonunun gerçekten katkı sağladığını ölçmek, yani
kolon düzeyinde değil GRUP DÜZEYİNDE ablasyon çalışması (ablation study) yapmak.

--------------------------------------------------------------------------------
3) DEĞERLENDİRME PROTOKOLÜ
--------------------------------------------------------------------------------
* StratifiedKFold / RepeatedStratifiedKFold: sınıf oranı her katmanda korunur.
  Veri dengesiz (pozitif ağırlıklı) olduğu için düz KFold yanıltıcı olurdu.
* Kategorik kodlama fold DIŞINDA değil fold İÇİNDE öğrenilir (yalnızca eğitim
  katlarındaki kategoriler kullanılır) -> veri sızıntısı (data leakage) önlenir.
  Doğrulama katında görülmemiş kategori NaN'a düşer; model bunu zaten kaldırır.
* Raporlanan metrikler:
    - F1     : pozitif sınıf için kesinlik/duyarlılık dengesi (eşik 0.50)
    - MCC    : Matthews korelasyon katsayısı; dengesiz veride en güvenilir tek
               sayı, karışıklık matrisinin dört hücresini de (TP/TN/FP/FN) kullanır
    - ROC-AUC: eşikten bağımsız ayırt etme gücü
    - AUPRC  : dengesiz veride ROC-AUC'den daha bilgilendirici olan
               kesinlik-duyarlılık eğrisi altındaki alan
  Sıralama MCC'ye göre yapılır (dengesizliğe en dayanıklı ölçüt).
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold

# ==============================================================================
# KONSOL AYARI
# ==============================================================================

# Windows konsolu varsayılan olarak cp1252 kullanıyor; proje yolunda 'ı', 'ğ'
# gibi harfler geçtiği için ilerleme satırları UnicodeEncodeError ile patlıyordu.
# stdout/stderr'i UTF-8'e çeviriyoruz; desteklenmeyen bir terminalde ise
# errors="replace" ile program çökmek yerine karakteri '?' olarak basıyor.
for _akis in (sys.stdout, sys.stderr):
    try:
        _akis.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):  # yeniden yönlendirilmiş akışlar
        pass


# ==============================================================================
# SABİTLER
# ==============================================================================

# Bit sırası: en anlamlı bitten (MSB) en anlamsıza (LSB).
# 0b1000 = AL, 0b0100 = CAT, 0b0010 = EK, 0b0001 = AA
GRUP_SIRASI: tuple[str, ...] = ("AL", "CAT", "EK", "AA")

# Öznitelik olmayan, modele asla girmeyecek kolonlar.
HEDEF_KOLON = "Label"
KIMLIK_KOLON = "Variant_ID"


# ==============================================================================
# VERİ HAZIRLIĞI
# ==============================================================================

def veri_yukle(csv_yolu: str) -> tuple[pd.DataFrame, np.ndarray]:
    """CSV'yi okur, öznitelik matrisi X ve hedef vektörü y döndürür.

    DİKKAT: Burada hiçbir eksik değer doldurulmaz, hiçbir satır atılmaz.
    Tek yaptığımız kimlik ve hedef kolonlarını X'ten ayırmaktır.
    """
    df = pd.read_csv(csv_yolu)

    y = df[HEDEF_KOLON].astype(int).to_numpy()
    X = df.drop(columns=[c for c in (HEDEF_KOLON, KIMLIK_KOLON) if c in df.columns])

    return X, y


def grup_kolonlari(X: pd.DataFrame, grup: str) -> list[str]:
    """Verilen ön ek grubuna ait kolon isimlerini döndürür (ör. 'AL' -> AL_1..AL_334)."""
    onek = grup + "_"
    return [c for c in X.columns if c.startswith(onek)]


def maske_kolonlari(X: pd.DataFrame, maske: int) -> list[str]:
    """4 bitlik maskeye karşılık gelen kolon listesini üretir.

    maske 0..15 arası bir tam sayıdır. GRUP_SIRASI'ndaki i. grup için ilgili bit:
        bit = (maske >> (len(GRUP_SIRASI) - 1 - i)) & 1
    """
    secilen: list[str] = []
    for i, grup in enumerate(GRUP_SIRASI):
        bit = (maske >> (len(GRUP_SIRASI) - 1 - i)) & 1
        if bit:
            secilen.extend(grup_kolonlari(X, grup))
    return secilen


def maske_metni(maske: int) -> str:
    """Maskeyi '1011' biçiminde okunabilir bit dizesine çevirir."""
    return format(maske, "04b")


def maske_etiketi(maske: int) -> str:
    """Maskeyi 'AL+EK+AA' gibi grup isimleriyle yazar (boş maske için '-')."""
    aktif = [
        g for i, g in enumerate(GRUP_SIRASI)
        if (maske >> (len(GRUP_SIRASI) - 1 - i)) & 1
    ]
    return "+".join(aktif) if aktif else "-"


# ==============================================================================
# KATEGORİK KODLAMA (eksikler korunarak)
# ==============================================================================

def kategorik_kodla(
    X_egitim: pd.DataFrame, X_dogrulama: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Metin (object) kolonlarını sayısal koda çevirir; NaN'ları NaN bırakır.

    ALGORİTMA — sızıntısız ordinal kodlama:
      1. Sözlük YALNIZCA eğitim katından çıkarılır (fit-on-train).
      2. Her benzersiz kategoriye 0, 1, 2, ... tam sayısı verilir.
      3. NaN hiçbir koda eşlenmez -> float sütunda np.nan olarak kalır,
         böylece ağaç modeli onu "eksik" olarak görmeye devam eder.
      4. Doğrulama katında eğitimde görülmemiş kategori de NaN'a düşer;
         bu, bilinmeyen kategoriyi rastgele bir sayıya eşlemekten daha güvenlidir.

    Not: One-hot yerine ordinal kodlama seçildi, çünkü (a) ağaç tabanlı modeller
    ordinal kodu eşik bölmeleriyle zaten parçalayabiliyor, (b) one-hot NaN'ı
    "hepsi sıfır" satırına dönüştürüp eksiklik bilgisini yok ediyor.
    """
    X_egitim = X_egitim.copy()
    X_dogrulama = X_dogrulama.copy()

    metin_kolonlar = X_egitim.select_dtypes(include="object").columns

    for kolon in metin_kolonlar:
        # Sözlük: eğitim katındaki benzersiz, boş olmayan değerler
        kategoriler = pd.Index(X_egitim[kolon].dropna().unique())
        sozluk = {deger: kod for kod, deger in enumerate(kategoriler)}

        # .map() sözlükte olmayan her şeyi (NaN dâhil) NaN yapar -> tam istediğimiz.
        X_egitim[kolon] = X_egitim[kolon].map(sozluk).astype("float64")
        X_dogrulama[kolon] = X_dogrulama[kolon].map(sozluk).astype("float64")

    return X_egitim, X_dogrulama


# ==============================================================================
# YAPILANDIRMA VE SONUÇ KAPLARI
# ==============================================================================

@dataclass
class DeneyAyari:
    """Bir panelin (veri setinin) deney yapılandırması."""

    veri_adi: str                 # 'MASTER', 'KANSER', ...
    csv_yolu: str
    cikti_yolu: str
    n_katman: int = 5             # StratifiedKFold katman sayısı
    n_tekrar: int = 1             # Küçük veride varyansı düşürmek için tekrar sayısı
    tohum: int = 42               # Yeniden üretilebilirlik (reproducibility)
    model_adi: str = "XGBoost"
    model_parametreleri: dict = field(default_factory=dict)


@dataclass
class MaskeSonucu:
    """Tek bir bit permütasyonunun çapraz doğrulama özeti."""

    maske: int
    etiket: str
    n_oznitelik: int
    eksik_yuzde: float
    f1: float
    mcc: float
    roc_auc: float
    auprc: float
    sure_sn: float


# ==============================================================================
# MODEL KAYIT DEFTERİ (4 ALGORİTMA)
# ==============================================================================
#
# Desteklenen algoritmalar ve EKSİK VERİYİ NASIL ELE ALDIKLARI:
#
#   XGBoost      : `missing=np.nan`. Her düğümde eksik örnekler için bir
#                  "varsayılan yön" (default direction) öğrenilir; NaN'lar
#                  eğitim kaybını en çok azaltan dala yönlendirilir.
#   LightGBM     : `use_missing=True` (varsayılan). XGBoost ile aynı mantık;
#                  ek olarak EFB/GOSS ile yüksek boyutta daha hızlı.
#   RandomForest : scikit-learn >= 1.4 ile ağaç bölücüsü NaN'ı natif destekler.
#                  Bölme sırasında eksikler tek blok hâlinde sola veya sağa
#                  gönderilir; hangisinin daha iyi olduğu eğitimde denenir.
#   Stacking     : Üç taban öğreniciyi (XGB + LGBM + RF) birleştirir.
#                  Taban modeller NaN'ı kendileri kaldırdığı için meta
#                  öğreniciye (LogisticRegression) sadece OLASILIKLAR gider,
#                  yani meta katmanda eksik değer sorunu hiç oluşmaz.
#
# HİÇBİR ALGORİTMADA imputation (doldurma) yapılmaz.
#
# SINIF DENGESİZLİĞİ:
#   Ağaç artırma (XGB/LGBM) -> scale_pos_weight = negatif / pozitif
#   Ormanlar / lojistik     -> class_weight = "balanced" (aynı oranı üretir)

# Kullanıcının yazdığı ismi normalleştirmek için (büyük/küçük harf, boşluk).
DESTEKLENEN_MODELLER = ("XGBoost", "LightGBM", "RandomForest", "Stacking")


def _xgboost_kur(ayar: "DeneyAyari", poz_agirlik: float, ek: dict):
    """XGBoost sınıflandırıcısını kurar."""
    from xgboost import XGBClassifier

    varsayilan = dict(
        n_estimators=400,
        learning_rate=0.05,
        max_depth=5,
        min_child_weight=1.0,
        subsample=0.9,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        scale_pos_weight=poz_agirlik,
        tree_method="hist",     # histogram tabanlı bölme -> hızlı ve NaN uyumlu
        missing=np.nan,         # EKSİK VERİ DOLDURULMADAN İŞLENİR
        eval_metric="logloss",
        random_state=ayar.tohum,
        n_jobs=-1,
    )
    varsayilan.update(ek)
    return XGBClassifier(**varsayilan)


def _lightgbm_kur(ayar: "DeneyAyari", poz_agirlik: float, ek: dict):
    """LightGBM sınıflandırıcısını kurar (yaprak-öncelikli / leaf-wise büyüme)."""
    from lightgbm import LGBMClassifier

    varsayilan = dict(
        n_estimators=400,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=10,
        subsample=0.9,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        scale_pos_weight=poz_agirlik,
        random_state=ayar.tohum,
        n_jobs=-1,
        verbose=-1,             # LightGBM'in bilgi mesajlarını sustur
    )
    varsayilan.update(ek)
    return LGBMClassifier(**varsayilan)


def _randomforest_kur(ayar: "DeneyAyari", poz_agirlik: float, ek: dict):
    """RandomForest sınıflandırıcısını kurar (torbalama / bagging + rastgele altuzay).

    Artırma (boosting) yöntemlerinden farkı: ağaçlar birbirinden BAĞIMSIZ
    eğitilir ve oyları ortalanır. Bu, küçük panellerde artırmaya göre daha
    düşük varyans verebiliyor — nitekim tablo2'de KANSER ve CFTR panellerinde
    en iyi MCC'yi RandomForest almış.
    """
    from sklearn.ensemble import RandomForestClassifier

    varsayilan = dict(
        n_estimators=500,
        max_depth=None,
        min_samples_leaf=2,
        max_features="sqrt",    # her bölmede sqrt(p) kolon -> ağaçları çeşitlendirir
        class_weight="balanced",
        random_state=ayar.tohum,
        n_jobs=-1,
    )
    varsayilan.update(ek)
    return RandomForestClassifier(**varsayilan)


def _stacking_kur(ayar: "DeneyAyari", poz_agirlik: float, ek: dict):
    """Stacking (yığınlama) topluluğunu kurar.

    ALGORİTMA:
      1. Taban öğreniciler (XGBoost, LightGBM, RandomForest) İÇ çapraz
         doğrulama ile eğitilir; her biri out-of-fold olasılık üretir.
      2. Bu olasılıklar yeni bir öznitelik matrisi olur.
      3. Meta öğrenici (LogisticRegression) bu matris üzerinde hangi tabana ne
         kadar güveneceğini öğrenir.

    İç CV şart: taban modellerin kendi eğitim verisi üzerindeki (aşırı iyimser)
    tahminleriyle meta öğreniciyi beslemek sızıntı yaratırdı. `cv=3` seçildi —
    5 yerine 3, çünkü dış CV zaten var ve maliyet katlanarak büyüyor.

    `ek` sözlüğünde tanınan özel anahtarlar:
        taban_parametreleri : taban öğrenicilere iletilecek ortak parametreler
        cv, passthrough     : StackingClassifier'a doğrudan geçer
    """
    from sklearn.ensemble import StackingClassifier
    from sklearn.linear_model import LogisticRegression

    ek = dict(ek)  # çağıranın sözlüğünü bozma
    taban_parametreleri = ek.pop("taban_parametreleri", {})

    tabanlar = [
        ("xgb", _xgboost_kur(ayar, poz_agirlik, taban_parametreleri)),
        ("lgbm", _lightgbm_kur(ayar, poz_agirlik, taban_parametreleri)),
        ("rf", _randomforest_kur(ayar, poz_agirlik, taban_parametreleri)),
    ]

    varsayilan = dict(
        estimators=tabanlar,
        final_estimator=LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=ayar.tohum,
        ),
        cv=3,                   # iç çapraz doğrulama katman sayısı
        stack_method="predict_proba",
        passthrough=False,      # meta öğrenici HAM özniteliği görmez -> NaN sorunu yok
        n_jobs=1,               # taban modeller zaten n_jobs=-1 kullanıyor
    )
    varsayilan.update(ek)
    return StackingClassifier(**varsayilan)


# İsim -> kurucu fonksiyon eşlemesi. Yeni bir algoritma eklemek için buraya
# bir satır yazmak yeterli; deney akışının geri kalanı değişmez.
MODEL_KURUCULARI = {
    "xgboost": _xgboost_kur,
    "lightgbm": _lightgbm_kur,
    "randomforest": _randomforest_kur,
    "stacking": _stacking_kur,
}


def model_olustur(ayar: DeneyAyari, y_egitim: np.ndarray):
    """Ayardaki `model_adi`'na göre uygun sınıflandırıcıyı üretir.

    Sınıf ağırlığı HER KATMANDA yeniden hesaplanır; katmanlar arasında
    pozitif/negatif oranı birebir aynı olmayabildiği için bu daha doğrudur.
    """
    neg = int((y_egitim == 0).sum())
    poz = int((y_egitim == 1).sum())
    poz_agirlik = (neg / poz) if poz > 0 else 1.0

    anahtar = ayar.model_adi.lower().replace(" ", "").replace("-", "")
    if anahtar not in MODEL_KURUCULARI:
        raise ValueError(
            f"Bilinmeyen model adi: {ayar.model_adi!r}. "
            f"Desteklenenler: {', '.join(DESTEKLENEN_MODELLER)}"
        )

    return MODEL_KURUCULARI[anahtar](ayar, poz_agirlik, ayar.model_parametreleri)


# ==============================================================================
# ÇAPRAZ DOĞRULAMA
# ==============================================================================

def capraz_dogrula(
    X: pd.DataFrame, y: np.ndarray, ayar: DeneyAyari
) -> tuple[float, float, float, float]:
    """Katmanlı çapraz doğrulama yapar, (F1, MCC, ROC-AUC, AUPRC) döndürür.

    Metrikler her katmanda ayrı ayrı hesaplanıp ORTALAMASI alınır (fold'lar
    üzerinde makro ortalama). Havuzlanmış (pooled) hesap yerine bunu tercih
    ettik; küçük panellerde tek bir talihsiz katmanın sonucu domine etmesini
    engelliyor.
    """
    cv = RepeatedStratifiedKFold(
        n_splits=ayar.n_katman, n_repeats=ayar.n_tekrar, random_state=ayar.tohum
    )

    f1_ler, mcc_ler, auc_lar, ap_ler = [], [], [], []

    for egitim_idx, dogrulama_idx in cv.split(X, y):
        X_eg, X_dg = X.iloc[egitim_idx], X.iloc[dogrulama_idx]
        y_eg, y_dg = y[egitim_idx], y[dogrulama_idx]

        # Kategorik sözlük yalnızca eğitim katından öğrenilir (sızıntı yok).
        X_eg, X_dg = kategorik_kodla(X_eg, X_dg)

        model = model_olustur(ayar, y_eg)
        model.fit(X_eg, y_eg)

        olasilik = model.predict_proba(X_dg)[:, 1]
        tahmin = (olasilik >= 0.50).astype(int)   # naif eşik

        f1_ler.append(f1_score(y_dg, tahmin, zero_division=0))
        mcc_ler.append(matthews_corrcoef(y_dg, tahmin))

        # Katmanda tek sınıf kalırsa AUC tanımsızdır -> o katman atlanır.
        if len(np.unique(y_dg)) > 1:
            auc_lar.append(roc_auc_score(y_dg, olasilik))
            ap_ler.append(average_precision_score(y_dg, olasilik))

    def ortalama(liste: list[float]) -> float:
        return float(np.mean(liste)) if liste else float("nan")

    return ortalama(f1_ler), ortalama(mcc_ler), ortalama(auc_lar), ortalama(ap_ler)


# ==============================================================================
# DENEY DÖNGÜSÜ
# ==============================================================================

def permutasyonlari_calistir(ayar: DeneyAyari) -> tuple[list[MaskeSonucu], dict]:
    """16 bit permütasyonunun tamamını sırayla dener.

    Maske 0 (0000) hiçbir öznitelik içermediği için atlanır -> 15 geçerli koşu.
    """
    X_ham, y = veri_yukle(ayar.csv_yolu)

    meta = {
        "satir": len(X_ham),
        "toplam_kolon": X_ham.shape[1],
        "pozitif": int((y == 1).sum()),
        "negatif": int((y == 0).sum()),
        "genel_eksik_yuzde": float(X_ham.isna().to_numpy().mean() * 100),
        "grup_boyutlari": {g: len(grup_kolonlari(X_ham, g)) for g in GRUP_SIRASI},
    }

    sonuclar: list[MaskeSonucu] = []

    for maske in range(1, 16):          # 1..15  (0000 anlamsız)
        kolonlar = maske_kolonlari(X_ham, maske)
        if not kolonlar:                # veri setinde o grup hiç yoksa
            continue

        X_alt = X_ham[kolonlar]
        eksik_yuzde = float(X_alt.isna().to_numpy().mean() * 100)

        baslangic = time.perf_counter()
        f1, mcc, auc, ap = capraz_dogrula(X_alt, y, ayar)
        gecen = time.perf_counter() - baslangic

        sonuclar.append(
            MaskeSonucu(
                maske=maske,
                etiket=maske_etiketi(maske),
                n_oznitelik=len(kolonlar),
                eksik_yuzde=eksik_yuzde,
                f1=f1,
                mcc=mcc,
                roc_auc=auc,
                auprc=ap,
                sure_sn=gecen,
            )
        )

        print(
            f"  [{maske_metni(maske):>4}] {ayar.veri_adi:<7} {sonuclar[-1].etiket:<14}"
            f" oz={len(kolonlar):>3}  F1={f1:.3f}  MCC={mcc:.3f}"
            f"  AUC={auc:.3f}  AUPRC={ap:.3f}  ({gecen:.1f} sn)",
            flush=True,
        )

    return sonuclar, meta


# ==============================================================================
# GRUP KATKI ANALİZİ
# ==============================================================================

def grup_katkilari(sonuclar: list[MaskeSonucu]) -> dict[str, float]:
    """Her grubun ortalama marjinal katkısını hesaplar.

    ALGORİTMA (eşleştirilmiş ablasyon / paired ablation):
      Bir G grubu için, G'nin KAPALI olduğu her maske m ile G'nin AÇIK olduğu
      eşi (m | bit(G)) çiftlenir. İkisinin MCC farkı alınır ve tüm çiftlerin
      ortalaması G'nin katkısı sayılır. Bu, Shapley değerinin "tüm alt kümeler
      üzerinden ortalama marjinal katkı" tanımının 4 oyuncu için tam sayımıdır.
    """
    mcc_haritasi = {s.maske: s.mcc for s in sonuclar}
    katkilar: dict[str, float] = {}

    for i, grup in enumerate(GRUP_SIRASI):
        bit = 1 << (len(GRUP_SIRASI) - 1 - i)
        farklar = []
        for maske in range(0, 16):
            if maske & bit:          # grup zaten açık -> bu maske "kapalı taban" değil
                continue
            acik = maske | bit
            # Maske 0'ın ölçümü yok; taban 0.0 kabul edilir (öznitelik yok = rastgele).
            taban = mcc_haritasi.get(maske, 0.0) if maske != 0 else 0.0
            if acik in mcc_haritasi:
                farklar.append(mcc_haritasi[acik] - taban)
        katkilar[grup] = float(np.mean(farklar)) if farklar else float("nan")

    return katkilar


# ==============================================================================
# RAPORLAMA
# ==============================================================================

def rapor_yaz(ayar: DeneyAyari, sonuclar: list[MaskeSonucu], meta: dict) -> None:
    """Sonuçları insan tarafından okunabilir bir .txt dosyasına yazar."""
    cizgi = "=" * 100

    satirlar: list[str] = []
    ekle = satirlar.append

    ekle(cizgi)
    ekle(f"  {ayar.veri_adi} PANELI  x  {ayar.model_adi.upper()}")
    ekle("  4x4 BIT PERMUTASYON DENEYI (16 KOMBINASYON, 15 EGITILEBILIR)")
    ekle(cizgi)
    ekle("")
    ekle("VERI OZETI")
    ekle("-" * 100)
    ekle(f"  Kaynak dosya        : {ayar.csv_yolu}")
    ekle(f"  Ornek sayisi        : {meta['satir']}")
    ekle(f"  Toplam oznitelik    : {meta['toplam_kolon']}")
    ekle(f"  Sinif dagilimi      : Patojenik(1)={meta['pozitif']}  Benign(0)={meta['negatif']}"
         f"  (oran {meta['pozitif'] / max(meta['negatif'], 1):.2f}:1)")
    ekle(f"  Genel eksik hucre   : %{meta['genel_eksik_yuzde']:.1f}  "
         f"(DOLDURULMADI - NaN olarak modele verildi)")
    ekle("  Grup boyutlari      : " +
         "  ".join(f"{g}={n}" for g, n in meta["grup_boyutlari"].items()))
    ekle("")
    ekle("PROTOKOL")
    ekle("-" * 100)
    ekle(f"  Model               : {ayar.model_adi} "
         f"(natif NaN destegi, scale_pos_weight ile sinif dengeleme)")
    ekle(f"  Capraz dogrulama    : RepeatedStratifiedKFold  "
         f"n_splits={ayar.n_katman}  n_repeats={ayar.n_tekrar}  seed={ayar.tohum}")
    ekle("  Eksik veri politik. : Imputation YOK. Agac dugumleri NaN icin "
         "varsayilan yon ogrenir.")
    ekle("  Kategorik kodlama   : Fold-ici ordinal encode; gorulmemis/eksik kategori NaN kalir.")
    ekle("  Karar esigi         : 0.50 (naif esik) - F1 ve MCC bu esikte hesaplandi.")
    ekle("  Bit duzeni          : " +
         "  ".join(f"bit{len(GRUP_SIRASI) - 1 - i}={g}" for i, g in enumerate(GRUP_SIRASI)))
    ekle("")

    # ---- Tüm permütasyonlar, maske sırasına göre -------------------------------
    ekle("TUM PERMUTASYONLAR (bit sirasina gore)")
    ekle("-" * 100)
    ekle(f"{'BIT':<6}{'GRUPLAR':<16}{'OZNTL':>7}{'EKSIK%':>9}{'F1':>9}"
         f"{'MCC':>9}{'ROC-AUC':>10}{'AUPRC':>9}{'SURE(sn)':>10}")
    ekle("-" * 100)
    for s in sorted(sonuclar, key=lambda r: r.maske):
        ekle(
            f"{maske_metni(s.maske):<6}{s.etiket:<16}{s.n_oznitelik:>7}"
            f"{s.eksik_yuzde:>9.1f}{s.f1:>9.3f}{s.mcc:>9.3f}"
            f"{s.roc_auc:>10.3f}{s.auprc:>9.3f}{s.sure_sn:>10.1f}"
        )
    ekle("")

    # ---- MCC'ye göre sıralı liste ----------------------------------------------
    ekle("SIRALAMA (MCC'ye gore azalan - dengesiz veride en guvenilir olcut)")
    ekle("-" * 100)
    ekle(f"{'#':<4}{'BIT':<6}{'GRUPLAR':<16}{'MCC':>9}{'F1':>9}{'ROC-AUC':>10}{'AUPRC':>9}")
    ekle("-" * 100)
    for sira, s in enumerate(sorted(sonuclar, key=lambda r: r.mcc, reverse=True), start=1):
        ekle(f"{sira:<4}{maske_metni(s.maske):<6}{s.etiket:<16}"
             f"{s.mcc:>9.3f}{s.f1:>9.3f}{s.roc_auc:>10.3f}{s.auprc:>9.3f}")
    ekle("")

    # ---- Grup katkı analizi -----------------------------------------------------
    katkilar = grup_katkilari(sonuclar)
    ekle("GRUP MARJINAL KATKISI (ortalama MCC degisimi; eslestirilmis ablasyon)")
    ekle("-" * 100)
    for grup, katki in sorted(katkilar.items(), key=lambda kv: kv[1], reverse=True):
        isaret = "+" if katki >= 0 else ""
        ekle(f"  {grup:<5} ({meta['grup_boyutlari'][grup]:>3} kolon) : {isaret}{katki:.4f} MCC")
    ekle("")
    ekle("  Yorum: pozitif deger, grup eklendiginde modelin ORTALAMA olarak iyilestigini;")
    ekle("         negatif deger, grubun gurultu ekleyip performansi dusurdugunu gosterir.")
    ekle("")

    # ---- En iyi permütasyon -----------------------------------------------------
    en_iyi = max(sonuclar, key=lambda r: r.mcc)
    tam = next((s for s in sonuclar if s.maske == 0b1111), None)
    ekle("SONUC")
    ekle("-" * 100)
    ekle(f"  En iyi permutasyon  : {maske_metni(en_iyi.maske)}  ({en_iyi.etiket})")
    ekle(f"  Oznitelik sayisi    : {en_iyi.n_oznitelik}")
    ekle(f"  MCC / F1            : {en_iyi.mcc:.4f} / {en_iyi.f1:.4f}")
    ekle(f"  ROC-AUC / AUPRC     : {en_iyi.roc_auc:.4f} / {en_iyi.auprc:.4f}")
    if tam is not None:
        fark = en_iyi.mcc - tam.mcc
        ekle(f"  Tam set (1111) MCC  : {tam.mcc:.4f}   -> en iyiye gore fark: {fark:+.4f}")
        if en_iyi.maske != 0b1111:
            ekle(f"  NOT: Tum gruplari kullanmak en iyi sonucu VERMEDI; "
                 f"{en_iyi.etiket} alt kumesi daha iyi genelledi.")
        else:
            ekle("  NOT: Tum gruplarin birlikte kullanimi en iyi sonucu verdi.")
    ekle("")
    ekle(cizgi)

    metin = "\n".join(satirlar) + "\n"
    with open(ayar.cikti_yolu, "w", encoding="utf-8") as dosya:
        dosya.write(metin)

    print(f"\n>> Rapor yazildi: {ayar.cikti_yolu}\n")


# ==============================================================================
# MAKİNE OKUNUR ÇIKTI (devam edebilme / resume için)
# ==============================================================================
#
# Insan icin .txt yaziyoruz, ama bir koşu yarıda kesilirse (oturum kapanması,
# makinenin uyuması) tamamlanmış (panel, algoritma) çiftlerini baştan koşmak
# saatler kaybettiriyor. Bu yüzden aynı sonuçları bir de .json olarak
# saklıyoruz; `tum_16_calistir.py` json'u görünce o çifti atlıyor.
#
# JSON, .txt'nin yanına aynı isimle yazılır:
#     testler/master_stacking_sonuclar.txt
#     testler/master_stacking_sonuclar.json


def json_yolu(cikti_yolu: str) -> Path:
    """Rapor .txt yolundan karşılık gelen .json yolunu üretir."""
    return Path(cikti_yolu).with_suffix(".json")


def sonuc_json_yaz(ayar: DeneyAyari, sonuclar: list[MaskeSonucu], meta: dict) -> None:
    """Sonuçları makine okunur biçimde kaydeder."""
    govde = {
        "veri_adi": ayar.veri_adi,
        "model_adi": ayar.model_adi,
        "n_katman": ayar.n_katman,
        "n_tekrar": ayar.n_tekrar,
        "tohum": ayar.tohum,
        "meta": meta,
        "sonuclar": [asdict(s) for s in sonuclar],
    }
    with open(json_yolu(ayar.cikti_yolu), "w", encoding="utf-8") as dosya:
        json.dump(govde, dosya, ensure_ascii=False, indent=2)


def sonuc_json_oku(cikti_yolu: str) -> tuple[list[MaskeSonucu], dict] | None:
    """Kaydedilmiş sonucu geri yükler; dosya yoksa veya bozuksa None döner."""
    yol = json_yolu(cikti_yolu)
    if not yol.exists():
        return None
    try:
        with open(yol, encoding="utf-8") as dosya:
            govde = json.load(dosya)
        sonuclar = [MaskeSonucu(**kayit) for kayit in govde["sonuclar"]]
        return sonuclar, govde["meta"]
    except (json.JSONDecodeError, KeyError, TypeError):
        # Yarım yazılmış / eski şemalı dosya -> yok say, çift yeniden koşulsun.
        return None


# ==============================================================================
# TEK GİRİŞ NOKTASI
# ==============================================================================

def deneyi_yurut(ayar: DeneyAyari) -> tuple[list[MaskeSonucu], dict]:
    """Bir panel için: veriyi yükle -> 15 permutasyonu çalıştır -> raporu yaz.

    Sonuç listesi ve meta bilgisi geri döndürülür; `tum_16_calistir.py`
    bunları kullanarak 4x4 panel x algoritma özetini üretiyor.
    """
    print(f"\n### {ayar.veri_adi} paneli baslatildi ({ayar.model_adi}) ###")
    sonuclar, meta = permutasyonlari_calistir(ayar)
    rapor_yaz(ayar, sonuclar, meta)
    sonuc_json_yaz(ayar, sonuclar, meta)
    return sonuclar, meta
