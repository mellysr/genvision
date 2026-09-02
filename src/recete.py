"""Panel bazlı reçete — ölçümle belirlendi, tahminle değil.

Kaynak ölçüm: iç içe (nested) eşik protokolüyle elde edilen "dürüst" tahmini
test F1. Raporlanan (eşiğin aynı veride seçildiği) F1 küçük panellerde 0.03-0.07
iyimser çıktığı için karar bu tabloya göre verildi:

    Panel    ham    +AA   ENS+AA      seçim
    MASTER  0.500  0.513  0.522   ->  ENS+AA
    KANSER  0.656  0.654  0.664   ->  ENS+AA
    PAH     0.627  0.586  0.578   ->  ham
    CFTR    0.616  0.574  0.556   ->  ham

Örüntü: MASTER (n=2931) ve KANSER (AUC 0.91, kolay panel) ek özellik ve model
çeşitliliğinden kazanıyor. PAH (AUC 0.78, zor) ve CFTR (n=111) ise ek kapasiteyle
aşırı uyum yapıyor -- ikisi de HAM, tek LightGBM ile en iyi.

Bu yüzden "her panele aynı gelişmiş boru hattı" YANLIŞ bir karardır; dört panel
dört ayrı reçete ister (hocanın "dört ayrı model" vurgusunun veri tarafındaki
karşılığı).
"""

RECETE = {
    "MASTER": {"kinds": ("lgb", "xgb", "cat"), "aa": True,  "sabit_at": True, "takviye": False},
    "KANSER": {"kinds": ("lgb", "xgb", "cat"), "aa": True,  "sabit_at": True, "takviye": False,
               # Optuna (optuna_arama.py, 60 deneme) — YALNIZ lgb ailesine uygulanır.
               # Kabul: doğrulama tohumlarında (101/202/303) eşleştirilmiş kazanç
               # +0.0355, katların %60'ında; KANSER'in tohum gürültü tabanı
               # -0.0043..+0.0195 (null_tohum.py) -> tabanı ~1.8 kat aşıyor.
               "hp": {"lgb": {
                   "class_weight": True,
                   "n_estimators": 550,
                   "learning_rate": 0.13724707675727593,
                   "num_leaves": 22,
                   "min_child_samples": 34,
                   "subsample": 0.8336296940280143,
                   "colsample_bytree": 0.2774125250552315,
                   "reg_lambda": 0.0382820600137762,
                   "reg_alpha": 0.005269789256455265,
                   "min_split_gain": 0.21149634320379002,
               }}},
    "PAH":    {"kinds": ("lgb",),              "aa": False, "sabit_at": False, "takviye": False,
               # Transdüktif mod YALNIZ bu panelde açık (deney_transduktif.py,
               # 20 bölünme, kilitli %30 test kompozisyonuna örneklenmiş,
               # etiketler hiç kullanılmadan):
               #   PAH     F1 0.5244 -> 0.5535 (+0.0291), katların %80'inde kazanç
               #   KANSER  +0.0041 ama kazanma %30  -> reddedildi
               #   MASTER  -0.0006 AUC, nötr        -> reddedildi
               #   CFTR    ölçülemedi (kilitli küme kompozisyona inince 7 satır)
               "transduktif": True},
    "CFTR":   {"kinds": ("lgb",),              "aa": False, "sabit_at": False, "takviye": True},
}

# CFTR takviyesi (MASTER satırlarını eğitime ekleme) — ölçüm sonucu:
#
#   protokol                          raporlanan  dürüst   AUC
#   A) takviye yok                       0.645    0.616   0.868
#   B) takviye, ID filtresiz             0.744    0.679   0.942   <- SIZINTILI
#   C) takviye, ID-temiz                 0.722    0.624   0.935
#
# Eski "0.60 -> 0.80" iddiası B protokolünden geliyordu; farkın 0.055'i doğrulama
# katındaki ID'lerin MASTER üzerinden eğitime sızmasıydı. Temiz protokolde F1
# katkısı yalnızca +0.008 (n=111'de sapma ±0.19, yani gürültü sınırında).
#
# Yine de AÇIK: AUC kazancı temiz protokolde bile büyük (0.868 -> 0.935). Yani
# sıralama gerçekten iyileşiyor, F1'e dönüşmemesinin sebebi CFTR'nin eşik platosunun
# sıfır genişlikte olması. Sıralama kazancı daha güvenilir bir sinyal olduğu ve
# ölçülen bir zarar bulunmadığı için takviye AÇIK bırakıldı.
#
# CV'de doğrulama katındaki ID'ler MASTER'dan çıkarılır (sızıntı kalkanı); nihai
# modelde doğrulama katı olmadığı için tüm MASTER satırları kullanılır.

# MASTER için Optuna kazancı (+0.0066) KABUL EDİLMEDİ: null_tohum.py ile ölçülen
# tohum gürültü tabanı -0.0121..+0.0037 (|maks| 0.0121) ve panel ortalamasına
# katkısı yalnız +0.0017 olurdu. PAH (-0.0263) ve CFTR (+0.0436, kazanma %58)
# zaten kabul kuralını geçmedi.

# Nested protokolle ölçülen dürüst beklenti (rapora bu yazılmalı, ham F1 değil)
DURUST_F1 = {"MASTER": 0.522, "KANSER": 0.664, "PAH": 0.627, "CFTR": 0.616}

# Eğitim tohumları: nihai modeller tüm veride bu tohumlarla ayrı ayrı eğitilip
# olasılıkları ortalanır (varyans azaltma).
SEEDS = (7, 21, 42)
