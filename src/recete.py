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
    "KANSER": {"kinds": ("lgb", "xgb", "cat"), "aa": True,  "sabit_at": True, "takviye": False},
    "PAH":    {"kinds": ("lgb",),              "aa": False, "sabit_at": False, "takviye": False},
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

# Nested protokolle ölçülen dürüst beklenti (rapora bu yazılmalı, ham F1 değil)
DURUST_F1 = {"MASTER": 0.522, "KANSER": 0.664, "PAH": 0.627, "CFTR": 0.616}

# Eğitim tohumları: nihai modeller tüm veride bu tohumlarla ayrı ayrı eğitilip
# olasılıkları ortalanır (varyans azaltma).
SEEDS = (7, 21, 42)
