# GenVision — Açık Kaynak Veri Havuzu

Her yeni kaynak eklerken lütfen aşağıdaki tablo formatını kullanın.
Kaynağı bulan kişi, kendi adını "Ekleyen" sütununa yazsın.

| Kaynak Adı | Link | Açıklama | Lisans / Kullanım Şartı | Hangi Panel İçin | Ekleyen |
|---|---|---|---|---|---|
| ClinVar | https://www.ncbi.nlm.nih.gov/clinvar/ | NCBI'nin klinik varyant-hastalık ilişkisi veritabanı. Patojenik/Benign/VUS etiketleri sağlar. Zaten ana kaynağımız — güncel sürümü tekrar çekip panellere ek örnek eklemek için kullanılabilir. | Kamuya açık (public domain) | Tüm paneller | Melike |
| gnomAD | https://gnomad.broadinstitute.org/ | Popülasyon allel frekansı veritabanı. Yaygın (yüksek frekanslı) varyantları çekerek benign sınıfını güçlendirmek için kullanılabilir — test setimiz %80 benign olduğu için önemli. | Açık erişim (attribution ile) | Tüm paneller, özellikle benign sınıf dengelemesi | Melike |
| dbNSFP | https://sites.google.com/site/jpopgen/dbNSFP | Grantham mesafesi, korunmuşluk, çoklu tahmin skorları ve frekans bilgisini tek tabloda birleştiren agregatör veritabanı. Feature engineering'i hızlandırır. | Akademik kullanım için ücretsiz | Tüm paneller (feature engineering) | Melike |
| UniProt / HumsaVar | https://www.uniprot.org/help/humsavar | ClinVar'dan bağımsız, ayrı bir kürasyon kaynağı. Çapraz doğrulama veya ek örnek için kullanılabilir. | Açık erişim | Tüm paneller (çapraz doğrulama) | Melike |
| AlphaMissense | https://alphamissense.hegelab.org/ | DeepMind'ın olası tüm missense varyantlar için ürettiği yapısal-tabanlı patojenite skorları. Ek özellik (feature) veya benchmark noktası olarak kullanılabilir. | CC BY-NC-SA (ticari olmayan kullanım) | Tüm paneller (feature/benchmark) | Melike |
| MaveDB | https://www.mavedb.org/ | Deneysel "Deep Mutational Scanning" verisi — laboratuvarda test edilmiş, fonksiyonel etkisi ölçülmüş varyantlar. Benign örnek azlığını gidermek için değerli. | Kaynağa göre değişir, kontrol edilmeli | Benign sınıf zenginleştirme | Melike |
| *(yeni kaynak buraya)* | | | | | |

## Not: Ham veri dosyalarını buraya değil `data/raw/` altına indirin (o klasör .gitignore'da, repo'ya yüklenmez).
