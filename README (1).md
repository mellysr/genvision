# GenVision — TEKNOFEST Sağlıkta Yapay Zeka Yarışması

Missense varyant patojenite tahmini üzerine çalışan takım reposu.

## Yapı

```
genvision-teknofest/
├── data/
│   ├── sources.md      ← Açık kaynak veri havuzu (link + açıklama)
│   ├── raw/             ← İndirilen ham veri (repoya yüklenmez, .gitignore'da)
│   └── processed/       ← Panel bazlı işlenmiş/temizlenmiş veri
├── notebooks/           ← Keşif ve deneme notebook'ları
├── src/                 ← Feature pipeline, model, eğitim scriptleri
└── data/sources.md      ← herkesin katkı yapacağı ortak kaynak listesi
```

## Veri kaynağı eklemek için

1. `data/sources.md` dosyasını aç.
2. Bulduğun kaynağı tablodaki formatta (Kaynak Adı, Link, Açıklama, Lisans, Hangi Panel İçin, Ekleyen) yeni bir satır olarak ekle.
3. Ham veri dosyasını indirdiysen `data/raw/` altına koy — bu klasör repoya yüklenmez, sadece kendi bilgisayarında/ortamında kalır. Büyük dosyaları asla `git add` ile ekleme.
4. Commit + push yap, ya da GitHub web arayüzünden direkt düzenleyip commit edebilirsin (komut satırı gerekmez).

## Panel Bilgisi

- 4 ayrı panel (veri seti) var, her biri için ayrı model geliştiriliyor.
- Çıktı formatı: ikili (0 = Benign, 1 = Patojenik), olasılık skoru değil.
- Puanlama: patojenik sınıf F1 skoru, 4 panelin ortalaması.
- İlk panel eğitim seti ~%80 patojenik/%20 benign, test seti ~%20 patojenik/%80 benign — bu prevalans farkı eşik kalibrasyonunda hesaba katılmalı.
