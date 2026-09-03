# Eğitim verisi

Eğitim CSV'leri depoda **tek konumda** duruyor:

    data/sources/ismail/modellerin_denenmesi/train_sets/YARISMA_TRAIN_<PANEL>.csv

`src/train2.py` varsayılan olarak `./veri` bekler. Kopyalamak yerine bağ kurun:

```bash
ln -s ../data/sources/ismail/modellerin_denenmesi/train_sets veri
# ya da
python3 src/train2.py --data data/sources/ismail/modellerin_denenmesi/train_sets --out artefakt
```

Dört panelin md5'i iki iş kolunda birebir aynıdır (02.09.2026'da doğrulandı) —
veri ayrışması yok.
