# Panel metrikleri (OOF)

Şartname 7.3 sıralamayı patojenik-odaklı F1 ile yapar ama MCC gibi
ek metriklere başvurabileceğini söyler. Aşağıdaki F1 sütunu test
kompozisyonuna taşınmış (projected) değerdir; MCC ve AUPRC eğitim
dağılımındaki OOF tahminlerinden hesaplanmıştır.

| Panel | Kalibre eşik | F1 (test'e taşınmış) | MCC (test'e taşınmış) | MCC (eğitim dağ.) | AUPRC | ROC-AUC | MCC-optimal eşik | MCC kaybı |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MASTER | 0.895 | 0.528 | 0.445 | 0.477 | 0.931 | 0.859 | 0.895 | +0.000 |
| KANSER | 0.750 | 0.690 | 0.637 | 0.742 | 0.939 | 0.917 | 0.750 | +0.000 |
| PAH | 0.935 | 0.623 | 0.449 | 0.429 | 0.932 | 0.780 | 0.935 | +0.000 |
| CFTR | 0.850 | 0.722 | 0.666 | 0.627 | 0.983 | 0.935 | 0.975 | -0.032 |
| **ORTALAMA** | | **0.641** | 0.549 | 0.569 | 0.946 | 0.873 | | |

**MCC kaybı** sütunu: şartname sıralamayı MCC'ye çevirirse, F1 için
seçtiğimiz eşikle o panelin ulaşılabilir en iyi MCC'si arasındaki fark.
Sıfıra yakın değerler iki metriğin çatışmadığını gösterir.

DİKKAT: MCC de F1 gibi TEST kompozisyonuna taşınarak hesaplanmalıdır.
Eğitim dağılımında hesaplanan MCC (ayrı sütun) yarışma koşulunu temsil
etmez — eğitimde benign %17-31, testte %71-86'dır.
