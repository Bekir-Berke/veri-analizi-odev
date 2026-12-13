# Çok Değişkenli Regresyon Analizi — Veri Analizi Dersi Ödevi

İki açık kaynak veri seti üzerinde çok değişkenli regresyon modelleri kurulmuş, model varsayımları
istatistiksel olarak sınanmış ve bulgular yorumlanmıştır.

| | Veri Seti | Bağımlı değişken | Model |
|---|---|---|---|
| 1 | [Medical Cost Personal (Insurance)](https://www.kaggle.com/datasets/mirichoi0218/insurance) — 1338 gözlem | `charges` (sürekli) | Çoklu lineer regresyon |
| 2 | [Pima Indians Diabetes](https://www.openml.org/d/37) — 768 gözlem | `Outcome` (0/1) | Çoklu ikili lojistik regresyon |

## Dosyalar

| Dosya | İçerik |
|---|---|
| `analiz.ipynb` | Çalıştırılmış Jupyter Notebook: ön işleme, varsayım testleri, modeller, grafikler |
| `analiz.py` | Notebook ile aynı kodun düz Python hâli |
| `data/` | Ham veri setleri |
| `ciktilar/` | Şekiller (`sekiller/*.png`) ve sayısal sonuçlar (`sonuclar.json`) |

## Yeniden üretme

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/jupyter nbconvert --to notebook --execute --inplace analiz.ipynb   # veya: .venv/bin/python analiz.py
```

Tüm rastgele işlemlerde `random_state = 42` kullanıldığından sonuçlar birebir tekrarlanabilir.
