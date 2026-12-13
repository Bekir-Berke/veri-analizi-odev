# %% [markdown]
# # Çok Değişkenli Regresyon Analizi Ödevi
# **Model 1:** Çoklu Lineer Regresyon — *Medical Cost Personal (Insurance)* veri seti
# **Model 2:** Çoklu (İkili) Lojistik Regresyon — *Pima Indians Diabetes* veri seti
#
# Araçlar: `pandas`, `statsmodels`, `scikit-learn`, `scipy`, `matplotlib`, `seaborn`.
# Tüm şekiller `ciktilar/sekiller/`, sayısal sonuçlar `ciktilar/sonuclar.json` dosyasına kaydedilir
# (PDF rapor bu dosyadan üretilir).

# %%
import sys, json, warnings
from pathlib import Path

import matplotlib
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.diagnostic import (het_breuschpagan, het_white, linear_reset, lilliefors,
                                          acorr_breusch_godfrey)
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson
from sklearn.model_selection import train_test_split
from sklearn.metrics import (mean_squared_error, mean_absolute_error, r2_score, confusion_matrix,
                             accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, roc_curve, ConfusionMatrixDisplay)

warnings.filterwarnings("ignore")
pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 30)
sns.set_theme(style="whitegrid", context="notebook")

SEED = 42
ALPHA = 0.05
OUT = Path("ciktilar")
FIG = OUT / "sekiller"
FIG.mkdir(parents=True, exist_ok=True)
R = {"lineer": {}, "lojistik": {}}   # rapora aktarılacak sonuçlar


def kaydet(ad):
    """Şekli kaydeder, notebook'ta gösterir ve kapatır."""
    plt.tight_layout()
    plt.savefig(FIG / f"{ad}.png", dpi=160, bbox_inches="tight")
    if "ipykernel" in sys.modules:
        plt.show()
    plt.close("all")


def tablo(df, ondalik=4):
    """DataFrame'i JSON'a yazılabilir biçime çevirir."""
    d = df.copy()
    d = d.reset_index()
    d.columns = [str(c) for c in d.columns]
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].round(ondalik)
    return {"columns": list(d.columns), "data": d.astype(object).where(d.notna(), None).values.tolist()}


def iqr_aykiri(s):
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    alt, ust = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return int(((s < alt) | (s > ust)).sum()), float(alt), float(ust)


def vif_tablosu(X):
    Xc = sm.add_constant(X.astype(float))
    return pd.DataFrame({"VIF": [variance_inflation_factor(Xc.values, i) for i in range(1, Xc.shape[1])]},
                        index=X.columns)


# %% [markdown]
# ---
# # BÖLÜM A — Veri Seti 1: Medical Cost Personal (Sürekli Y)
# **Kaynak:** Kaggle — https://www.kaggle.com/datasets/mirichoi0218/insurance
# (ham dosya: https://github.com/stedy/Machine-Learning-with-R-datasets/blob/master/insurance.csv)
#
# | Değişken | Tanım |
# |---|---|
# | age | Sigortalının yaşı (yıl) |
# | sex | Cinsiyet (female / male) |
# | bmi | Vücut kitle indeksi (kg/m²) |
# | children | Sigorta kapsamındaki çocuk sayısı |
# | smoker | Sigara kullanımı (yes / no) |
# | region | ABD'deki yerleşim bölgesi (northeast, northwest, southeast, southwest) |
# | **charges** | **Bağımlı değişken:** yıllık bireysel sağlık sigortası maliyeti (USD) |

# %%
ins_ham = pd.read_csv("data/insurance.csv")
print("Boyut:", ins_ham.shape)
print(ins_ham.dtypes)
ins_ham.head()

# %% [markdown]
# ## A.1 Veri ön işleme: eksik değer, tekrar eden kayıt, aykırı değer

# %%
eksik = ins_ham.isna().sum()
tekrar = int(ins_ham.duplicated().sum())
print("Eksik değerler:\n", eksik)
print("Tekrar eden satır sayısı:", tekrar)
print(ins_ham[ins_ham.duplicated(keep=False)])
ins = ins_ham.drop_duplicates().reset_index(drop=True)
print("Tekrar silindikten sonra boyut:", ins.shape)

aykiri = {}
for c in ["age", "bmi", "children", "charges"]:
    n, alt, ust = iqr_aykiri(ins[c])
    aykiri[c] = {"n": n, "alt": round(alt, 2), "ust": round(ust, 2)}
aykiri_df = pd.DataFrame(aykiri).T
print(aykiri_df)

# charges aykırılarının sigara içicilerle ilişkisi
_, _, ust_ch = iqr_aykiri(ins["charges"])
ayk_ch = ins[ins["charges"] > ust_ch]
pay_sigara = float((ayk_ch["smoker"] == "yes").mean())
print(f"charges aykırılarının %{100*pay_sigara:.1f}'i sigara içicisi.")

R["lineer"].update({
    "n_ham": int(ins_ham.shape[0]), "n": int(ins.shape[0]), "p_ham": int(ins_ham.shape[1] - 1),
    "eksik_toplam": int(eksik.sum()), "tekrar": tekrar,
    "aykiri": tablo(aykiri_df.rename(columns={"n": "Aykırı sayısı", "alt": "Alt sınır", "ust": "Üst sınır"}), 2),
    "aykiri_charges_n": aykiri["charges"]["n"], "aykiri_bmi_n": aykiri["bmi"]["n"],
    "aykiri_charges_sigara_pay": pay_sigara,
})

# %% [markdown]
# ## A.2 Keşifsel veri analizi (EDA)

# %%
eda_sayisal = ins.describe().T[["mean", "std", "min", "25%", "50%", "75%", "max"]]
eda_sayisal.columns = ["Ort.", "Std", "Min", "Q1", "Medyan", "Q3", "Maks"]
print(eda_sayisal.round(2))
kat_ozet = pd.concat([ins[c].value_counts().rename_axis("Düzey").to_frame("n").assign(Değişken=c)
                      for c in ["sex", "smoker", "region"]]).reset_index()[["Değişken", "Düzey", "n"]]
kat_ozet["%"] = (100 * kat_ozet["n"] / len(ins)).round(1)
print(kat_ozet)
ort_sigara = ins.groupby("smoker")["charges"].mean()
R["lineer"].update({"eda": tablo(eda_sayisal, 2), "kat_ozet": tablo(kat_ozet.set_index("Değişken"), 1),
                    "ort_sigara_yes": float(ort_sigara["yes"]), "ort_sigara_no": float(ort_sigara["no"]),
                    "skew_charges": float(stats.skew(ins["charges"]))})

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
sns.histplot(ins["charges"], kde=True, ax=ax[0], color="#4C72B0")
ax[0].set_title("charges dağılımı")
sns.boxplot(data=ins, x="smoker", y="charges", ax=ax[1], palette="Set2")
ax[1].set_title("Sigara kullanımına göre charges")
sns.heatmap(ins[["age", "bmi", "children", "charges"]].corr(), annot=True, fmt=".2f", cmap="RdBu_r",
            vmin=-1, vmax=1, ax=ax[2])
ax[2].set_title("Pearson korelasyon matrisi")
kaydet("A1_eda")

# %% [markdown]
# ## A.3 Kategorik değişkenlerin kodlanması (One-Hot Encoding) ve eğitim/test ayrımı
# `sex`, `smoker` ikili; `region` 4 düzeyli. Kukla değişken tuzağını önlemek için `drop_first=True`
# kullanılmıştır → referans düzeyler: **female, no (sigara içmeyen), northeast**.

# %%
ins_kod = pd.get_dummies(ins, columns=["sex", "smoker", "region"], drop_first=True, dtype=int)
print(ins_kod.head())
tr_i, te_i = train_test_split(ins_kod, test_size=0.20, random_state=SEED)
print("Eğitim:", tr_i.shape, " Test:", te_i.shape)
R["lineer"].update({"n_train": int(len(tr_i)), "n_test": int(len(te_i)),
                    "kod_sutunlar": [c for c in ins_kod.columns if c != "charges"]})

# %% [markdown]
# ## A.4 Temel model (Model 1a): tüm değişkenler doğrusal, ham charges

# %%
X1_cols = ["age", "bmi", "children", "sex_male", "smoker_yes",
           "region_northwest", "region_southeast", "region_southwest"]
y_tr, y_te = tr_i["charges"], te_i["charges"]
m1a = sm.OLS(y_tr, sm.add_constant(tr_i[X1_cols])).fit()
print(m1a.summary())


def varsayim_testleri(model, X, ad):
    """5 temel OLS varsayımı için test istatistikleri."""
    e = model.resid
    z = (e - e.mean()) / e.std(ddof=1)
    sw = stats.shapiro(e)
    ks = stats.kstest(z, "norm")
    lf = lilliefors(e, dist="norm", pvalmethod="approx")   # parametreler tahmin edildiği için düzeltilmiş KS
    bp = het_breuschpagan(e, model.model.exog)
    wh = het_white(e, model.model.exog)
    reset = linear_reset(model, power=2, use_f=True)
    # Otokorelasyon: train_test_split satırları karıştırdığından, DW karışık sırada hesaplanırsa 2'ye yakın
    # çıkması garantidir. Bu nedenle model, verinin ORİJİNAL dosya sırasına göre dizilip yeniden kestirilir
    # (katsayılar aynıdır) ve DW ile Breusch-Godfrey (p-değeri veren) testleri bu sırada yapılır.
    sira = np.argsort(np.asarray(model.model.data.row_labels))
    m_sirali = sm.OLS(model.model.endog[sira], model.model.exog[sira]).fit()
    dw = durbin_watson(m_sirali.resid)
    bg = acorr_breusch_godfrey(m_sirali, nlags=1)
    vif = vif_tablosu(X)
    sonuc = {
        "reset_F": float(reset.fvalue), "reset_p": float(reset.pvalue),
        "shapiro_W": float(sw.statistic), "shapiro_p": float(sw.pvalue),
        "ks_D": float(ks.statistic), "ks_p": float(ks.pvalue),
        "lilliefors_D": float(lf[0]), "lilliefors_p": float(lf[1]),
        "carpiklik": float(stats.skew(e)), "basiklik": float(stats.kurtosis(e)),
        "bp_LM": float(bp[0]), "bp_p": float(bp[1]),
        "white_LM": float(wh[0]), "white_p": float(wh[1]),
        "dw": float(dw), "bg_LM": float(bg[0]), "bg_p": float(bg[1]), "vif_max": float(vif["VIF"].max()), "vif": tablo(vif, 2),
    }
    print(f"\n=== {ad} varsayım testleri ===")
    for k, v in sonuc.items():
        if k != "vif":
            print(f"{k:>14}: {v:.4g}")
    print(vif.round(2))
    return sonuc


def tani_grafikleri(model, ad, baslik):
    e = model.resid
    fit = model.fittedvalues
    z = e / e.std(ddof=1)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    ax[0].scatter(fit, e, s=10, alpha=0.5)
    ax[0].axhline(0, color="red", lw=1)
    lw = sm.nonparametric.lowess(e, fit, frac=0.3)
    ax[0].plot(lw[:, 0], lw[:, 1], color="orange", lw=2, label="LOWESS")
    ax[0].set(xlabel="Tahmin edilen değer", ylabel="Artık", title="Artık – Tahmin (doğrusallık)")
    ax[0].legend()
    sm.qqplot(z, line="45", ax=ax[1], markersize=3)
    ax[1].set(title="Normal Q-Q grafiği", xlabel="Teorik kantiller", ylabel="Örneklem kantilleri")
    ax[2].scatter(fit, np.sqrt(np.abs(z)), s=10, alpha=0.5)
    lw2 = sm.nonparametric.lowess(np.sqrt(np.abs(z)), fit, frac=0.3)
    ax[2].plot(lw2[:, 0], lw2[:, 1], color="orange", lw=2)
    ax[2].set(xlabel="Tahmin edilen değer", ylabel="√|standart artık|", title="Ölçek – Konum (eşvaryans)")
    fig.suptitle(baslik, y=1.02, fontsize=13)
    kaydet(ad)


vt_1a = varsayim_testleri(m1a, tr_i[X1_cols], "Model 1a")
tani_grafikleri(m1a, "A2_tani_model1a", "Model 1a (temel model) tanı grafikleri")

# Saçılım grafikleri: sürekli X'ler ile Y (doğrusallık)
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for a, c in zip(ax, ["age", "bmi", "children"]):
    sns.scatterplot(data=ins, x=c, y="charges", hue="smoker", s=14, alpha=0.6, ax=a, palette="Set1")
    a.set_title(f"charges ~ {c}")
kaydet("A3_sacilim")

# %% [markdown]
# **Gözlem:** Saçılım grafiklerinde (i) yaş–maliyet ilişkisinin hafif dışbükey (eğrisel) olduğu,
# (ii) BMI'nin etkisinin yalnızca **sigara içenlerde ve BMI ≥ 30 (obez)** grubunda belirgin bir sıçrama
# yaptığı görülmektedir. Artık–tahmin grafiğindeki belirgin desen ve RESET testi doğrusallık / model
# belirleme sorununa işaret eder; Breusch-Pagan ve White testleri değişen varyansı gösterir.
#
# ## A.5 Düzeltici işlemler
# 1. **Doğrusallık:** yaşın karesi (age²) ve `sigara × obez` etkileşim terimi eklendi.
# 2. **Çoklu doğrusal bağlantı:** age ve age² arasındaki yapısal bağlantıyı önlemek için yaş **merkezlendi**
#    (age_c = age − ortalama). Kare terimi merkezlenmiş yaştan üretildi.
# 3. **Eşvaryanslılık:** log(charges) dönüşümü denendi; ayrıca son modelde **HC3 dirençli standart hatalar**
#    kullanıldı (değişen varyans kalsa bile çıkarım geçerli olur).
# 4. **Normallik:** n büyük olduğundan (Merkezi Limit Teoremi) katsayı tahminleri asimptotik olarak normaldir;
#    HC3 standart hataları ile birlikte çıkarım güvenilirdir.

# %%
yas_ort = tr_i["age"].mean()


def ozellik_ekle(d):
    d = d.copy()
    d["age_c"] = d["age"] - yas_ort
    d["age_c2"] = d["age_c"] ** 2
    d["obese"] = (d["bmi"] >= 30).astype(int)
    d["smoker_x_obese"] = d["smoker_yes"] * d["obese"]
    return d


tr_i2, te_i2 = ozellik_ekle(tr_i), ozellik_ekle(te_i)

# Merkezleme öncesi/sonrası VIF karşılaştırması (age – age²)
vif_merkezsiz = vif_tablosu(tr_i2[["age"]].assign(age2=tr_i2["age"] ** 2))
vif_merkezli = vif_tablosu(tr_i2[["age_c", "age_c2"]])
print("Merkezsiz age/age² VIF:\n", vif_merkezsiz.round(2))
print("Merkezli age_c/age_c² VIF:\n", vif_merkezli.round(2))

X1b_cols = ["age_c", "age_c2", "bmi", "children", "sex_male", "smoker_yes", "obese", "smoker_x_obese",
            "region_northwest", "region_southeast", "region_southwest"]

# Alternatif: log dönüşümü
m1_log = sm.OLS(np.log(y_tr), sm.add_constant(tr_i2[X1b_cols])).fit()
vt_log = varsayim_testleri(m1_log, tr_i2[X1b_cols], "log(charges) modeli")

# Son model (Model 1b): ham ölçek + düzeltilmiş fonksiyonel form, HC3 dirençli SE
m1b_ols = sm.OLS(y_tr, sm.add_constant(tr_i2[X1b_cols])).fit()
m1b = m1b_ols.get_robustcov_results(cov_type="HC3")
print(m1b.summary())
vt_1b = varsayim_testleri(m1b_ols, tr_i2[X1b_cols], "Model 1b")
tani_grafikleri(m1b_ols, "A4_tani_model1b", "Model 1b (düzeltilmiş model) tanı grafikleri")

R["lineer"].update({
    "vt_1a": vt_1a, "vt_log": vt_log, "vt_1b": vt_1b,
    "vif_merkezsiz_max": float(vif_merkezsiz["VIF"].max()),
    "vif_merkezli_max": float(vif_merkezli["VIF"].max()),
    "yas_ort": float(yas_ort),
    "log_r2": float(m1_log.rsquared),
})

# %% [markdown]
# **Düzeltme sonrası durum (Model 1b):**
# * RESET p > 0,05 → fonksiyonel form sorunu giderildi (doğrusallık sağlandı).
# * Breusch-Pagan ve White p > 0,05 → değişen varyans ortadan kalktı. log(charges) dönüşümü ise
#   değişen varyansı gidermedi ve RESET'i kötüleştirdi; bu nedenle ham ölçek tercih edildi.
# * VIF < 5 → çoklu doğrusal bağlantı yok (merkezleme ile age–age² VIF'i ~43'ten ~1'e indi).
#   statsmodels'ın verdiği yüksek "condition number" uyarısı değişkenlerin ölçek farkından kaynaklanır, VIF ile
#   doğrulandığı üzere gerçek bir bağlantı sorunu değildir.
# * Durbin-Watson ≈ 2 ve Breusch-Godfrey p > 0,05 → otokorelasyon yok (testler verinin orijinal sırasında
#   yapılmıştır; veri kesitsel olduğundan beklenen sonuç).
# * Shapiro-Wilk / KS → normallik hâlâ reddediliyor: sigara içmediği hâlde çok yüksek maliyeti olan küçük bir
#   alt grup sağ kuyrukta yığılma yaratıyor. n = 1069 olduğundan MLT gereği katsayı dağılımları yaklaşık normaldir
#   ve HC3 dirençli standart hatalar kullanılmıştır.
#
# ## A.6 Model performansı (R², Düzeltilmiş R², RMSE, MAE, F-testi)

# %%
def performans(model_ols, Xtr, Xte):
    p_tr = model_ols.predict(sm.add_constant(Xtr, has_constant="add"))
    p_te = model_ols.predict(sm.add_constant(Xte, has_constant="add"))
    return {
        "R2": float(model_ols.rsquared), "R2_adj": float(model_ols.rsquared_adj),
        "F": float(model_ols.fvalue), "F_p": float(model_ols.f_pvalue),
        "df_model": int(model_ols.df_model), "df_resid": int(model_ols.df_resid),
        "RMSE_train": float(np.sqrt(mean_squared_error(y_tr, p_tr))),
        "MAE_train": float(mean_absolute_error(y_tr, p_tr)),
        "RMSE_test": float(np.sqrt(mean_squared_error(y_te, p_te))),
        "MAE_test": float(mean_absolute_error(y_te, p_te)),
        "R2_test": float(r2_score(y_te, p_te)),
    }


perf_1a = performans(m1a, tr_i[X1_cols], te_i[X1_cols])
perf_1b = performans(m1b_ols, tr_i2[X1b_cols], te_i2[X1b_cols])
perf_1b["F_robust"] = float(np.squeeze(m1b.fvalue))
perf_1b["F_robust_p"] = float(np.squeeze(m1b.f_pvalue))
perf_df = pd.DataFrame({"Model 1a (temel)": perf_1a, "Model 1b (son)": perf_1b}).T
print(perf_df.round(4))

pred_te = m1b_ols.predict(sm.add_constant(te_i2[X1b_cols], has_constant="add"))
fig, ax = plt.subplots(figsize=(5.5, 5))
ax.scatter(y_te, pred_te, s=14, alpha=0.6)
lim = [0, max(y_te.max(), pred_te.max()) * 1.05]
ax.plot(lim, lim, "r--", lw=1)
ax.set(xlabel="Gerçek charges (test)", ylabel="Tahmin", title="Model 1b: gerçek vs. tahmin (test seti)")
kaydet("A5_gercek_tahmin")
R["lineer"].update({"perf_1a": perf_1a, "perf_1b": perf_1b})

# %% [markdown]
# ## A.7 Katsayılar (HC3 dirençli standart hatalarla)

# %%
ci = m1b.conf_int()
kats = pd.DataFrame({"B": m1b.params, "SE (HC3)": m1b.bse, "t": m1b.tvalues, "p": m1b.pvalues,
                     "%95 GA alt": ci[:, 0], "%95 GA üst": ci[:, 1]},
                    index=["const"] + X1b_cols)
print(kats.round(4))
R["lineer"]["katsayilar"] = tablo(kats, 4)
R["lineer"]["kats_dict"] = {k: {"B": float(v["B"]), "p": float(v["p"])} for k, v in kats.iterrows()}

# Standartlaştırılmış (beta) katsayılar — sürekli X'lerin göreli önemi için
Xs = tr_i2[X1b_cols].astype(float)
beta = m1b_ols.params[X1b_cols] * Xs.std() / y_tr.std()
print("Standartlaştırılmış beta:\n", beta.round(3))

# %% [markdown]
# ---
# # BÖLÜM B — Veri Seti 2: Pima Indians Diabetes (İkili Y)
# **Kaynak:** UCI ML Repository (NIDDK) — OpenML kaydı: https://www.openml.org/d/37
# (ham dosya: https://github.com/jbrownlee/Datasets/blob/master/pima-indians-diabetes.data.csv)
#
# | Değişken | Tanım |
# |---|---|
# | Pregnancies | Gebelik sayısı |
# | Glucose | 2 saatlik oral glukoz tolerans testinde plazma glukozu (mg/dL) |
# | BloodPressure | Diyastolik kan basıncı (mm Hg) |
# | SkinThickness | Triseps deri kıvrım kalınlığı (mm) |
# | Insulin | 2 saatlik serum insülini (µU/mL) |
# | BMI | Vücut kitle indeksi (kg/m²) |
# | DiabetesPedigreeFunction | Aile geçmişine dayalı diyabet yatkınlık skoru |
# | Age | Yaş (yıl) |
# | **Outcome** | **Bağımlı değişken:** 5 yıl içinde diyabet tanısı (1 = var, 0 = yok) |

# %%
kolonlar = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI",
            "DiabetesPedigreeFunction", "Age", "Outcome"]
pima_ham = pd.read_csv("data/diabetes.csv", header=None, names=kolonlar)
print("Boyut:", pima_ham.shape)
pima_ham.head()

# %% [markdown]
# ## B.1 Bağımlı değişkenin yapısı ve sınıf dengesizliği

# %%
print("Outcome benzersiz değerleri:", sorted(pima_ham["Outcome"].unique()))
sinif = pima_ham["Outcome"].value_counts().sort_index()
oran = sinif / sinif.sum()
dengesizlik = float(sinif[0] / sinif[1])
print(sinif, "\n", oran.round(3), "\nDengesizlik oranı (0:1) =", round(dengesizlik, 2))
R["lojistik"].update({
    "n": int(len(pima_ham)), "p_ham": 8, "y_degerler": [int(v) for v in sorted(pima_ham["Outcome"].unique())],
    "n0": int(sinif[0]), "n1": int(sinif[1]), "pay1": float(oran[1]), "dengesizlik": dengesizlik,
    "tekrar": int(pima_ham.duplicated().sum()),
})

# %% [markdown]
# ## B.2 Eksik değerler
# Veri setinde `NaN` yoktur; ancak Glucose, BloodPressure, SkinThickness, Insulin ve BMI için **0 değeri
# biyolojik olarak imkânsızdır** ve eksik veriyi temsil eder. Bu sıfırlar `NaN`'a çevrilmiştir.
# (Pregnancies = 0 geçerli bir değerdir.)

# %%
pima = pima_ham.copy()
sifir_eksik = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
for c in sifir_eksik:
    pima.loc[pima[c] == 0, c] = np.nan
eksik_p = pima.isna().sum().to_frame("Eksik (n)")
eksik_p["Eksik (%)"] = (100 * eksik_p["Eksik (n)"] / len(pima)).round(1)
eksik_p = eksik_p[eksik_p["Eksik (n)"] > 0]
print(eksik_p)
R["lojistik"]["eksik"] = tablo(eksik_p, 1)

# %% [markdown]
# **Karar:** `Insulin` gözlemlerin ~%49'unda eksiktir; bu kadar yüksek oranda doldurma (imputation) değişkenin
# dağılımını yapay biçimde bozacağından **modelden çıkarılmıştır**. Diğer eksik değerler, veri sızıntısını
# (data leakage) önlemek amacıyla **yalnızca eğitim setinden hesaplanan medyan** ile doldurulmuştur.
# Ayrım, sınıf oranını korumak için katmanlı (stratified) yapılmıştır.

# %%
pima = pima.drop(columns="Insulin")
tr_p, te_p = train_test_split(pima, test_size=0.20, stratify=pima["Outcome"], random_state=SEED)
medyan = tr_p.drop(columns="Outcome").median()
tr_p = tr_p.fillna(medyan)
te_p = te_p.fillna(medyan)
print("Eğitim:", tr_p.shape, "Test:", te_p.shape, "| Kalan eksik:", int(tr_p.isna().sum().sum() + te_p.isna().sum().sum()))
R["lojistik"].update({"n_train": int(len(tr_p)), "n_test": int(len(te_p)),
                      "medyan": {k: float(v) for k, v in medyan.items()}})

# %% [markdown]
# ## B.3 Aykırı değer analizi ve EDA

# %%
X_cols_p = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "BMI", "DiabetesPedigreeFunction", "Age"]
ayk_p = pd.DataFrame({c: dict(zip(["Aykırı sayısı", "Alt sınır", "Üst sınır"], iqr_aykiri(tr_p[c])))
                      for c in X_cols_p}).T
print(ayk_p)
eda_p = tr_p.groupby("Outcome")[X_cols_p].mean().T
eda_p.columns = ["Ort. (Outcome=0)", "Ort. (Outcome=1)"]
eda_p["Fark p (Welch t)"] = [stats.ttest_ind(tr_p.loc[tr_p.Outcome == 1, c], tr_p.loc[tr_p.Outcome == 0, c],
                                             equal_var=False).pvalue for c in X_cols_p]
print(eda_p.round(3))
R["lojistik"].update({"aykiri": tablo(ayk_p, 2), "eda": tablo(eda_p, 4),
                      "eda_genel": tablo(tr_p[X_cols_p].describe().T[["mean", "std", "min", "50%", "max"]]
                                         .rename(columns={"mean": "Ort.", "std": "Std", "min": "Min",
                                                          "50%": "Medyan", "max": "Maks"}), 2)})

fig, ax = plt.subplots(1, 3, figsize=(16, 4.2), gridspec_kw={"width_ratios": [1, 2.4, 1.6]})
sns.countplot(data=pima_ham, x="Outcome", ax=ax[0], palette="Set2")
for p_ in ax[0].patches:
    ax[0].annotate(f"{int(p_.get_height())}", (p_.get_x() + p_.get_width() / 2, p_.get_height()),
                   ha="center", va="bottom")
ax[0].set_title("Sınıf dağılımı")
uzun = tr_p.melt(id_vars="Outcome", value_vars=["Glucose", "BloodPressure", "SkinThickness", "BMI", "Age"])
sns.boxplot(data=uzun, x="variable", y="value", hue="Outcome", ax=ax[1], palette="Set2", fliersize=2)
ax[1].set(xlabel="", ylabel="Değer", title="Sınıflara göre dağılımlar (eğitim seti)")
sns.heatmap(tr_p[X_cols_p].corr(), annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, ax=ax[2],
            annot_kws={"size": 7})
ax[2].set_title("Korelasyon matrisi")
kaydet("B1_eda")

# %% [markdown]
# **Aykırı değer kararı:** IQR yöntemiyle işaretlenen değerler klinik olarak mümkün aralıktadır
# (ör. yüksek gebelik sayısı, yüksek DPF), bu nedenle silinmemiştir. Modelin katsayılarını aşırı etkileyen
# gözlemler, model kurulduktan sonra **Cook's Distance** ve **standartlaştırılmış artıklar** ile ayrıca
# incelenmiştir (B.7).
#
# ## B.4 Gözlemlerin bağımsızlığı
# Veri, ABD Ulusal Diyabet, Sindirim ve Böbrek Hastalıkları Enstitüsü (NIDDK) tarafından Arizona'daki Gila
# River Pima topluluğunda yürütülen bir çalışmadan alınmıştır. Her satır **21 yaş üstü farklı bir kadına**
# ait tek bir muayene kaydıdır; aynı kişiye ait tekrarlı ölçüm ya da zaman serisi yapısı yoktur. Veri setinde
# tamamen aynı olan satır da bulunmamaktadır. Dolayısıyla gözlemlerin bağımsızlığı varsayımı tasarım gereği
# sağlanmaktadır.
#
# ## B.5 Logit doğrusallığı — Box-Tidwell testi
# Her sürekli Xⱼ için modele **Xⱼ·ln(Xⱼ)** terimi eklenir.
# H₀: Xⱼ ile logit(p) arasındaki ilişki doğrusaldır (etkileşim katsayısı = 0).
# H₁: İlişki doğrusal değildir.
# ln tanımlı olması için sıfır içeren `Pregnancies` değişkenine +1 eklenmiştir.

# %%
y_tr_p, y_te_p = tr_p["Outcome"], te_p["Outcome"]


def box_tidwell(X, y, surekli):
    W = X.copy().astype(float)
    for c in surekli:
        W[f"{c}·ln({c})"] = W[c] * np.log(W[c])
    m = sm.Logit(y, sm.add_constant(W)).fit(disp=0)
    terimler = [f"{c}·ln({c})" for c in surekli]
    return pd.DataFrame({"Katsayı": m.params[terimler].values, "z": m.tvalues[terimler].values,
                         "p": m.pvalues[terimler].values}, index=surekli)


Xbt = tr_p[X_cols_p].copy()
Xbt["Pregnancies"] = Xbt["Pregnancies"] + 1
bt1 = box_tidwell(Xbt, y_tr_p, X_cols_p)
bt1["Karar"] = np.where(bt1["p"] < ALPHA, "H0 red (doğrusal değil)", "H0 reddedilemez")
print(bt1.round(4))

# %% [markdown]
# **Düzeltme:** Box-Tidwell sonucunda doğrusallığı ihlal eden değişkenler için:
# * `DiabetesPedigreeFunction` → sağa çarpık olduğundan **doğal logaritması** alındı (ln_DPF).
# * `Age` → logit ile ilişkisi ters-U biçimli olduğundan **yaş grupları** (21–30 referans, 31–40, 41–50, 51+)
#   şeklinde kategorik değişkene çevrildi ve one-hot kodlandı (kategorik değişkenler için logit doğrusallığı
#   varsayımı gerekmez).
#
# Dönüşüm sonrası test tekrarlanmıştır (ln_DPF negatif değer aldığından Box-Tidwell için pozitif aralığa
# kaydırılmıştır; kaydırma katsayının logit üzerindeki etkisini değiştirmez).

# %%
# Logit-ampirik ilişki grafiği (desil bazında gözlenen log-odds)
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for a, c in zip(ax, ["Age", "DiabetesPedigreeFunction", "Glucose"]):
    q = pd.qcut(tr_p[c], 10, duplicates="drop")
    g = tr_p.groupby(q, observed=True).agg(x=(c, "mean"), p=("Outcome", "mean"))
    g["p"] = g["p"].clip(0.01, 0.99)
    a.plot(g["x"], np.log(g["p"] / (1 - g["p"])), "o-")
    a.set(xlabel=c, ylabel="Gözlenen log-odds", title=f"{c} – logit (desiller)")
kaydet("B2_logit_dogrusallik")


def lojistik_ozellik(d):
    d = d.copy()
    d["ln_DPF"] = np.log(d["DiabetesPedigreeFunction"])
    d["Age31_40"] = d["Age"].between(31, 40).astype(int)
    d["Age41_50"] = d["Age"].between(41, 50).astype(int)
    d["Age51p"] = (d["Age"] >= 51).astype(int)
    return d


tr_p2, te_p2 = lojistik_ozellik(tr_p), lojistik_ozellik(te_p)
X2_cont = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "BMI", "ln_DPF"]
X2_cols = X2_cont + ["Age31_40", "Age41_50", "Age51p"]

Xbt2 = tr_p2[X2_cols].copy().astype(float)
Xbt2["Pregnancies"] += 1
Xbt2["ln_DPF"] = Xbt2["ln_DPF"] - tr_p2["ln_DPF"].min() + 1
bt2 = box_tidwell(Xbt2, y_tr_p, X2_cont)
bt2["Karar"] = np.where(bt2["p"] < ALPHA, "H0 red (doğrusal değil)", "H0 reddedilemez")
print(bt2.round(4))
yas_grup_n = tr_p2[["Age31_40", "Age41_50", "Age51p"]].sum().to_dict()
yas_grup_n["Age21_30"] = int(len(tr_p2) - sum(yas_grup_n.values()))
R["lojistik"].update({"bt1": tablo(bt1, 4), "bt2": tablo(bt2, 4),
                      "bt1_ihlal": bt1.index[bt1["p"] < ALPHA].tolist(),
                      "bt2_ihlal": bt2.index[bt2["p"] < ALPHA].tolist(),
                      "bt1_p": bt1["p"].to_dict(), "yas_grup_n": {k: int(v) for k, v in yas_grup_n.items()}})

# %% [markdown]
# ## B.6 Çoklu doğrusal bağlantı (VIF)

# %%
vif_p = vif_tablosu(tr_p2[X2_cols])
print(vif_p.round(3))
R["lojistik"].update({"vif": tablo(vif_p, 2), "vif_max": float(vif_p["VIF"].max())})

# %% [markdown]
# ## B.7 Model kurulumu ve uç değer / etkili gözlem analizi
# Model statsmodels `Logit` ile kurulmuş; Cook's Distance ve standartlaştırılmış Pearson artıkları için
# eşdeğer Binomial GLM'nin etki (influence) ölçüleri kullanılmıştır.
# Eşikler: Cook's D > 4/n, |standartlaştırılmış artık| > 3.

# %%
Xtr2 = sm.add_constant(tr_p2[X2_cols].astype(float))
Xte2 = sm.add_constant(te_p2[X2_cols].astype(float), has_constant="add")
m2 = sm.Logit(y_tr_p, Xtr2).fit(disp=0)
print(m2.summary())

glm2 = sm.GLM(y_tr_p, Xtr2, family=sm.families.Binomial()).fit()
infl = glm2.get_influence()
cooks = infl.cooks_distance[0]
std_res = infl.resid_studentized
n_tr = len(y_tr_p)
esik_cook = 4 / n_tr
etkili = (cooks > esik_cook)
uc_artik = (np.abs(std_res) > 3)
print(f"Cook's D > 4/n ({esik_cook:.4f}): {etkili.sum()} gözlem; maks Cook's D = {cooks.max():.4f}")
print(f"|std. artık| > 3: {uc_artik.sum()} gözlem; Cook's D > 1: {(cooks > 1).sum()}")

fig, ax = plt.subplots(1, 2, figsize=(14, 4.2))
ax[0].stem(np.arange(n_tr), cooks, markerfmt=",", basefmt=" ")
ax[0].axhline(esik_cook, color="red", ls="--", label=f"4/n = {esik_cook:.4f}")
ax[0].set(xlabel="Gözlem sırası", ylabel="Cook's D", title="Cook's Distance")
ax[0].legend()
renk = np.where(y_tr_p.values == 1, "#C44E52", "#4C72B0")
ax[1].scatter(glm2.fittedvalues, std_res, c=renk, s=12, alpha=0.6)
for h in (-3, 3):
    ax[1].axhline(h, color="red", ls="--")
ax[1].set(xlabel="Tahmin edilen olasılık", ylabel="Standartlaştırılmış Pearson artığı",
          title="Standartlaştırılmış artıklar (kırmızı: Outcome=1)")
kaydet("B3_etkili_gozlem")

# Duyarlılık analizi: etkili gözlemler çıkarılarak yeniden kestirim
maske = ~(etkili | uc_artik)
m2_ss = sm.Logit(y_tr_p[maske], Xtr2[maske]).fit(disp=0)
duyar = pd.DataFrame({"B (tüm veri)": m2.params, "p (tüm veri)": m2.pvalues,
                      "B (etkililer çıkarıldı)": m2_ss.params, "p (etkililer çıkarıldı)": m2_ss.pvalues})
duyar["İşaret aynı mı"] = np.where(np.sign(duyar.iloc[:, 0]) == np.sign(duyar.iloc[:, 2]), "Evet", "Hayır")
print(duyar.round(4))
anlamlilik_degisen = duyar.index[(duyar["p (tüm veri)"] < ALPHA) != (duyar["p (etkililer çıkarıldı)"] < ALPHA)].tolist()
R["lojistik"].update({
    "cook_esik": esik_cook, "n_cook": int(etkili.sum()), "cook_max": float(cooks.max()),
    "n_cook1": int((cooks > 1).sum()), "n_uc_artik": int(uc_artik.sum()), "n_cikarilan": int((~maske).sum()),
    "duyarlilik": tablo(duyar, 4), "isaret_degisen": duyar.index[duyar["İşaret aynı mı"] == "Hayır"].tolist(),
    "anlamlilik_degisen": anlamlilik_degisen,
})

# %% [markdown]
# Hiçbir gözlemin Cook's D değeri 1'i aşmamaktadır. Etkili gözlemler çıkarıldığında **tüm katsayıların
# işaretleri ve anlamlılık kararları (α = 0,05) aynı kalmaktadır**; katsayıların mutlak büyüklüğü ise artar.
# Bu beklenen bir durumdur: modelin en kötü açıkladığı gözlemler çıkarılınca sınıflar yapay olarak daha
# ayrışabilir hâle gelir ve katsayılar şişer. Bu gözlemler veri giriş hatası değil, geçerli klinik kayıtlar
# olduğundan **modelde tutulmuştur**; nihai model tüm eğitim verisiyle kestirilmiştir.
#
# ## B.8 Model performansı (test seti)

# %%
p_te = m2.predict(Xte2)
p_tr = m2.predict(Xtr2)


def siniflama_metrikleri(y, p, esik):
    yhat = (p >= esik).astype(int)
    return {"esik": float(esik), "Accuracy": accuracy_score(y, yhat), "Precision": precision_score(y, yhat),
            "Recall": recall_score(y, yhat), "F1": f1_score(y, yhat),
            "Specificity": recall_score(y, yhat, pos_label=0), "cm": confusion_matrix(y, yhat).tolist()}


met_05 = siniflama_metrikleri(y_te_p, p_te, 0.5)
fpr_tr, tpr_tr, thr_tr = roc_curve(y_tr_p, p_tr)
youden = float(thr_tr[np.argmax(tpr_tr - fpr_tr)])       # eşik eğitim setinden seçilir
met_y = siniflama_metrikleri(y_te_p, p_te, youden)
auc_te = roc_auc_score(y_te_p, p_te)
auc_tr = roc_auc_score(y_tr_p, p_tr)
for m_ in (met_05, met_y):
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in m_.items()})
print("ROC-AUC test:", round(auc_te, 4), " eğitim:", round(auc_tr, 4))

# Hosmer-Lemeshow uyum iyiliği testi (eğitim seti, 10 grup)
hl = pd.DataFrame({"y": y_tr_p.values, "p": p_tr.values})
hl["g"] = pd.qcut(hl["p"], 10, labels=False, duplicates="drop")
gg = hl.groupby("g").agg(O=("y", "sum"), E=("p", "sum"), n=("y", "size"))
hl_stat = float((((gg.O - gg.E) ** 2) / (gg.E * (1 - gg.E / gg.n))).sum())
hl_p = float(1 - stats.chi2.cdf(hl_stat, len(gg) - 2))
print(f"Hosmer-Lemeshow χ² = {hl_stat:.3f}, p = {hl_p:.4f}")

fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
ConfusionMatrixDisplay(np.array(met_05["cm"]), display_labels=["0 (Yok)", "1 (Diyabet)"]).plot(
    ax=ax[0], cmap="Blues", colorbar=False)
ax[0].set_title("Karmaşıklık matrisi (eşik = 0,50)")
ConfusionMatrixDisplay(np.array(met_y["cm"]), display_labels=["0 (Yok)", "1 (Diyabet)"]).plot(
    ax=ax[1], cmap="Oranges", colorbar=False)
ax[1].set_title(f"Karmaşıklık matrisi (Youden eşiği = {youden:.2f})".replace(".", ","))
for a in ax[:2]:
    a.grid(False)
    a.set(xlabel="Tahmin edilen sınıf", ylabel="Gerçek sınıf")
fpr, tpr, _ = roc_curve(y_te_p, p_te)
ax[2].plot(fpr, tpr, lw=2, label=f"Test AUC = {auc_te:.3f}")
ax[2].plot(fpr_tr, tpr_tr, lw=1, alpha=0.6, label=f"Eğitim AUC = {auc_tr:.3f}")
ax[2].plot([0, 1], [0, 1], "k--", lw=1)
ax[2].set(xlabel="Yanlış pozitif oranı (1 − Özgüllük)", ylabel="Doğru pozitif oranı (Duyarlılık)",
          title="ROC eğrisi")
ax[2].legend(loc="lower right")
kaydet("B4_performans")

R["lojistik"].update({
    "met_05": met_05, "met_youden": met_y, "youden": youden, "auc_test": float(auc_te), "auc_train": float(auc_tr),
    "hl_stat": hl_stat, "hl_p": hl_p, "pseudo_r2": float(m2.prsquared), "llr": float(m2.llr),
    "llr_p": float(m2.llr_pvalue), "aic": float(m2.aic), "df_model": int(m2.df_model),
})

# %% [markdown]
# ## B.9 Katsayılar ve Odds Oranları — exp(B)

# %%
ci2 = m2.conf_int()
or_tab = pd.DataFrame({"B": m2.params, "SE": m2.bse, "z": m2.tvalues, "p": m2.pvalues,
                       "exp(B)": np.exp(m2.params), "OR %95 GA alt": np.exp(ci2[0]),
                       "OR %95 GA üst": np.exp(ci2[1])})
print(or_tab.round(4))
R["lojistik"]["or_tablo"] = tablo(or_tab, 4)
R["lojistik"]["or_dict"] = {k: {"B": float(v["B"]), "p": float(v["p"]), "OR": float(v["exp(B)"]),
                                "lo": float(v["OR %95 GA alt"]), "hi": float(v["OR %95 GA üst"])}
                            for k, v in or_tab.iterrows()}

fig, ax = plt.subplots(figsize=(7, 4.2))
o = or_tab.drop(index="const")
ax.errorbar(o["exp(B)"], range(len(o)), xerr=[o["exp(B)"] - o["OR %95 GA alt"], o["OR %95 GA üst"] - o["exp(B)"]],
            fmt="o", capsize=3)
ax.axvline(1, color="red", ls="--")
ax.set_yticks(range(len(o)))
ax.set_yticklabels(o.index)
ax.set_xscale("log")
ax.set_xticks([0.5, 0.75, 1, 1.5, 2, 3, 5, 7])
ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set(xlabel="Odds oranı (log ölçek) ve %95 GA", title="Lojistik regresyon odds oranları")
kaydet("B5_odds_oranlari")

# %%
with open(OUT / "sonuclar.json", "w", encoding="utf-8") as f:
    json.dump(R, f, ensure_ascii=False, indent=2, default=float)
print("Sonuçlar kaydedildi:", OUT / "sonuclar.json")
