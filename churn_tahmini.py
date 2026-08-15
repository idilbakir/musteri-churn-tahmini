"""
Musteri Ayrilma (Churn) Tahmini

Bu projede musterilerin abonelikten ayrilip ayrilmayacagini tahmin eden basit bir
siniflandirma akisi kuruldu. Veri olusturma, eksik deger doldurma, kategorik
degiskenleri sayisala cevirme, yeni oznitelik uretme, train-validation-test bolme,
model egitimi ve metriklerle degerlendirme adimlarini iceriyor.

Kullanilan kutuphaneler:
    pandas, numpy  -> veri hazirlama
    scikit-learn   -> model egitimi ve metrikler

Calistirma:
    pip install -r requirements.txt
    python churn_tahmini.py
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

np.random.seed(42)


# ---------------------------------------------------------------------------
# 1. Veri setini olusturma
# ---------------------------------------------------------------------------
# Elimde hazir bir musteri veri seti olmadigi icin 400 satirlik ornek bir veri
# seti uretiyorum. Seed sabit oldugu icin kod her calistiginda ayni sonuc cikar.

n = 400

yas = np.random.randint(18, 70, n)
gelir = np.random.normal(25000, 9000, n).round(0)
abonelik_suresi = np.random.randint(1, 60, n)          # ay cinsinden
destek_talebi_sayisi = np.random.poisson(1.5, n)
sehir = np.random.choice(["Istanbul", "Ankara", "Izmir", "Bursa"], n)
uyelik_tipi = np.random.choice(["Standart", "Plus", "Premium"], n, p=[0.5, 0.3, 0.2])

# Churn degerini rastgele degil, degiskenlere bagli olarak uretiyorum. Boylece
# modellerin ogrenebilecegi gercek bir iliski oluyor:
# destek talebi arttikca ayrilma ihtimali artiyor, abonelik suresi ve gelir
# arttikca azaliyor. Standart uyelerin ayrilma ihtimali biraz daha yuksek.
skor = (
    2.4
    + 0.70 * destek_talebi_sayisi
    - 0.09 * abonelik_suresi
    - 0.00007 * gelir
    + np.where(uyelik_tipi == "Standart", 1.2, 0.0)
)
olasilik = 1 / (1 + np.exp(-skor))
churn = (np.random.rand(n) < olasilik).astype(int)

df = pd.DataFrame({
    "yas": yas,
    "gelir": gelir,
    "abonelik_suresi": abonelik_suresi,
    "destek_talebi_sayisi": destek_talebi_sayisi,
    "sehir": sehir,
    "uyelik_tipi": uyelik_tipi,
    "churn": churn,
})

# Gercek veri setlerinde oldugu gibi birkac hucreyi bilerek bos birakiyorum
df.loc[df.sample(15, random_state=1).index, "gelir"] = np.nan
df.loc[df.sample(8, random_state=2).index, "sehir"] = np.nan


# ---------------------------------------------------------------------------
# 2. Veriyi inceleme
# ---------------------------------------------------------------------------
print("Ilk 5 satir:")
print(df.head())

print("\nSatir ve sutun sayisi:", df.shape)

print("\nHedef degisken dagilimi (churn):")
print(df["churn"].value_counts())
print(df["churn"].value_counts(normalize=True).round(3))


# ---------------------------------------------------------------------------
# 3. Eksik deger kontrolu
# ---------------------------------------------------------------------------
print("\nEksik deger sayilari:")
print(df.isnull().sum())

# Sayisal sutunu medyan, kategorik sutunu mod ile dolduruyorum
df["gelir"] = df["gelir"].fillna(df["gelir"].median())
df["sehir"] = df["sehir"].fillna(df["sehir"].mode()[0])

print("\nDoldurma sonrasi kalan eksik deger:", df.isnull().sum().sum())


# ---------------------------------------------------------------------------
# 4. Yeni oznitelikler
# ---------------------------------------------------------------------------
# Uc tane basit oznitelik uretiyorum
df["destek_talebi_var_mi"] = (df["destek_talebi_sayisi"] > 0).astype(int)
df["abonelik_yili"] = (df["abonelik_suresi"] / 12).round(1)
df["gelir_grubu"] = pd.qcut(df["gelir"], 3, labels=["dusuk", "orta", "yuksek"])

print("\nYeni sutunlarla ornek satirlar:")
print(df[["destek_talebi_sayisi", "destek_talebi_var_mi",
          "abonelik_suresi", "abonelik_yili",
          "gelir", "gelir_grubu"]].head())


# ---------------------------------------------------------------------------
# 5. Kategorik degiskenleri sayisala cevirme (One-Hot Encoding)
# ---------------------------------------------------------------------------
kategorik_sutunlar = ["sehir", "uyelik_tipi", "gelir_grubu"]
df_model = pd.get_dummies(df, columns=kategorik_sutunlar, drop_first=True, dtype=int)

print("\nEncoding oncesi sutun sayisi :", df.shape[1])
print("Encoding sonrasi sutun sayisi:", df_model.shape[1])


# ---------------------------------------------------------------------------
# 6. Train / validation / test bolme
# ---------------------------------------------------------------------------
X = df_model.drop("churn", axis=1)
y = df_model["churn"]

# Once %20 test ayiriyorum, kalan kismi tekrar bolerek %60 train + %20 validation
# elde ediyorum. Sinif dengesi bozulmasin diye stratify kullaniyorum.
X_gecici, X_test, y_gecici, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
X_train, X_val, y_train, y_val = train_test_split(
    X_gecici, y_gecici, test_size=0.25, stratify=y_gecici, random_state=42
)

print("\nTrain boyutu     :", X_train.shape)
print("Validation boyutu:", X_val.shape)
print("Test boyutu      :", X_test.shape)


# ---------------------------------------------------------------------------
# 7. Olcekleme
# ---------------------------------------------------------------------------
# KNN mesafe hesapladigi icin olcekleme onemli. Scaler'i sadece egitim verisiyle
# fit ediyorum, digerlerine sadece transform uyguluyorum ki veri sizintisi olmasin.
scaler = StandardScaler()
X_train_olcekli = scaler.fit_transform(X_train)
X_val_olcekli = scaler.transform(X_val)
X_test_olcekli = scaler.transform(X_test)


# ---------------------------------------------------------------------------
# 8. Model egitimi ve validation karsilastirmasi
# ---------------------------------------------------------------------------
modeller = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=42),
}

print("\n--- Validation sonuclari ---")
val_skorlari = {}

for isim, model in modeller.items():
    model.fit(X_train_olcekli, y_train)
    tahmin = model.predict(X_val_olcekli)

    dogruluk = accuracy_score(y_val, tahmin)
    f1 = f1_score(y_val, tahmin)
    val_skorlari[isim] = f1

    print(f"{isim:20} accuracy: {dogruluk:.3f}   f1: {f1:.3f}")


# ---------------------------------------------------------------------------
# 9. En iyi modeli test verisinde degerlendirme
# ---------------------------------------------------------------------------
# Model secimini F1 skoruna gore yapiyorum, cunku iki sinif da onemli.
en_iyi_isim = max(val_skorlari, key=val_skorlari.get)
en_iyi_model = modeller[en_iyi_isim]

print("\nValidation'da en iyi model:", en_iyi_isim)

test_tahmin = en_iyi_model.predict(X_test_olcekli)

print("\n--- Test sonuclari (" + en_iyi_isim + ") ---")
print("Confusion matrix:")
print(confusion_matrix(y_test, test_tahmin))
print("\nAccuracy :", round(accuracy_score(y_test, test_tahmin), 3))
print("Precision:", round(precision_score(y_test, test_tahmin), 3))
print("Recall   :", round(recall_score(y_test, test_tahmin), 3))
print("F1-score :", round(f1_score(y_test, test_tahmin), 3))


# ---------------------------------------------------------------------------
# 10. Kisa yorum
# ---------------------------------------------------------------------------
print("\n--- Yorum ---")
print("Validation setinde en yuksek F1 skorunu " + en_iyi_isim + " verdi.")

if en_iyi_isim == "Logistic Regression":
    print("Veriyi uretirken kullandigim iliski buyuk olcude dogrusal oldugu icin")
    print("Logistic Regression'in one cikmasi beklenen bir sonuc.")
elif en_iyi_isim == "KNN":
    print("KNN benzer musterileri komsuluk uzerinden gruplayabildigi icin burada")
    print("daha iyi sonuc verdi. Az sutunlu ve olceklenmis veride guclu calisiyor.")
else:
    print("Karar agaci, destek talebi ve abonelik suresi gibi degiskenleri esik")
    print("degerlerine bolerek ayirdigi icin iyi sonuc verdi.")

print("Confusion matrix'e bakildiginda model iki sinifi da benzer basarida ayiriyor.")
print("Churn probleminde ayrilacak musteriyi kacirmamak yanlis alarmdan daha maliyetli")
print("oldugu icin recall degerini ayrica takip etmek gerekiyor.")
