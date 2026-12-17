# might be exam question
# MLP ile regresyon (California ev fiyatlari)
import pandas as pd
from sklearn.neural_network import MLPRegressor  # Tahmin
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
from sklearn.datasets import fetch_california_housing

# Veri setini yukle
veri = fetch_california_housing()
X = pd.DataFrame(veri.data, columns=veri.feature_names)
y = veri.target

# Ozellik (sutun) isimleri
isimler = veri.feature_names

# %80 egitim, %20 test
X_egitim, X_test, y_egitim, y_test = train_test_split(X, y, test_size=0.2, random_state=12)

# Olcekleme (ortalama 0, standart sapma 1)
# ESKI (HATA): ayni olcek once X'e sonra y'ye fit ediliyordu,
# bu yuzden X'in olcek bilgisi kayboluyordu (X_test'i olceklemek mumkun degildi)
# olcek = StandardScaler()
# X_egitim_olcek = olcek.fit_transform(X_egitim)
# y_egitim_olcek = olcek.fit_transform(y_egitim.reshape(-1, 1))
# DUZELTME: X ve y icin ayri olcekler
olcek_X = StandardScaler()
olcek_y = StandardScaler()
X_egitim_olcek = olcek_X.fit_transform(X_egitim)
X_test_olcek = olcek_X.transform(X_test)  # test verisi sadece transform edilir (fit yok)
y_egitim_olcek = olcek_y.fit_transform(y_egitim.reshape(-1, 1))

# 3 gizli katmanli MLP regresyon modeli
model = MLPRegressor(
    hidden_layer_sizes=(64, 64, 64),
    activation="relu",
    solver="adam",
    random_state=1,
    max_iter=1500,
).fit(X_egitim_olcek, y_egitim_olcek.ravel())

# ESKI (HATA): egitim verisi (16512 satir) uzerinde tahmin yapilip
# y_test (4128 satir) ile karsilastiriliyordu -> ValueError (boyut uyusmazligi)
# Ayrica r2_score parametre sirasi (gercek, tahmin) olmali.
# y_tahmin = model.predict(X_egitim_olcek)
# r_kare = r2_score(y_tahmin, y_test)

# DUZELTME: test verisi uzerinde tahmin yap, sonra olcegi geri al (gercek fiyat birimine don)
y_tahmin_olcek = model.predict(X_test_olcek)
y_tahmin = olcek_y.inverse_transform(y_tahmin_olcek.reshape(-1, 1)).ravel()

# R kare: 1'e ne kadar yakinsa o kadar iyi
r_kare = r2_score(y_test, y_tahmin)
print("R kare: ", r_kare)

# 5 katmanli capraz dogrulama
# 5 katmanli ile ilgili hatalar (5. katmanli oldugu icin basina neg prefixi gelir)
r5kare = cross_val_score(model, X, y, cv=5, scoring="r2")
r5mse = cross_val_score(model, X, y, cv=5, scoring="neg_mean_squared_error")
r5mae = cross_val_score(model, X, y, cv=5, scoring="neg_mean_absolute_error")
