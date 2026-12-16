# might be exam question
from sklearn.neural_network import MLPRegressor  # Tahmin
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import cross_val_score

veri = fetch_california_housing()
X = pd.DataFrame(veri.data, columns=veri.feature_names)
y = veri.target

isimler = veri.feature_names

X_egitim, X_test, y_egitim, y_test = train_test_split(X, y, test_size=0.2, random_state=12)

olcek = StandardScaler()
X_egitim_olcek = olcek.fit_transform(X_egitim)
y_egitim_olcek = olcek.fit_transform(y_egitim.reshape(-1, 1))

model = MLPRegressor(
    hidden_layer_sizes=(64, 64, 64),
    activation="relu",
    solver="adam",
    random_state=1,
    max_iter=1500,
).fit(X_egitim_olcek, y_egitim_olcek.ravel())

y_tahmin = model.predict(X_egitim_olcek)

r_kare = r2_score(y_tahmin, y_test)
print("R kare: ", r_kare)

# 5 katmanli capraz dogrulama
# 5 katmanli ile ilgili hatalar (5. katmanli oldugu icin basina neg prefixi gelir)
r5kare = cross_val_score(model, X, y, cv=5, scoring="r2")
r5mse = cross_val_score(model, X, y, cv=5, scoring="neg_mean_squared_error")
r5mae = cross_val_score(model, X, y, cv=5, scoring="neg_mean_absolute_error")
