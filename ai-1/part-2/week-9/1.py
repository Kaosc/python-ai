# Yapay Sinir Ağı (YSA) - Perceptron ile Iris sınıflandırma
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris


class ysa:

    # Init
    # eta: öğrenme oranı, n_iter: epoch sayısı, random_state: rastgelelik tohumu
    def __init__(self, eta=0.01, n_iter=50, random_state=1):
        self.eta = eta
        self.n_iter = n_iter
        self.random_state = random_state

    # Model eğitimi
    def fit(self, X, y):
        rgen = np.random.RandomState(self.random_state)

        # Ağırlık
        self.w_ = rgen.normal(loc=0.0, scale=0.01, size=X.shape[1])

        # Hata değer (Başta sıfır olarak kabul edilir.)
        self.b_ = 0.0

        # Her epoch'taki hatalı tahmin sayısı
        self.errors_ = []

        # "_" tüm veri dönmesi için.
        for _ in range(self.n_iter):
            errors = 0

            for xi, target in zip(X, y):
                # Perceptron kuralı: hata * öğrenme oranı
                update = self.eta * (target - self.predict(xi))
                self.w_ += update * xi
                self.b_ += update
                errors += int(update != 0.0)

            self.errors_.append(errors)

        return self

    # Parametre X olarak eşleştirildi
    # Net giriş: X . w + b
    def net_input(self, X):
        return np.dot(X, self.w_) + self.b_

    # Basamak fonksiyonu: net giriş >= 0 ise 1, değilse 0
    def predict(self, X):
        return np.where(self.net_input(X) >= 0.0, 1, 0)


# Veri setini yükle
iris = load_iris()

df = pd.DataFrame(iris.data, columns=iris.feature_names)
df["species"] = iris.target_names[iris.target]

# 0 - 100 arası veriler
y = df.iloc[0:100, 4].values
# "setosa" ==> 0, "versicolor" ==> 1
y = np.where(y == "setosa", 0, 1)

# Giriş: ilk 100 satır, sepal_length ve petal_length
X = df.iloc[0:100, [0, 2]].values

# Model oluştur
model = ysa(eta=0.1, n_iter=10, random_state=1)
# Eğit
model.fit(X, y)
# Tahmin
y_predict = model.predict(X)
accuarcy = np.mean(y_predict == y)

print("Başarı oranı: ", accuarcy)


# Epoch grafiği
plt.figure(figsize=(7, 5))
plt.plot(range(1, len(model.errors_) + 1), model.errors_, marker="o")
plt.show()

print("Ağırlık değeri =", model.w_)
print("Bias değeri: ", model.b_)
print("Epoch güncelleme sayısı: ", model.errors_)
