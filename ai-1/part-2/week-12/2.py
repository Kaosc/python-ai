# MLP Modeli uygulama
import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, roc_curve
from matplotlib import pyplot

# Kalp hastaligi ile ilgili olan veri setini kullan.
X = pd.read_csv("heart.csv")

# Veri ayirma
Y = X["target"]
# Istenmeyen verileri cikar. Yukarida ayirdik.
X.drop(["target"], axis=1, inplace=True)

# Egitim icin ayirma
x_train, x_test, y_train, y_test = train_test_split(
    X, Y, test_size=0.2, random_state=3
)
# Gecen haftaya referans.

# Model olusturma (activation'dan emin degilim.)
# 4 gizli katman: 256, 128, 64, 32 noron
model = MLPClassifier(
    hidden_layer_sizes=(256, 128, 64, 32),
    activation="relu",
    solver="adam",
    max_iter=1000,
)
model.fit(x_train, y_train)

ogr_tahmin = model.predict_proba(x_test)
# 1. Sutun yani hasta olanlari filtrele
ogr_tahmin = ogr_tahmin[:, 1]

# Yeteneksiz model: herkese 0 (hasta degil) tahmini
y_siz = [0 for _ in range(len(y_test))]
y_siz_auc = roc_auc_score(y_test, y_siz)
print("Modelsiz tahmin:", y_siz_auc)

# Roc egri cizimi
# ypo: yanlis pozitif orani, dpo: dogru pozitif orani
y_siz_ypo, y_siz_dpo, _ = roc_curve(y_test, y_siz)
ogr_ypo, ogr_dpo, _ = roc_curve(y_test, ogr_tahmin)
pyplot.plot(y_siz_ypo, y_siz_dpo, linestyle="--", label="Yeteneksiz")
# ESKI (HATA): "**" gecerli bir cizgi stili degil -> ValueError
# pyplot.plot(ogr_ypo, ogr_dpo, linestyle="**", label="MLP")
# DUZELTME: "*" isareti icin linestyle degil marker kullanilir
pyplot.plot(ogr_ypo, ogr_dpo, marker="*", label="MLP")
pyplot.show()
