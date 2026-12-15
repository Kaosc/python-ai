# NLP Modeli caprazlama
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from matplotlib import pyplot
from sklearn.model_selection import cross_val_score
from sklearn import metrics

X, y = make_classification(n_samples=1000, n_classes=2, random_state=17)

x_egitim, x_test, y_egitim, y_test = train_test_split(
    X, y, test_size=0.3, random_state=21
)
model = MLPClassifier(
    hidden_layer_sizes=(256, 128, 64, 32),
    activation="relu",
    solver="adam",
    max_iter=1000,
)
model.fit(x_egitim, y_egitim)

y_tahmin = model.predict(x_test)

basari = model.score(x_test, y_test)
print("Basari Orani:", basari)  # Basari Orani: 0.8833333333333333

dogruluk = metrics.accuracy_score(y_test, y_tahmin)
print("Dogruluk Orani:", dogruluk)  # Dogruluk Orani: 0.85

karmat = confusion_matrix(y_test, y_tahmin, labels=[0, 1])
print(karmat)

ConfusionMatrixDisplay.from_estimator(
    model, x_test, y_test, display_labels=[0, 1]
)
pyplot.xlabel("Tahmin edilen sinif")
pyplot.ylabel("Gercek sinif")
pyplot.show()

# Caprazlama / 5 katmanli dogruluk orani
dog5 = cross_val_score(model, X, y, cv=5)
print(dog5)  # [0.88  0.83  0.865 0.91  0.905]
