from sklearn.pipeline import make_pipeline

# Ön işleme
from sklearn.preprocessing import StandardScaler

# Model
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import PolynomialFeatures
from sklearn.model_selection import train_test_split
from sklearn.datasets import make_classification

X, y = make_classification(
    n_samples=1000,  # Toplam örnek sayısı
    n_classes=2,  # Toplam sınıf
    random_state=1,
)

x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

# Model
model = make_pipeline(PolynomialFeatures(degree=3), StandardScaler(), LinearSVC(C=10, max_iter=10000, random_state=42))

model.fit(x_train, y_train)

tahmin = model.predict(x_test)

print("Doğruluk oranı: ", accuracy_score(y_test, tahmin))

# Matriks çizdirme

matris = confusion_matrix(y_test, tahmin, labels=[0, 1])
print("Matris:", matris)

# Rapor
rapor = classification_report(y_test, tahmin)
print("Rapor: ", rapor)

from sklearn.ensemble import RandomForestClassifier

# Grafik olarak göstermek için
from sklearn.metrics import ConfusionMatrixDisplay
import matplotlib.pyplot as plt
