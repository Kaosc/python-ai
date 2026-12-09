# Model
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.datasets import make_classification
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.ensemble import RandomForestClassifier

# Grafik olarak göstermek için
from sklearn.metrics import ConfusionMatrixDisplay

X, y = make_classification(
    n_samples=1000,  # Toplam örnek sayısı
    n_classes=2,  # Toplam sınıf
    random_state=1,
)

x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

# Model
model = RandomForestClassifier(max_depth=True, min_samples_split=2)

model.fit(x_train, y_train)

y_tahmin = model.predict(x_test)

matris = confusion_matrix(y_test, y_tahmin, labels=[0, 1])

km = ConfusionMatrixDisplay(confusion_matrix=matris, display_labels=model.classes_)

km.plot()
