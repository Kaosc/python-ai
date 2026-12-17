# RandomForest ile sınıflandırma ve karmaşıklık matrisi
from sklearn.model_selection import train_test_split
from sklearn.datasets import make_classification

# Model
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix

# Grafik olarak göstermek için
from sklearn.metrics import ConfusionMatrixDisplay

# Yapay veri seti oluştur
X, y = make_classification(
    n_samples=1000,  # Toplam örnek sayısı
    n_classes=2,  # Toplam sınıf
    random_state=1,
)

# %80 eğitim, %20 test
x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

# Model
model = RandomForestClassifier(max_depth=True, min_samples_split=2)

# Eğit
model.fit(x_train, y_train)

# Tahmin
y_tahmin = model.predict(x_test)

# Karmaşıklık matrisi
matris = confusion_matrix(y_test, y_tahmin, labels=[0, 1])

# Matrisi grafik olarak çiz
km = ConfusionMatrixDisplay(confusion_matrix=matris, display_labels=model.classes_)

km.plot()
