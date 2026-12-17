# Sınıflandırma başarı metrikleri
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    classification_report,
    roc_auc_score,
    log_loss,
    average_precision_score,
)

# Gerçek değerler ve modelin tahminleri
X_gercek = [1,1,0,1,0,0,1,0,0,0]
y_tahmin = [1,0,1,1,1,0,1,1,0,0]

# Karmaşıklık matrisi
sonuclar = confusion_matrix(X_gercek, y_tahmin)
print(sonuclar)

# Doğruluk oranı
dogruluk = accuracy_score(X_gercek, y_tahmin)
print("dogruluk= %.3f" %(dogruluk))

# precision, recall, f1-score raporu
rapor = classification_report(X_gercek, y_tahmin)
print(rapor)

# ROC AUC skoru
auc_deger = roc_auc_score(X_gercek, y_tahmin)
print("auc skor değeri = ", auc_deger)

# Log kaybı (log loss) - düşük olması iyidir
logkayıt = log_loss(X_gercek, y_tahmin)
print("log kayıt değeri = ", logkayıt)

# Ortalama kesinlik (average precision)
kesinlik = average_precision_score(X_gercek, y_tahmin)
print("kesinlik değeri = ", kesinlik)
