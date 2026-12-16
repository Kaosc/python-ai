X_gercek = [1,1,0,1,0,0,1,0,0,0]
y_tahmin = [1,0,1,1,1,0,1,1,0,0]

from sklearn.metrics import confusion_matrix

sonuclar = confusion_matrix(X_gercek, y_tahmin)
print(sonuclar)

from sklearn.metrics import accuracy_score

dogruluk = accuracy_score(X_gercek, y_tahmin)
print("dogruluk= %.3f" %(dogruluk))

from sklearn.metrics import classification_report
rapor = classification_report(X_gercek, y_tahmin)
print(rapor)

from sklearn.metrics import roc_auc_score, roc_curve

auc_deger = roc_auc_score(X_gercek, y_tahmin)
print("auc skor değeri = ", auc_deger)

from sklearn.metrics  import log_loss
logkayıt = log_loss(X_gercek, y_tahmin)
print("log kayıt değeri = ", logkayıt)

from sklearn.metrics import average_precision_score
kesinlik = average_precision_score(X_gercek, y_tahmin)
print("kesinlik değeri = ", kesinlik)