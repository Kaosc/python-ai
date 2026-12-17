# Kumeleme basari metrikleri: Rand index
from sklearn import metrics

# Gercek etiketler ve modelin tahminleri
y_gercek = [0, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 0]
y_tahmin = [1, 0, 0, 1, 1, 1, 0, 1, 0, 0, 1, 1]

# Modelin basari orani (gercek, tahmin)
ri = metrics.rand_score(y_gercek, y_tahmin)
print("Rand index: ", ri)
# Rand index: 0.5151515151515151

# Ayarlanmis basari orani (gercek, tahmin)
# Negatif olursa hatalidir.
ari = metrics.adjusted_rand_score(y_gercek, y_tahmin)
print("Adjusted Rand index: ", ari)
