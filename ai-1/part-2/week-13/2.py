# 2. Model: DBSCAN (yoğunluk tabanlı kümeleme)
# Küme sayısı verilmez; yoğun bölgeler küme olur.
# Seyrek bölgedeki noktalar gürültü sayılır (etiket = -1); veriden silinmez.

from sklearn.datasets import make_blobs
from sklearn.cluster import DBSCAN
import matplotlib.pyplot as plt

X_gercek, y_gercek = make_blobs(n_samples=500, centers=4, shuffle=False, random_state=1)

# eps: komşuluk yarıçapı
# min_samples: çekirdek nokta için yarıçap içinde gereken nokta sayısı (kendisi dahil)
model1 = DBSCAN(eps=0.3, min_samples=10)
model1.fit(X_gercek)
y1_tahmin = model1.labels_

# Küme sayısı: farklı etiketleri say, gürültü (-1) varsa onu çıkar
kumesayisi = len(set(y1_tahmin)) - (1 if -1 in y1_tahmin else 0)
# Çizdir
# DİKKAT: iki eksende de X_gercek[:, 0] var, noktalar köşegen çizgi olur.
# Doğrusu: y için X_gercek[:, 1]; kümeleri renkli görmek için c=y1_tahmin.
plt.scatter(X_gercek[:, 0], X_gercek[:, 0])
plt.show()
