from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans

# En uygun küme sayısını (k) bulma: Elbow ve Silhouette yöntemleri
X_gercek, y_gercek = make_blobs(n_samples=500, centers=4, random_state=1, shuffle=True)

# Denenecek k değerleri: 2..10 (silhouette en az 2 küme ister)
k_aralik = range(2, 11)
deger = []

# Elbow (dirsek) yöntemi
# inertia_: noktaların kendi küme merkezine uzaklıklarının kareleri toplamı.
# k arttıkça hep azalır; azalışın belirgin yavaşladığı "dirsek" noktası seçilir.

for k in k_aralik:
    model = KMeans(n_clusters=k, random_state=1, n_init="auto")
    model.fit(X_gercek)
    deger.append(model.inertia_)

# DİKKAT: figsize [en, boy] olmalı; tek sayı hata verir.
plt.figure(figsize=8)
plt.plot(k_aralik, deger, marker = "o", linestyle = "-", color = "blue")
plt.xlabel("Küme Sayısı")
plt.ylabel("Küme kare toplamı")
plt.xticks(k_aralik)
plt.show()

# Silhouette skoru
# Her k için ortalama skor hesaplanır; skoru EN YÜKSEK olan k seçilir.

siluet_scorelari = []

for k in k_aralik:
    model = KMeans(n_clusters=k, random_state=1, n_init="auto")
    # DİKKAT: fit() veri ister -> model.fit(X_gercek) ya da model.fit_predict(X_gercek)
    y_tahmin = model.fit().predict(X_gercek)
    skor = silhouette_score(X_gercek, y_tahmin)
    siluet_scorelari.append(skor)
    print(f"Küme sayısı: {k}, Silhouette skoru: {skor}")

plt.figure(figsize=[8, 5])
plt.plot(k_aralik, siluet_scorelari, marker="o", linestyle="-", color="blue")
plt.xlabel("Küme Sayısı")
plt.ylabel("Silet skorları toplamı")
plt.xticks(k_aralik)
plt.grid(True)
plt.show()
