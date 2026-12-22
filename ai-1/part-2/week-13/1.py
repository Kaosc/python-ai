from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans

# KÜMELEME (Clustering) - denetimsiz öğrenme: model etiketleri görmeden verileri gruplar.
# make_blobs: 4 merkez etrafında 500 noktalık yapay veri üretir.
# y_gercek (gerçek küme numaraları) eğitimde kullanılmaz, sadece değerlendirme içindir.
X_gercek, y_gercek = make_blobs(n_samples=500, centers=4, random_state=1, shuffle=True)

import matplotlib.pyplot as plt

plt.scatter(X_gercek[:, 0], X_gercek[:, 1])
plt.show()

# 1. Model: K-Means
# Her noktayı en yakın merkeze atar, merkezleri kümenin ortalamasına taşır;
# merkezler değişmeyene kadar tekrarlar. Küme sayısı (n_clusters) baştan verilir.
model = KMeans(n_clusters=4)
model.fit(X_gercek)
y_tahmin = model.labels_  # Eğitim verisinin küme numaraları. predict yeni veri içindir.

# Küme merkezleri (siyah, büyük, yarı saydam noktalar)
centers = model.cluster_centers_

plt.scatter(
    X_gercek[:, 0],
    X_gercek[:, 1],
    c="green",
)
plt.scatter(centers[:, 0], centers[:, 1], c="black", s=200, alpha=0.5)

plt.show()

#####################################################################
################ Kümeleme başarı ölçütleri (metrikler) ###############
#####################################################################

# Küme numaralarının sırası önemsizdir (gerçek 0, tahminde 2 olabilir);
# ölçütler sadece hangi noktaların aynı grupta olduğuna bakar.

# --- Dış ölçütler: gerçek etiket (y_gercek) gerekir ---

# Rand indeksi: nokta çiftlerinin kaçında iki gruplama hemfikir? 0-1, yüksek iyi.
from sklearn.metrics import rand_score

randDegeri = rand_score(y_gercek, y_tahmin)
print("Rand değeri: ", randDegeri) # 0.9785731462925852

# Ayarlanmış Rand: şans eseri uyuşmayı çıkarır. Rastgele ~0, kusursuz 1, negatif olabilir.
from sklearn.metrics import adjusted_rand_score

randAyar = adjusted_rand_score(y_gercek, y_tahmin)
print("Ayarlanmış rand değeri: ", randAyar) # 0.9426354318084436

# --- İç ölçüt: gerçek etiket gerekmez, veri + küme etiketleri yeter ---

# Silhouette: nokta kendi kümesine yakın, diğerlerine uzak mı? -1 ile 1, yüksek iyi.
# DİKKAT: burada y_gercek verilmiş, yani gerçek gruplamanın skoru ölçülüyor.
# Modeli değerlendirmek için y_tahmin verilmeli.
from sklearn.metrics import silhouette_score

silhouette = silhouette_score(X_gercek, y_gercek)
print("Silhouette değeri: ", silhouette) # 0.6338662884971418

# Davies-Bouldin (iç ölçüt): küme içi yayılımın kümeler arası uzaklığa oranı.
# 0'a yakın, yani DÜŞÜK değer iyi.
from sklearn.metrics import davies_bouldin_score

davies = davies_bouldin_score(X_gercek, y_tahmin)
print("Davies değeri: ", davies) # 0.4776988389567719

# Karşılıklı bilgi (dış ölçüt): bir gruplamayı bilmek diğeri hakkında ne kadar bilgi verir?
# Yüksek iyi; üst sınırı 1 değildir. Ayarlanmış hali şans etkisini çıkarır (kusursuz 1).
from sklearn.metrics import mutual_info_score, adjusted_mutual_info_score

mutual = mutual_info_score(y_gercek, y_tahmin)
adjustedMutual = adjusted_mutual_info_score(y_gercek, y_tahmin)
print("Mutual değeri: ", mutual) # 1.2837827571671108
print("Ayarlanmış mutual değeri: ", adjustedMutual) # 0.9256036708396168

# Calinski-Harabasz (iç ölçüt): kümeler arası dağılım / küme içi dağılım.
# Yüksek iyi; sabit bir aralığı yoktur, aynı veride modelleri kıyaslamak için kullanılır.
from sklearn.metrics import calinski_harabasz_score

calinski = calinski_harabasz_score(X_gercek, y_tahmin)
print("Calinski değeri: ", calinski) # 2704.4858735121097


