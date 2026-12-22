import pandas as pd
import numpy as np
from sklearn import datasets
from sklearn.preprocessing import StandardScaler

# PCA (Temel Bileşen Analizi) - boyut indirgeme
# Veriyi, en fazla varyansı taşıyan yeni eksenlere (temel bileşenlere) yansıtır.
# Burada iris verisi 4 özellikten 2 bileşene indirilmek isteniyor.

load_iris = datasets.load_iris()
# DİKKAT: columns=[...] çok seviyeli sütun oluşturur; köşeli parantez gereksiz.
iris_df = pd.DataFrame(data=load_iris.data, columns=[load_iris.feature_names])
iris_df.head()

# 1) Standartlaştır (ortalama 0, std 1): büyük ölçekli özellik baskın çıkmasın
standart_x = StandardScaler().fit_transform(load_iris.data)

# 2) Kovaryans matrisi (4x4). np.cov satırları değişken sayar, bu yüzden .T
covarience_matrix_x = np.cov(standart_x.T)
# 3) Özdeğer: bileşenin taşıdığı varyans. Özvektör (sütun): bileşenin yönü.
eigen_values, eigen_vectors = np.linalg.eig(covarience_matrix_x)

# 4) Her bileşenin açıkladığı varyans yüzdesi
# DİKKAT: sum(eigen_values) olmalı, özvektörler toplanmaz.
toplam = sum(eigen_vectors)

varariance = [(i / toplam) * 100 for i in sorted(eigen_values, reverse=True)]

# 5) Eşleştirme: (özdeğer, özvektör) çiftleri, büyükten küçüğe sıralanmalı
# DİKKAT: doğrusu (np.abs(eigen_values[i]), eigen_vectors[:, i]) - parantez hatalı.
eigenpairs = [np.abs(eigen_values[i], eigen_vectors[:, i]) for i in range(len(eigen_values))]

# 6) İlk 2 özvektörden 4x2 izdüşüm matrisi
matrisgenislik = np.hstack((eigenpairs[0][1].reshape(4, 1), eigenpairs[1][1].reshape(4, 1)))

# 7) Veriyi yeni eksenlere yansıt: (150x4) . (4x2) = 150x2
Y = standart_x.dot(matrisgenislik)
