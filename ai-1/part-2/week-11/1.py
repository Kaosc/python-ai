from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

X, y = make_classification(n_samples=1000, n_classes=2, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1)

ysiz_tahmin = [0 for _ in range(len(y_test))]

model = LogisticRegression(solver="lbfgs")
model.fit(X_train, y_train)

y_tahmin = model.predict(X_test)

ogr_tah = model.predict_proba(X_test)

ogr_tah = ogr_tah[:, 1]

from sklearn.metrics import roc_auc_score, roc_curve

ysiz_auc = roc_auc_score(y_test, ysiz_tahmin)
model_auc = roc_auc_score(y_test, ogr_tah)

print("yeteneksiz roc auc= %.3f" % (ysiz_auc))
print("model roc auc= %.3f" % (model_auc))

ysiz_ypo, ysiz_dpo, _ = roc_curve(y_test, ysiz_tahmin)
ogr_ypo, ogr_dpo, _ = roc_curve(y_test, ogr_tah)

from matplotlib import pyplot

pyplot.plot(ysiz_ypo, ysiz_dpo, linestyle="--", label="Yeteneksiz Model")
pyplot.plot(ogr_ypo, ogr_dpo, marker=".", label="Model")
pyplot.legend()
pyplot.show()
