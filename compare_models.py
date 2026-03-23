import deepchem as dc
from deepchem.models import MultitaskClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.multioutput import MultiOutputClassifier
from sklearn.metrics import roc_auc_score

tasks, datasets, transformers = dc.molnet.load_tox21()
train, valid, test = datasets

dl_model = MultitaskClassifier(
    n_tasks=len(tasks),
    n_features=1024
)

dl_model.fit(train, nb_epoch=10)

metric = dc.metrics.Metric(dc.metrics.roc_auc_score)
print("DL Model:", dl_model.evaluate(test, [metric]))

X_train, y_train = train.X, train.y
X_test, y_test = test.X, test.y

import numpy as np
mask = ~np.isnan(y_train)
y_train = np.where(mask, y_train, 0)

mask_test = ~np.isnan(y_test)
y_test = np.where(mask_test, y_test, 0)

rf = MultiOutputClassifier(RandomForestClassifier(n_estimators=100))
rf.fit(X_train, y_train)

y_pred = rf.predict_proba(X_test)

y_pred_final = []
for i in range(len(tasks)):
    y_pred_final.append(y_pred[i][:, 1])
y_pred_final = np.array(y_pred_final).T

score = roc_auc_score(y_test, y_pred_final, average="macro")
print("Random Forest:", score)