import deepchem as dc
import numpy as np
import joblib
from sklearn.metrics import roc_auc_score

model = joblib.load("tox21_model.pkl")

tasks, datasets, transformers = dc.molnet.load_tox21()
train, valid, test = datasets

X_test, y_test = test.X, test.y

y_test = np.nan_to_num(y_test, nan=-1)

preds = model.predict_proba(X_test)

final_preds = []
for i in range(len(tasks)):
    final_preds.append(preds[i][:, 1])
final_preds = np.array(final_preds).T

score = roc_auc_score(y_test, final_preds, average="macro")

print("Test ROC-AUC:", score)