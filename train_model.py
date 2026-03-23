import deepchem as dc
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.multioutput import MultiOutputClassifier
from sklearn.metrics import roc_auc_score

tasks, datasets, transformers = dc.molnet.load_tox21()
train, valid, test = datasets

X_train, y_train = train.X, train.y
X_test, y_test = test.X, test.y

y_train = np.nan_to_num(y_train, nan=-1)
y_test = np.nan_to_num(y_test, nan=-1)

model = MultiOutputClassifier(
    RandomForestClassifier(
        n_estimators=300,
        max_depth=10,
        class_weight="balanced",  
        random_state=42
    )
)

model.fit(X_train, y_train)

preds = model.predict_proba(X_test)

final_preds = []
for i in range(len(tasks)):
    final_preds.append(preds[i][:, 1])
final_preds = np.array(final_preds).T

score = roc_auc_score(y_test, final_preds, average="macro")
print("Test ROC-AUC:", score)

joblib.dump(model, "tox21_model.pkl")

print("Model saved as tox21_model.pkl")