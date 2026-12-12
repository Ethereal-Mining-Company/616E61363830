# simple_xgboost_model.py
import numpy as np
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from data_loader import load_data
def run():
    X_tr, X_te, y_tr, y_te = load_data()
    y_tr_m, y_te_m = np.where(y_tr == 2, 0, 1), np.where(y_te == 2, 0, 1)
    m = XGBClassifier(random_state=42, eval_metric='logloss').fit(X_tr, y_tr_m)
    p = m.predict(X_te)
    return accuracy_score(y_te_m, p), confusion_matrix(y_te_m, p)