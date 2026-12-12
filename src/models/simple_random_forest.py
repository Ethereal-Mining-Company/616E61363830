# simple_random_forest.py
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from data_loader import load_data
def run():
    X_tr, X_te, y_tr, y_te = load_data()
    m = RandomForestClassifier(n_estimators=10, random_state=42).fit(X_tr, y_tr)
    p = m.predict(X_te)
    return accuracy_score(y_te, p), confusion_matrix(y_te, p)