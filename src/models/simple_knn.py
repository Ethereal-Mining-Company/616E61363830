# simple_knn.py
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from data_loader import load_data
def run():
    X_tr, X_te, y_tr, y_te = load_data()
    m = KNeighborsClassifier(n_neighbors=5).fit(X_tr, y_tr)
    p = m.predict(X_te)
    return accuracy_score(y_te, p), confusion_matrix(y_te, p)