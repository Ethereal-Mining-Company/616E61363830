# data_loader.py
import os, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load_data():
    base = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    p = os.path.join(base, 'data', 'breast-cancer-wisconsin.data')
    
    df = pd.read_csv(p, header=None, na_values='?').dropna()
    df = df.iloc[:, 1:]
    
    X, y = df.iloc[:, :-1].values, df.iloc[:, -1].values
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42)
    sc = StandardScaler()
    return sc.fit_transform(X_tr), sc.transform(X_te), y_tr, y_te

def get_fig_dir():
    d = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'figures')
    os.makedirs(d, exist_ok=True)
    return d
