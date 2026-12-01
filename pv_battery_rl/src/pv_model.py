
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


def pv_physical(ghi, temp, kwp, pr=0.82, gamma=-0.004, noct_k=0.03):
    tcell = temp + noct_k * ghi
    p = kwp * (ghi / 1000.0) * pr * (1 + gamma * (tcell - 25.0))
    return np.clip(p, 0, kwp)


def features(wx: pd.DataFrame) -> pd.DataFrame:
    idx = wx.index
    f = pd.DataFrame(index=idx)
    for c in ("ghi", "dni", "dif", "temp", "cloud"):
        f[c] = wx[c].values
    f["hs"], f["hc"] = np.sin(2 * np.pi * idx.hour / 24), np.cos(2 * np.pi * idx.hour / 24)
    doy = idx.dayofyear
    f["ds"], f["dc"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    return f


def fit_regression(wx, label, train_frac=0.7, seed=0):
    X = features(wx)
    n = int(len(X) * train_frac)
    m = HistGradientBoostingRegressor(random_state=seed, max_iter=300, learning_rate=0.08)
    m.fit(X.iloc[:n], label.iloc[:n])
    pred = np.clip(m.predict(X.iloc[n:]), 0, None)
    y = label.iloc[n:]
    met = dict(MAE=mean_absolute_error(y, pred),
               RMSE=float(np.sqrt(mean_squared_error(y, pred))),
               nRMSE=float(np.sqrt(mean_squared_error(y, pred)) / max(y.max(), 1e-9)))
    return m, met
