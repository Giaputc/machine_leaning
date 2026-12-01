
from __future__ import annotations
import argparse
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import config, tariff, pv_model


def noisy_weather(wx, sigma, seed):
    rng = np.random.default_rng(seed)
    nday = len(wx) // 24 + 2
    day = rng.normal(0, sigma, nday)
    hour = rng.normal(0, sigma * 0.5, len(wx))
    eps = day[(np.arange(len(wx)) // 24)] + hour
    out = wx.copy()
    for c in ("ghi", "dni", "dif"):
        out[c] = wx[c] * np.exp(eps - 0.5 * sigma ** 2)
    return out

def build(load: pd.Series, wx: pd.DataFrame, kwp=config.PV_KWP, sigma=0.15, seed=0,
          pv_label: pd.Series | None = None, sell=config.SELL_PRICE):
    idx = load.dropna().index.intersection(wx.index)
    label = pv_label if pv_label is not None else pd.Series(
        pv_model.pv_physical(wx["ghi"].values, wx["temp"].values, kwp), index=wx.index)
    model, met = pv_model.fit_regression(wx, label, train_frac=0.7, seed=seed)
    wx_fc = noisy_weather(wx, sigma, seed)
    pv_hat_all = pd.Series(np.clip(model.predict(pv_model.features(wx_fc)), 0, kwp), index=wx.index)

    full = load.reindex(pd.date_range(load.index.min(), load.index.max(), freq="1h"))
    lh = full.shift(168).fillna(full.shift(24))
    df = pd.DataFrame(index=idx)
    df["load"] = load.loc[idx]
    df["pv"] = label.loc[idx]
    df["pv_hat"] = pv_hat_all.loc[idx]
    df["load_hat"] = lh.reindex(idx).fillna(df["load"].mean())
    df["price"] = tariff.hourly_price(idx)
    df["sell"] = sell
    return df, met


def split_time(df, frac=(0.6, 0.2, 0.2)):
    n = len(df)
    a, b = int(n * frac[0]), int(n * (frac[0] + frac[1]))
    return df.iloc[:a], df.iloc[a:b], df.iloc[b:]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--load", default="data/processed/load_hourly.csv")
    ap.add_argument("--weather", default="data/processed/weather.csv")
    ap.add_argument("--sigma", type=float, default=0.15)
    ap.add_argument("--out", default="data/processed/hourly.csv")
    a = ap.parse_args()
    load = pd.read_csv(a.load, index_col=0, parse_dates=True)["load_kw"]
    wx = pd.read_csv(a.weather, index_col=0, parse_dates=True)
    df, met = build(load, wx, sigma=a.sigma)
    df.to_csv(a.out)
    print("PV regression (test theo thời gian):", met)
    print(df.describe().T[["count", "mean", "max"]])
