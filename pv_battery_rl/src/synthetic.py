
import numpy as np
import pandas as pd


def make_weather(start="2018-06-01", days=200, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=days * 24, freq="1h")
    h = idx.hour.values
    clear = np.clip(np.sin(np.pi * (h - 6) / 12), 0, None) * 950
    cloud = np.clip(rng.beta(2, 2, size=days).repeat(24) + rng.normal(0, 0.05, len(idx)), 0, 1)
    ghi = clear * (1 - 0.75 * cloud)
    temp = 27 + 5 * np.sin(np.pi * (h - 8) / 12) + rng.normal(0, 0.7, len(idx))
    wx = pd.DataFrame(dict(ghi=ghi, dni=ghi * 0.7, dif=ghi * 0.3, temp=temp, cloud=cloud * 100), index=idx)
    return wx


def make_load(idx, base=60.0, seed=1):
    rng = np.random.default_rng(seed)
    h, dow = idx.hour.values, idx.dayofweek.values
    occ = ((h >= 8) & (h < 19) & (dow < 5)).astype(float)
    load = base * (0.35 + 0.9 * occ) + rng.normal(0, 3, len(idx)) + 8 * np.sin(np.pi * (h - 9) / 12).clip(0)
    return pd.Series(np.clip(load, 5, None), index=idx, name="load_kw")
