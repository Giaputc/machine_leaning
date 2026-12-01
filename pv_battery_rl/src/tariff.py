import numpy as np
import pandas as pd
from src import config


def _tier(dow: int, minute_of_day: int) -> str:
    """Khung gio TOU theo Dieu 5 Thong tu 16/2014/TT-BCT (giu nguyen trong
    23/VBHN-BCT/2018; Thong tu 25/2018/TT-BCT khong sua khung gio nay)."""
    h = minute_of_day / 60.0
    if h >= 22 or h < 4:
        return "offpeak"
    if dow < 6 and (9.5 <= h < 11.5 or 17 <= h < 20):
        return "peak"
    return "normal"


def build_price_table(tariff=None) -> np.ndarray:
    """Bang gia 7 ngay x 24 gio, lay trung binh 60 phut trong moi gio.

    Vi khung cao diem bat dau luc 9h30/11h30 nen gio 9 va 11 co gia bang
    trung binh cua gia binh thuong va gia cao diem.
    """
    tariff = tariff or config.TARIFF
    tab = np.zeros((7, 24))
    for d in range(7):
        for h in range(24):
            tab[d, h] = np.mean([tariff[_tier(d, h * 60 + m)] for m in range(60)])
    return tab


def hourly_price(index: pd.DatetimeIndex, regimes=None) -> np.ndarray:
    """Gia TOU theo timestamp, doi theo ngay ap dung cua quyet dinh gia.

    regimes: danh sach (ngay_bat_dau, dict(normal, offpeak, peak)) da sap xep
    tang dan theo ngay; mac dinh lay config.TARIFF_REGIMES.
    """
    regimes = regimes or config.TARIFF_REGIMES
    idx = pd.DatetimeIndex(index)
    dates = idx.normalize()
    out = np.empty(len(idx), dtype=float)
    for i, (start, tariff) in enumerate(regimes):
        end = regimes[i + 1][0] if i + 1 < len(regimes) else pd.Timestamp.max
        mask = np.asarray((dates >= pd.Timestamp(start)) & (dates < pd.Timestamp(end)))
        if not mask.any():
            continue
        tab = build_price_table(tariff)
        out[mask] = tab[np.asarray(dates[mask].dayofweek),
                        np.asarray(idx[mask].hour)]
    return out
