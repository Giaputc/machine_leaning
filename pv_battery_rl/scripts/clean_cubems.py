
import argparse
import numpy as np
import pandas as pd

def clean_one(path, cap=None):
    df = pd.read_csv(path)
    tcol = [c for c in df.columns if c.lower() in ("date", "timestamp", "time")][0]
    df[tcol] = pd.to_datetime(df[tcol])
    df = df.set_index(tcol).sort_index()
    df = df[~df.index.duplicated()]
    kw = [c for c in df.columns if c.strip().endswith("(kW)")]
    df = df[kw].apply(pd.to_numeric, errors="coerce")
    report = {}
    for c in kw:
        x = df[c]
        thr = cap if cap else max(5 * x.quantile(0.999), 1.0)
        bad = (x < 0) | (x > thr)
        report[c] = dict(n_bad=int(bad.sum()), thr=float(thr), n_nan0=int(x.isna().sum()))
        df.loc[bad, c] = np.nan
    df = df.resample("1min").mean()
    df = df.interpolate(limit=5, limit_area="inside")
    return df, report


def to_hourly(df):
    valid = df.notna().sum(axis=1)  
    total = df.sum(axis=1, min_count=1)
    full = (valid == df.shape[1])   
    tot = total.where(full)
    h_mean = tot.resample("1h").mean()
    h_cnt = full.resample("1h").sum()
    out = h_mean.where(h_cnt >= 45)
    return out.rename("load_kw")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--floor", action="append", required=True,
                    help="các file CSV của MỘT tầng, cách nhau dấu phẩy (vd 2018,2019). Lặp lại cho nhiều tầng.")
    ap.add_argument("--cap", type=float, default=None)
    ap.add_argument("--out", default="data/processed/load_hourly.csv")
    a = ap.parse_args()
    reports, floors = {}, []
    for grp in a.floor:
        parts = []
        for p in grp.split(","):
            d, r = clean_one(p, a.cap)
            reports[p] = r
            parts.append(d)
        df = pd.concat(parts)
        df = df[~df.index.duplicated()].sort_index()
        floors.append(to_hourly(df))          
    hourly = pd.concat(floors, axis=1)
    hourly = hourly.sum(axis=1, min_count=len(floors)).rename("load_kw")   
    hourly.to_csv(a.out)
    print("giờ hợp lệ:", int(hourly.notna().sum()), "/", len(hourly))
    for p, r in reports.items():
        print(p)
        for c, v in r.items():
            print(f"  {c:20s} loại {v['n_bad']:6d} điểm (ngưỡng {v['thr']:.1f} kW), thiếu gốc {v['n_nan0']}")
