"""Vẽ đường cong học từ các file Monitor của 3 thuật toán (Phần A/D).

Lưu ý: cột ``l`` trong CSV của ``stable_baselines3.Monitor`` là **độ dài episode**
(168 bước), không phải số bước tích lũy. Trục x vì thế luôn được tạo từ
``chỉ số episode × 168 / 1000`` (nghìn bước), với chú thích rõ 1 episode = 168h.
Bốn đường ngang là mức thưởng tham chiếu của các chiến lược cố định trên cùng
tập huấn luyện, quy về cùng thước ``-adj_cost / r_scale``.
"""

from __future__ import annotations

import glob
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts import build_dataset as bd
from src import baselines
from src.config import Battery
from src.env import BatteryPVEnv


def series(path: str, window: int = 20):
    d = pd.read_csv(path, skiprows=1)
    r = d["r"].to_numpy(dtype=float)
    ep_len = float(np.median(d["l"].to_numpy(dtype=float)))
    r = pd.Series(r).rolling(window, min_periods=1).mean().to_numpy()
    return ep_len, r


def reference_rewards(data="data/processed/hourly.csv"):
    b = Battery()
    df = pd.read_csv(data, index_col=0, parse_dates=True)
    tr, _, _ = bd.split_time(df)
    env = BatteryPVEnv(tr, b, ep_len=168)
    ref, runs = baselines.evaluate_all(tr, b)
    v = baselines.v_term_of(tr)
    out = {}
    for name in ("no_battery", "rule", "mpc_forecast", "lp_oracle"):
        p, sf = runs[name]
        out[name] = -baselines.metrics(tr, p, sf, b, v)["adj_cost"] / env.rscale
    return out, env.rscale


def main(out="report/figures/learning_curves.png"):
    refs, rscale = reference_rewards()
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    xmax = 0.0
    for algo, color in [("custom_ppo", "#d95f02"), ("ppo", "#1b9e77"),
                        ("sac", "#7570b3"), ("bc_ppo", "#e6ab02"),
                        ("residual_ppo", "#e7298a")]:
        curves = []
        for f in sorted(glob.glob(f"results/monitors/{algo}_seed*.monitor.csv")):
            ep_len, r = series(f)
            x = np.arange(1, len(r) + 1) * ep_len / 1000.0  # nghìn bước, ep_len = 168
            curves.append((x, r))
        if not curves:
            continue
        max_len = max(len(r) for _, r in curves)
        step = curves[0][0][1] - curves[0][0][0]
        grid = np.arange(1, max_len + 1) * step
        vals = np.array([np.interp(grid, x, r) for x, r in curves])
        m = np.mean(vals, axis=0)
        s = np.std(vals, axis=0, ddof=1) if len(vals) > 1 else np.zeros_like(m)
        ax.plot(grid, m, lw=1.8, color=color, label=algo)
        ax.fill_between(grid, m - s, m + s, color=color, alpha=0.15)
        xmax = max(xmax, grid[-1])
    for name, style, color, label in [
        ("no_battery", ":", "#444444", "no_battery (tham chiếu)"),
        ("rule", "--", "#444444", "rule (tham chiếu)"),
        ("mpc_forecast", "-.", "#444444", "MPC dự báo (tham chiếu)"),
        ("lp_oracle", "--", "#b2182b", "LP oracle (cận dưới)"),
    ]:
        ax.axhline(refs[name], ls=style, lw=1.1, color=color, label=label)
    ax.set_xlim(0, xmax)
    ax.set_xlabel("Bước huấn luyện (nghìn bước; 1 episode = 168 giờ)")
    ax.set_ylabel("Thưởng trung bình (làm mượt 20 episode)")
    ax.set_title("Đường cong học trên tập huấn luyện (5 seed)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out, dpi=160)
    print("đã ghi", out, "| rscale =", rscale, "| tham chiếu:",
          {k: round(v, 2) for k, v in refs.items()})


if __name__ == "__main__":
    main()
