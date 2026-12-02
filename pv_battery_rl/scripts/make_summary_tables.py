"""In các dòng bảng đã định dạng để dán vào report/main.tex và docs/MODEL_CARD.md.

Chỉ đọc results/, không ghi file. Chạy sau khi đã regenerate toàn bộ kết quả.
"""

from __future__ import annotations

import os
import numpy as np
import pandas as pd


def fmt_cell(mean, std=None, scale=1e8, digits=3):
    if std is None or (isinstance(std, float) and not np.isfinite(std)):
        return f"{mean / scale:.{digits}f}"
    return f"$({mean / scale:.{digits}f} \\pm {std / scale:.{digits}f})$"


def main():
    ref = pd.read_csv("results/baselines_metrics.csv", index_col=0)
    print("=== Bảng D.5 (LaTeX) ===")
    for name, label in [("no_battery", "Không pin"), ("rule", "Quy tắc kinh nghiệm"),
                        ("mpc_forecast", "MPC (dự báo)"), ("lp_oracle", "LP Oracle (cận dưới)")]:
        r = ref.loc[name]
        print(f"{label} & {r['adj_cost']/1e8:.3f} & {r['saving_ratio_vs_LP']:.3f} "
              f"& {r['self_consumption']:.3f} & {r['cycles']:.1f} \\\\")
    for algo, label, steps in [("custom_ppo", "PPO tự cài", "300k"),
                               ("ppo", "PPO/SB3", "300k"), ("sac", "SAC/SB3", "150k"),
                               ("residual_ppo", "PPO residual (rule prior)", "300k"),
                               ("bc_ppo", "PPO + BC", "300k")]:
        d = pd.read_csv(f"results/{algo}_metrics.csv", index_col=0)
        print(f"{label} ({steps} bước) & "
              f"{fmt_cell(d['adj_cost'].mean(), d['adj_cost'].std(ddof=1))} & "
              f"{fmt_cell(d['saving_ratio_vs_LP'].mean(), d['saving_ratio_vs_LP'].std(ddof=1), scale=1, digits=3)} & "
              f"{fmt_cell(d['self_consumption'].mean(), d['self_consumption'].std(ddof=1), scale=1, digits=3)} & "
              f"{fmt_cell(d['cycles'].mean(), d['cycles'].std(ddof=1), scale=1, digits=1)} \\\\")

    print("\n=== Markdown (MODEL_CARD) ===")
    for name in ("no_battery", "rule", "mpc_forecast", "lp_oracle"):
        r = ref.loc[name]
        print(f"| `{name}` | ${r['adj_cost']:.3e}$ | {r['saving_ratio_vs_LP']:.3f} | "
              f"{r['self_consumption']:.3f} | {r['cycles']:.1f} |")
    for algo in ("custom_ppo", "ppo", "sac", "residual_ppo", "bc_ppo"):
        d = pd.read_csv(f"results/{algo}_metrics.csv", index_col=0)
        print(f"| `{algo}` | $({d['adj_cost'].mean():.3e} \\pm {d['adj_cost'].std(ddof=1):.3e})$ | "
              f"${d['saving_ratio_vs_LP'].mean():.3f} \\pm {d['saving_ratio_vs_LP'].std(ddof=1):.3f}$ | "
              f"{d['self_consumption'].mean():.3f} | {d['cycles'].mean():.1f} |")

    if os.path.exists("results/val_tuning.csv"):
        t = pd.read_csv("results/val_tuning.csv")
        print("\n=== Tuning trên val ===")
        print(t.sort_values(["algo", "val_adj_cost"]).round(4).to_string(index=False))

    if os.path.exists("results/robustness_summary.csv"):
        r = pd.read_csv("results/robustness_summary.csv")
        print("\n=== Độ bền (mean / median / CI 95% theo seed + CI theo tuần) ===")
        cols = ["scenario", "algo", "mean", "std", "median", "ci_low", "ci_high",
                "weekly_ci_low", "weekly_ci_high", "saving_mean", "saving_ci_low",
                "saving_ci_high"]
        print(r[cols].round(4).to_string(index=False))

    if os.path.exists("results/importance.csv"):
        imp = pd.read_csv("results/importance.csv")
        print("\n=== Tầm quan trọng dự báo ===")
        g = imp[imp["perturbation"] != "baseline"].groupby(["algo", "perturbation"])
        print(g[["delta_cost_pct", "mean_abs_action_change", "action_change_frac"]]
              .mean().round(4).to_string())


if __name__ == "__main__":
    main()
