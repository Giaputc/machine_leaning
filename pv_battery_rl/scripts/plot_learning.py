"""Vẽ đường cong học từ các file Monitor của năm tác tử (Phần A/D).

Ngữ nghĩa các đường tham chiếu
------------------------------
Cột ``l`` trong CSV của ``stable_baselines3.Monitor`` là **độ dài episode**
(168 bước), không phải số bước tích lũy. Trục x vì thế luôn được tạo từ
``chỉ số episode × 168 / 1000`` (nghìn bước).

Các đường ngang không được lấy từ tổng chi phí trên toàn tập train chia cho
``rscale``: cách đó phóng thang đo lên số episode tương đương của tập train
(7601 / 168 = 45.244). Thay vào đó, mỗi baseline được chạy qua **chính môi
trường huấn luyện** với episode 168 giờ, SoC đầu ``s0 = 150 kWh``, cùng
``v_term``, cùng ``rscale`` và cùng hạng tử shaping. Reward của mỗi episode
được cộng lại rồi lấy trung bình, nên cùng thang với ``r`` trong Monitor.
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
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts import build_dataset as bd
from src import baselines
from src.config import Battery
from src.env import BatteryPVEnv


EP_LEN = 168
STEPS = {
    "custom_ppo": 300_000,
    "ppo": 300_000,
    "sac": 150_000,
    "bc_ppo": 300_000,
    "residual_ppo": 300_000,
}
COLORS = {
    "custom_ppo": "#d95f02",
    "ppo": "#1b9e77",
    "sac": "#7570b3",
    "bc_ppo": "#e6ab02",
    "residual_ppo": "#e7298a",
}
LABELS = {
    "custom_ppo": "PPO tự cài",
    "ppo": "PPO/SB3",
    "sac": "SAC/SB3",
    "bc_ppo": "PPO + BC",
    "residual_ppo": "PPO residual",
}
GROUPS = [
    ("RL thuần (học từ đầu)", ["custom_ppo", "ppo", "sac"]),
    ("Biến thể bám rule/prior", ["bc_ppo", "residual_ppo"]),
]
REF_SPECS = [
    ("no_battery", ":", "#444444", "no_battery (tham chiếu)"),
    ("rule", "--", "#666666", "rule (tham chiếu)"),
    ("mpc_forecast", "-.", "#1f77b4", "MPC dự báo (tham chiếu)"),
    ("lp_oracle", "--", "#b2182b", "LP oracle (cận dưới)"),
]


def series(path: str, window: int = 20):
    d = pd.read_csv(path, skiprows=1)
    r = d["r"].to_numpy(dtype=float)
    ep_len = float(np.median(d["l"].to_numpy(dtype=float)))
    r = pd.Series(r).rolling(window, min_periods=1).mean().to_numpy()
    return ep_len, r


def reference_rewards(data: str = "data/processed/hourly.csv"):
    """Reward trung bình mỗi episode 168h của baseline trên tập train.

    Dùng chính ``BatteryPVEnv`` của huấn luyện: reset SoC về ``b.s0``, cửa sổ
    168 giờ, ``v_term = price.mean()`` trên train, ``rscale`` lấy từ env.
    Chính sách baseline là đầu ra tất định của ``baselines.evaluate_all``.
    """
    b = Battery()
    df = pd.read_csv(data, index_col=0, parse_dates=True)
    tr, _, _ = bd.split_time(df)
    env = BatteryPVEnv(tr, b, ep_len=EP_LEN, v_term=baselines.v_term_of(tr))
    ref_table, runs = baselines.evaluate_all(tr, b)

    out: dict[str, float] = {}
    starts = list(range(0, len(tr) - EP_LEN + 1, EP_LEN))
    if not starts:
        raise RuntimeError("Tập train ngắn hơn một episode 168 giờ.")

    for name in ("no_battery", "rule", "mpc_forecast", "lp_oracle"):
        actions = np.asarray(runs[name][0], dtype=float)
        rewards = []
        for start in starts:
            env.reset(options={"start": start, "length": EP_LEN})
            total = 0.0
            for i in range(start, start + EP_LEN):
                action = np.array([np.clip(actions[i] / b.P, -1.0, 1.0)], dtype=np.float32)
                _, reward, terminated, truncated, _ = env.step(action)
                total += float(reward)
                if terminated or truncated:
                    break
            rewards.append(total)
        out[name] = float(np.mean(rewards))

        # Phép kiểm tra nhanh: lấy adj_cost trên toàn train, đưa về thưởng rồi
        # nhân 168/len(tr). Khác biệt đến từ việc reset SoC theo từng episode.
        rough = -float(ref_table.loc[name, "adj_cost"]) / env.rscale * EP_LEN / len(tr)
        delta = out[name] - rough
        if abs(delta) > 1.0:
            print(
                f"CẢNH BÁO: tham chiếu {name} = {out[name]:.3f} lệch {delta:+.3f} "
                f"so với phép kiểm tra chia {len(tr) / EP_LEN:.3f} (= {rough:.3f})."
            )

    return out, env.rscale


def collect_curve(algo: str):
    """Trả về (grid, mean, std, n_seed); bỏ seed chưa học đủ ngân sách."""
    min_episodes = int(STEPS[algo] / EP_LEN * 0.98)
    curves = []
    for path in sorted(glob.glob(f"results/monitors/{algo}_seed*.monitor.csv")):
        ep_len, reward = series(path)
        if len(reward) < min_episodes:
            print(
                f"BỎ QUA {path}: {len(reward)} episode < {min_episodes} "
                f"(ngân sách {STEPS[algo]:,} bước)."
            )
            continue
        x = np.arange(1, len(reward) + 1) * ep_len / 1000.0
        curves.append((x, reward))
    if not curves:
        print(f"KHÔNG CÓ monitor hợp lệ cho {algo}.")
        return None

    step = curves[0][0][1] - curves[0][0][0]
    min_x = min(x[-1] for x, _ in curves)
    grid = np.arange(step, min_x + step / 2, step)
    values = np.array([np.interp(grid, x, reward) for x, reward in curves])
    mean = values.mean(axis=0)
    std = values.std(axis=0, ddof=1) if len(values) > 1 else np.zeros_like(mean)
    return grid, mean, std, len(values)


def main(out: str = "report/figures/learning_curves.png"):
    refs, rscale = reference_rewards()
    print("tham chiếu Monitor-semantics:", {k: round(v, 3) for k, v in refs.items()})

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.8), sharey=True)
    legend_handles = []

    for (title, algos), ax in zip(GROUPS, axes):
        for algo in algos:
            curve = collect_curve(algo)
            if curve is None:
                continue
            grid, mean, std, n_seed = curve
            ax.plot(grid, mean, lw=1.8, color=COLORS[algo])
            ax.fill_between(grid, mean - std, mean + std, color=COLORS[algo], alpha=0.16)
            legend_handles.append(
                Line2D(
                    [0], [0], color=COLORS[algo], lw=1.8,
                    label=f"{LABELS[algo]} ({n_seed} seed)",
                )
            )
        for name, style, color, label in REF_SPECS:
            ax.axhline(refs[name], ls=style, lw=1.1, color=color)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Bước huấn luyện (nghìn bước; 1 episode = 168 giờ)", fontsize=9)
        ax.set_ylim(-110, -75)
        ax.grid(alpha=0.3)

    axes[0].set_ylabel("Thưởng trung bình (làm mượt 20 episode)", fontsize=9)
    for name, style, color, label in REF_SPECS:
        legend_handles.append(
            Line2D([0], [0], color=color, lw=1.1, ls=style, label=label)
        )
    fig.legend(handles=legend_handles, loc="center right", bbox_to_anchor=(0.99, 0.5),
               fontsize=8, frameon=True)
    fig.suptitle("Đường cong học trên tập huấn luyện", fontsize=12)
    fig.subplots_adjust(left=0.07, right=0.78, bottom=0.16, top=0.86, wspace=0.12)

    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out, dpi=160)
    print("đã ghi", out, "| rscale =", rscale)


if __name__ == "__main__":
    main()
