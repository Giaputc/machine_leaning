"""Tuning nhẹ trên tập validation (không đụng vào test).

Sàng 1 seed với ngân sách rút gọn, chọn cấu hình có val_adj_cost thấp nhất,
ghi results/val_tuning.csv và results/best_configs.json để train_sb3.py dùng.

Grid:
  custom_ppo / ppo : clip_range ∈ {0.1, 0.2}, ent_coef ∈ {0, 0.01}
  sac              : learning_rate ∈ {3e-4, 1e-4}, train_freq ∈ {1, 4}
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import warnings

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore", message="TARIFF")

from scripts import build_dataset as bd
from scripts.train_sb3 import eval_model, make_env
from src import baselines
from src.config import Battery

GRIDS = {
    "custom_ppo": [dict(clip_range=c, ent_coef=e)
                   for c, e in itertools.product((0.1, 0.2), (0.0, 0.01))],
    "ppo": [dict(clip_range=c, ent_coef=e)
            for c, e in itertools.product((0.1, 0.2), (0.0, 0.01))],
    "sac": [dict(learning_rate=lr, train_freq=tf)
            for lr, tf in itertools.product((3e-4, 1e-4), (1, 4))],
}
SCREEN_STEPS = {"custom_ppo": 30_000, "ppo": 30_000, "sac": 20_000}


def build_model(algo, env, cfg, seed=0):
    if algo == "ppo":
        from stable_baselines3 import PPO
        return PPO("MlpPolicy", env, seed=seed, n_steps=2048, batch_size=256,
                   n_epochs=10, gamma=0.99, gae_lambda=0.95, verbose=0, **cfg)
    if algo == "sac":
        from stable_baselines3 import SAC
        return SAC("MlpPolicy", env, seed=seed, buffer_size=200_000, batch_size=256,
                   gamma=0.99, gradient_steps=1, verbose=0, **cfg)
    from src.custom_ppo import CustomPPO
    return CustomPPO(env, seed=seed, n_steps=2048, batch_size=256, n_epochs=10,
                     gamma=0.99, gae_lambda=0.95, **cfg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/hourly.csv")
    ap.add_argument("--algs", default="custom_ppo,ppo,sac")
    ap.add_argument("--steps", type=int, default=None,
                    help="Ghi đè số bước sàng (mặc định 30k cho PPO, 20k cho SAC).")
    ap.add_argument("--out", default="results/val_tuning.csv")
    ap.add_argument("--best", default="results/best_configs.json")
    a = ap.parse_args()

    b = Battery()
    df = pd.read_csv(a.data, index_col=0, parse_dates=True)
    tr, va, _ = bd.split_time(df)
    nb_val = baselines.metrics(va, [0.0] * len(va), b.s0, b,
                               baselines.v_term_of(va))["adj_cost"]
    rows, best = [], {}
    for algo in [x.strip() for x in a.algs.split(",") if x.strip()]:
        steps = a.steps or SCREEN_STEPS[algo]
        for cfg in GRIDS[algo]:
            env = make_env(tr, b, seed=0)
            model = build_model(algo, env, cfg, seed=0)
            model.learn(steps)
            val = eval_model(model, va, b)
            row = dict(algo=algo, steps=steps, val_adj_cost=val["adj_cost"],
                       val_saving_vs_nobat=(nb_val - val["adj_cost"]) / nb_val, **cfg)
            rows.append(row)
            print(f"{algo:11s} {cfg} -> val_adj_cost={val['adj_cost']:.5g}")
            env.close()
        sub = pd.DataFrame([r for r in rows if r["algo"] == algo])
        # Giữ cả metadata (steps, val_adj_cost, ...) để dashboard đọc được;
        # train_sb3.py chỉ lấy các khóa hyperparameter mà nó cần.
        best[algo] = sub.loc[sub["val_adj_cost"].idxmin()].to_dict()
        print(f"--> tot nhat {algo}: {best[algo]}")

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    with open(a.best, "w", encoding="utf-8") as fh:
        json.dump(best, fh, indent=2)
    print("\nDa ghi", a.out, "va", a.best)
    print(json.dumps(best, indent=2))


if __name__ == "__main__":
    main()
