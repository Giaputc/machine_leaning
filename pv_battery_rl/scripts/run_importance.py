"""Kiểm tra tác tử có thực sự dùng tín hiệu dự báo hay không.

Với mỗi algo/seed trên tập test, so sánh hành động/chi phí khi:
  - pv_hat bị xáo trộn ngẫu nhiên theo thời gian (permutation);
  - pv_hat bị thay bằng giá trị trung bình (masking);
  - load_hat bị xáo trộn / masking tương tự.

Kết quả ghi results/importance.csv. Δcost dương nghĩa là can thiệp làm chi phí
tăng (tín hiệu đó có ích cho chính sách).
"""

from __future__ import annotations

import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore", message="TARIFF")

from scripts import build_dataset as bd
from scripts.run_robustness import load_model
from src import baselines
from src.config import Battery
from src.env import BatteryPVEnv
from src.residual import RuleResidualEnv


def perturb(te: pd.DataFrame, target: str, kind: str, seed: int):
    out = te.copy()
    rng = np.random.default_rng(seed)
    if kind == "permute":
        out[target] = rng.permutation(out[target].to_numpy())
    elif kind == "mask":
        out[target] = float(out[target].mean())
    else:
        raise ValueError(kind)
    return out


def act_rollout(model, te, b: Battery, residual: bool = False,
                residual_alpha: float = 0.25):
    env = BatteryPVEnv(te, b, ep_len=len(te))
    if residual:
        env = RuleResidualEnv(env, alpha=residual_alpha)
    obs, _ = env.reset(options={"start": 0, "length": len(te)})
    acts, ps = [], []
    done = False
    while not done:
        a = model.predict(obs, deterministic=True)[0]
        acts.append(float(np.asarray(a).reshape(-1)[0]))
        obs, _, term, trunc, info = env.step(a)
        ps.append(info["p"])
        done = bool(term or trunc)
    return np.asarray(acts), np.asarray(ps), float(env.s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/hourly.csv")
    ap.add_argument("--algs", default="custom_ppo,ppo,sac,residual_ppo,bc_ppo")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--residual-alpha", type=float, default=0.25)
    ap.add_argument("--out", default="results/importance.csv")
    a = ap.parse_args()

    b = Battery()
    full = pd.read_csv(a.data, index_col=0, parse_dates=True)
    _, _, te = bd.split_time(full)
    v = baselines.v_term_of(te)
    cases = [("baseline", None, None)] + [
        (f"{target}_{kind}", target, kind)
        for target in ("pv_hat", "load_hat") for kind in ("permute", "mask")
    ]

    rows = []
    for algo in [x.strip() for x in a.algs.split(",") if x.strip()]:
        for seed in range(a.seeds):
            model, path = load_model(algo, seed, te, b)
            if model is None:
                print("bo qua (chua co model):", path)
                continue
            residual = algo == "residual_ppo"
            a0, p0, sf0 = act_rollout(model, te, b, residual=residual,
                                      residual_alpha=a.residual_alpha)
            c0 = baselines.metrics(te, p0, sf0, b, v)["adj_cost"]
            for name, target, kind in cases:
                te_i = te if target is None else perturb(te, target, kind, seed=100 + seed)
                ai, pi, sfi = act_rollout(model, te_i, b, residual=residual,
                                          residual_alpha=a.residual_alpha)
                ci = baselines.metrics(te_i, pi, sfi, b, v)["adj_cost"]
                d = np.abs(ai - a0)
                rows.append(dict(
                    algo=algo, seed=seed, perturbation=name,
                    adj_cost=ci, base_adj_cost=c0,
                    delta_cost=ci - c0, delta_cost_pct=(ci - c0) / c0 * 100.0,
                    mean_abs_action_change=float(d.mean()),
                    action_change_frac=float(np.mean(d > 0.05)),
                ))
            print(f"{algo:11s} seed {seed}: base={c0:.5g}")

    out = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    out.to_csv(a.out, index=False)
    show = ["algo", "seed", "perturbation", "delta_cost_pct",
            "mean_abs_action_change", "action_change_frac"]
    print("\n", out[show].round(4).to_string(index=False))
    print("\nDa ghi", a.out)


if __name__ == "__main__":
    main()
