"""Chẩn đoán chi phí theo từng seed: tại sao policy thua 'không làm gì'?

Với mỗi algo/seed trên tập test, tách:
    adj_cost = energy_cost + deg_cost + terminal_adj
trong đó terminal_adj = -v_term * (SoC_cuối - SoC_đầu)  (dương = bị phạt).

Đồng thời ghi SoC cuối, |action| trung bình, |p| trung bình và tỷ lệ action
thô nằm ngoài [-1, 1] (được clip/squash trước khi đưa vào env).

Kết quả: results/diagnose_policy.csv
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


def raw_action_mean(model, algo: str, obs):
    """Action thô trước clip/squash (dùng chẩn đoán, không dùng để thi hành)."""
    if algo == "custom_ppo":
        return float(np.asarray(model.raw_actions(obs)).reshape(-1)[0])
    import torch
    ot = torch.as_tensor(np.asarray(obs, dtype=np.float32)).unsqueeze(0)
    with torch.no_grad():
        if algo in ("ppo", "bc_ppo", "residual_ppo"):
            m = model.policy.get_distribution(ot).distribution.mean
        elif algo == "sac":
            m = model.policy.actor.get_action_dist_params(ot)[0]
        else:
            raise ValueError(algo)
    return float(m.detach().cpu().numpy().reshape(-1)[0])


def rollout_record(model, algo: str, te, b: Battery, length: int | None = None,
                   residual: bool = False, residual_alpha: float = 0.25):
    length = length or len(te)
    env = BatteryPVEnv(te, b, ep_len=length)
    if residual:
        env = RuleResidualEnv(env, alpha=residual_alpha)
    obs, _ = env.reset(options={"start": 0, "length": length})
    ps, raw, applied = [], [], []
    done = False
    while not done:
        a = model.predict(obs, deterministic=True)[0]
        raw.append(raw_action_mean(model, algo, obs))
        applied.append(float(np.asarray(a).reshape(-1)[0]))
        obs, _, term, trunc, info = env.step(a)
        ps.append(info["p"])
        done = bool(term or trunc)
    return np.asarray(ps), float(env.s), np.asarray(raw), np.asarray(applied)


def make_row(name: str, seed: int, te, b: Battery, v: float, p, sf,
             raw=None, applied=None, base=0.0, orc=1.0):
    m = baselines.metrics(te, p, sf, b, v)
    raw = np.asarray(raw if raw is not None else p * 0.0)
    applied = np.asarray(applied if applied is not None else p * 0.0)
    return dict(
        algo=name, seed=seed,
        adj_cost=m["adj_cost"], cost=m["cost"],
        energy_cost=m["energy_cost"], deg_cost=m["deg_cost"],
        terminal_adj=-v * (sf - b.s0),
        s_final=sf, delta_soc=sf - b.s0,
        cycles=m["cycles"],
        mean_abs_action=float(np.mean(np.abs(applied))),
        mean_abs_p=float(np.mean(np.abs(p))),
        clip_fraction=float(np.mean(np.abs(raw) > 1.0)),
        self_consumption=m["self_consumption"],
        saving_ratio_vs_LP=(base - m["adj_cost"]) / max(base - orc, 1e-9),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/hourly.csv")
    ap.add_argument("--algs", default="custom_ppo,ppo,sac,residual_ppo,bc_ppo")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--residual-alpha", type=float, default=0.25)
    ap.add_argument("--out", default="results/diagnose_policy.csv")
    a = ap.parse_args()

    b = Battery()
    full = pd.read_csv(a.data, index_col=0, parse_dates=True)
    _, _, te = bd.split_time(full)
    v = baselines.v_term_of(te)
    ref, runs = baselines.evaluate_all(te, b)
    base, orc = ref.loc["no_battery", "adj_cost"], ref.loc["lp_oracle", "adj_cost"]

    rows = []
    for name in ("no_battery", "rule", "mpc_forecast", "lp_oracle"):
        p, sf = runs[name]
        rows.append(make_row(name, -1, te, b, v, p, sf, base=base, orc=orc))

    for algo in [x.strip() for x in a.algs.split(",") if x.strip()]:
        for seed in range(a.seeds):
            model, path = load_model(algo, seed, te, b)
            if model is None:
                print("bo qua (chua co model):", path)
                continue
            p, sf, raw, applied = rollout_record(
                model, algo, te, b,
                residual=(algo == "residual_ppo"),
                residual_alpha=a.residual_alpha,
            )
            rows.append(make_row(algo, seed, te, b, v, p, sf, raw, applied, base=base, orc=orc))
            print(f"{algo:11s} seed {seed}: adj={rows[-1]['adj_cost']:.5g} "
                  f"terminal={rows[-1]['terminal_adj']:+.3g} SoCcuoi={sf:.1f} "
                  f"clip={rows[-1]['clip_fraction']:.3f}")

    out = pd.DataFrame(rows)
    cols = ["algo", "seed", "adj_cost", "cost", "energy_cost", "deg_cost", "terminal_adj",
            "s_final", "delta_soc", "cycles", "mean_abs_action", "mean_abs_p",
            "clip_fraction", "saving_ratio_vs_LP", "self_consumption"]
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    out.to_csv(a.out, index=False, columns=cols)
    show = ["algo", "seed", "energy_cost", "deg_cost", "terminal_adj", "delta_soc",
            "cycles", "mean_abs_action", "clip_fraction", "saving_ratio_vs_LP"]
    print("\n", out[show].round(4).to_string(index=False))
    print("\nDa ghi", a.out)


if __name__ == "__main__":
    main()
