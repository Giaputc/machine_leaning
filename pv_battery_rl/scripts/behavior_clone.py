"""Behavior cloning tu rule de tao prior cho PPO.

Script nay:
1. Sinh episode bang rule tren tap train, co the them nhieu nho de phu trang thai.
2. Hoc map obs -> a_rule bang MLP 64-64 Tanh.
3. Luu checkpoint de train_sb3.py --algo bc_ppo khoi tao policy PPO.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts import build_dataset as bd
from src import baselines
from src.config import Battery
from src.env import BatteryPVEnv, rollout
from src.residual import rule_action, rule_thresholds


class BCNet(nn.Module):
    def __init__(self, obs_dim: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.net(x)


def collect_rule_data(df, b: Battery, episodes: int, ep_len: int,
                      noise: float, seed: int):
    env = BatteryPVEnv(df, b, ep_len=ep_len, seed=seed)
    rng = np.random.default_rng(seed + 1234)
    lo, hi = rule_thresholds(env.price)
    n = len(df)
    max_start = max(n - ep_len, 0)
    xs, ys = [], []
    for _ in range(episodes):
        start = int(rng.integers(0, max_start + 1))
        s0 = float(rng.uniform(b.smin, b.smax))
        obs, _ = env.reset(options={"start": start, "length": ep_len, "s0": s0})
        for _ in range(ep_len):
            a_rule = rule_action(env, lo, hi)
            xs.append(obs.copy())
            ys.append([a_rule])
            a_exec = float(np.clip(a_rule + noise * rng.normal(), -1.0, 1.0))
            obs, _, terminated, truncated, _ = env.step(
                np.array([a_exec], dtype=np.float32)
            )
            if terminated or truncated:
                break
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)


def train_bc(x, y, epochs: int, batch_size: int, lr: float,
             val_frac: float, seed: int, hidden: int = 64):
    rng = np.random.default_rng(seed)
    n = len(x)
    idx = rng.permutation(n)
    n_val = max(1, int(n * val_frac))
    va_idx, tr_idx = idx[:n_val], idx[n_val:]

    x_tr = torch.as_tensor(x[tr_idx], dtype=torch.float32)
    y_tr = torch.as_tensor(y[tr_idx], dtype=torch.float32)
    x_va = torch.as_tensor(x[va_idx], dtype=torch.float32)
    y_va = torch.as_tensor(y[va_idx], dtype=torch.float32)
    loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=batch_size, shuffle=True)

    torch.manual_seed(seed)
    model = BCNet(x.shape[1], hidden=hidden)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    best_state, best_val = None, float("inf")
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            tr_loss += float(loss.item()) * len(xb)
        tr_loss /= len(x_tr)
        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(x_va), y_va).item())
        history.append({"epoch": epoch, "train_mse": tr_loss, "val_mse": val_loss})
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_val, history


def eval_bc(model: BCNet, df, b: Battery):
    env = BatteryPVEnv(df, b, ep_len=len(df))
    model.eval()

    def act(obs):
        with torch.no_grad():
            a = model(torch.as_tensor(obs, dtype=torch.float32)).item()
        return np.array([float(np.clip(a, -1.0, 1.0))], dtype=np.float32)

    p, sf = rollout(env, act, start=0, length=len(df))
    return baselines.metrics(df, p, sf, b, baselines.v_term_of(df))


def load_bc_into_ppo(model, path: str, log_std: float = -1.0):
    """Copy MLP BC vao policy PPO SB3 (cung kien truc 64-64 Tanh)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    bc = BCNet(int(ckpt["obs_dim"]), int(ckpt.get("hidden", 64)))
    bc.load_state_dict(ckpt["state_dict"])
    pnet = model.policy.mlp_extractor.policy_net
    with torch.no_grad():
        pnet[0].weight.copy_(bc.net[0].weight)
        pnet[0].bias.copy_(bc.net[0].bias)
        pnet[2].weight.copy_(bc.net[2].weight)
        pnet[2].bias.copy_(bc.net[2].bias)
        model.policy.action_net.weight.copy_(bc.net[4].weight)
        model.policy.action_net.bias.copy_(bc.net[4].bias)
        if getattr(model.policy, "log_std", None) is not None:
            model.policy.log_std.data.fill_(float(log_std))
    return bc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/hourly.csv")
    ap.add_argument("--episodes", type=int, default=400)
    ap.add_argument("--ep-len", type=int, default=168)
    ap.add_argument("--noise", type=float, default=0.05,
                    help="Nhieu khi roll out rule de phu trang thai off-rule.")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/models/bc_policy.pt")
    ap.add_argument("--metrics-out", default="results/bc_metrics.json")
    a = ap.parse_args()

    df = pd.read_csv(a.data, index_col=0, parse_dates=True)
    tr, va, _ = bd.split_time(df)
    b = Battery()
    x, y = collect_rule_data(tr, b, a.episodes, a.ep_len, a.noise, a.seed)
    model, val_mse, history = train_bc(
        x, y, a.epochs, a.batch_size, a.lr, a.val_frac, a.seed
    )
    m_va = eval_bc(model, va, b)
    ref_va, _ = baselines.evaluate_all(va, b)
    base, orc = ref_va.loc["no_battery", "adj_cost"], ref_va.loc["lp_oracle", "adj_cost"]
    m_va["saving_ratio_vs_LP"] = (base - m_va["adj_cost"]) / max(base - orc, 1e-9)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    torch.save({
        "obs_dim": int(x.shape[1]),
        "hidden": 64,
        "state_dict": model.state_dict(),
        "val_mse": val_mse,
        "noise": a.noise,
        "episodes": a.episodes,
    }, a.out)
    metrics = {
        "samples": int(len(x)),
        "episodes": a.episodes,
        "noise": a.noise,
        "val_mse": val_mse,
        "val_adj_cost": float(m_va["adj_cost"]),
        "val_saving_vs_LP": float(m_va["saving_ratio_vs_LP"]),
        "history": history,
        "out": a.out,
    }
    os.makedirs(os.path.dirname(a.metrics_out) or ".", exist_ok=True)
    with open(a.metrics_out, "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2, ensure_ascii=False)
    print(f"BC samples={len(x)} val_mse={val_mse:.6g}")
    print(f"BC val adj_cost={m_va['adj_cost']:.4g} saving/LP={m_va['saving_ratio_vs_LP']:.3f}")
    print("da ghi", a.out, "va", a.metrics_out)


if __name__ == "__main__":
    main()
