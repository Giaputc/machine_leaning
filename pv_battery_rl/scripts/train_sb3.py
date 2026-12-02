
import argparse
import json
import os
import subprocess
import sys
import types
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

if "torch.utils.tensorboard" not in sys.modules:
    _tb = types.ModuleType("torch.utils.tensorboard")
    _tb.SummaryWriter = object
    sys.modules["torch.utils.tensorboard"] = _tb

from stable_baselines3 import PPO, SAC
from stable_baselines3.common.monitor import Monitor
from scripts import build_dataset as bd
from src import baselines
from src.config import Battery
from src.env import BatteryPVEnv, rollout
from src.residual import RuleResidualEnv

warnings.filterwarnings("ignore", message="TARIFF")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROVENANCE_PATH = os.path.join(ROOT, "results", "provenance.csv")


def git_commit_short() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT, text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


def record_provenance(algo: str, seed: int, steps: int, cfg: dict,
                      monitor_path: str, model_path: str) -> None:
    """Ghi một dòng/seed vào results/provenance.csv (ghi đè seed cũ)."""
    columns = [
        "algo", "seed", "git_commit", "steps", "config",
        "learning_rate", "train_freq", "monitor_path", "model_path", "run_utc",
    ]
    row = {
        "algo": algo,
        "seed": seed,
        "git_commit": git_commit_short(),
        "steps": steps,
        "config": json.dumps(cfg, sort_keys=True, ensure_ascii=False) if cfg else "{}",
        "learning_rate": cfg.get("learning_rate", "default"),
        "train_freq": cfg.get("train_freq", "default"),
        "monitor_path": monitor_path,
        "model_path": model_path,
        "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    if os.path.exists(PROVENANCE_PATH):
        old = pd.read_csv(PROVENANCE_PATH)
    else:
        old = pd.DataFrame(columns=columns)
    old = old[~((old["algo"] == algo) & (old["seed"] == seed))]
    updated = pd.concat([old, pd.DataFrame([row])], ignore_index=True)
    updated = updated[columns]
    updated.to_csv(PROVENANCE_PATH, index=False)


def make_env(df, b, ep_len=168, seed=0, log_file=None,
             residual=False, residual_alpha=0.25):
    env = BatteryPVEnv(df, b, ep_len=ep_len, seed=seed)
    if residual:
        env = RuleResidualEnv(env, alpha=residual_alpha)
    if log_file is not None:
        os.makedirs(os.path.dirname(log_file) or ".", exist_ok=True)
        env = Monitor(env, filename=log_file)
    return env

def eval_model(model, df, b, residual=False, residual_alpha=0.25):
    env = BatteryPVEnv(df, b, ep_len=len(df))
    if residual:
        env = RuleResidualEnv(env, alpha=residual_alpha)
    act = lambda o: model.predict(o, deterministic=True)[0]
    p, sf = rollout(env, act, start=0, length=len(df))
    return baselines.metrics(df, p, sf, b, baselines.v_term_of(df))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=["ppo", "sac", "custom_ppo", "bc_ppo", "residual_ppo"],
                    default="ppo")
    ap.add_argument("--steps", type=int, default=200_000)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--data", default="data/processed/hourly.csv")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--sigma", type=float, default=0.15)
    ap.add_argument("--config-file", default="results/best_configs.json",
                    help="Cấu hình tốt nhất từ tune_val.py (nếu tồn tại).")
    ap.add_argument("--no-config", action="store_true", help="Bỏ qua file cấu hình.")
    ap.add_argument("--bc-path", default="results/models/bc_policy.pt",
                    help="Checkpoint behavior cloning cho --algo bc_ppo.")
    ap.add_argument("--bc-log-std", type=float, default=-1.0,
                    help="log_std khi khoi tao PPO tu BC.")
    ap.add_argument("--residual-alpha", type=float, default=0.25,
                    help="Bien do residual quanh rule cho --algo residual_ppo.")
    ap.add_argument("--residual-log-std", type=float, default=-1.0,
                    help="log_std khi residual_ppo bat dau tu residual=0.")
    a = ap.parse_args()

    all_cfg = {}
    if not a.no_config and os.path.exists(a.config_file):
        with open(a.config_file, encoding="utf-8") as fh:
            all_cfg = json.load(fh)
    cfg = all_cfg.get(a.algo, {})
    if a.algo in ("bc_ppo", "residual_ppo") and not cfg:
        cfg = all_cfg.get("ppo", {})
    if cfg:
        print("dung cau hinh tune:", a.algo, cfg)

    b = Battery()
    if a.synthetic:
        from src import synthetic
        wx = synthetic.make_weather(days=200)
        df, _ = bd.build(synthetic.make_load(wx.index), wx, sigma=a.sigma)
    else:
        df = pd.read_csv(a.data, index_col=0, parse_dates=True)
    tr, va, te = bd.split_time(df)
    ref, _ = baselines.evaluate_all(te, b)
    base, orc = ref.loc["no_battery", "adj_cost"], ref.loc["lp_oracle", "adj_cost"]
    rows = []
    model_dir = "results/models"
    os.makedirs(model_dir, exist_ok=True)
    residual = a.algo == "residual_ppo"
    for seed in range(a.seeds):
        log_file = f"results/monitors/{a.algo}_seed{seed}.monitor.csv"
        env = make_env(tr, b, seed=seed, log_file=log_file,
                       residual=residual, residual_alpha=a.residual_alpha)
        if a.algo in ("ppo", "bc_ppo", "residual_ppo"):
            model = PPO("MlpPolicy", env, seed=seed, n_steps=2048, batch_size=256, n_epochs=10,
                        gamma=0.99, gae_lambda=0.95, verbose=0,
                        clip_range=cfg.get("clip_range", 0.2),
                        ent_coef=cfg.get("ent_coef", 0.0))
            if a.algo == "bc_ppo":
                if not os.path.exists(a.bc_path):
                    raise FileNotFoundError(
                        f"Khong thay BC checkpoint {a.bc_path}; chay scripts/behavior_clone.py truoc."
                    )
                from scripts.behavior_clone import load_bc_into_ppo
                load_bc_into_ppo(model, a.bc_path, log_std=a.bc_log_std)
            elif a.algo == "residual_ppo":
                import torch
                with torch.no_grad():
                    model.policy.action_net.weight.zero_()
                    model.policy.action_net.bias.zero_()
                    model.policy.log_std.data.fill_(a.residual_log_std)
        elif a.algo == "sac":
            model = SAC("MlpPolicy", env, seed=seed, buffer_size=200_000,
                        batch_size=256, gamma=0.99, gradient_steps=1, verbose=0,
                        learning_rate=cfg.get("learning_rate", 3e-4),
                        train_freq=cfg.get("train_freq", 4))
        else:
            from src.custom_ppo import CustomPPO
            model = CustomPPO(env, seed=seed, n_steps=2048, batch_size=256, n_epochs=10,
                              gamma=0.99, gae_lambda=0.95,
                              clip_range=cfg.get("clip_range", 0.2),
                              ent_coef=cfg.get("ent_coef", 0.0))
        model.learn(a.steps)
        m_val = eval_model(model, va, b, residual=residual, residual_alpha=a.residual_alpha)
        m_te = eval_model(model, te, b, residual=residual, residual_alpha=a.residual_alpha)
        m_te["saving_ratio_vs_LP"] = (base - m_te["adj_cost"]) / max(base - orc, 1e-9)
        m_te["val_adj_cost"] = m_val["adj_cost"]
        rows.append(m_te)
        ext = "pt" if a.algo == "custom_ppo" else "zip"
        model_path = os.path.join(model_dir, f"{a.algo}_seed{seed}.{ext}")
        model.save(model_path)
        record_provenance(a.algo, seed, a.steps, cfg, log_file, model_path)
        env.close()
        print(f"seed {seed}: test adj_cost={m_te['adj_cost']:.4g}  saving/LP={m_te['saving_ratio_vs_LP']:.3f}")

    res = pd.DataFrame(rows)
    res.to_csv(f"results/{a.algo}_metrics.csv")
    print("\nRL", a.algo.upper(), "(mean ± std):")
    print(pd.DataFrame({"mean": res.mean(), "std": res.std(ddof=1) if len(res) > 1 else 0}).round(4))
    print("\nChuẩn:")
    print(ref.round(3))
