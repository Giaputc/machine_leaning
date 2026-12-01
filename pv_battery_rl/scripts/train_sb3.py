
import argparse
import json
import os
import sys
import types
import warnings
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

warnings.filterwarnings("ignore", message="TARIFF")

def make_env(df, b, ep_len=168, seed=0, log_file=None):
    env = BatteryPVEnv(df, b, ep_len=ep_len, seed=seed)
    if log_file is not None:
        os.makedirs(os.path.dirname(log_file) or ".", exist_ok=True)
        env = Monitor(env, filename=log_file)
    return env

def eval_model(model, df, b):
    env = BatteryPVEnv(df, b, ep_len=len(df))
    act = lambda o: model.predict(o, deterministic=True)[0]
    p, sf = rollout(env, act, start=0, length=len(df))
    return baselines.metrics(df, p, sf, b, baselines.v_term_of(df))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=["ppo", "sac", "custom_ppo"], default="ppo")
    ap.add_argument("--steps", type=int, default=200_000)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--data", default="data/processed/hourly.csv")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--sigma", type=float, default=0.15)
    ap.add_argument("--config-file", default="results/best_configs.json",
                    help="Cấu hình tốt nhất từ tune_val.py (nếu tồn tại).")
    ap.add_argument("--no-config", action="store_true", help="Bỏ qua file cấu hình.")
    a = ap.parse_args()

    cfg = {}
    if not a.no_config and os.path.exists(a.config_file):
        with open(a.config_file, encoding="utf-8") as fh:
            cfg = json.load(fh).get(a.algo, {})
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
    for seed in range(a.seeds):
        log_file = f"results/monitors/{a.algo}_seed{seed}.monitor.csv"
        env = make_env(tr, b, seed=seed, log_file=log_file)
        if a.algo == "ppo":
            model = PPO("MlpPolicy", env, seed=seed, n_steps=2048, batch_size=256, n_epochs=10,
                        gamma=0.99, gae_lambda=0.95, verbose=0,
                        clip_range=cfg.get("clip_range", 0.2),
                        ent_coef=cfg.get("ent_coef", 0.0))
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
        m_val = eval_model(model, va, b)
        m_te = eval_model(model, te, b)
        m_te["saving_ratio_vs_LP"] = (base - m_te["adj_cost"]) / max(base - orc, 1e-9)
        m_te["val_adj_cost"] = m_val["adj_cost"]
        rows.append(m_te)
        ext = "pt" if a.algo == "custom_ppo" else "zip"
        model.save(os.path.join(model_dir, f"{a.algo}_seed{seed}.{ext}"))
        env.close()
        print(f"seed {seed}: test adj_cost={m_te['adj_cost']:.4g}  saving/LP={m_te['saving_ratio_vs_LP']:.3f}")

    res = pd.DataFrame(rows)
    res.to_csv(f"results/{a.algo}_metrics.csv")
    print("\nRL", a.algo.upper(), "(mean ± std):")
    print(pd.DataFrame({"mean": res.mean(), "std": res.std(ddof=1) if len(res) > 1 else 0}).round(4))
    print("\nChuẩn:")
    print(ref.round(3))
