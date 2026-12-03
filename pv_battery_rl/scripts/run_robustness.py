"""Thí nghiệm độ bền cho Đề tài 15, phần D.5.

- Sai số dự báo PV: giữ chính sách cố định, đổi sigma khi dựng pv_hat.
- Sai số dự báo phụ tải: giữ chính sách cố định, thêm nhiễu log-normal vào
  `load_hat` với sigma riêng (pv_hat giữ ở mức mặc định 0.15).
- Biểu giá thay đổi: đánh giá zero-shot với biểu giá hiện hành (QĐ 2892/QĐ-BCT,
  hiệu lực 01/11/2026) và khung giờ QĐ 963/QĐ-BCT (hiệu lực 22/04/2026).

Kết quả:
  results/robustness.csv          - từng seed, kèm saving_ratio_vs_LP
  results/robustness_weekly.csv   - từng seed × tuần (168 giờ)
  results/robustness_summary.csv  - mean/std/median + bootstrap CI (seed & tuần)
  results/robustness_summary.txt  - bản dễ đọc của summary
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
from src import baselines, battery as bat
from src.config import Battery
from src.env import BatteryPVEnv
from src.residual import RuleResidualEnv

# Kinh doanh khac, trung ap > 1 kV, chua VAT (QĐ 2892/QĐ-BCT, 01/11/2026)
CURRENT_PRICE = dict(normal=2829.0, offpeak=1577.0, peak=4924.0)
WEEK = 168


def _tier_963(dow: int, minute: int) -> str:
    h = minute / 60.0
    if h < 6:
        return "offpeak"
    if dow < 6 and 17.5 <= h < 22.5:
        return "peak"
    return "normal"


def current_hourly_price(index: pd.DatetimeIndex) -> np.ndarray:
    idx = pd.DatetimeIndex(index)
    tab = np.array([[np.mean([CURRENT_PRICE[_tier_963(d, h * 60 + m)] for m in range(60)])
                     for h in range(24)] for d in range(7)])
    return tab[idx.day_of_week.to_numpy(), idx.hour.to_numpy()]


def noisy_load_forecast(te: pd.DataFrame, sigma: float, seed: int) -> pd.DataFrame:
    out = te.copy()
    if sigma == 0:
        return out
    rng = np.random.default_rng(seed)
    eps = rng.normal(0.0, sigma, len(out)) - 0.5 * sigma ** 2
    out["load_hat"] = np.clip(out["load_hat"].to_numpy() * np.exp(eps), 0.0, None)
    return out


def load_model(algo: str, seed: int, df, b):
    path = f"results/models/{algo}_seed{seed}.{'pt' if algo == 'custom_ppo' else 'zip'}"
    if not os.path.exists(path):
        return None, path
    if algo == "custom_ppo":
        from src.custom_ppo import CustomPPO
        model = CustomPPO(BatteryPVEnv(df, b), seed=seed).load(path)
    else:
        from stable_baselines3 import PPO, SAC
        model = SAC.load(path) if algo == "sac" else PPO.load(path)
    return model, path


def rollout_detailed(model, te, b: Battery, residual: bool = False,
                     residual_alpha: float = 0.25):
    """Trả về p, SoC trước/sau mỗi bước để tách chi phí theo từng tuần."""
    env = BatteryPVEnv(te, b, ep_len=len(te))
    if residual:
        env = RuleResidualEnv(env, alpha=residual_alpha)
    obs, _ = env.reset(options={"start": 0, "length": len(te)})
    ps, s_before, s_after = [], [], []
    done = False
    while not done:
        s_before.append(env.s)
        a = model.predict(obs, deterministic=True)[0]
        obs, _, term, trunc, info = env.step(a)
        ps.append(info["p"])
        s_after.append(info["s"])
        done = bool(term or trunc)
    return np.asarray(ps), np.asarray(s_before), np.asarray(s_after)


def soc_traj(p, b: Battery):
    s = [b.s0]
    for pi in p:
        _, s2 = bat.step(s[-1], pi, b)
        s.append(s2)
    return np.asarray(s[:-1]), np.asarray(s[1:])


def weekly_metrics(te, p, s_before, s_after, b: Battery, v: float):
    """adj_cost trên từng khối 168 giờ, dùng đầu/cuối SoC của chính khối đó."""
    load = te["load"].to_numpy()
    pv = te["pv"].to_numpy()
    sell = te["sell"].to_numpy()
    out = []
    for st in range(0, len(te), WEEK):
        en = min(st + WEEK, len(te))
        net = load[st:en] - pv[st:en] + p[st:en]
        imp, exp = np.maximum(net, 0), np.maximum(-net, 0)
        energy = (te["price"].to_numpy()[st:en] * imp - sell[st:en] * exp).sum() * b.dt
        deg = b.kappa * np.abs(p[st:en]).sum() * b.dt
        adj = energy + deg - v * (s_after[en - 1] - s_before[st])
        out.append(dict(week=st // WEEK + 1, hours=en - st,
                        adj_cost=adj, energy_cost=energy, deg_cost=deg,
                        terminal_adj=-v * (s_after[en - 1] - s_before[st]),
                        delta_soc=s_after[en - 1] - s_before[st],
                        cycles=np.abs(p[st:en]).sum() * b.dt / (2 * b.E)))
    return pd.DataFrame(out)


def evaluate_model(model, te, b: Battery, week_ref=None, residual: bool = False,
                   residual_alpha: float = 0.25):
    p, sb, sa = rollout_detailed(model, te, b, residual=residual,
                                 residual_alpha=residual_alpha)
    m = baselines.metrics(te, p, sa[-1], b, baselines.v_term_of(te))
    wk = weekly_metrics(te, p, sb, sa, b, baselines.v_term_of(te))
    if week_ref is not None:
        base_w = week_ref["no_battery"]["adj_cost"].to_numpy()
        orc_w = week_ref["lp_oracle"]["adj_cost"].to_numpy()
        wk["saving_ratio_vs_LP"] = (base_w - wk["adj_cost"]) / np.maximum(base_w - orc_w, 1e-9)
    return m, wk


def boot_ci(x, n=2000, seed=0):
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return float(x[0]), float(x[0])
    rng = np.random.default_rng(seed)
    means = np.array([np.mean(x[rng.integers(0, len(x), len(x))]) for _ in range(n)])
    return tuple(np.percentile(means, [2.5, 97.5]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/hourly.csv")
    ap.add_argument("--algs", default="ppo,sac,custom_ppo,residual_ppo,bc_ppo")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--sigmas", default="0,0.1,0.15,0.2,0.3")
    ap.add_argument("--load-sigmas", default="0,0.05,0.1,0.2")
    ap.add_argument("--tariff-change", action="store_true")
    ap.add_argument("--residual-alpha", type=float, default=0.25)
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()

    b = Battery()
    base_df = pd.read_csv(a.data, index_col=0, parse_dates=True)
    _, _, te0 = bd.split_time(base_df)
    load = pd.read_csv("data/processed/load_hourly.csv", index_col=0,
                       parse_dates=True)["load_kw"]
    wx = pd.read_csv("data/processed/weather.csv", index_col=0, parse_dates=True)

    scenarios = []
    for sigma in [float(s) for s in a.sigmas.split(",")]:
        df, _ = bd.build(load, wx, sigma=sigma)
        _, _, te_s = bd.split_time(df)
        scenarios.append((f"sigma={sigma:g}", te_s))
    for sigma in [float(s) for s in a.load_sigmas.split(",") if float(s) > 0]:
        scenarios.append((f"load_sigma={sigma:g}", noisy_load_forecast(te0, sigma, seed=0)))
    if a.tariff_change:
        te_t = te0.copy()
        te_t["price"] = current_hourly_price(te_t.index)
        scenarios.append(("tariff_2026_zero_shot", te_t))

    rows, week_rows = [], []
    for name, te_s in scenarios:
        v = baselines.v_term_of(te_s)
        ref, runs = baselines.evaluate_all(te_s, b)
        base_cost = ref.loc["no_battery", "adj_cost"]
        orc = ref.loc["lp_oracle", "adj_cost"]
        week_ref = {}
        for ref_name in ("no_battery", "lp_oracle"):
            p, _ = runs[ref_name]
            sb, sa = soc_traj(p, b)
            week_ref[ref_name] = weekly_metrics(te_s, p, sb, sa, b, v)
        for ref_name in ("no_battery", "rule", "mpc_forecast", "lp_oracle"):
            r = ref.loc[ref_name].to_dict()
            r.update(scenario=name, algo=ref_name, seed=-1,
                     saving_ratio_vs_LP=(base_cost - r["adj_cost"]) / max(base_cost - orc, 1e-9))
            rows.append(r)
            p, _ = runs[ref_name]
            sb, sa = soc_traj(p, b)
            wk = weekly_metrics(te_s, p, sb, sa, b, v)
            bw = week_ref["no_battery"]["adj_cost"].to_numpy()
            ow = week_ref["lp_oracle"]["adj_cost"].to_numpy()
            wk["saving_ratio_vs_LP"] = (bw - wk["adj_cost"]) / np.maximum(bw - ow, 1e-9)
            for k, val in wk.iterrows():
                week_rows.append(dict(scenario=name, algo=ref_name, seed=-1, **val.to_dict()))

        for algo in [x.strip() for x in a.algs.split(",") if x.strip()]:
            for seed in range(a.seeds):
                model, path = load_model(algo, seed, te_s, b)
                if model is None:
                    print("bo qua (chua co model):", path)
                    continue
                r, wk = evaluate_model(
                    model, te_s, b, week_ref,
                    residual=(algo == "residual_ppo"),
                    residual_alpha=a.residual_alpha,
                )
                r.update(scenario=name, algo=algo, seed=seed,
                         saving_ratio_vs_LP=(base_cost - r["adj_cost"]) / max(base_cost - orc, 1e-9))
                rows.append(r)
                for k, val in wk.iterrows():
                    week_rows.append(dict(scenario=name, algo=algo, seed=seed, **val.to_dict()))
                print(f"{name:22s} {algo:11s} seed {seed}: adj={r['adj_cost']:.4g}")

    out = pd.DataFrame(rows)
    cols = ["scenario", "algo", "seed", "adj_cost", "saving_ratio_vs_LP",
            "self_consumption", "cycles", "energy_cost", "deg_cost"]
    os.makedirs("results", exist_ok=True)
    out.to_csv("results/robustness.csv", index=False, columns=cols)
    pd.DataFrame(week_rows).to_csv("results/robustness_weekly.csv", index=False)

    wk = pd.DataFrame(week_rows)
    summary = []
    group = out[out["seed"] >= 0].groupby(["scenario", "algo"])
    for (scen, algo), g in group:
        w = wk[(wk["scenario"] == scen) & (wk["algo"] == algo) & (wk["seed"] >= 0)]
        wk_seed_mean = w.groupby("week")["adj_cost"].mean().to_numpy()
        n_weeks = len(wk_seed_mean)
        lo, hi = boot_ci(g["adj_cost"].to_numpy(), a.boot)
        wlo, whi = boot_ci(wk_seed_mean, a.boot)
        slo, shi = boot_ci(g["saving_ratio_vs_LP"].to_numpy(), a.boot)
        summary.append(dict(
            scenario=scen, algo=algo, n_seeds=len(g),
            mean=g["adj_cost"].mean(), std=g["adj_cost"].std(ddof=1),
            median=g["adj_cost"].median(), ci_low=lo, ci_high=hi,
            weekly_ci_low=wlo * n_weeks, weekly_ci_high=whi * n_weeks,
            saving_mean=g["saving_ratio_vs_LP"].mean(),
            saving_median=g["saving_ratio_vs_LP"].median(),
            saving_ci_low=slo, saving_ci_high=shi))
    summ = pd.DataFrame(summary).round(4)
    summ.to_csv("results/robustness_summary.csv", index=False)
    with open("results/robustness_summary.txt", "w", encoding="utf-8") as fh:
        fh.write(summ.to_string(index=False))
    print("\n", summ.to_string(index=False))


if __name__ == "__main__":
    main()
