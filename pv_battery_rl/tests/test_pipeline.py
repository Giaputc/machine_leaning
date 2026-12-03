
import os
import sys
import warnings
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import synthetic, baselines, battery as bat, lp, tariff
from src.custom_ppo import CustomPPO
from scripts import build_dataset as bd
from src.config import Battery
from src.env import BatteryPVEnv, rollout
from src.residual import RuleResidualEnv

warnings.filterwarnings("ignore", message="TARIFF")


def check_tariff():
    stamps = pd.to_datetime([
        "2018-07-01 00:00:00",  # CN, thap diem (QD 4495)
        "2018-07-02 09:00:00",  # Thu 2, nua cao diem
        "2018-07-02 10:00:00",  # Thu 2, cao diem
        "2018-07-02 12:00:00",  # Thu 2, binh thuong
        "2019-03-19 10:00:00",  # QD 4495 con hieu luc
        "2019-03-20 10:00:00",  # QD 648 co hieu luc
        "2019-03-20 00:00:00",  # thap diem QD 648
    ])
    got = tariff.hourly_price(stamps)
    want = np.array([1256.0, 3088.5, 3923.0, 2254.0, 3923.0, 4251.0, 1361.0])
    assert np.allclose(got, want), (got, want)
    print("OK 0: bien gia QD 4495 -> QD 648 tu 20/03/2019")


def check_custom_ppo_logprob():
    import torch
    wx = synthetic.make_weather(days=30)
    df, _ = bd.build(synthetic.make_load(wx.index), wx)
    env = BatteryPVEnv(df, Battery(), ep_len=168)
    model = CustomPPO(env, seed=0, n_steps=16, batch_size=8, n_epochs=1)
    obs, _ = env.reset()
    ob, ac, lp, _, _, _, _, _ = model._collect(obs)
    d = model.net.dist(torch.as_tensor(ob, device=model.device))
    lp2 = d.log_prob(torch.as_tensor(ac, device=model.device)).sum(-1).detach().cpu().numpy()
    assert np.allclose(lp, lp2, atol=1e-5), (lp[:3], lp2[:3])
    print("OK 6: custom PPO log-prob tính từ action đã clip (ratio bắt đầu = 1)")


def check_gae_truncation():
    class Dummy:
        gamma = 1.0
        gae_lambda = 1.0
    rew = np.array([1.0, 1.0])
    val = np.array([0.0, 0.0])
    adv_t, _ = CustomPPO._gae(Dummy(), rew, np.array([0.0, 0.0]), val, 5.0)
    adv_d, _ = CustomPPO._gae(Dummy(), rew, np.array([0.0, 1.0]), val, 5.0)
    assert np.allclose(adv_t, [7.0, 6.0]), adv_t   # truncation: bootstrap last_v=5
    assert np.allclose(adv_d, [2.0, 1.0]), adv_d   # terminal: không bootstrap
    print("OK 7: GAE bootstrap ở bước cuối, dừng tại terminal "
          "(chưa phủ truncation giữa buffer)")


def check_data_continuity():
    h = pd.read_csv("data/processed/hourly.csv", index_col=0, parse_dates=True)
    assert h.index.is_monotonic_increasing and not h.index.duplicated().any()
    assert np.isfinite(h[["load", "pv", "pv_hat", "load_hat", "price"]].to_numpy()).all()
    ld = pd.read_csv("data/processed/load_hourly.csv", index_col=0, parse_dates=True)["load_kw"]
    full = ld.reindex(pd.date_range(ld.index.min(), ld.index.max(), freq="1h"))
    lh = full.shift(168).fillna(full.shift(24)).fillna(full.mean())
    assert np.allclose(h["load_hat"].to_numpy(), lh.reindex(h.index).to_numpy(), atol=1e-8)
    print("OK 8: index đơn điệu/không trùng, load_hat không look-ahead "
          "(chuỗi có khoảng trống >1h)")


def check_rule_residual_zero(te, b):
    env = RuleResidualEnv(BatteryPVEnv(te, b, ep_len=len(te)), alpha=0.25)
    p, sf = rollout(env, lambda o: np.zeros(1, dtype=np.float32), start=0, length=len(te))
    p_rule, sf_rule = baselines.run_rule(te, b)
    assert np.allclose(p, p_rule), np.max(np.abs(p - p_rule))
    assert abs(sf - sf_rule) < 1e-9, (sf, sf_rule)
    print("OK 9: residual=0 trung khit rule")


def main():
    check_tariff()
    b = Battery()
    wx = synthetic.make_weather(days=120)
    df, _ = bd.build(synthetic.make_load(wx.index), wx)
    te = df.iloc[-720:]
    v = baselines.v_term_of(te)
    env = BatteryPVEnv(te, b, ep_len=168)
    rng = np.random.default_rng(0)
    obs, _ = env.reset(seed=0)
    for _ in range(500):
        obs, r, term, trunc, info = env.step(rng.uniform(-1, 1, size=1))
        assert b.smin - 1e-9 <= info["s"] <= b.smax + 1e-9
        assert abs(info["p"]) <= b.P + 1e-9
        assert obs.shape == env.observation_space.shape and np.isfinite(obs).all()
        if trunc:
            obs, _ = env.reset()
    print("OK 1: ràng buộc SoC/công suất")

    out, runs = baselines.evaluate_all(te, b)
    lp_cost = out.loc["lp_oracle", "adj_cost"]
    assert (out["adj_cost"] >= lp_cost - 1e-3).all(), out["adj_cost"]
    print("OK 2: LP <= mọi phương pháp")

    p_lp, _ = runs["lp_oracle"]
    it = iter(p_lp)
    env2 = BatteryPVEnv(te, b, ep_len=len(te), v_term=v)
    ps, sf = rollout(env2, lambda o: np.array([next(it) / b.P]))
    m = baselines.metrics(te, ps, sf, b, v)
    assert abs(m["adj_cost"] - lp_cost) / lp_cost < 1e-6, (m["adj_cost"], lp_cost)
    print("OK 3: env == LP về chi phí")

    env3 = BatteryPVEnv(te, b, ep_len=len(te), v_term=v)
    it = iter(p_lp)
    obs, _ = env3.reset(options={"start": 0, "length": len(te)})
    tot, done = 0.0, False
    while not done:
        obs, r, _, done, _ = env3.step(np.array([next(it) / b.P])); tot += r
    assert abs(-tot * env3.rscale - lp_cost) / lp_cost < 1e-6
    print("OK 4: tổng thưởng = -chi phí hiệu chỉnh")

    try:
        from gymnasium.utils.env_checker import check_env
        check_env(env, skip_render_check=True)
        print("OK 5: gymnasium check_env")
    except Exception as e:
        print("check_env:", e)
    check_custom_ppo_logprob()
    check_gae_truncation()
    check_data_continuity()
    check_rule_residual_zero(te, b)


if __name__ == "__main__":
    main()
