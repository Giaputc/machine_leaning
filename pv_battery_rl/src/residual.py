from __future__ import annotations

import gymnasium as gym
import numpy as np

from src.env import BatteryPVEnv


def rule_thresholds(price) -> tuple[float, float]:
    """Nguong lo/hi giong het src.baselines.run_rule."""
    pr = np.asarray(price, dtype=float)
    pmin, pmax, pmed = pr.min(), pr.max(), np.median(pr)
    return 0.5 * (pmin + pmed), 0.5 * (pmed + pmax)


def rule_action(env: BatteryPVEnv, lo: float | None = None, hi: float | None = None) -> float:
    """Hanh dong chuan hoa [-1, 1] cua rule tai trang thai hien tai."""
    if lo is None or hi is None:
        lo, hi = rule_thresholds(env.price)
    t = env.t
    net = float(env.load[t] - env.pv[t])
    price = float(env.price[t])
    if net < 0:
        cmd = -net
    elif price >= hi:
        cmd = -min(net, env.b.P)
    elif price <= lo:
        cmd = env.b.P
    else:
        cmd = 0.0
    return float(np.clip(cmd / env.b.P, -1.0, 1.0))


class RuleResidualEnv(gym.Wrapper):
    """env ma action cua policy la phan hieu chinh quanh rule.

    a_env = clip(a_rule + alpha * a_policy, -1, 1)

    Voi a_policy = 0, env trung khit voi baseline rule.
    """

    def __init__(self, env: BatteryPVEnv, alpha: float = 0.25):
        super().__init__(env)
        self.alpha = float(alpha)
        self.lo, self.hi = rule_thresholds(env.price)

    def __getattr__(self, name):
        # gym.Wrapper khong tu dong forward cac thuoc tinh nhu .s, .t, .n.
        return getattr(self.env, name)

    def rule_action(self) -> float:
        return rule_action(self.env, self.lo, self.hi)

    def step(self, action):
        a_rule = self.rule_action()
        a_res = float(np.asarray(action).reshape(-1)[0])
        a_env = float(np.clip(a_rule + self.alpha * a_res, -1.0, 1.0))
        obs, reward, terminated, truncated, info = self.env.step(
            np.array([a_env], dtype=np.float32)
        )
        info = dict(info)
        info.update(a_rule=a_rule, a_res=a_res, a_env=a_env)
        return obs, reward, terminated, truncated, info
