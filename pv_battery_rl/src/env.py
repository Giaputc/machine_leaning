
from __future__ import annotations
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from src import battery as bat
from src.config import Battery


class BatteryPVEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, df, b: Battery | None = None, H=6, ep_len=168, v_term=None, seed=0):
        super().__init__()
        self.b = b or Battery()
        self.H, self.ep_len = H, ep_len
        self.n = len(df)
        self.load = df["load"].values.astype(float)
        self.pv = df["pv"].values.astype(float)
        self.load_hat = df["load_hat"].values.astype(float)
        self.pv_hat = df["pv_hat"].values.astype(float)
        self.price = df["price"].values.astype(float)
        self.sell = df["sell"].values.astype(float)
        self.hour = df.index.hour.values
        self.weekend = (df.index.dayofweek.values >= 5).astype(float)
        self.v_term = float(self.price.mean()) if v_term is None else v_term
        self.ls, self.ps = max(self.load.max(), 1.0), max(self.pv.max(), 1.0)
        self.prs = self.price.max()
        self.rscale = self.prs * self.b.P * self.b.dt
        d = 7 + 2 * H
        self.observation_space = spaces.Box(-5.0, 5.0, shape=(d,), dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
        self._rng = np.random.default_rng(seed)

    def _obs(self):
        t, b = self.t, self.b
        k = np.minimum(self.t + 1 + np.arange(self.H), self.n - 1)
        o = [(self.s - b.smin) / (b.smax - b.smin),
             np.sin(2 * np.pi * self.hour[t] / 24), np.cos(2 * np.pi * self.hour[t] / 24),
             self.weekend[t], self.price[t] / self.prs,
             self.load[t] / self.ls, self.pv[t] / self.ps]
        return np.concatenate([o, self.load_hat[k] / self.ls, self.pv_hat[k] / self.ps]).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        options = options or {}
        self.len = int(options.get("length", self.ep_len))
        self.len = min(self.len, self.n)
        if "start" in options:
            self.t0 = int(options["start"])
        else:
            self.t0 = int(self._rng.integers(0, self.n - self.len + 1))
        self.t = self.t0
        self.s = self.b.s0 if "s0" not in options else float(options["s0"])
        self.s_init = self.s
        return self._obs(), {}

    def step(self, action):
        b, t = self.b, self.t
        p, s2 = bat.step(self.s, float(np.asarray(action).reshape(-1)[0]) * b.P, b)
        cost, imp, exp = bat.step_cost(p, self.load[t], self.pv[t], self.price[t], self.sell[t], b)
        reward = -(cost - self.v_term * (s2 - self.s)) / self.rscale
        self.s = s2
        self.t += 1
        truncated = self.t >= self.t0 + self.len or self.t >= self.n
        if self.t >= self.n:
            self.t = self.n - 1
        return self._obs(), float(reward), False, bool(truncated), dict(p=p, cost=cost, imp=imp, exp=exp, s=self.s)


def rollout(env: BatteryPVEnv, act_fn, start=0, length=None):
    length = length or (env.n - start)
    obs, _ = env.reset(options={"start": start, "length": length})
    ps, done = [], False
    while not done:
        obs, r, term, trunc, info = env.step(act_fn(obs))
        ps.append(info["p"])
        done = term or trunc
    return np.array(ps), env.s
