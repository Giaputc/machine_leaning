"""PPO tự cài đặt cho không gian hành động liên tục (Đề tài 15, phần A).

- Chính sách Gauss: pi(a|s) = N(mu_theta(s), diag(exp(2 log_sigma))).
- Lợi thế tổng quát GAE(gamma, lambda); bootstrap ở bước cuối của rollout.
  Lưu ý: truncation xảy ra giữa buffer hiện dùng xấp xỉ (xem docs/MODEL_CARD.md).
- Mục tiêu cắt L_CLIP, chuẩn hóa lợi thế theo lô, mất mát hàm giá trị
  (chuẩn hóa giá trị bằng thống kê chạy), entropy.

Lưu ý quan trọng: log-prob được tính từ **action đã clip**, khớp với action
thực sự đưa vào môi trường và với log-prob ở bước cập nhật.
"""

from __future__ import annotations

import os
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal


def _mlp(in_dim: int, out_dim: int, hidden=(64, 64)) -> nn.Module:
    layers, d = [], in_dim
    for h in hidden:
        layers += [nn.Linear(d, h), nn.Tanh()]
        d = h
    layers.append(nn.Linear(d, out_dim))
    return nn.Sequential(*layers)


def _ortho_init(net: nn.Module, output_layers):
    for m in net.modules():
        if isinstance(m, nn.Linear):
            gain = 1.0 if m in output_layers else np.sqrt(2.0)
            nn.init.orthogonal_(m.weight, gain=gain)
            nn.init.zeros_(m.bias)


class GaussianActorCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, log_std_init=-0.5):
        super().__init__()
        self.actor_mean = _mlp(obs_dim, act_dim)
        self.log_std = nn.Parameter(torch.full((act_dim,), log_std_init))
        self.critic = _mlp(obs_dim, 1)
        nn.init.constant_(self.log_std, log_std_init)
        _ortho_init(self, {self.actor_mean[-1], self.critic[-1]})

    def dist(self, obs: torch.Tensor) -> Normal:
        return Normal(self.actor_mean(obs), self.log_std.exp().clamp(min=1e-4))


class CustomPPO:
    def __init__(self, env, seed=0, gamma=0.99, gae_lambda=0.95, clip_range=0.2,
                 ent_coef=0.0, vf_coef=0.5, lr=3e-4, max_grad_norm=0.5,
                 n_steps=2048, batch_size=256, n_epochs=10, device="cpu"):
        self.env = env
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.gamma, self.gae_lambda, self.clip_range = gamma, gae_lambda, clip_range
        self.ent_coef, self.vf_coef = ent_coef, vf_coef
        self.max_grad_norm, self.n_steps = max_grad_norm, n_steps
        self.batch_size, self.n_epochs = batch_size, n_epochs
        self.device = torch.device(device)
        obs_dim = int(np.prod(env.observation_space.shape))
        act_dim = int(np.prod(env.action_space.shape))
        self.net = GaussianActorCritic(obs_dim, act_dim).to(self.device)
        self.optim = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.act_limit = float(env.action_space.high[0])
        self.num_timesteps = 0
        # Thống kê chạy của return để chuẩn hóa mục tiêu critic.
        self.ret_mean, self.ret_std, self.ret_count = 0.0, 1.0, 0

    # ------------------------------------------------------------------

    def _obs_t(self, obs):
        return torch.as_tensor(np.asarray(obs, dtype=np.float32), device=self.device)

    def _value(self, obs_t: torch.Tensor) -> torch.Tensor:
        """Giá trị ở thước đo reward thật (critic được huấn luyện ở thước chuẩn hóa)."""
        return self.net.critic(obs_t).squeeze(-1) * self.ret_std + self.ret_mean

    def raw_actions(self, obs):
        """Action thô (trước clip) để chẩn đoán tỷ lệ bị clip."""
        with torch.no_grad():
            return self.net.actor_mean(self._obs_t(obs).unsqueeze(0)).squeeze(0).cpu().numpy()

    def predict(self, obs, deterministic=False):
        with torch.no_grad():
            d = self.net.dist(self._obs_t(obs).unsqueeze(0))
            mean = d.mean.squeeze(0)
            a = mean if deterministic else d.sample().squeeze(0)
            a = a.clamp(-self.act_limit, self.act_limit)
        return a.cpu().numpy(), None

    def _collect(self, obs):
        n = self.n_steps
        ob = np.zeros((n,) + self.env.observation_space.shape, dtype=np.float32)
        ac = np.zeros((n,) + self.env.action_space.shape, dtype=np.float32)
        lp = np.zeros(n, dtype=np.float32)
        rew = np.zeros(n, dtype=np.float32)
        done = np.zeros(n, dtype=np.float32)
        val = np.zeros(n, dtype=np.float32)
        for t in range(n):
            ot = self._obs_t(obs).unsqueeze(0)
            with torch.no_grad():
                d = self.net.dist(ot)
                a = d.sample().squeeze(0)
                a_clip = a.clamp(-self.act_limit, self.act_limit)
                logp = d.log_prob(a_clip).sum(-1)  # <-- khớp action thực thi
                v = self._value(ot)
            ob[t], ac[t], lp[t], val[t] = obs, a_clip.cpu().numpy(), logp.item(), v.item()
            obs, r, term, trunc, _ = self.env.step(a_clip.cpu().numpy())
            rew[t], done[t] = r, float(term)  # truncation được bootstrap, không đánh dấu terminal
            if term or trunc:
                # TODO: nếu trunc giữa buffer, cần lưu V(s_T) trước reset để cắt GAE
                # đúng tại biên episode; hiện tại chỉ dùng last_v ở cuối rollout.
                obs, _ = self.env.reset()
        with torch.no_grad():
            last_v = float(self._value(self._obs_t(obs).unsqueeze(0)).item())
        return ob, ac, lp, rew, done, val, last_v, obs

    def _gae(self, rew, done, val, last_v):
        n = len(rew)
        adv = np.zeros(n, dtype=np.float32)
        gae = 0.0
        for t in reversed(range(n)):
            next_v = val[t + 1] if t + 1 < n else last_v
            nonterminal = 1.0 - done[t]
            delta = rew[t] + self.gamma * next_v * nonterminal - val[t]
            gae = delta + self.gamma * self.gae_lambda * nonterminal * gae
            adv[t] = gae
        return adv, adv + val

    def _update_value_stats(self, ret):
        m, s = float(np.mean(ret)), float(np.std(ret)) + 1e-8
        if self.ret_count == 0:
            self.ret_mean, self.ret_std = m, s
        else:
            w = min(self.ret_count, 1000) / (self.ret_count + 1000.0)
            self.ret_mean = w * self.ret_mean + (1 - w) * m
            self.ret_std = w * self.ret_std + (1 - w) * s
        self.ret_count += len(ret)

    def learn(self, total_timesteps: int, callback=None):
        obs, _ = self.env.reset()
        while self.num_timesteps < total_timesteps:
            ob, ac, lp, rew, done, val, last_v, obs = self._collect(obs)
            adv, ret = self._gae(rew, done, val, last_v)
            self._update_value_stats(ret)
            self.num_timesteps += self.n_steps
            ret_norm = (ret - self.ret_mean) / self.ret_std
            for _ in range(self.n_epochs):
                idx = np.random.permutation(self.n_steps)
                for start in range(0, self.n_steps, self.batch_size):
                    b = idx[start:start + self.batch_size]
                    ob_t = torch.as_tensor(ob[b], device=self.device)
                    ac_t = torch.as_tensor(ac[b], device=self.device)
                    old_lp = torch.as_tensor(lp[b], device=self.device)
                    adv_t = torch.as_tensor(adv[b], device=self.device)
                    ret_t = torch.as_tensor(ret_norm[b], device=self.device)
                    adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)
                    d = self.net.dist(ob_t)
                    new_lp = d.log_prob(ac_t).sum(-1)
                    ratio = (new_lp - old_lp).exp()
                    surr = torch.min(ratio * adv_t,
                                     ratio.clamp(1 - self.clip_range, 1 + self.clip_range) * adv_t)
                    v_pred = self.net.critic(ob_t).squeeze(-1)
                    loss = (-surr.mean() + self.vf_coef * (v_pred - ret_t).pow(2).mean()
                            - self.ent_coef * d.entropy().sum(-1).mean())
                    self.optim.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.net.parameters(), self.max_grad_norm)
                    self.optim.step()
            if callback is not None:
                callback(self.num_timesteps)
        return self

    # ------------------------------------------------------------------

    def save(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save(dict(net=self.net.state_dict(), gamma=self.gamma,
                        gae_lambda=self.gae_lambda, clip_range=self.clip_range,
                        ret_mean=self.ret_mean, ret_std=self.ret_std,
                        ret_count=self.ret_count), path)

    def load(self, path: str):
        ck = torch.load(path, map_location=self.device, weights_only=False)
        self.net.load_state_dict(ck["net"])
        self.ret_mean = ck.get("ret_mean", 0.0)
        self.ret_std = ck.get("ret_std", 1.0)
        self.ret_count = ck.get("ret_count", 0)
        return self
