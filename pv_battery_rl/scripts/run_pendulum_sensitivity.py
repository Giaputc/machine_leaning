"""Khảo sát độ nhạy của PPO theo hệ số clip epsilon trên Pendulum-v1.

Bài tập 4 (Phần C): 5 hạt giống x 3 mức epsilon = {0.1, 0.2, 0.3},
ngân sách 100.000 bước mỗi lần chạy, đánh giá bằng return trung bình của
20 episode cuối (chính sách tất định).

Kết quả:
  results/pendulum_sensitivity.csv          # từng seed
  results/pendulum_sensitivity_summary.csv  # trung bình, độ lệch chuẩn, CI 95%

Chạy (từ thư mục gốc):
  python scripts/run_pendulum_sensitivity.py --workers 3
"""
from __future__ import annotations

import argparse
import math
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

EPSILONS = (0.1, 0.2, 0.3)
SEEDS = (0, 1, 2, 3, 4)
T_975_4 = 2.776  # phân phối t, bậc tự do 4


def evaluate(model, n_episodes: int = 20) -> np.ndarray:
    import gymnasium as gym

    env = gym.make("Pendulum-v1")
    returns = []
    for i in range(n_episodes):
        obs, _ = env.reset(seed=10_000 + i)
        done = False
        total = 0.0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            total += float(reward)
            done = terminated or truncated
        returns.append(total)
    env.close()
    return np.asarray(returns, dtype=float)


def run_one(job: tuple[float, int, int]) -> dict:
    epsilon, seed, steps = job
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv
    import gymnasium as gym

    torch.set_num_threads(1)
    np.random.seed(seed)

    def make_env():
        return gym.make("Pendulum-v1")

    env = DummyVecEnv([make_env])
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=epsilon,
        seed=seed,
        verbose=0,
        device="cpu",
    )
    model.learn(total_timesteps=steps, progress_bar=False)
    returns = evaluate(model, n_episodes=20)
    env.close()
    return {
        "epsilon": epsilon,
        "seed": seed,
        "steps": steps,
        "eval_episodes": int(returns.size),
        "mean_return": float(returns.mean()),
        "std_return": float(returns.std(ddof=1)),
        "min_return": float(returns.min()),
        "max_return": float(returns.max()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=100_000)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", default="results/pendulum_sensitivity.csv")
    ap.add_argument("--summary-out", default="results/pendulum_sensitivity_summary.csv")
    args = ap.parse_args()

    jobs = [(eps, seed, args.steps) for eps in EPSILONS for seed in SEEDS]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_one, job): job for job in jobs}
        for fut in as_completed(futures):
            row = fut.result()
            rows.append(row)
            print(
                f"epsilon={row['epsilon']:.1f} seed={row['seed']} "
                f"return={row['mean_return']:.2f}",
                flush=True,
            )

    df = pd.DataFrame(rows).sort_values(["epsilon", "seed"]).reset_index(drop=True)
    df.to_csv(args.out, index=False)

    summary = []
    for eps, grp in df.groupby("epsilon", sort=True):
        r = grp["mean_return"].to_numpy()
        n = r.size
        mean = float(r.mean())
        std = float(r.std(ddof=1))
        half = T_975_4 * std / math.sqrt(n)
        summary.append(
            {
                "epsilon": float(eps),
                "n_seeds": n,
                "mean_return": mean,
                "std_return": std,
                "ci95_low": mean - half,
                "ci95_high": mean + half,
                "cv": std / abs(mean),
            }
        )
    sdf = pd.DataFrame(summary)
    sdf["delta_vs_best"] = sdf["mean_return"].max() - sdf["mean_return"]
    sdf.to_csv(args.summary_out, index=False)
    print(sdf.to_string(index=False))
    print(f"Đã ghi {args.out} và {args.summary_out}")


if __name__ == "__main__":
    main()
