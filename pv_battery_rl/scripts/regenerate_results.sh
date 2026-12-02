#!/usr/bin/env bash
# Chạy sau khi tune_val.py đã xong: huấn luyện full + regenerate mọi bảng/hình.
set -euo pipefail
# Cho phép override: PY=/duong/dan/venv/bin/python bash scripts/regenerate_results.sh
PY="${PY:-python3}"

$PY -m py_compile src/custom_ppo.py scripts/*.py tests/test_pipeline.py

$PY scripts/train_sb3.py --algo custom_ppo --steps 300000 --seeds 5 --data data/processed/hourly.csv
$PY scripts/train_sb3.py --algo ppo --steps 300000 --seeds 5 --data data/processed/hourly.csv
$PY scripts/train_sb3.py --algo sac --steps 150000 --seeds 5 --data data/processed/hourly.csv
$PY scripts/behavior_clone.py --episodes 400 --epochs 40 --noise 0.05
$PY scripts/train_sb3.py --algo residual_ppo --steps 300000 --seeds 5 --data data/processed/hourly.csv
$PY scripts/train_sb3.py --algo bc_ppo --steps 300000 --seeds 5 --data data/processed/hourly.csv

$PY scripts/run_baselines.py --data data/processed/hourly.csv
$PY scripts/diagnose_policy.py
$PY scripts/run_importance.py
$PY scripts/run_robustness.py --data data/processed/hourly.csv --sigmas 0,0.1,0.15,0.2,0.3 --tariff-change
$PY scripts/plot_learning.py
$PY scripts/make_summary_tables.py > results/summary_tables.txt

$PY tests/test_pipeline.py
