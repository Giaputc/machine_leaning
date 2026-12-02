$ErrorActionPreference = "Stop"

Write-Host "=== 1. Kiểm thử logic hệ thống (dữ liệu giả lập) ==="
python tests/test_pipeline.py

Write-Host "=== 2. Làm sạch phụ tải CU-BEMS (tổng 7 tầng, 2018-2019) ==="
python scripts/clean_cubems.py `
  --floor data/raw/2018Floor1.csv,data/raw/2019Floor1.csv `
  --floor data/raw/2018Floor2.csv,data/raw/2019Floor2.csv `
  --floor data/raw/2018Floor3.csv,data/raw/2019Floor3.csv `
  --floor data/raw/2018Floor4.csv,data/raw/2019Floor4.csv `
  --floor data/raw/2018Floor5.csv,data/raw/2019Floor5.csv `
  --floor data/raw/2018Floor6.csv,data/raw/2019Floor6.csv `
  --floor data/raw/2018Floor7.csv,data/raw/2019Floor7.csv `
  --out data/processed/load_hourly.csv

Write-Host "=== 3. Tải dữ liệu thời tiết Open-Meteo (2017-2019) ==="
if (-not (Test-Path "data/processed/weather.csv")) {
    python scripts/fetch_weather.py
} else {
    Write-Host "Đã có data/processed/weather.csv, bỏ qua bước tải lại."
}

Write-Host "=== 4. Ghép bảng dữ liệu theo giờ & hồi quy PV ==="
python scripts/build_dataset.py --sigma 0.15 --out data/processed/hourly.csv

Write-Host "=== 5. Sinh Datasheet ==="
python scripts/make_datasheet.py

Write-Host "=== 6. Chạy các chuẩn so sánh (No-Battery, Rule, MPC, LP Oracle) ==="
python scripts/run_baselines.py --data data/processed/hourly.csv | Tee-Object -FilePath results/result_baselines.txt

Write-Host "=== 7. Tuning nhẹ trên validation ==="
python scripts/tune_val.py | Tee-Object -FilePath results/result_tuning.txt

Write-Host "=== 8. Huấn luyện PPO tự cài, PPO/SAC SB3 (5 hạt giống, cấu hình tune được) ==="
# SAC dùng lr=1e-4, train_freq=1 (tốt nhất trên val) -> 150k gradient steps, chạy lâu hơn.
python scripts/train_sb3.py --algo custom_ppo --steps 300000 --seeds 5 --data data/processed/hourly.csv | Tee-Object -FilePath results/result_custom_ppo.txt
python scripts/train_sb3.py --algo ppo --steps 300000 --seeds 5 --data data/processed/hourly.csv | Tee-Object -FilePath results/result_ppo.txt
python scripts/train_sb3.py --algo sac --steps 150000 --seeds 5 --data data/processed/hourly.csv | Tee-Object -FilePath results/result_sac.txt

Write-Host "=== 9. Behavior cloning từ rule + hai biến thể residual/BC ==="
python scripts/behavior_clone.py --episodes 400 --epochs 40 --noise 0.05 | Tee-Object -FilePath results/result_bc.txt
python scripts/train_sb3.py --algo residual_ppo --steps 300000 --seeds 5 --data data/processed/hourly.csv | Tee-Object -FilePath results/result_residual_ppo.txt
python scripts/train_sb3.py --algo bc_ppo --steps 300000 --seeds 5 --data data/processed/hourly.csv | Tee-Object -FilePath results/result_bc_ppo.txt

Write-Host "=== 10. Chẩn đoán chi phí theo seed (tách energy/deg/phạt SoC cuối) ==="
python scripts/diagnose_policy.py

Write-Host "=== 11. Tầm quan trọng của pv_hat/load_hat ==="
python scripts/run_importance.py

Write-Host "=== 12. Độ bền dự báo PV/load_hat và biểu giá (D.5) ==="
python scripts/run_robustness.py --data data/processed/hourly.csv --sigmas 0,0.1,0.15,0.2,0.3 --tariff-change

Write-Host "=== 13. Đường cong học (kèm đường tham chiếu) ==="
python scripts/plot_learning.py

Write-Host "=== 14. Sinh bảng tổng hợp ==="
python scripts/make_summary_tables.py > results/summary_tables.txt

Write-Host "=== 15. Kiểm thử cuối ==="
python tests/test_pipeline.py

Write-Host "=== Hoàn tất pipeline chính ==="
