# Đề tài 15 – Phần D: Pin lưu trữ + Điện mặt trời mái nhà (CU-BEMS + Biểu giá EVN)

## Cấu trúc thư mục
```text
pv_battery_rl/
├── data/
│   ├── raw/            # 14 tệp gốc CU-BEMS (2018Floor1..7.csv, 2019Floor1..7.csv)
│   └── processed/      # load_hourly.csv, weather.csv, hourly.csv
├── src/                # Mã nguồn cốt lõi (config, battery, tariff, pv_model, lp, env, baselines, residual, synthetic)
├── scripts/            # Các script CLI và reproduce.ps1
├── tests/              # Kiểm thử (test_pipeline.py)
├── results/            # Kết quả chạy và mô hình đã lưu
├── docs/               # DATASHEET.md, MODEL_CARD.md, Beginner_Guide.md (giải thích cho người mới)
├── report/             # Báo cáo LaTeX (main.tex)
├── dashboard/          # Streamlit dashboard tổng quan (app.py + requirements.txt)
├── .streamlit/         # Theme/config cho dashboard khi chạy local
├── requirements.txt
└── README.md
```

## Dashboard tổng quan (Streamlit)
Dashboard đọc trực tiếp dữ liệu đã xử lý và kết quả trong `results/`, không cần model RL:

```bash
pip install -r dashboard/requirements.txt
streamlit run dashboard/app.py
```

Deploy lên Streamlit Community Cloud: chọn repo, branch, main file
`pv_battery_rl/dashboard/app.py` (đường dẫn từ gốc repo GitHub).
Dashboard có 8 tab, gồm **Phân tích chuyên sâu**, **Mô hình & siêu tham số** và
tab **Quản trị** được bảo vệ bằng mật khẩu cấu hình qua Streamlit secrets.
Xem hướng dẫn chi tiết trong `dashboard/README.md`.

## Thứ tự chạy (từ thư mục gốc `pv_battery_rl/`)
```powershell
pip install -r requirements.txt

# 1. Kiểm thử logic (dữ liệu giả lập)
python tests/test_pipeline.py

# 2. Làm sạch phụ tải CU-BEMS (ví dụ Tầng 1)
python scripts/clean_cubems.py --floor data/raw/2018Floor1.csv,data/raw/2019Floor1.csv --out data/processed/load_hourly.csv

# 3. Tải thời tiết Bangkok 2017-2019 (Open-Meteo) -> ghi ngày truy cập vào docs/DATASHEET.md
python scripts/fetch_weather.py

# 4. Ghép bảng theo giờ (PV, dự báo, giá) và sinh datasheet
python scripts/build_dataset.py --sigma 0.15
python scripts/make_datasheet.py

# 5. Chạy chuẩn so sánh: không pin / quy tắc / MPC / LP biết trước (cận B.6)
python scripts/run_baselines.py --data data/processed/hourly.csv

# 6. Tuning nhẹ trên validation (1 seed/ngân sách rút gọn) -> results/best_configs.json
python scripts/tune_val.py

# 7. Huấn luyện RL đầy đủ (5 hạt giống; dùng cấu hình tune được ở bước 6)
python scripts/train_sb3.py --algo custom_ppo --steps 300000 --seeds 5 --data data/processed/hourly.csv
python scripts/train_sb3.py --algo ppo --steps 300000 --seeds 5 --data data/processed/hourly.csv
python scripts/train_sb3.py --algo sac --steps 150000 --seeds 5 --data data/processed/hourly.csv

# 8. Behavior cloning từ rule trên train -> results/models/bc_policy.pt
python scripts/behavior_clone.py --episodes 400 --epochs 40 --noise 0.05

# 9. Hai biến thể dùng rule làm prior (5 seed, 300k bước)
python scripts/train_sb3.py --algo residual_ppo --steps 300000 --seeds 5 --data data/processed/hourly.csv
python scripts/train_sb3.py --algo bc_ppo --steps 300000 --seeds 5 --data data/processed/hourly.csv

# 10. Chẩn đoán chi phí theo seed (tách energy/deg/phạt SoC cuối)
python scripts/diagnose_policy.py

# 11. Kiểm tra tầm quan trọng của pv_hat/load_hat (permutation + masking)
python scripts/run_importance.py

# 12. Độ bền: quét sigma PV, sigma load_hat và đổi biểu giá 2026 (zero-shot)
python scripts/run_robustness.py --data data/processed/hourly.csv --sigmas 0,0.1,0.15,0.2,0.3 --tariff-change

# 13. Đường cong học từ các file Monitor (kèm 4 đường tham chiếu)
python scripts/plot_learning.py

# 14. Sinh bảng tổng hợp LaTeX/Markdown
python scripts/make_summary_tables.py > results/summary_tables.txt
```

> Kết quả báo cáo dùng bản đầy đủ: custom PPO, PPO, residual PPO và PPO + BC 300.000 bước; SAC 150.000 bước (5 seed), dùng **đúng cấu hình tốt nhất trên `val`** (`results/val_tuning.csv`, `results/best_configs.json`): custom `clip=0.2, ent=0.01`; PPO `clip=0.2, ent=0.0`; SAC `lr=1e-4, train_freq=1` (150k gradient steps, chạy lâu hơn nhưng không đổi cấu hình vì thời gian). Trước khi huấn luyện đã sửa PPO tự cài: log-prob tính từ action đã clip, khởi tạo orthogonal, chuẩn hóa value target, bootstrap GAE đúng tại truncation — kiểm chứng ở `tests/test_pipeline.py` (OK 6–8), thêm OK 9 xác nhận residual = 0 trùng khít rule.

> **Kết quả chính**: PPO residual đạt `adj_cost = 4.540e8 ± 1.526e6`, saving/LP `0.857 ± 0.040`; PPO + BC đạt `4.554e8 ± 1.579e6`, saving `0.821 ± 0.041`. Cả hai đều vượt MPC dự báo (`4.564e8`, saving `0.794`) và chỉ còn cách rule (`4.530e8`, saving `0.882`) khoảng 0,2–0,5%. SAC đạt `4.629e8` (saving `0.626`); custom/PPO học từ đầu vẫn kém ổn định. `scripts/diagnose_policy.py` tách `adj_cost` thành năng lượng + hao mòn + phạt SoC cuối. Lưu ý `ent_coef=0.01` chỉ hơn `0.0` 0,04% ở 30k bước nhưng làm custom PPO kém ở 300k bước — được báo cáo trung thực. Bảng báo cáo dùng `adj_cost`; `run_baselines.py` in cả `cost` và `adj_cost`. `--synthetic` chỉ để thử mã, không dùng cho báo cáo.
Hoặc chạy một lượt bằng `.\scripts\reproduce.ps1`. Trên Linux/macOS có thể dùng `PY=/duong/dan/venv/bin/python bash scripts/regenerate_results.sh` (script này giả định `tune_val.py` đã xong và huấn luyện lại cả 5 tác tử, gồm BC + residual).
`--synthetic` ở `run_baselines.py` / `train_sb3.py` chỉ dùng dữ liệu giả để thử mã, KHÔNG dùng cho báo cáo.

## Biểu giá điện đang dùng
- `src/config.py`: `TARIFF_REGIMES` chứa hai chế độ giá kinh doanh ≥ 22 kV (chưa VAT): QĐ 4495/QĐ-BCT từ 01/12/2017 và QĐ 648/QĐ-BCT từ 20/03/2019. `TARIFF_VERIFIED = True`.
- `src/tariff.py`: `hourly_price()` áp giá theo ngày; khung giờ TOU theo Thông tư 16/2014/TT-BCT (TT 25/2018 không đổi khung giờ). Chạy lại `python scripts/build_dataset.py --sigma 0.15` sau mỗi lần đổi giá.

## Kiểm tra trước khi dùng cho báo cáo
- `src/config.py`: chỉnh `PV_KWP`, `Battery.E/P/kappa` theo quy mô phụ tải chọn dùng nếu đổi quy mô hệ thống.
- `report/main.tex` / `docs/MODEL_CARD.md`: đã điền toàn bộ số liệu định lượng và hình đường cong học (`scripts/plot_learning.py` → `report/figures/learning_curves.png`). Còn chỗ trống **tên 3 thành viên** và các bài tự luận/đồ thị của Phần A/C (cơ chế cắt, Pendulum, Monte Carlo) — cần tự điền theo yêu cầu riêng của các phần đó.
- `scripts/run_robustness.py` đã dùng biểu giá 2026 cho kịch bản zero-shot `tariff_2026_zero_shot`; không cần đổi `TARIFF_REGIMES` (đây là giá lịch sử khớp dữ liệu 2018–2019). Nếu muốn huấn luyện lại hoàn toàn với giá 2026, phải cập nhật `TARIFF_REGIMES` rồi chạy lại toàn bộ pipeline.
