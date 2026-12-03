# Đề tài 15 – Phần D: Pin lưu trữ + Điện mặt trời mái nhà (CU-BEMS + Biểu giá EVN)

> **Lưu ý về phạm vi dữ liệu**: phụ tải CU-BEMS là của một tòa nhà ở Bangkok (Thái Lan), được dùng làm **proxy** cho phụ tải văn phòng và để kiểm tra khả năng chuyển bối cảnh (transferability) sang biểu giá TOU Việt Nam. Đây **không phải** case study đo đạc tại Việt Nam; kết quả không đại diện cho chi phí thực tế của một tòa nhà cụ thể ở Việt Nam.

> **Lưu ý về dự báo PV**: trong môi trường mô phỏng, `pv_hat` là **oracle forecast có nhiễu** — được tính từ thời tiết thực của các giờ tương lai rồi thêm nhiễu log-normal (`sigma=0.15` mặc định), không phải dự báo nhân quả chỉ dùng thông tin có tại thời điểm `t`. Vì vậy kết quả là **upper bound có điều kiện theo chất lượng dự báo**, không dùng để khẳng định hiệu quả triển khai thực tế. `load_hat` là persistence từ quá khứ nên là nhân quả. Chi tiết xem `docs/MODEL_CARD.md` mục 3 và 6.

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
├── report/             # Báo cáo LaTeX (main.tex đã nối đủ Phần A–D + phụ lục)
├── slides/             # Slide PowerPoint (de_tai_15.pptx) + hình minh họa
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
`pv_battery_rl/dashboard/app.py` (đường dẫn từ gốc repo GitHub). Sau khi push thay
đổi, mở app → **⋮** → **Reboot app** để nạp code/dependency mới.
Dashboard có 8 tab, gồm **Phân tích chuyên sâu**, **Mô hình & siêu tham số** và
tab **Quản trị** được bảo vệ bằng mật khẩu cấu hình qua Streamlit secrets.
Xem hướng dẫn chi tiết trong `dashboard/README.md`.

## Slide thuyết trình
File chính: **`slides/de_tai_15.pptx`** — 11 slide 16:9, có speaker notes và thời lượng ở footer.

```bash
xdg-open slides/de_tai_15.pptx      # Linux
# hoặc: open slides/de_tai_15.pptx  # macOS
# hoặc: start slides/de_tai_15.pptx # Windows
```

Tạo lại slide (đọc trực tiếp từ `results/`):

```bash
pip install python-pptx matplotlib pillow pandas
python scripts/make_slides.py
```

Xuất PDF: mở PPTX bằng PowerPoint/LibreOffice Impress → **Save as PDF**.
Xem chi tiết trong `slides/README.md`; talk track, FAQ và checklist demo nằm trong `slides/docs/`.

## Thứ tự chạy (từ thư mục gốc `pv_battery_rl/`)
```powershell
pip install -r requirements.txt

# 1. Kiểm thử logic (dữ liệu giả lập)
python tests/test_pipeline.py

# 2. Làm sạch phụ tải CU-BEMS (tổng 7 tầng, 2018-2019)
python scripts/clean_cubems.py `
  --floor data/raw/2018Floor1.csv,data/raw/2019Floor1.csv `
  --floor data/raw/2018Floor2.csv,data/raw/2019Floor2.csv `
  --floor data/raw/2018Floor3.csv,data/raw/2019Floor3.csv `
  --floor data/raw/2018Floor4.csv,data/raw/2019Floor4.csv `
  --floor data/raw/2018Floor5.csv,data/raw/2019Floor5.csv `
  --floor data/raw/2018Floor6.csv,data/raw/2019Floor6.csv `
  --floor data/raw/2018Floor7.csv,data/raw/2019Floor7.csv `
  --out data/processed/load_hourly.csv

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

> Kết quả báo cáo dùng bản đầy đủ: custom PPO, PPO, residual PPO và PPO + BC 300.000 bước; SAC 150.000 bước (5 seed), dùng **đúng cấu hình tốt nhất trên `val`** (`results/val_tuning.csv`, `results/best_configs.json`): custom `clip=0.2, ent=0.01`; PPO `clip=0.2, ent=0.0`; SAC `lr=1e-4, train_freq=1` (150k gradient steps, chạy lâu hơn nhưng không đổi cấu hình vì thời gian). Trước khi huấn luyện đã sửa PPO tự cài: log-prob tính từ action đã clip, khởi tạo orthogonal, chuẩn hóa value target; GAE bootstrap ở bước cuối đã được kiểm tra, còn truncation giữa buffer là xấp xỉ và chưa có test — kiểm chứng ở `tests/test_pipeline.py` (OK 6–8), thêm OK 9 xác nhận residual = 0 trùng khít rule.

> **Kết quả chính**: PPO residual đạt `adj_cost = 4.540e8 ± 1.526e6`, saving/LP `0.857 ± 0.040`; PPO + BC đạt `4.554e8 ± 1.579e6`, saving `0.821 ± 0.041`. Cả hai đều vượt MPC dự báo (`4.564e8`, saving `0.794`) và chỉ còn cách rule (`4.530e8`, saving `0.882`) khoảng 0,2–0,5%. Tuy nhiên, trên test lịch sử 2019, **cả 5/5 seed residual và 5/5 seed BC đều thua rule**; seed tốt nhất của residual (seed 1) vẫn cao hơn rule đúng 0,0017%. Residual/BC được thêm **sau khi đã xem test**, nên chỉ là **hậu kiểm**, không dùng để chọn mô hình hay tuyên bố vượt rule. SAC đạt `4.608e8` (saving `0.679`); custom/PPO học từ đầu vẫn kém ổn định. `scripts/diagnose_policy.py` tách `adj_cost` thành năng lượng + hao mòn + phạt SoC cuối. Lưu ý `ent_coef=0.01` chỉ hơn `0.0` 0,04% ở 30k bước nhưng làm custom PPO kém ở 300k bước — được báo cáo trung thực. Bảng báo cáo dùng `adj_cost`; `run_baselines.py` in cả `cost` và `adj_cost`. `--synthetic` chỉ để thử mã, không dùng cho báo cáo.
Hoặc chạy một lượt bằng `.\scripts\reproduce.ps1`. Trên Linux/macOS có thể dùng `PY=/duong/dan/venv/bin/python bash scripts/regenerate_results.sh` (script này giả định `tune_val.py` đã xong và huấn luyện lại cả 5 tác tử, gồm BC + residual).
`--synthetic` ở `run_baselines.py` / `train_sb3.py` chỉ dùng dữ liệu giả để thử mã, KHÔNG dùng cho báo cáo.

## Biểu giá điện đang dùng
- `src/config.py`: `TARIFF_REGIMES` chứa hai chế độ giá kinh doanh ≥ 22 kV (chưa VAT): QĐ 4495/QĐ-BCT từ 01/12/2017 và QĐ 648/QĐ-BCT từ 20/03/2019. `TARIFF_VERIFIED = True`.
- `src/tariff.py`: `hourly_price()` áp giá theo ngày; khung giờ TOU theo Thông tư 16/2014/TT-BCT (TT 25/2018 không đổi khung giờ). Chạy lại `python scripts/build_dataset.py --sigma 0.15` sau mỗi lần đổi giá.
- **Biểu giá 2026 (zero-shot)**: `scripts/run_robustness.py` dùng QĐ 2892/QĐ-BCT (hiệu lực 01/11/2026) cho nhóm kinh doanh khác, cấp trung áp trở lên: bình thường 2.829; thấp điểm 1.577; cao điểm 4.924 đ/kWh (chưa VAT), cùng khung giờ QĐ 963/QĐ-BCT (cao điểm 17h30–22h30 T2–T7; thấp điểm 00h–06h; Chủ nhật không cao điểm). Đây chỉ là kịch bản đánh giá, không thay đổi `TARIFF_REGIMES` lịch sử dùng để huấn luyện.

## Kiểm tra trước khi dùng cho báo cáo
- `src/config.py`: chỉnh `PV_KWP`, `Battery.E/P/kappa` theo quy mô phụ tải chọn dùng nếu đổi quy mô hệ thống.
- `report/main.tex`: đã nối đủ Phần A (cài đặt), Phần B (chứng minh), Phần C (bài tập/kiểm chứng), Phần D (ứng dụng) và phụ lục; các file `report/phan_a.tex`, `report/phan_b_c.tex` vẫn giữ làm bản standalone. Còn chỗ trống **tên 3 thành viên/MSSV và phân công** — cần điền trước khi nộp.
- `scripts/run_robustness.py` đã dùng biểu giá 2026 cho kịch bản zero-shot `tariff_2026_zero_shot`; không cần đổi `TARIFF_REGIMES` (đây là giá lịch sử khớp dữ liệu 2018–2019). Nếu muốn huấn luyện lại hoàn toàn với giá 2026, phải cập nhật `TARIFF_REGIMES` rồi chạy lại toàn bộ pipeline.
