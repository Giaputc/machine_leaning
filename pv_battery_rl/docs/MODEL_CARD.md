# Model Card – Bộ điều khiển Pin lưu trữ kết hợp Điện mặt trời mái nhà (Đề tài 15 – Phần D)

> Tham chiếu cấu trúc: Mitchell et al. (2019), *Model Cards for Model Reporting*, FAT* 2019.

## 1. Thông tin chung (Model Details)
- **Tên mô hình**: Bộ điều khiển sạc/xả pin lưu trữ liên tục dựa trên học tăng cường sâu (`PPO-SB3`, `SAC-SB3`, và `PPO-Custom` từ Phần A).
- **Nhóm phát triển**: `[ĐIỀN TÊN NHÓM / 3 THÀNH VIÊN]` – Sinh viên năm cuối.
- **Phiên bản & Ngày phát hành**: v1.0 (`2026-11-28`).
- **Kiến trúc**:
  - Mạng chính sách & giá trị: MLP (`MlpPolicy` của Stable-Baselines3 hoặc mạng tự cài đặt Phần A).
  - Không gian quan sát (`obs`, $19$ chiều liên tục trong $[-5, 5]$):
    1. Trạng thái sạc chuẩn hóa: $(s_t - s_{\min}) / (s_{\max} - s_{\min})$
    2. Mã hóa tuần hoàn giờ trong ngày: $\sin(2\pi h_t / 24), \cos(2\pi h_t / 24)$
    3. Chỉ báo cuối tuần: $\mathbb{I}(\text{dayofweek} \ge 5)$
    4. Giá điện hiện hành chuẩn hóa: $\text{price}_t / \max(\text{price})$
    5. Phụ tải đo chuẩn hóa: $\text{load}_t / \max(\text{load})$
    6. Sản lượng PV chuẩn hóa: $\text{pv}_t / \max(\text{pv})$
    7. $H = 6$ giờ dự báo phụ tải chuẩn hóa ($\widehat{\text{load}}_{t+1:t+6}$)
    8. $H = 6$ giờ dự báo sản lượng PV chuẩn hóa ($\widehat{\text{pv}}_{t+1:t+6}$)
  - Không gian hành động (`act`, $1$ chiều liên tục trong $[-1, 1]$): lệnh công suất phía AC $p_{\text{cmd}} = a \cdot P_{\max}$ (kW, $p > 0$ là sạc, $p < 0$ là xả), được cắt về miền khả thi bởi `battery.step(...)`.
- **Hàm thưởng**:
  $$r_t = -\frac{\text{cost}_t - v_{\text{term}}(s_{t+1} - s_t)}{r_{\text{scale}}}$$
  với $\text{cost}_t = (\text{price}_t \cdot \text{import}_t - \text{sell}_t \cdot \text{export}_t + \kappa |p_t|) \Delta t$. Thành phần định hình thế năng $v_{\text{term}}(s_{t+1} - s_t)$ đảm bảo tổng phần thưởng trên toàn tập tỷ lệ thuận với âm của chi phí hiệu chỉnh, tránh hiện tượng tác tử xả cạn pin ở cuối tập.
- **Giấy phép**: Mã nguồn phục vụ mục đích học tập & nghiên cứu.

## 2. Mục đích sử dụng (Intended Use)
- **Mục đích chính**: Điều độ công suất sạc/xả theo giờ cho hệ thống pin lưu trữ kết hợp điện mặt trời mái nhà (PV) tại tòa nhà văn phòng/thương mại nhằm tối thiểu hóa chi phí tiền điện theo biểu giá TOU (giờ cao điểm, bình thường, thấp điểm) có xét đến chi phí suy giảm pin.
- **Ngoài phạm vi sử dụng (Out-of-Scope)**:
  - Không dùng trực tiếp cho điều khiển phần cứng thời gian thực (mili-giây/giây) hoặc điều khiển ổn định tần số/điện áp lưới (chỉ mô phỏng bước thời gian $\Delta t = 1$ giờ).
  - Không áp dụng trực tiếp khi biểu giá, công suất PV lắp đặt hoặc dung lượng pin thay đổi mạnh mà chưa kiểm định lại hoặc tái huấn luyện.

## 3. Dữ liệu huấn luyện & Đánh giá (Training & Evaluation Data)
- **Phụ tải**: Bộ dữ liệu CU-BEMS (tòa nhà văn phòng tại Bangkok, Thái Lan; 1 phút được làm sạch và tổng hợp theo giờ trong `clean_cubems.py`).
- **Thời tiết**: Dữ liệu tái phân tích theo giờ từ Open-Meteo Historical Weather API (2017–2019, 3 năm).
- **Sản lượng PV**: Dự báo hồi quy (`pv_model.py`) từ biến thời tiết; dự báo phụ tải dùng persistence theo tuần (`t - 168h`).
- **Biểu giá điện**: mô phỏng theo QĐ 4495/QĐ-BCT đến 19/03/2019 và QĐ 648/QĐ-BCT từ 20/03/2019 (kinh doanh ≥ 22 kV, chưa VAT), khung giờ theo TT 16/2014/TT-BCT; giá bán lên lưới `sell = 0`. Chi tiết xem `docs/DATASHEET.md` mục 3.
- **Chia tập theo thời gian** (`build_dataset.py:split_time`):
  - Tập huấn luyện (`train`): 60% đầu theo thời gian (đến 13/05/2019; độ dài mỗi tập con `ep_len = 168` giờ = 1 tuần).
  - Tập kiểm định (`val`): 20% kế tiếp (14/05/2019 – 27/08/2019; dùng để **tuning nhẹ** qua `scripts/tune_val.py`, không đụng vào tập test).
  - Tập kiểm tra (`test`): 20% cuối cùng (28/08/2019 – 31/12/2019; chỉ dùng để báo cáo kết quả cuối).
  - Lưu ý: `train` chứa cả hai chế độ giá (chủ yếu QĐ 4495), trong khi `val` và `test` nằm hoàn toàn dưới QĐ 648 — tỷ lệ giá giữa hai chế độ chỉ cao hơn đúng 8,36% ở mọi bậc (`2442/2254 = 1361/1256 = 4251/3923`), nên `price / max(price)` không đổi; khác biệt thực tế nằm ở `r_scale`, không phải một dịch chuyển phân phối lớn. Kịch bản giá 2026 được đánh giá riêng ở mục Độ bền.

## 4. Siêu tham số & Quy trình huấn luyện
- **Số hạt giống**: $\ge 5$ hạt giống độc lập (`seed = 0, 1, 2, 3, 4`).
- **Đường cong học**: mỗi seed được ghi qua `stable_baselines3.common.monitor.Monitor` tại `results/monitors/{algo}_seed{s}.monitor.csv`. Lưu ý cột `l` là **độ dài episode** (`168`), không phải bước tích lũy; `scripts/plot_learning.py` dùng `episode_index × 168 / 1000` làm trục x (nghìn bước) cho cả ba tác tử, kèm 4 đường thưởng tham chiếu của no_battery/rule/MPC/LP trên cùng tập train. Số episode đầy đủ: custom/PPO ~1786 episode/seed (300k bước), SAC ~893 episode/seed (150k bước). Diễn giải số học cuối cùng được cập nhật sau bản full.
- **Sửa cài đặt PPO tự cài**: log-prob được tính từ action đã clip (khớp action thi hành và log-prob lúc cập nhật), khởi tạo orthogonal cho actor/critic, chuẩn hóa value target bằng thống kê chạy và denormalize khi bootstrap GAE; test OK 6--8 kiểm chứng ratio bắt đầu bằng 1 và bootstrap truncation đúng. Không thêm đặc trưng `time-to-end` vì hạng tử thế năng `v_term` đã định giá SoC cuối tập.
- **Quy trình tuning**: `scripts/tune_val.py` sàng 1 seed với 30k bước (PPO/custom) và 20k bước (SAC) trên `train`, chọn cấu hình có `val_adj_cost` nhỏ nhất rồi huấn luyện lại 5 seed đầy đủ. Chi tiết: `results/val_tuning.csv`, `results/best_configs.json`.
- **Siêu tham số (đã tuning nhẹ trên `val`, dùng đúng cấu hình tốt nhất)**:
  - `PPO-SB3`: `n_steps=2048`, `batch_size=256`, `n_epochs=10`, `gamma=0.99`, `gae_lambda=0.95`, `clip_range=0.2`, `ent_coef=0.0`, `total_timesteps=300,000`.
  - `SAC-SB3`: `learning_rate=1e-4`, `buffer_size=200,000`, `batch_size=256`, `gamma=0.99`, `train_freq=1`, `gradient_steps=1`, `total_timesteps=150,000` (tức 150k lần cập nhật gradient; `val_adj_cost = 5,5279e8`, tốt nhất trong grid).
  - `PPO-Custom (Phần A)`: MLP 64–64 Tanh (khởi tạo orthogonal), `log_std` khởi tạo $-0.5$, `n_steps=2048`, `batch_size=256`, `n_epochs=10`, `gamma=0.99`, `gae_lambda=0.95`, `clip_range=0.2`, `vf_coef=0.5`, `ent_coef=0.01`, `lr=3e-4`, value target chuẩn hóa bằng thống kê chạy, `total_timesteps=300,000`.
  - **Caveat tuning**: `ent_coef=0.01` chỉ hơn `0.0` khoảng `0,04%` ở 30k bước trên `val`, nhưng ở 300k bước làm custom PPO dao động mạnh (`clip_fraction` 0,49--0,66, 3/5 seed kết thúc ở biên SoC) và kém bản cũ. Đây là bằng chứng tuning ngắn hạn không chuyển sang được ngân sách dài; phân tích chi tiết ở mục Kết quả.

## 5. Kết quả định lượng (Quantitative Analyses)
> Ghi báo cáo dạng **trung bình ± độ lệch chuẩn** trên $\ge 5$ hạt giống tại tập `test`.

| Phương pháp | Chi phí hiệu chỉnh (`adj_cost`, đ) | Tỷ lệ tiết kiệm / LP (`saving_ratio_vs_LP`) | Tỷ lệ tự tiêu thụ PV (`self_consumption`) | Số chu kỳ pin (`cycles`) |
|---|---:|---:|---:|---:|
| Không pin (`no_battery`) | $4.869\times10^8$ | `0.000` | 0.962 | 0.0 |
| Quy tắc kinh nghiệm (`rule`) | $4.530\times10^8$ | 0.882 | 0.981 | 75.0 |
| MPC dự báo (`mpc_forecast`) | $4.564\times10^8$ | 0.794 | 0.949 | 80.1 |
| PPO tự cài (100k bước) | $(4.839 \pm 0.045)\times10^8$ | $0.079 \pm 0.116$ | $0.963 \pm 0.003$ | $13.4 \pm 15.3$ |
| PPO/SB3 (100k bước) | $(4.757 \pm 0.161)\times10^8$ | $0.291 \pm 0.420$ | $0.959 \pm 0.003$ | $28.1 \pm 39.1$ |
| SAC/SB3 (50k bước, `train_freq=4`) | $(4.673 \pm 0.127)\times10^8$ | $0.511 \pm 0.330$ | $0.945 \pm 0.013$ | $70.0 \pm 25.3$ |
| Quy hoạch tuyến tính (`lp_oracle`) | $4.485\times10^8$ | `1.000` | 1.000 | 79.9 |

> **Chú thích chỉ số/ngân sách**: Bảng dùng `adj_cost = cost − v_term·(SoC_cuối − SoC_đầu)`. `run_baselines.py` in cả `cost` và `adj_cost`; ví dụ rule `cost = 4.532e8` nhưng `adj_cost = 4.530e8`, MPC `4.566e8 / 4.564e8`, LP `4.487e8 / 4.485e8`. Mọi `saving_ratio_vs_LP` đều dùng `adj_cost`. Ba tác tử RL **không cùng ngân sách**: SAC 50k bước + 1 gradient/4 bước, hai PPO 100k bước; thứ hạng chỉ mang tính tham khảo. Chi tiết đầy đủ: `results/baselines_metrics.csv`.

> **Nhận xét ngắn**: Với ngân sách huấn luyện hạn chế và **chưa tuning**, các tác tử RL có độ phân tán rất lớn giữa các seed; một số seed gần như không dùng pin (`saving_ratio_vs_LP \approx 0` hoặc âm nhỏ do hao mòn). SAC ổn định hơn nhưng vẫn thua quy tắc/MPC. Đường cong học (`report/figures/learning_curves.png`) cho thấy thưởng còn tăng ở cuối huấn luyện nhưng chưa plateau; không nên đọc giá trị trung bình như kết quả đã hội tụ.

### Độ bền (Robustness)
- **Khi sai số dự báo bức xạ thay đổi** ($\sigma \in \{0, 0.1, 0.15, 0.2, 0.3\}$): giữ policy cố định, chỉ dựng lại `pv_hat`; chi phí của PPO/SAC/custom PPO đổi $<0.1\%$ (xem `results/robustness.csv`, `scenario = sigma=...`). MPC dự báo là phương pháp nhạy nhất: tỷ lệ tiết kiệm giảm $0.819 \to 0.750$ khi $\sigma: 0 \to 0.3$; quy tắc và LP oracle không đổi.
- **Khi biểu giá điện thay đổi**: đánh giá zero-shot với QĐ 2892/QĐ-BCT + khung QĐ 963/QĐ-BCT (01/11/2026); chi phí tuyệt đối tăng $\approx 27\%$ cho mọi tác tử (`no_battery` $4.869\to6.174\times10^8$ đ, `lp_oracle` $4.485\to5.710\times10^8$ đ). Tỷ lệ tiết kiệm tương đối của RL vẫn tương đương (SAC $0.511\to0.497$, PPO $0.291\to0.312$), nhưng quy tắc giảm $0.882\to0.769$ và MPC tăng $0.794\to0.909$. Cần huấn luyện/tinh chỉnh lại trước khi triển khai với giá mới. Chi tiết: `results/robustness.csv`, `scenario = tariff_2026_zero_shot`.

## 6. Giới hạn & Rủi ro đạo đức (Limitations & Ethical Considerations)
- Dữ liệu thời tiết từ Open-Meteo là dữ liệu tái phân tích, có thể sai lệch so với cảm biến đo bức xạ tại chỗ; sản lượng PV chuẩn dùng mô hình vật lý vì chưa có số liệu biến tần thực tế.
- Phụ tải CU-BEMS là của tòa nhà trường đại học ở Bangkok (Thái Lan), không phải tòa nhà kinh doanh; đề tài **giả định chuyển bối cảnh** sang khách hàng kinh doanh ≥ 22 kV để có biểu giá TOU (phụ tải TB ~107 kW, max ~287 kW, ~75 MWh/tháng — lớn hơn nhiều ngưỡng 2.000 kWh/tháng của TT 16/2014). Kết quả không thể hiểu là chi phí thực tế của tòa nhà gốc.
- Tập huấn luyện kết thúc 13/05/2019 (chủ yếu giá QĐ 4495), tập kiểm định/kiểm tra nằm hoàn toàn dưới giá QĐ 648; độ lệch này được tận dụng như một kịch bản độ bền biểu giá nhưng cần nêu rõ khi báo cáo.
- Không có dữ liệu cá nhân trong bộ phụ tải tòa nhà công cộng.
