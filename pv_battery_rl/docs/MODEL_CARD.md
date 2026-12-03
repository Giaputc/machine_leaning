# Model Card – Bộ điều khiển Pin lưu trữ kết hợp Điện mặt trời mái nhà (Đề tài 15 – Phần D)

> Tham chiếu cấu trúc: Mitchell et al. (2019), *Model Cards for Model Reporting*, FAT* 2019.

## 1. Thông tin chung (Model Details)
- **Tên mô hình**: Bộ điều khiển sạc/xả pin lưu trữ liên tục dựa trên học tăng cường sâu (`PPO-SB3`, `SAC-SB3`, `PPO-Custom` từ Phần A, `PPO-Residual` và `PPO+BC`).
- **Nhóm phát triển**: `[ĐIỀN TÊN NHÓM / 3 THÀNH VIÊN]` – Sinh viên năm cuối.
- **Phiên bản & Ngày phát hành**: v1.2 (`2026-12-03`).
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
    8. $H = 6$ giờ dự báo sản lượng PV chuẩn hóa ($\widehat{\text{pv}}_{t+1:t+6}$; là oracle có nhiễu trong mô phỏng — xem mục 3)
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

### 2.1. Chiến lược điều độ (Control strategy)
- **Cốt lõi**: arbitrage theo TOU — sạc khi giá thấp, xả khi giá cao, ưu tiên tự dùng PV; `sell = 0` nên không có doanh thu bán ngược lưới.
- **Giá 2019 (QĐ 648)**: thấp điểm 1.361; bình thường 2.442; cao điểm 4.251 đ/kWh. Chênh lệch `4.251 − 1.361 = 2.890 đ/kWh`, lớn hơn hao mòn `500 đ/kWh` và tổn hao hiệu suất.
- **Rule baseline** (`src/baselines.py`): (i) PV thừa → sạc; (ii) giá ≥ `hi` → xả; (iii) giá ≤ `lo` → sạc từ lưới; (iv) còn lại → giữ pin. Với QĐ 648, `lo = (1361 + 2442)/2 ≈ 1.902` và `hi = (2442 + 4251)/2 ≈ 3.347` đ/kWh.
- **Ràng buộc vật lý**: `E = 300 kWh`, `P = 100 kW`, SoC 30–270 kWh, `ηc = ηd = 0.95`, `κ = 500 đ/kWh`, `sell = 0`; cuối episode dùng `v_term = mean(price)` để định giá năng lượng còn lại.
- **PPO/SAC** không được viết sẵn luật; chúng học ánh xạ `obs → action` từ reward. Vì vậy cùng một cấu trúc phần thưởng có thể cho hành vi tốt hoặc rơi vào nghiệm “xả cạn rồi đứng im” tùy seed.
- **PPO residual** dùng rule làm prior: `a_env = clip(a_rule + 0.25·a_θ, -1, 1)`. Policy chỉ học phần hiệu chỉnh quanh rule; khi `a_θ = 0`, hành vi trùng khít baseline rule. Cách này tránh được nghiệm xả cạn/đứng im và giữ độ bền của rule.
- **PPO + BC** học một MLP 64–64 từ các episode rule có nhiễu nhẹ trên tập train, rồi dùng trọng số BC khởi tạo PPO và tinh chỉnh toàn bộ policy bằng reward. BC không dùng dữ liệu test.

## 3. Dữ liệu huấn luyện & Đánh giá (Training & Evaluation Data)
- **Phụ tải**: Bộ dữ liệu CU-BEMS (tòa nhà tại Bangkok, Thái Lan; 1 phút được làm sạch và tổng hợp theo giờ trong `clean_cubems.py`). Đây là dữ liệu **proxy** cho phụ tải văn phòng, không phải dữ liệu đo tại Việt Nam; kết quả minh họa khả năng chuyển bối cảnh (transferability) sang biểu giá TOU Việt Nam, không đại diện cho một tòa nhà cụ thể tại Việt Nam.
- **Thời tiết**: Dữ liệu tái phân tích theo giờ từ Open-Meteo Historical Weather API (2017–2019, 3 năm).
- **Sản lượng PV**: `pv` là sản lượng vật lý từ bức xạ/nhiệt độ (hồi quy trong `pv_model.py`). Giá trị `pv_hat` dùng trong quan sát là **oracle forecast có nhiễu**: `pv_hat[t+k]` được tính từ thời tiết thực tại `t+k` rồi nhân nhiễu log-normal (`sigma=0.15` mặc định), **không phải** dự báo nhân quả chỉ dùng thông tin có tại `t`. Vì vậy agent thấy PV tương lai gần như chính xác (tương quan ~0,985; MAE ~1,7 kW so với PV trung bình ~15,1 kW); kết quả là **upper bound có điều kiện theo chất lượng dự báo**, không dùng để khẳng định triển khai thực tế. Dự báo phụ tải `load_hat` dùng persistence theo tuần (`t - 168h`) nên là nhân quả.
- **Biểu giá điện**: mô phỏng theo QĐ 4495/QĐ-BCT đến 19/03/2019 và QĐ 648/QĐ-BCT từ 20/03/2019 (kinh doanh ≥ 22 kV, chưa VAT), khung giờ theo TT 16/2014/TT-BCT; giá bán lên lưới `sell = 0`. Kịch bản độ bền zero-shot dùng thêm biểu giá hiện hành QĐ 2892/QĐ-BCT (từ 01/11/2026; kinh doanh khác cấp trung áp trở lên: bình thường 2.829, thấp điểm 1.577, cao điểm 4.924 đ/kWh) và khung giờ QĐ 963/QĐ-BCT. Chi tiết xem `docs/DATASHEET.md` mục 3.
- **Chia tập theo thời gian** (`build_dataset.py:split_time`):
  - Tập huấn luyện (`train`): 60% đầu theo thời gian, `2018-07-01 00:00` – `2019-06-03 10:00` (7.601 giờ; độ dài mỗi tập con `ep_len = 168` giờ = 1 tuần). Chuỗi train có 9 khoảng trống >1 giờ, lớn nhất 469 giờ (468 giờ thiếu dữ liệu; `2018-08-22 01:00` → `2018-09-10 14:00`); index vẫn đơn điệu và không trùng, nhưng episode lấy mẫu ngẫu nhiên có thể bắc qua khoảng trống. Tập test liên tục.
  - Tập kiểm định (`val`): 20% kế tiếp, `2019-06-03 11:00` – `2019-09-17 09:00` (2.534 giờ; dùng để **tuning nhẹ** qua `scripts/tune_val.py`, không đụng vào tập test).
  - Tập kiểm tra (`test`): 20% cuối cùng, `2019-09-17 10:00` – `2019-12-31 23:00` (2.534 giờ; chỉ dùng để báo cáo kết quả cuối).
  - Lưu ý: `train` chứa cả hai chế độ giá (chủ yếu QĐ 4495), trong khi `val` và `test` nằm hoàn toàn dưới QĐ 648 — tỷ lệ giá giữa hai chế độ chỉ cao hơn đúng 8,36% ở mọi bậc (`2442/2254 = 1361/1256 = 4251/3923`), nên `price / max(price)` không đổi; khác biệt thực tế nằm ở `r_scale`, không phải một dịch chuyển phân phối lớn. Kịch bản giá 2026 được đánh giá riêng ở mục Độ bền.

## 4. Siêu tham số & Quy trình huấn luyện
- **Số hạt giống**: $\ge 5$ hạt giống độc lập (`seed = 0, 1, 2, 3, 4`).
- **Đường cong học**: mỗi seed được ghi qua `stable_baselines3.common.monitor.Monitor` tại `results/monitors/{algo}_seed{s}.monitor.csv`. Lưu ý cột `l` là **độ dài episode** (`168`), không phải bước tích lũy; `scripts/plot_learning.py` dùng `episode_index × 168 / 1000` làm trục x (nghìn bước). Hình có hai ô: RL thuần (custom/PPO/SAC) và biến thể bám rule/prior (BC/residual). Bốn đường tham chiếu là **reward trung bình mỗi episode 168 giờ** của baseline, tính bằng cách chạy chính sách tất định qua chính môi trường huấn luyện (SoC đầu `s0 = 150 kWh`, cùng `v_term`, `r_scale` và hạng tử shaping) trên các cửa sổ tuần của tập train; không lấy tổng `adj_cost` chia cho 45,244. Đường học có nhiễu hành động nên thấp hơn nhẹ so với baseline tất định. Số episode đầy đủ: custom/PPO/residual/BC ~1792 episode/seed (300k bước), SAC ~892 episode/seed (150k bước). Diễn giải số học dùng bản full 300k/150k, không dùng các lần chạy rút gọn.
- **Provenance**: `scripts/train_sb3.py` ghi `results/provenance.csv` một dòng cho mỗi `(algo, seed)` với commit Git, số bước, cấu hình, learning rate, train frequency, ngày chạy UTC và đường dẫn monitor/model. Toàn bộ 5 seed SAC đã được chạy lại sạch ngày `2026-12-03` trên cùng commit/cấu hình (commit `bc907a3`), thay cho các seed cũ dùng cấu hình mặc định trước khi `best_configs.json` được commit.
- **Sửa cài đặt PPO tự cài**: log-prob được tính từ action đã clip (khớp action thi hành và log-prob lúc cập nhật), khởi tạo orthogonal cho actor/critic, chuẩn hóa value target bằng thống kê chạy và denormalize khi bootstrap GAE; test OK 6 kiểm tra ratio bắt đầu bằng 1, test OK 7 kiểm tra dừng tại terminal và bootstrap ở bước cuối. Bản hiện tại **chưa** có test cho truncation xảy ra giữa buffer; phần này được ghi nhận là xấp xỉ và custom PPO chỉ dùng làm baseline tham khảo (xem mục 6). Không thêm đặc trưng `time-to-end` vì hạng tử thế năng `v_term` đã định giá SoC cuối tập.
- **Quy trình tuning**: `scripts/tune_val.py` sàng 1 seed với 30k bước (PPO/custom) và 20k bước (SAC) trên `train`, chọn cấu hình có `val_adj_cost` nhỏ nhất rồi huấn luyện lại 5 seed đầy đủ. Chi tiết: `results/val_tuning.csv`, `results/best_configs.json`.
- **Siêu tham số (đã tuning nhẹ trên `val`, dùng đúng cấu hình tốt nhất)**:
  - `PPO-SB3`: `n_steps=2048`, `batch_size=256`, `n_epochs=10`, `gamma=0.99`, `gae_lambda=0.95`, `clip_range=0.2`, `ent_coef=0.0`, `total_timesteps=300,000`.
  - `SAC-SB3`: `learning_rate=1e-4`, `buffer_size=200,000`, `batch_size=256`, `gamma=0.99`, `train_freq=1`, `gradient_steps=1`, `total_timesteps=150,000` (tức 150k lần cập nhật gradient; trong grid tuning 20k cấu hình này có `val_adj_cost = 5,5279e8`, tốt nhất; đánh giá cuối 150k trên `val` là `5,4995e8`).
  - `PPO-Custom (Phần A)`: MLP 64–64 Tanh (khởi tạo orthogonal), `log_std` khởi tạo $-0.5$, `n_steps=2048`, `batch_size=256`, `n_epochs=10`, `gamma=0.99`, `gae_lambda=0.95`, `clip_range=0.2`, `vf_coef=0.5`, `ent_coef=0.01`, `lr=3e-4`, value target chuẩn hóa bằng thống kê chạy, `total_timesteps=300,000`.
  - `PPO-Residual`: PPO/SB3 như trên, action là residual quanh rule, `α=0.25`, action head khởi tạo 0 và `log_std=-1.0`; `total_timesteps=300,000`.
  - `PPO+BC`: BC MLP 64–64 Tanh, 400 episode × 168 giờ rule có nhiễu chuẩn 0,05, 40 epoch, `val_mse≈2,55e-3`, `val_adj_cost≈5,466e8` (saving `0,690`); sau đó PPO/SB3 tinh chỉnh 300.000 bước với `log_std` khởi tạo $-1.0$.
  - **Caveat tuning**: `ent_coef=0.01` chỉ hơn `0.0` khoảng `0,04%` ở 30k bước trên `val`, nhưng ở 300k bước làm custom PPO dao động mạnh (`clip_fraction` 0,49--0,66, 3/5 seed kết thúc ở biên SoC) và kém bản cũ. Đây là bằng chứng tuning ngắn hạn không chuyển sang được ngân sách dài; phân tích chi tiết ở mục Kết quả.

## 5. Kết quả định lượng (Quantitative Analyses)
> Ghi báo cáo dạng **trung bình ± độ lệch chuẩn** trên $\ge 5$ hạt giống tại tập `test`.

| Phương pháp | Chi phí hiệu chỉnh (`adj_cost`, đ) | Tỷ lệ tiết kiệm / LP (`saving_ratio_vs_LP`) | Tỷ lệ tự tiêu thụ PV (`self_consumption`) | Số chu kỳ pin (`cycles`) |
|---|---:|---:|---:|---:|
| Không pin (`no_battery`) | $4.869\times10^8$ | `0.000` | 0.962 | 0.0 |
| Quy tắc kinh nghiệm (`rule`) | $4.530\times10^8$ | 0.882 | 0.981 | 75.0 |
| MPC dự báo (`mpc_forecast`) | $4.564\times10^8$ | 0.794 | 0.949 | 80.1 |
| PPO tự cài (300k bước) | $(4.954 \pm 0.241)\times10^8$ | $-0.223 \pm 0.629$ | $0.937 \pm 0.030$ | $45.7 \pm 30.7$ |
| PPO/SB3 (300k bước) | $(4.744 \pm 0.171)\times10^8$ | $0.326 \pm 0.447$ | $0.953 \pm 0.009$ | $33.1 \pm 42.0$ |
| SAC/SB3 (150k bước, `train_freq=1`) | $(4.608 \pm 0.026)\times10^8$ | $0.679 \pm 0.067$ | $0.944 \pm 0.007$ | $88.0 \pm 5.2$ |
| PPO residual (300k bước) | $(4.540 \pm 0.015)\times10^8$ | $0.857 \pm 0.040$ | $0.966 \pm 0.007$ | $79.5 \pm 2.2$ |
| PPO + BC (300k bước) | $(4.554 \pm 0.016)\times10^8$ | $0.821 \pm 0.041$ | $0.947 \pm 0.011$ | $80.6 \pm 4.2$ |
| Quy hoạch tuyến tính (`lp_oracle`) | $4.485\times10^8$ | `1.000` | 1.000 | 79.9 |

> **Chú thích chỉ số/ngân sách**: Bảng dùng `adj_cost = cost − v_term·(SoC_cuối − SoC_đầu)`. `run_baselines.py` in cả `cost` và `adj_cost`; ví dụ rule `cost = 4.532e8` nhưng `adj_cost = 4.530e8`, MPC `4.566e8 / 4.564e8`, LP `4.487e8 / 4.485e8`. Mọi `saving_ratio_vs_LP` đều dùng `adj_cost`. Custom/PPO/residual/BC dùng 300k bước tương tác, SAC 150k bước; **không cùng số gradient**: SAC cập nhật 1 gradient mỗi bước (150k lần), PPO cập nhật theo batch 2.048 bước. Chi tiết đầy đủ: `results/baselines_metrics.csv`.

> **Nhận xét ngắn**: Với ngân sách hạn chế và tuning nhẹ trên `val`, các tác tử học từ đầu vẫn có độ phân tán lớn giữa các seed. PPO tự cài trung bình còn tệ hơn không pin (`adj_cost` $4.954\times10^8$) vì 3/5 seed kết thúc ở biên SoC; PPO/SB3 có 2/5 seed gần như không dùng pin. SAC ổn định hơn (trung bình $4.608\times10^8$, median $4.604\times10^8$, độ lệch chuẩn $0.026\times10^8$) nhưng vẫn thua quy tắc. **PPO residual** là tác tử RL tốt nhất: trung bình $4.540\times10^8$, median $4.534\times10^8$, saving $0.857$; trung bình chỉ cao hơn rule $0.22\%$ và tốt hơn MPC dự báo ($4.564\times10^8$). **PPO + BC** đạt $4.554\times10^8$ (saving $0.821$). Tuy nhiên, trên test lịch sử 2019, **cả 5/5 seed residual và 5/5 seed BC đều thua rule**; seed tốt nhất của residual (seed 1, $4.53049958\times10^8$) vẫn cao hơn rule ($4.53042144\times10^8$) đúng $0.0017\%$. Đây là **hậu kiểm** (thêm sau khi đã xem test), không dùng để chọn mô hình hay tuyên bố vượt rule. Hai biến thể này dùng rule làm prior nên tránh được nghiệm xả cạn/đứng im; residual chỉ học phần hiệu chỉnh, BC học từ episode rule rồi PPO tinh chỉnh. Đường cong học (`report/figures/learning_curves.png`) cho thấy thưởng còn tăng ở cuối huấn luyện nhưng chưa plateau; không nên đọc giá trị trung bình như kết quả đã hội tụ.

### Độ bền (Robustness)
- **Khi sai số dự báo bức xạ thay đổi** ($\sigma \in \{0, 0.1, 0.15, 0.2, 0.3\}$): giữ policy cố định, chỉ dựng lại `pv_hat`; chi phí của PPO/SAC/custom PPO đổi dưới $0{,}5\%$ (SAC khoảng $0{,}4\%$; xem `results/robustness.csv`, `scenario = sigma=...`). Residual PPO và PPO + BC gần như bất biến vì hành vi cơ sở rule dùng phụ tải/PV hiện tại, không dùng `pv_hat`; đây là lợi thế độ bền nhưng cũng là giới hạn về khai thác dự báo. Ngược lại, SAC phản ứng rõ khi hoán vị `pv_hat` (chi phí tăng trung bình $12{,}3\%$), cho thấy policy có dùng tín hiệu dự báo dù chi phí ít thay đổi khi chỉ tăng $\sigma$. MPC dự báo là phương pháp nhạy nhất: tỷ lệ tiết kiệm giảm $0.819 \to 0.750$ khi $\sigma: 0 \to 0.3$; quy tắc và LP oracle không đổi. Các cột $\sigma$ dựng lại `pv_hat` trên toàn chuỗi rồi mới chia test (cùng quy trình với bảng chính), nên $\sigma=0{,}15$ trùng khít bảng chính; chỉ mức nhiễu thay đổi. Lưu ý đây là nhiễu log-normal quanh **oracle** PV tương lai, không phải sai số của một dự báo nhân quả; chỉ nên so sánh xu hướng tương đối.
- **Khi biểu giá điện thay đổi**: đánh giá zero-shot với QĐ 2892/QĐ-BCT (hiệu lực 01/11/2026) và khung QĐ 963/QĐ-BCT (hiệu lực 22/04/2026); chi phí tuyệt đối tăng $\approx 26{,}8\%$ cho mọi tác tử (`no_battery` $4.869\to6.174\times10^8$ đ, `lp_oracle` $4.485\to5.710\times10^8$ đ). Dưới giá 2026: rule $5.817\times10^8$ đ (saving $0.769$), MPC $5.752\times10^8$ đ ($0.909$), residual PPO $5.822\times10^8$ đ ($0.759$), PPO + BC $5.812\times10^8$ đ ($0.780$), SAC $5.890\times10^8$ đ ($0.612$). Residual/BC vẫn là RL tốt nhất nhưng MPC vượt lên; cần huấn luyện/tinh chỉnh lại trước khi triển khai với giá mới. Chi tiết: `results/robustness.csv`, `scenario = tariff_2026_zero_shot`.

## 6. Giới hạn & Rủi ro đạo đức (Limitations & Ethical Considerations)
- Dữ liệu thời tiết từ Open-Meteo là dữ liệu tái phân tích, có thể sai lệch so với cảm biến đo bức xạ tại chỗ; sản lượng PV chuẩn dùng mô hình vật lý vì chưa có số liệu biến tần thực tế.
- Phụ tải CU-BEMS là của tòa nhà trường đại học ở Bangkok (Thái Lan), không phải tòa nhà kinh doanh; đề tài dùng dữ liệu này làm **proxy** và **giả định chuyển bối cảnh** sang khách hàng kinh doanh ≥ 22 kV để áp biểu giá TOU Việt Nam (phụ tải TB ~107 kW, max ~287 kW, ~75 MWh/tháng — lớn hơn nhiều ngưỡng 2.000 kWh/tháng của TT 16/2014). Đây là bài toán proxy + transferability, **không phải case study Việt Nam thực tế**; kết quả không thể hiểu là chi phí thực tế của tòa nhà gốc.
- Tập huấn luyện kết thúc `2019-06-03 10:00` (chủ yếu giá QĐ 4495), tập kiểm định/kiểm tra nằm hoàn toàn dưới giá QĐ 648; độ lệch này được tận dụng như một kịch bản độ bền biểu giá nhưng cần nêu rõ khi báo cáo.
- Residual/BC dùng rule làm prior dựa trên phụ tải và PV **hiện tại**, không dùng dự báo tương lai. Vì vậy kết quả chứng minh hiệu quả của việc kết hợp rule với RL, không chứng minh policy khai thác tốt tín hiệu dự báo; muốn đánh giá khai thác dự báo cần thiết kế observation/rule prior khác.
- `pv_hat` là **oracle forecast có nhiễu**, không phải dự báo nhân quả (chi tiết mục 3). Kết quả vì thế là upper bound theo chất lượng dự báo; không dùng để khẳng định lợi ích triển khai thực tế. Cần thay bằng persistence/AR/Open-Meteo historical forecast và đánh giá rolling-origin trước khi triển khai.
- Chuỗi train có lỗ hổng dữ liệu (9 khoảng trống >1 giờ, lớn nhất 469 giờ, tức 468 giờ thiếu dữ liệu). Các episode lấy mẫu ngẫu nhiên có thể bắc qua khoảng trống; test liên tục nên kết quả test không bị ảnh hưởng trực tiếp, nhưng quá trình học có thể bị nhiễu.
- Custom PPO hiện dùng xấp xỉ bootstrap truncation: khi episode bị cắt giữa buffer, giá trị trạng thái cuối chưa được lưu riêng trước khi reset. Kết quả custom PPO chỉ dùng làm baseline tham khảo, không dùng cho kết luận chính; sửa đầy đủ cần lưu `V(s_T)` trước reset, cắt GAE tại biên episode và huấn luyện lại.
- Không có dữ liệu cá nhân trong bộ phụ tải tòa nhà công cộng.
