# Giới thiệu Dashboard Streamlit (8 tab)

> Dashboard: `https://6b07116c66226db3006ed3da.streamlit.app/`  
> Đọc dữ liệu từ `data/processed/` và `results/`, không dùng số liệu giả cho phần báo cáo.  
> App có thể yêu cầu đăng nhập (private). Nếu redirect sang login, đăng nhập trước hoặc dùng fallback slide.

## 0. Cảnh báo đầu trang (mọi tab)

Dashboard hiển thị cảnh báo: **`pv_hat` là oracle forecast có nhiễu** (thời tiết thực tương lai + nhiễu log-normal), nên kết quả là **upper bound** theo chất lượng dự báo, không dùng để khẳng định hiệu quả triển khai thực tế. `load_hat` là persistence nhân quả.

**Khi demo:** nhắc cảnh báo này trong 5–10 giây đầu.

## 1. Tổng quan

**Mục đích:** bức tranh chung nhanh nhất.

- **KPI chính**: PPO residual 4,540 (85,7% LP), rule 4,530 (88,2%), MPC 4,564 (79,4%), best RL vs rule +0,22%.
- **Bổ sung**: LP 4,485, không pin 4,869, best RL vs không pin 6,8%, 25 seed-runs/5 tác tử RL.
- **Kết luận nhanh**: residual tốt nhất nhóm RL nhưng chỉ gần rule (~0,22%) và là **hậu kiểm, thua 5/5 seed**. RL thuần chưa ổn định.
- **Bảng xếp hạng / biểu đồ saving / learning curve / độ phủ dữ liệu**.

**Demo 10s:** đọc KPI + cảnh báo oracle + “RL thuần chưa vượt rule”.

## 2. Dữ liệu & biểu giá

**Mục đích:** dữ liệu đầu vào, chất lượng, biểu giá, cảnh báo phạm vi.

- Nguồn: CU-BEMS Bangkok (proxy), Open-Meteo, biểu giá VN QĐ 4495/648; 2026 zero-shot QĐ 2892/963.
- Phạm vi: 2018-07-01 → 2019-12-31, 12.669 giờ hợp lệ / 13.176 giờ.
- Biểu đồ: load/PV/giá theo thời gian, trung bình theo giờ, phân bố giá, diễn biến theo tháng.
- **Biểu giá 2026**: QĐ 2892/QĐ-BCT + QĐ 963/QĐ-BCT, **biểu giá đã công bố, zero-shot, không retrain**; chi phí tuyệt đối tăng ~26,8%.
- **Cảnh báo gap**: 9 khoảng trống > 1 giờ, lớn nhất 469 giờ (468 giờ thiếu); test liên tục, train có gap.

**Demo:** nhấn proxy + transferability, gap train, 2026 là zero-shot.

## 3. So sánh phương pháp

**Mục đích:** so sánh chi phí hiệu chỉnh, phân phối seed, đối đầu trực tiếp.

- Bảng/boxplot theo seed (mean/std/min/max/saving).
- Đối đầu theo seed để thấy phương sai.
- Phân rã chi phí.

**Demo:** “không chọn seed đẹp”; PPO trải rộng, SAC ổn định hơn nhưng trên rule, residual bám rule nhưng thua 5/5 seed.

## 4. Học & độ bền

**Mục đích:** learning curve, nhiễu dự báo, kịch bản biểu giá 2026.

- Learning curve train/monitor; chưa plateau rõ ở nhiều trường hợp.
- Nhiễu σ 0→0.3: SAC 0,693→0,642; residual/BC gần phẳng vì bám rule.
- `tariff_2026_zero_shot`: MPC 0,909 > BC 0,780 > rule 0,769 > residual 0,759 > SAC 0,612.
- SAC có dùng tín hiệu dự báo (hoán vị `pv_hat` làm chi phí tăng ~12,3%).

**Demo:** 2026 là biểu giá đã công bố, zero-shot; MPC bền hơn khi chưa retrain.

## 5. Mô phỏng nhanh

**Mục đích:** chạy minh họa rule-based/kịch bản nhanh theo khoảng thời gian.

- Chọn khoảng thời gian, chạy mô phỏng, xem cân bằng năng lượng/hành động pin/chi phí.
- Chỉ mở nếu bị hỏi “chạy thế nào”; không thay thế đánh giá 5 seed.

## 6. Phân tích chuyên sâu

**Mục đích:** phân tích dữ liệu nâng cao (forecast quality, giá, tương quan, mùa vụ).

- Nhiều hình, dễ mất thời gian. Chỉ mở khi bị hỏi kỹ thuật.
- Liên hệ caveat `pv_hat` oracle có nhiễu.

## 7. Mô hình & siêu tham số

**Mục đích:** kiến trúc, tuning, ngân sách huấn luyện, giới hạn.

- Obs 19 chiều, action [-1,1]=±100kW, reward/BC/residual.
- Config tốt nhất sau tuning (`best_configs.json`), grid validation, BC learning curve.
- Ngân sách: PPO 300k bước; SAC 150k bước, 150k lần cập nhật gradient.
- **Giới hạn cần đọc cùng kết quả**:
  - Open-Meteo tái phân tích, không phải cảm biến tại chỗ.
  - CU-BEMS Bangkok là proxy, transferability.
  - `pv_hat` oracle có nhiễu → upper bound; cần dự báo nhân quả + rolling-origin.
  - Train 9 gap >1h (lớn nhất 469h); test liên tục.
  - Residual/BC bám rule prior → hybrid, không chứng minh khai thác dự báo tốt.
  - **Custom PPO xấp xỉ GAE truncation giữa buffer** → baseline tham khảo.
  - Learning curve chưa plateau rõ.
  - Giá 2026 zero-shot, chưa retrain.

## 8. Quản trị

**Mục đích:** kiểm tra vận hành, dữ liệu, seed, file kết quả.

- Cần mật khẩu. **Không mở trước khán giả** trừ khi hỏi tái lập/đủ file.

## Kịch bản demo 30 giây

1. **Tổng quan (10s):** KPI + cảnh báo oracle + “RL thuần chưa vượt rule”.
2. **So sánh phương pháp (10s):** phân phối seed, chống cherry-pick.
3. **Học & độ bền (10s):** giá 2026 zero-shot đã công bố + caveat.

## Caveat phải nhắc

- `pv_hat` là oracle có nhiễu → upper bound.
- Residual/BC là hậu kiểm và thua rule 5/5 seed.
- Custom PPO là baseline tham khảo do xấp xỉ GAE truncation.
- Train có 9 gap >1h; test liên tục.
- Giá 2026 là biểu giá đã công bố, zero-shot, chưa retrain — **không phải dự đoán giá**.
