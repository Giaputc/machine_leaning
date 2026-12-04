# Giới thiệu chi tiết Dashboard (8 tab)

> Dashboard Streamlit: `https://6b07116c66226db3006ed3da.streamlit.app/`  
> Bản app hiện tại đọc trực tiếp từ `data/processed/` và `results/`, không dùng số liệu giả cho phần báo cáo.  
> Ứng dụng có thể yêu cầu đăng nhập (private) trên Streamlit Cloud; nếu bị redirect sang trang đăng nhập, hãy đăng nhập trước hoặc mở bản public nếu đã bật chia sẻ.

## 0) Lưu ý đầu trang (xuất hiện ở mọi tab)

Ở đầu trang có khối cảnh báo:

- **Giả định dự báo PV (quan trọng)**: trong mô phỏng, `pv_hat` là **oracle forecast có nhiễu** (tính từ thời tiết thực tương lai + nhiễu log-normal). Kết quả là **upper bound** theo chất lượng dự báo, không dùng để khẳng định hiệu quả triển khai thực tế.
- `load_hat` là persistence từ quá khứ nên nhân quả.
- Gợi ý xem thêm: **Mô hình & siêu tham số → Giới hạn**.

**Khi thuyết trình/demo:** nên nhắc cảnh báo này trong 5–10 giây đầu (nhất là khi mở tab **Tổng quan**) để tránh hiểu sai kết quả.

---

## 1) Tab “Tổng quan”

**Mục đích:** trình bày bức tranh chung nhanh nhất cho hội đồng/khán giả.

### Phần header/sidebar
- Bên trái hiển thị nguồn dữ liệu (CU-BEMS proxy, Open-Meteo, biểu giá lịch sử QĐ 4495/648, biểu giá 2026 QĐ 2892/963 zero-shot).
- Phạm vi dữ liệu báo cáo: **2018-07-01 → 2019-12-31**.
- Có nhắc: “CU-BEMS là proxy để kiểm tra transferability, không phải case study đo đạc tại Việt Nam”.
- Sidebar có mục quản trị (nếu chưa cấu hình mật khẩu sẽ có cảnh báo).

### Các nội dung chính
1. **KPI chính (4 ô metric)**
- `PPO residual (tốt nhất RL)`: **4.540 × 10⁸ đ** (85.7% so với LP)
- `Quy tắc kinh nghiệm`: **4.530 × 10⁸ đ** (88.2% so với LP)
- `MPC dự báo`: **4.564 × 10⁸ đ** (79.4% so với LP)
- `Best RL vs rule`: **+0.22%** (chi phí cao hơn rule)

2. **Chỉ số bổ sung**
- `LP Oracle (cận dưới)`: **4.485 × 10⁸ đ**
- `Không pin (mốc)`: **4.869 × 10⁸ đ**
- `Best RL vs không pin`: **6.8%** tiết kiệm
- `Quy mô thực nghiệm`: **25 seed-runs, 5 tác tử RL**

3. **Kết luận nhanh (text)**
- Nhấn mạnh: **PPO residual tốt nhất RL**, vượt MPC dự báo nhưng chỉ gần rule (~0.22%).
- Nhấn mạnh: **RL thuần chưa ổn định** bằng residual/BC (nhiều seed yếu rơi biên SoC).
- Nhấn mạnh: ưu thế residual/BC đến từ **rule prior**, không phải khai thác dự báo tốt hơn rule.

4. **Bảng xếp hạng nhanh**
- Bảng tóm tắt theo thứ tự phương pháp (đọc cùng ý nghĩa cột/cost/saving trong bảng).

5. **Độ phủ dữ liệu**
- Số giờ: **12,669**
- Bắt đầu: **2018-07-01**
- Kết thúc: **2019-12-31**
- Ô thiếu: **0** (theo hiển thị trong phần này)

6. **Bức tranh tổng thể (chart)**
- Biểu đồ tỷ lệ tiết kiệm so với LP (range từ âm đến gần 100% tùy phương pháp).

7. **Đường cong học**
- Hiển thị learning curve/visual liên quan (phần tổng quan có mục này).

### Gợi ý dùng trong demo (20–30 giây)
- 8–10 giây: đọc 4 KPI đầu + nhắc cảnh báo oracle.
- 8–10 giây: chỉ bảng xếp hạng/bức tranh tổng thể để nhấn “RL thuần chưa vượt rule”.
- 3–5 giây: kết luận “residual gần rule nhưng là hậu kiểm/ưu thế từ prior”.

---

## 2) Tab “Dữ liệu & biểu giá”

**Mục đích:** cho thấy dữ liệu đầu vào, chất lượng dữ liệu, biểu giá và các cảnh báo phạm vi dữ liệu.

### Nội dung chính quan sát được
1. **Khối mô tả nguồn và phạm vi**
- Nguồn dữ liệu, proxy, date range, nhấn mạnh không phải case study Việt Nam.

2. **Khối “Dữ liệu theo giờ”**
- Chọn khoảng thời gian (ví dụ mẫu: 2018-07-01 → 2018-07-07).
- KPI nhanh theo khoảng: số giờ, phụ tải TB, PV TB, giá TB.
- Biểu đồ:
  - Phụ tải và PV theo thời gian.
  - Giá điện TOU theo thời gian.
  - Phụ tải/PV trung bình theo giờ.
  - Giá điện trung bình theo giờ.

3. **Ghi chú xử lý dữ liệu**
- “Dữ liệu đã qua xử lý…” nhấn rõ dùng CU-BEMS proxy, Open-Meteo, dự báo load/PV, biểu giá EVN theo ngày; `--synthetic` không dùng cho báo cáo.

4. **Biểu giá 2026 (zero-shot)**
- QĐ 2892/QĐ-BCT từ 01/11/2026, kinh doanh khác cấp trung áp trở lên (chưa VAT), khung giờ QĐ 963/QĐ-BCT từ 22/04/2026.
- Là kịch bản zero-shot, không retrain.
- Nhắc chi phí tuyệt đối tăng khoảng **26.8%** so với biểu giá lịch sử.

5. **Chất lượng dữ liệu toàn bộ (có thể mở rộng)**
- Phần kiểm tra chi tiết dữ liệu.

6. **Cảnh báo quan trọng về khoảng trống dữ liệu**
- Có **9 khoảng trống > 1 giờ**, lớn nhất **469 giờ** (tương đương **468 giờ thiếu dữ liệu**).
- Test 2019 liên tục, nhưng train có lỗ hổng nên episode lấy mẫu ngẫu nhiên có thể bắc qua gap.

7. **Diễn biến theo tháng**
- Biểu đồ trung bình theo tháng cho load/pv/giá (nhắc tháng đầu/cuối có thể chưa đủ ngày).

8. **Phân bố giá trong khoảng đã chọn**
- Histogram phân bố giá (đ/kWh) trong cửa sổ đang chọn.

9. **Tải dữ liệu khoảng đã chọn (CSV)**
- Có nút/tính năng export để tra cứu.

### Gợi ý dùng trong demo
- Nêu nhanh: proxy Bangkok + biểu giá VN là **transferability test**.
- Nhấn cảnh báo 9 gap (giải thích test sạch nhưng train có gap).
- Mở nhanh biểu đồ giá 2026 để dẫn sang phần độ bền.

---

## 3) Tab “So sánh phương pháp”

**Mục đích:** so sánh các phương pháp theo chi phí hiệu chỉnh, phân phối theo seed, đối đầu trực tiếp.

### Nội dung chính (theo cấu trúc tab)
- So sánh chi phí hiệu chỉnh giữa baseline/RL/hậu kiểm.
- Thống kê theo seed (mean/std/min/max/saving… tùy bảng).
- Đối đầu trực tiếp theo seed để thấy phương sai giữa các run.

### Điểm cần nói khi demo
- Nhấn “không chọn seed đẹp”: phải nhìn cả phân phối 5 seed.
- PPO/SAC/custom có phương sai khác nhau; residual/BC bám rule hơn.
- Residual tốt hơn MPC dự báo nhưng **vẫn chưa vượt rule** trên test lịch sử.

---

## 4) Tab “Học & độ bền”

**Mục đích:** xem đường cong học, đánh giá độ bền theo nhiễu dự báo và theo kịch bản biểu giá 2026.

### Nội dung chính
- **Đường cong học** (train/monitor), lưu ý chưa plateau rõ ở nhiều trường hợp.
- **Độ bền**:
  - Kịch bản nhiễu sigma (vd 0 → 0.3) cho các tác tử.
  - Kịch bản `tariff_2026_zero_shot`.
  - Ghi chú SAC nhạy hơn với biến đổi dự báo; residual/BC gần phẳng vì bám rule.

### Điểm cần nói khi demo
- SAC có phản ứng rõ khi tín hiệu dự báo bị thay đổi (như đã ghi trong tài liệu/robustness).
- Residual/BC “bền” hơn về chi phí nhưng đó là do bám rule, chưa chứng minh khai thác dự báo tốt.
- Giá 2026 là zero-shot, chưa retrain nên không kết luận triển khai trực tiếp.

---

## 5) Tab “Mô phỏng nhanh”

**Mục đích:** chạy/simulate nhanh rule-based hoặc một số kịch bản minh họa theo khoảng thời gian.

### Nội dung chính
- Chọn khoảng thời gian.
- Chạy mô phỏng rule-based (hoặc chế độ minh họa có trong tab).
- Xem kết quả cân bằng năng lượng, hành động pin, chi phí theo kịch bản.

### Điểm cần nói khi demo
- Chỉ mở nếu bị hỏi “chạy thế nào”, không nên dành nhiều thời gian.
- Nhấn đây là minh họa/tra cứu nhanh, không thay thế đánh giá đầy đủ 5 seed trên test.

---

## 6) Tab “Phân tích chuyên sâu”

**Mục đích:** các hình/phân tích dữ liệu nâng cao (forecast quality, giá, tương quan, mùa vụ...).

### Nội dung chính (theo nhóm phân tích)
- Chất lượng dự báo và sai số liên quan.
- Cơ cấu biểu giá, đường cong thời lượng.
- Độ phủ/mùa vụ.
- Tương quan các tín hiệu.

### Điểm cần nói khi demo
- Nên tránh mở quá lâu; chỉ vào khi được hỏi kỹ thuật.
- Liên hệ lại caveat `pv_hat` là oracle có nhiễu nên đánh giá forecast trong môi trường mô phỏng khác với triển khai thực tế.

---

## 7) Tab “Mô hình & siêu tham số”

**Mục đích:** trình bày kiến trúc, cấu hình tuning, ngân sách huấn luyện và giới hạn.

### Nội dung chính quan sát được
1. **Kiến trúc và tín hiệu**
- Quan sát 19 chiều, action [-1,1] tương ứng ±100 kW, thông tin mạng/policy/value, reward shaping/residual/BC như mô tả.
- Dữ liệu chia train/val/test theo thời gian.

2. **Cấu hình tốt nhất sau tuning**
- Bảng/khối cấu hình đã chọn (custom PPO/PPO/SAC theo `best_configs.json`).

3. **Grid tuning trên validation**
- Biểu đồ/visualization các cấu hình tuning (val_adj_cost).

4. **BC learning curve**
- Learning curve của BC (train/val MSE theo bước/epoch trong chế độ hiển thị).

5. **Ngân sách huấn luyện**
- Bảng tóm tắt số bước, số seed, chế độ cập nhật (đặc biệt nhắc PPO vs SAC).

6. **Giới hạn cần đọc cùng kết quả** (rất quan trọng)
- Thời tiết là tái phân tích Open-Meteo, không phải cảm biến tại chỗ.
- CU-BEMS Bangkok là proxy, giả định áp biểu giá VN là transferability.
- `pv_hat` là oracle forecast có nhiễu → upper bound; cần dự báo nhân quả + rolling-origin nếu triển khai thực tế.
- Train có **9 khoảng trống > 1 giờ** (lớn nhất **469 giờ**, tức 468 giờ thiếu dữ liệu), test liên tục.
- Residual/BC dựa rule prior (load/PV hiện tại) → chứng minh hybrid, không chứng minh khai thác dự báo tốt.
- **Custom PPO dùng xấp xỉ bootstrap truncation giữa buffer** → chỉ nên coi là baseline tham khảo.
- Learning curve chưa plateau rõ → không đọc kết quả trung bình như đã hội tụ.
- Giá 2026 là zero-shot, chưa retrain (MPC vượt trong kịch bản này).

### Gợi ý dùng trong demo
- Khi bị hỏi “tại sao PPO/SAC khác nhau?”, vào đây để nói ngân sách và cập nhật gradient.
- Khi bị hỏi “kết luận có chắc không?”, trích mục Giới hạn và nói rõ phạm vi.

---

## 8) Tab “Quản trị”

**Mục đích:** kiểm tra vận hành, dữ liệu, seed, file kết quả (dành cho người triển khai/kiểm tra).

### Nội dung chính
- Đăng nhập quản trị (nếu chưa cấu hình mật khẩu sẽ có cảnh báo).
- Các kiểm tra: schema dữ liệu, seed/baseline, file kết quả, tải xuống phục vụ kiểm tra.

### Lưu ý khi trình bày
- **Không mở trước khán giả** nếu không cần, vì có thể yêu cầu mật khẩu.
- Chỉ mở khi bị hỏi về “làm sao kiểm tra tính tái lập” hoặc “repo có đủ file kết quả không”.

---

## Gợi ý kịch bản dùng dashboard trong 30 giây
1. **Tổng quan (10s):** đọc KPI + cảnh báo oracle + câu “RL thuần chưa vượt rule”.
2. **So sánh phương pháp (10s):** chỉ phân phối seed để chống cherry-pick.
3. **Học & độ bền hoặc Mô hình & Giới hạn (10s):** nhấn caveat 2026 zero-shot và/hoặc giới hạn cài đặt (GAE truncation, gap dữ liệu).

---

## Danh sách caveat phải nhắc khi dùng dashboard
- `pv_hat` là oracle có nhiễu → kết quả upper bound.
- Residual/BC là hậu kiểm và thua rule 5/5 seed trên test lịch sử.
- Custom PPO là baseline tham khảo do xấp xỉ truncation GAE.
- Train có 9 gap > 1h; test liên tục.
- Giá 2026 là zero-shot, chưa retrain.