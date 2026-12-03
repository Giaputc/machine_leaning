# Demo checklist — Dashboard Streamlit

> Demo chỉ nên kéo dài **20–30 giây**. Mục tiêu là chứng minh dashboard đọc kết quả thật từ
> `results/`, không phải trình diễn lại toàn bộ báo cáo. Nếu app lỗi, bỏ demo ngay và dùng
> slide 6/7/9.

## 1. Đường dẫn

```text
https://6b07116c66226db3006ed3da.streamlit.app/
```

App có thể ở chế độ **private** và trả về trang login. Đây không phải lỗi code; kiểm tra
quyền chia sẻ của app hoặc đăng nhập bằng tài khoản có quyền trước giờ thuyết trình.

## 2. Trước giờ 5 phút

- [ ] Mở URL bằng tab riêng; đăng nhập nếu app yêu cầu.
- [ ] Chờ app load xong tab **Tổng quan**; nếu app “sleep”, bấm **Wake up** và đợi 30–60 giây.
- [ ] Kiểm tra bảng xếp hạng có **LP 4,485**, **rule 4,530**, **SAC 4,608** (đơn vị `×10⁸ đ`).
- [ ] Xác nhận cảnh báo **oracle `pv_hat`** hiện đầu trang; không ẩn cảnh báo này khi demo.
- [ ] Mở thử tab **So sánh phương pháp** và **Học & độ bền**; xác nhận biểu đồ render.
- [ ] Đóng tab **Quản trị**; không bấm trước mặt khán giả vì cần mật khẩu.
- [ ] Đặt zoom 100–110%, ẩn bookmark, tắt thông báo.
- [ ] Mở sẵn slide 9 hoặc slide 10 để quay lại nhanh.
- [ ] Có backup: `slides/de_tai_15.pptx` và `slides/figures/seed_cost.png`,
      `slides/figures/robustness.png`.
- [ ] Mở sẵn `slides/docs/HUONG_DAN_THUYET_TRINH.md` nếu cần nhắc số liệu.

## 3. Kịch bản demo 20–30 giây

### Bước 1 — Tổng quan (8–10 giây)

Mở tab **Tổng quan**, chỉ vào bảng xếp hạng và cảnh báo đầu trang:

> “Đây là dashboard đọc trực tiếp từ thư mục `results/`, không phải số nhập tay. Cảnh báo
> đầu trang nhắc rằng `pv_hat` là **oracle có nhiễu**, nên đây là **upper bound** theo chất
> lượng dự báo. LP là cận dưới **4,485**; rule **4,530**; SAC **4,608**.”

### Bước 2 — So sánh phương pháp (8–10 giây)

Chuyển sang tab **So sánh phương pháp**, chỉ vào boxplot/bảng seed:

> “Tab này cho thấy từng seed, không chỉ trung bình. PPO trải rộng; SAC sát nhau hơn nhưng
> vẫn trên rule; residual bám rule nhưng không seed nào vượt.”

### Bước 3 — Học & độ bền (8–10 giây)

Chuyển sang tab **Học & độ bền**, chỉ vào phần giá 2026:

> “Dưới giá 2026 zero-shot, MPC vượt lên; SAC tụt còn **0,612**; residual vẫn dưới rule.
> Đây là lý do nhóm nói cần retrain nếu triển khai với giá hiện hành.”

### Bước 4 — Kết thúc (3–5 giây)

Quay lại slide 10:

> “Dashboard chỉ để tra cứu; kết luận vẫn là RL thuần chưa vượt rule trong bài toán này.”

## 4. Nếu được hỏi sâu

| Tab | Có thể chỉ | Ý chính |
|---|---|---|
| Tổng quan | KPI, bảng xếp hạng, độ phủ dữ liệu | Bức tranh tổng, không sa vào chi tiết; nhắc cảnh báo oracle `pv_hat` |
| Dữ liệu & biểu giá | Bảng giá 2026, ghi chú proxy, cảnh báo 9 gap | Nói rõ Bangkok là proxy, không phải Việt Nam; test liên tục nhưng train có gap |
| So sánh phương pháp | Boxplot, bảng 25 seed, phân rã chi phí | Phương sai giữa seed là điểm chính |
| Học & độ bền | Learning curve, nhiễu, tariff 2026 | SAC nhạy hơn với giá mới; residual/BC bám rule |
| Mô phỏng nhanh | Rule-based, cân bằng năng lượng | Chỉ mở nếu hỏi “chạy thế nào” |
| Mô hình & siêu tham số | Kiến trúc, reward, config, ngân sách | Giải thích PPO/SAC, không mở bảng quá lâu |
| Quản trị | Kiểm tra dữ liệu/kết quả/seed | Chỉ mở khi được hỏi; cần mật khẩu |

**Không mở** tab **Phân tích chuyên sâu** trừ khi bị hỏi trực tiếp; tab này nhiều hình, dễ
làm mất thời gian.

## 5. Fallback khi app không mở

| Tình huống | Xử lý |
|---|---|
| Trang login / 303 | Nói “app đang yêu cầu đăng nhập”, bỏ demo, dùng slide 6/7/9. Không debug. |
| App “sleep” | Bấm **Wake up**, đợi tối đa 20–30 giây; quá thời gian thì bỏ. |
| Lỗi tải dữ liệu | Chuyển sang slide 6/7/9; nói dashboard đọc từ `results/`. |
| Mạng yếu | Dùng ảnh trong PPTX; không chia sẻ màn hình nếu lag. |
| Không có mạng | Chỉ dùng PPTX; slide 11 có bảng backup. |

**Câu nói khi bỏ demo:**

> “Phần demo dashboard đang yêu cầu đăng nhập, nhưng toàn bộ số liệu trên slide được sinh
> trực tiếp từ `results/`; em xin tiếp tục với hình kết quả.”

Không xin lỗi quá lâu và không thử sửa app trước khán giả.

## 6. Sau demo

- [ ] Quay lại slide 10, không để dashboard mở.
- [ ] Tắt chia sẻ màn hình nếu không cần.
- [ ] Kiểm tra âm thanh/câu hỏi trước khi chuyển Q&A.
- [ ] Nếu bị hỏi số chi tiết, mở slide 11 hoặc `FAQ.md`, không mở dashboard tiếp.

## 7. Checklist kỹ thuật trước khi rời khỏi máy

- [ ] `results/sac_metrics.csv`, `results/baselines_metrics.csv`,
      `results/robustness_summary.csv` tồn tại.
- [ ] Dashboard không hiện lỗi `FileNotFoundError`.
- [ ] Tab **Tổng quan** và **So sánh phương pháp** tải dưới 10 giây.
- [ ] Có ít nhất một ảnh backup của hình seed và robustness.
- [ ] Không lưu mật khẩu dashboard trong file thuyết trình.
