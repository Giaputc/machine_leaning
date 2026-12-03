# Streamlit dashboard

Dashboard tổng quan cho dự án Pin + PV + Học tăng cường.

> **Phạm vi dữ liệu:** phụ tải CU-BEMS là của một tòa nhà ở Bangkok, dùng làm
> **proxy** để kiểm tra khả năng chuyển bối cảnh (transferability) sang biểu giá
> TOU Việt Nam. Đây không phải case study đo đạc tại Việt Nam.

> **Giả định dự báo PV:** `pv_hat` trong mô phỏng là **oracle forecast có nhiễu**
> (thời tiết thực tương lai + nhiễu log-normal), không phải dự báo nhân quả. Kết quả
> là upper bound theo chất lượng dự báo; dashboard hiển thị cảnh báo này ở đầu trang.

## Chạy local

Từ thư mục dự án `pv_battery_rl/`:

```bash
pip install -r dashboard/requirements.txt
streamlit run dashboard/app.py
```

Nếu đứng ở gốc repo GitHub (`duanmachine/`), dùng:

```bash
streamlit run pv_battery_rl/dashboard/app.py
```

Nếu dùng môi trường ảo riêng:

```bash
python -m venv .venv-streamlit
source .venv-streamlit/bin/activate
pip install -r dashboard/requirements.txt
streamlit run dashboard/app.py
```

## Deploy lên Streamlit Community Cloud

1. Push repo lên GitHub (nhánh đang dùng, ví dụ `main`).
2. Vào <https://share.streamlit.io>, đăng nhập bằng GitHub.
3. Chọn **Create app** → **Yup, I have an app**.
4. Điền:
   - **Repository**: repo chứa dự án này.
   - **Branch**: nhánh muốn deploy.
   - **Main file path**: `pv_battery_rl/dashboard/app.py` (đường dẫn tính từ gốc repo GitHub).
5. Trong **Advanced settings**, chọn phiên bản Python mà Streamlit Cloud đang hỗ trợ
   (khuyến nghị 3.12 hoặc 3.13; `requirements.txt` đã có điều kiện cho Altair 5/6).
6. Bấm **Deploy**.

Sau khi push thay đổi mới, mở app → menu **⋮** → **Reboot app** để Streamlit Cloud
cài lại dependency và nạp code mới. Nếu app báo thiếu package, kiểm tra
`dashboard/requirements.txt` nằm cùng thư mục với `app.py` và xem log build.

> Streamlit Community Cloud chưa có CLI/API deploy; lần tạo app đầu tiên phải làm
> trên web. Bạn cần quyền **admin** với repo GitHub; nếu repo thuộc người khác,
> hãy fork repo trước rồi deploy từ bản fork.

Streamlit Cloud sẽ dùng `dashboard/requirements.txt` (nằm cùng thư mục với app),
nên không cần cài `stable-baselines3`/PyTorch cho dashboard. Dashboard chỉ đọc
các file đã có trong repo:

- `data/processed/hourly.csv`
- `results/*.csv`
- `report/figures/learning_curves.png`

## Dữ liệu và biểu giá

- Phụ tải: CU-BEMS (Bangkok, 2018–2019) — proxy + transferability.
- Thời tiết: Open-Meteo (bức xạ, nhiệt độ).
- Biểu giá lịch sử: QĐ 4495/QĐ-BCT và QĐ 648/QĐ-BCT.
- Biểu giá 2026 (zero-shot): QĐ 2892/QĐ-BCT (bình thường 2.829, thấp điểm
  1.577, cao điểm 4.924 đ/kWh; hiệu lực 01/11/2026) và khung giờ QĐ 963/QĐ-BCT
  (cao điểm 17:30–22:30 T2–T7; thấp điểm 00:00–06:00; Chủ nhật không cao điểm).

## Các tab

1. **Tổng quan** – KPI, bảng xếp hạng, độ phủ dữ liệu, kết luận nhanh.
2. **Dữ liệu & biểu giá** – xem theo khoảng ngày, chất lượng dữ liệu, mô tả cột,
   diễn biến tháng, phân bố giá, bảng biểu giá 2026, tải dữ liệu.
3. **So sánh phương pháp** – bảng điểm, thống kê seed, boxplot, bảng 25 seed,
   phân rã chi phí.
4. **Học & độ bền** – learning curve, nhiễu PV/phụ tải, tariff 2026, bản đồ độ bền,
   importance và mức thay đổi hành động.
5. **Mô phỏng nhanh** – rule-based, cân bằng năng lượng, trao đổi lưới, chi phí ngày,
   tải kết quả.
6. **Phân tích chuyên sâu** – sai số dự báo PV/phụ tải, scatter thực tế–dự báo,
   cơ cấu giá, đường cong thời lượng, heatmap độ phủ, tương quan.
7. **Mô hình & siêu tham số** – kiến trúc, reward, cấu hình tốt nhất, grid tuning,
   BC learning curve, ngân sách huấn luyện và giới hạn.
8. **Quản trị** – kiểm tra dữ liệu/kết quả/seed/schema, SHA-256, tải xuống,
   môi trường chạy, xoá cache và đăng xuất.

## Tab Quản trị

Dashboard có tab **Quản trị** để kiểm tra dữ liệu, kết quả, seed, môi trường chạy
và tải xuống. Tab này yêu cầu mật khẩu, đọc từ Streamlit secrets hoặc biến môi
trường — không lưu mật khẩu trong mã nguồn.

### Chạy local

Cách 1: dùng biến môi trường (nhanh):

```bash
export DASHBOARD_ADMIN_PASSWORD='mat-khau-cua-ban'
streamlit run dashboard/app.py
```

Cách 2: tạo file `.streamlit/secrets.toml` tại thư mục bạn chạy Streamlit.
Nếu chạy lệnh từ `pv_battery_rl/`:

```bash
mkdir -p .streamlit
cat > .streamlit/secrets.toml <<'EOF'
[admin]
password = "mat-khau-cua-ban"
EOF
```

Nếu chạy lệnh từ thư mục `dashboard/`, đặt file tại
`dashboard/.streamlit/secrets.toml`.

### Streamlit Community Cloud

Vào **App settings → Secrets**, thêm:

```toml
[admin]
password = "mat-khau-cua-ban"
```

Sau đó mở tab **Quản trị**, nhập mật khẩu. Nếu chưa cấu hình, tab này chỉ hiển
thị hướng dẫn và không cho truy cập.

> Đây là lớp bảo vệ đơn giản cho dashboard demo, không thay thế SSO/phân quyền
> đầy đủ. Không đặt dữ liệu nhạy cảm trong repo công khai.

## Lưu ý

- Không cần `results/models/` cho dashboard.
- Nếu muốn dashboard chạy model RL thật, cần thêm model vào repo hoặc tải từ
  nơi khác; khi đó cần bổ sung `torch`/`stable-baselines3` vào requirements.
- Dashboard hiện dùng rule-based simulation để minh họa, không thay thế kết quả
  đánh giá RL trong báo cáo.
- `secrets.toml` đã được thêm vào `.gitignore`; không commit mật khẩu.
