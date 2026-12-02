# Streamlit dashboard

Dashboard tổng quan cho dự án Pin + PV + Học tăng cường.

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

1. Push repo lên GitHub (nhánh đang dùng, ví dụ `giap/main`).
2. Vào <https://share.streamlit.io>, đăng nhập bằng GitHub.
3. Chọn **Create app** → **Yup, I have an app**.
4. Điền:
   - **Repository**: repo chứa dự án này.
   - **Branch**: nhánh muốn deploy.
   - **Main file path**: `pv_battery_rl/dashboard/app.py` (đường dẫn tính từ gốc repo GitHub).
5. Trong **Advanced settings**, chọn Python 3.12 (mặc định hiện tại) hoặc 3.11.
6. Bấm **Deploy**.

> Streamlit Community Cloud chưa có CLI/API deploy; lần tạo app đầu tiên phải làm
> trên web. Bạn cần quyền **admin** với repo GitHub; nếu repo thuộc người khác,
> hãy fork repo trước rồi deploy từ bản fork.

Streamlit Cloud sẽ dùng `dashboard/requirements.txt` (nằm cùng thư mục với app),
nên không cần cài `stable-baselines3`/PyTorch cho dashboard. Dashboard chỉ đọc
các file đã có trong repo:

- `data/processed/hourly.csv`
- `results/*.csv`
- `report/figures/learning_curves.png`

## Lưu ý

- Không cần `results/models/` cho dashboard.
- Nếu muốn dashboard chạy model RL thật, cần thêm model vào repo hoặc tải từ
  nơi khác; khi đó cần bổ sung `torch`/`stable-baselines3` vào requirements.
- Dashboard hiện dùng rule-based simulation để minh họa, không thay thế kết quả
  đánh giá RL trong báo cáo.
