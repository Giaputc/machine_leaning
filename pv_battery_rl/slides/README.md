# Slide thuyết trình — Đề tài 15

## File chính

**`slides/de_tai_15.pptx`** — 11 slide PowerPoint 16:9, có **speaker notes** cho từng slide.

Mở bằng PowerPoint, LibreOffice Impress hoặc WPS:

```bash
xdg-open slides/de_tai_15.pptx      # Linux
# hoặc: open slides/de_tai_15.pptx  # macOS
# hoặc: start slides/de_tai_15.pptx # Windows
```

Khi trình bày, dùng **Presenter View** để đọc speaker notes và xem thời lượng ở footer.

## Tài liệu thuyết trình

Bộ tài liệu chi tiết nằm trong `slides/docs/`:

| File | Dùng khi nào |
|---|---|
| [`docs/HUONG_DAN_THUYET_TRINH.md`](docs/HUONG_DAN_THUYET_TRINH.md) | **Bản tổng hợp mới nhất**: 3 câu chốt, bảng số liệu, script 10/5/2 phút, Q&A nhanh, checklist |
| [`docs/GIOI_THIEU_DASHBOARD.md`](docs/GIOI_THIEU_DASHBOARD.md) | Giới thiệu chi tiết 8 tab dashboard: nội dung, số liệu, caveat, gợi ý khi demo |
| [`docs/TALK_TRACK.md`](docs/TALK_TRACK.md) | Script từng slide chi tiết, thời lượng, câu chuyển ý, phương án cắt còn 5/2 phút |
| [`docs/FAQ.md`](docs/FAQ.md) | Câu hỏi thường gặp khi bảo vệ: proxy Bangkok, LP, PPO lưỡng cực, residual, oracle `pv_hat`, GAE, giá 2026 |
| [`docs/DEMO_CHECKLIST.md`](docs/DEMO_CHECKLIST.md) | Checklist trước giờ, kịch bản demo 20–30 giây, fallback khi Streamlit lỗi/login |

Gợi ý: đọc `HUONG_DAN_THUYET_TRINH.md` trước để nắm khung, sau đó `TALK_TRACK.md` để tập nói,
mở `FAQ.md` khi ôn câu hỏi và `DEMO_CHECKLIST.md` trước giờ G.
Nếu bắt buộc đúng 10 phút, bỏ phần demo ở slide 10.

## Nội dung và thời lượng

| Slide | Nội dung | Thời lượng |
|---|---|---|
| 1 | Tiêu đề | — |
| 2 | Bài toán và dư địa: pin, PV, TOU; LP chỉ tiết kiệm 7,9% | 1 phút |
| 3 | Dữ liệu và giả định: proxy Bangkok, QĐ 4495/648, chia thời gian | 1 phút |
| 4 | Bài toán RL: quan sát, hành động, reward; PPO tự cài; cận LP | 1,5 phút |
| 5 | Chuẩn so sánh và tác tử: baseline, PPO, SAC, 5 seed, tuning | 1,5 phút |
| 6 | Kết quả — hình theo seed | 2,5 phút (1/2) |
| 7 | Kết quả — ba điểm: dư địa nhỏ, PPO lưỡng cực, residual thua rule 5/5 | 2,5 phút (2/2) |
| 8 | Chẩn đoán: seed đứng yên, bão hòa, phạt cuối kỳ; nguyên nhân là giả thuyết | 1 phút |
| 9 | Độ bền và giới hạn: nhiễu dự báo, giá 2026, proxy/1 tòa nhà | 1,5 phút |
| 10 | Kết luận / demo: RL thuần chưa vượt rule; residual ổn định hơn | 1 phút |
| 11 | Backup số liệu — chỉ mở khi Q&A | dự phòng |

Tổng theo outline khoảng **11 phút**. Nếu bắt buộc đúng 10 phút, bỏ phần demo ở slide 10.

## Tạo lại slide

Từ thư mục gốc repo:

```bash
pip install python-pptx matplotlib pillow pandas
python scripts/make_slides.py
```

Script đọc trực tiếp:

- `results/*_metrics.csv`
- `results/baselines_metrics.csv`
- `results/robustness_summary.csv`
- `results/robustness.csv`

và tạo lại:

- `slides/de_tai_15.pptx`
- `slides/figures/seed_cost.png`
- `slides/figures/robustness.png`

## Xuất PDF

Mở `slides/de_tai_15.pptx` bằng PowerPoint/LibreOffice Impress → **Save as PDF**.
Nếu dùng PowerPoint, chọn **Export → Create PDF/XPS**.

## Nguồn số liệu

- `results/sac_metrics.csv`
- `results/custom_ppo_metrics.csv`, `results/ppo_metrics.csv`
- `results/residual_ppo_metrics.csv`, `results/bc_ppo_metrics.csv`
- `results/baselines_metrics.csv`
- `results/robustness_summary.csv`, `results/robustness.csv`
- `results/diagnose_policy.csv`
- `results/summary_tables.txt`

## Lưu ý phương pháp

Residual PPO và PPO + BC được thêm **sau khi đã quan sát test**, nên chỉ là phân tích hậu kiểm.
Không dùng các kết quả này để chọn mô hình chính thức hoặc tuyên bố vượt rule.

Trong môi trường mô phỏng, `pv_hat` là **oracle forecast có nhiễu** (thời tiết thực tương lai
+ nhiễu log-normal `sigma=0,15`), không phải dự báo nhân quả; vì vậy kết quả là **upper bound**
theo chất lượng dự báo. Custom PPO còn dùng xấp xỉ GAE truncation giữa buffer và chỉ nên xem là
baseline tham khảo. Chi tiết trong `docs/FAQ.md` mục E và `../docs/MODEL_CARD.md`.
