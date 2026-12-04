# Slide thuyết trình — Đề tài 15

## File chính

**`slides/de_tai_15.pptx`** — 11 slide PowerPoint 16:9, có **speaker notes** cho từng slide.

```bash
xdg-open slides/de_tai_15.pptx      # Linux
# open slides/de_tai_15.pptx        # macOS
# start slides/de_tai_15.pptx       # Windows
```

Khi trình bày, dùng **Presenter View** để đọc speaker notes và xem thời lượng ở footer.

## Tài liệu thuyết trình (`slides/docs/`)

| File | Dùng khi nào |
|---|---|
| [`docs/HUONG_DAN_THUYET_TRINH.md`](docs/HUONG_DAN_THUYET_TRINH.md) | **Bản tổng hợp**: 3 câu chốt, bảng số liệu, script 10/5/2 phút, Q&A nhanh, checklist |
| [`docs/TALK_TRACK.md`](docs/TALK_TRACK.md) | Script từng slide chi tiết, câu chuyển ý, phương án cắt 5/2 phút |
| [`docs/FAQ.md`](docs/FAQ.md) | Câu hỏi bảo vệ: proxy, LP, PPO lưỡng cực, residual, oracle `pv_hat`, GAE, giá 2026 |
| [`docs/DEMO_CHECKLIST.md`](docs/DEMO_CHECKLIST.md) | Checklist trước giờ, demo 20–30 giây, fallback khi Streamlit lỗi/login |
| [`docs/GIOI_THIEU_DASHBOARD.md`](docs/GIOI_THIEU_DASHBOARD.md) | Giới thiệu chi tiết 8 tab dashboard, caveat, gợi ý demo |

Gợi ý: đọc `HUONG_DAN_THUYET_TRINH.md` trước → `TALK_TRACK.md` để tập nói → `FAQ.md` để ôn hỏi đáp → `DEMO_CHECKLIST.md` trước giờ G.

## Nội dung và thời lượng

| Slide | Nội dung | Thời lượng |
|---|---|---:|
| 1 | Tiêu đề | 0:20 |
| 2 | Bài toán và dư địa: LP chỉ tiết kiệm 7,9%, rule lấy 88,2% | 1:00 |
| 3 | Dữ liệu và giả định: proxy Bangkok, QĐ 4495/648, split thời gian, gap train | 1:00 |
| 4 | Bài toán RL: obs/action/reward, PPO, caveat `pv_hat` oracle | 1:30 |
| 5 | Chuẩn so sánh và tác tử: baseline, 5 seed, tuning, hậu kiểm | 1:30 |
| 6 | Kết quả — hình theo seed | 1:15 |
| 7 | Kết quả — ba điểm: dư địa nhỏ, PPO lưỡng cực, residual thua rule 5/5 | 1:15 |
| 8 | Chẩn đoán: đứng yên/bão hòa, clip, giả thuyết, caveat GAE | 1:00 |
| 9 | Độ bền và giới hạn: nhiễu, giá 2026 zero-shot, caveat hiển thị | 1:30 |
| 10 | Kết luận / demo: RL thuần chưa vượt rule; residual ổn định hơn | 1:00 |
| 11 | Backup số liệu — chỉ mở khi Q&A | dự phòng |

Tổng ~10:20. Nếu bắt buộc 10 phút, bỏ demo ở slide 10.

## Tạo lại slide

Từ thư mục gốc repo:

```bash
pip install python-pptx matplotlib pillow pandas
python scripts/make_slides.py
```

Script đọc `results/*_metrics.csv`, `results/baselines_metrics.csv`, `results/robustness_summary.csv`, `results/robustness.csv` và tạo lại `slides/de_tai_15.pptx`, `slides/figures/seed_cost.png`, `slides/figures/robustness.png`.

## Nguồn số liệu

- `results/baselines_metrics.csv`
- `results/custom_ppo_metrics.csv`, `results/ppo_metrics.csv`, `results/sac_metrics.csv`
- `results/residual_ppo_metrics.csv`, `results/bc_ppo_metrics.csv`
- `results/robustness_summary.csv`, `results/robustness.csv`
- `results/diagnose_policy.csv`, `results/summary_tables.txt`

## Lưu ý phương pháp

- **Residual/BC là hậu kiểm**: thêm sau khi đã xem test, không dùng để tuyên bố vượt rule.
- **`pv_hat` là oracle forecast có nhiễu** (thời tiết thực tương lai + nhiễu log-normal σ=0,15), không phải dự báo nhân quả; kết quả là **upper bound**.
- **Custom PPO** dùng xấp xỉ GAE truncation giữa buffer; chỉ baseline tham khảo.
- **Giá 2026** là biểu giá đã công bố (QĐ 2892/963), kiểm tra zero-shot, không phải dự đoán giá.

Chi tiết: `docs/FAQ.md`, `../docs/MODEL_CARD.md`.
