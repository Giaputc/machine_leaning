# Slide thuyết trình — Đề tài 15

## Mở slide

Mở trực tiếp file `slides/index.html` bằng trình duyệt (Chrome/Edge/Firefox):

```bash
xdg-open slides/index.html      # Linux
# hoặc: open slides/index.html  # macOS
# hoặc: start slides/index.html # Windows
```

Slide tự chứa CSS/JS, **không cần cài LaTeX**, không cần Internet (trừ khi ảnh learning curve bị di chuyển khỏi repo).

## Điều khiển

| Phím / thao tác | Chức năng |
|---|---|
| `→`, `Space`, `PageDown` | Slide tiếp theo |
| `←`, `PageUp` | Slide trước |
| `Home` / `End` | Slide đầu / cuối |
| `F` | Bật/tắt toàn màn hình |
| Nút `←` / `→` góc phải dưới | Chuyển slide |

## Xuất PDF

Cách nhanh nhất: mở file bằng Chrome/Edge → `Ctrl+P` → chọn **Save as PDF**.
CSS đã có chế độ in 16:9; nên chọn **Landscape** và bỏ header/footer.

## Nội dung

15 slide:

1. Tiêu đề
2. Nội dung trình bày
3. Bài toán pin–PV–TOU
4. Dữ liệu Bangkok: proxy + transferability
5. Biểu giá lịch sử và 2026
6. Mô hình hệ thống
7. Phương pháp: PPO, SAC, residual, BC
8. Chia tập 60/20/20 và 5 seed
9. Bảng kết quả chính
10. Learning curve
11. Độ bền theo nhiễu dự báo
12. Độ bền theo biểu giá 2026
13. Importance của tín hiệu dự báo
14. Kết luận và giới hạn
15. Q&A

## Nguồn số liệu

Các số trong slide lấy từ:

- `results/sac_metrics.csv`
- `results/baselines_metrics.csv`
- `results/robustness_summary.csv`
- `results/importance.csv`
- `results/summary_tables.txt`
- `report/figures/learning_curves.png`

Khi cập nhật kết quả, chạy lại các script trong `scripts/` rồi sửa số tương ứng trong `slides/index.html`.
