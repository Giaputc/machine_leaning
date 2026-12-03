# Báo cáo LaTeX

## Cấu trúc

- `main.tex` — bản báo cáo tổng hợp **đầy đủ Phần A–D + phụ lục**.
  Nội dung Phần A/B/C đã được trích từ hai file standalone bên dưới và gộp vào `main.tex`.
- `phan_a.tex` — bản standalone Phần A (cài đặt), có preamble riêng.
- `phan_b_c.tex` — bản standalone Phần B + C (chứng minh/bài tập), có preamble riêng.
- `figures/learning_curves.png` — hình đường cong học dùng trong Phần D.

## Biên dịch

Khuyến nghị dùng `pdflatex` (hỗ trợ T5/vietnamese):

```bash
cd report
pdflatex main.tex
pdflatex main.tex       # lần 2 để cập nhật mục lục/tham chiếu
```

Hoặc:

```bash
cd report
latexmk -pdf main.tex
```

Nếu muốn biên dịch riêng từng phần:

```bash
pdflatex phan_a.tex
pdflatex phan_b_c.tex
```

## Trước khi nộp

Điền các placeholder còn lại trong `main.tex`:

- `[Họ và tên SV 1 -- MSSV]`, `[Họ và tên SV 2 -- MSSV]`, `[Họ và tên SV 3 -- MSSV]`
- `[ĐIỀN PHÂN CÔNG]` cho 3 thành viên

Các số liệu, bảng kết quả, ngày split và biểu giá 2026 đã được đồng bộ với `results/` và `docs/`.
