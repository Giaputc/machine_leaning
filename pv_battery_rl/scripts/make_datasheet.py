
import datetime as dt
import os
import sys
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import config


def describe_series(s: pd.Series, freq="1h"):
    full = pd.date_range(s.index.min(), s.index.max(), freq=freq)
    s = s.reindex(full)
    return dict(start=str(full[0]), end=str(full[-1]), n=len(s), valid=int(s.notna().sum()),
                missing_pct=100 * float(s.isna().mean()), mean=float(s.mean()), max=float(s.max()),
                weeks=len(full) / 168)


def main(out="docs/DATASHEET.md"):
    L = [f"# Datasheet – Đề tài 15, Phần D\n\nSinh tự động ngày {dt.date.today()}\n"]
    if os.path.exists("data/processed/weather.csv"):
        wx = pd.read_csv("data/processed/weather.csv", index_col=0, parse_dates=True)
        L += ["## 1. Thời tiết (bức xạ, nhiệt độ)",
              "- Nguồn: Open-Meteo Historical Weather API (https://archive-api.open-meteo.com/v1/archive); dữ liệu tái phân tích, không phải đo tại chỗ.",
              f"- Vị trí: {config.LAT}N, {config.LON}E (Bangkok); múi giờ {config.TZ}",
              "- Biến: temperature_2m, shortwave_radiation, direct_normal_irradiance, diffuse_radiation, cloud_cover",
              f"- Ngày tạo/tải lại file: {dt.datetime.fromtimestamp(os.path.getmtime('data/processed/weather.csv')):%Y-%m-%d} (thời gian tải thực tế không được lưu trong file; dùng mtime làm mốc đối chiếu)",
              "- Giấy phép/ghi nguồn: Open-Meteo Historical Weather API, ghi nguồn `Open-Meteo.com`, CC BY 4.0; xem https://open-meteo.com/en/terms"]
        for c in ("ghi", "temp"):
            d = describe_series(wx[c])
            L.append(f"- {c}: {d['start']} → {d['end']}, {d['n']} giờ, thiếu {d['missing_pct']:.2f}%, TB {d['mean']:.1f}, max {d['max']:.1f}")
        L.append(f"- Độ dài: {len(wx)/8760:.2f} năm (yêu cầu ≥ 2 năm)\n")
    if os.path.exists("data/processed/load_hourly.csv"):
        ld = pd.read_csv("data/processed/load_hourly.csv", index_col=0, parse_dates=True)["load_kw"]
        d = describe_series(ld)
        L += ["## 2. Phụ tải",
              "- Nguồn: CU-BEMS, Pipattanasomporn, Chitalia, Songsiri (2020), Scientific Data 7:241, doi:10.1038/s41597-020-00582-3; Chulalongkorn University, Bangkok. CC BY 4.0.",
              "- Gốc: công suất (kW) từng nhóm tải theo phút; xử lý: loại giá trị âm/vượt ngưỡng, nội suy khe ≤ 5 phút, trung bình theo giờ, cộng các nhóm tải (xem clean_cubems.py).",
              f"- Sau xử lý: {d['start']} → {d['end']}, {d['valid']} giờ hợp lệ / {d['n']} ({d['missing_pct']:.2f}% thiếu), ≈ {d['valid']/168:.1f} tuần hợp lệ (yêu cầu ≥ 8 tuần)",
              f"- Tải TB {d['mean']:.1f} kW, cực đại {d['max']:.1f} kW",
              "- Dữ liệu người: tòa nhà công cộng, không có thông tin cá nhân; nguồn công bố mở CC BY 4.0 (đã ghi nguồn ở dòng trên).",
              "- Hạn chế: tòa nhà ở Thái Lan (khí hậu nhiệt đới tương tự miền Nam VN) được dùng làm **proxy** cho phụ tải văn phòng; không phải dữ liệu đo tại Việt Nam. Kết quả minh họa khả năng chuyển bối cảnh (transferability) sang khung giá TOU Việt Nam, không đại diện cho một tòa nhà cụ thể tại Việt Nam.\n"]
    L += ["## 3. Biểu giá",
          "- **Giả định phân loại khách hàng**: tòa nhà được mô hình hóa như khách hàng *kinh doanh, cấp điện áp từ 22 kV trở lên*, áp biểu giá ba giá (TOU). Các mức giá dưới đây **chưa gồm VAT**; mã nguồn cũng dùng giá chưa VAT để nhất quán.",
          "- **01/12/2017 – 19/03/2019**: Quyết định 4495/QĐ-BCT ngày 30/11/2017 (mục 3.1): bình thường 2.254; thấp điểm 1.256; cao điểm 3.923 đ/kWh. https://thuvienphapluat.vn/van-ban/Tai-chinh-nha-nuoc/Quyet-dinh-4495-QD-BCT-2017-quy-dinh-ve-gia-ban-dien-368676.aspx",
          "- **20/03/2019 – 31/12/2019**: Quyết định 648/QĐ-BCT ngày 20/03/2019 (cùng nhóm khách hàng): bình thường 2.442; thấp điểm 1.361; cao điểm 4.251 đ/kWh. https://thuvienphapluat.vn/van-ban/Tai-chinh-nha-nuoc/Quyet-dinh-648-QD-BCT-2019-dieu-chinh-muc-gia-ban-le-dien-binh-quan-va-quy-dinh-gia-ban-dien-409426.aspx",
          "- Năm 2018 không điều chỉnh giá; dữ liệu 2018–2019 chỉ trải qua hai chế độ trên (đổi mốc 20/03/2019).",
          "- **Biểu giá hiện hành 2026 (chỉ dùng cho kịch bản độ bền zero-shot)**: Quyết định 2892/QĐ-BCT ngày 31/10/2026, hiệu lực 01/11/2026, nhóm *kinh doanh khác*, cấp điện áp từ trung áp trở lên (trên 01 kV): bình thường 2.829; thấp điểm 1.577; cao điểm 4.924 đ/kWh (chưa VAT). https://evn.com.vn/d/vi-VN/news/Gia-ban-le-dien-cho-cac-nhom-khach-hang-su-dung-dien-theo-Quyet-dinh-so-2892QD-BCT-ngay-31102026-cua-Bo-Cong-Thuong-60-28-510170",
          "- **Khung giờ 2026**: Quyết định 963/QĐ-BCT ngày 22/04/2026: cao điểm 17h30–22h30 thứ Hai–thứ Bảy; bình thường 06h00–17h30 và 22h30–24h00 (Chủ nhật 06h00–24h00); thấp điểm 00h00–06h00 tất cả các ngày; Chủ nhật không có cao điểm. Khung giờ này được dùng để tính giá 2026 trong `scripts/run_robustness.py` (kịch bản `tariff_2026_zero_shot`), không thay đổi cột `price` lịch sử dùng để huấn luyện.",
          "- **Khung giờ TOU**: Điều 5 Thông tư 16/2014/TT-BCT (TT 25/2018 không sửa Điều 5 theo Văn bản hợp nhất 23/VBHN-BCT/2018): thấp điểm 22h–4h; cao điểm 9h30–11h30 và 17h–20h T2–T7; CN không có cao điểm. Giờ 9 và 11 ngày thường lấy trung bình giá bình thường/cao điểm.",
          f"- Triển khai trong `src/config.py` (`TARIFF_REGIMES`) và `src/tariff.py` (`hourly_price`); cờ `TARIFF_VERIFIED = {config.TARIFF_VERIFIED}`; đối chiếu văn bản ngày {dt.date.today()}.",
          "- **Chiến lược điều độ dùng các mức giá lịch sử**: rule baseline sạc khi giá ≤ `lo ≈ 1.902`, xả khi giá ≥ `hi ≈ 3.347`, ưu tiên PV thừa; chi tiết ở `docs/MODEL_CARD.md` §2.1 và `docs/Beginner_Guide.md` §3.1. Hai biến thể `residual_ppo` và `bc_ppo` dùng chính rule này làm prior: residual cộng thêm phần hiệu chỉnh học được, BC bắt chước rule trên tập train rồi PPO tinh chỉnh; không dùng test để chọn.\n",
          "## 4. PV",
          f"- Không có số liệu biến tần. Sản lượng 'thật' = mô hình vật lý, kWp = {config.PV_KWP} (hoặc chuỗi PVGIS nếu dùng). Hồi quy học từ bức xạ → công suất.",
          "- Dự báo đầu vào cho tác tử: nhiễu log-normal nhân lên bức xạ theo ngày và giờ với `sigma = 0.15`, `seed = 0` (`scripts/build_dataset.py`); chỉ lưu `pv_hat`, không lưu `load` nhiễu.\n"]
    if os.path.exists("data/processed/hourly.csv"):
        h = pd.read_csv("data/processed/hourly.csv", index_col=0, parse_dates=True)
        L += ["## 5. Bảng ghép theo giờ",
              f"- {len(h)} giờ, {h.index.min()} → {h.index.max()}; cột: {', '.join(h.columns)}",
              "- Cột `price` lấy theo ngày từ hai chế độ giá mục 3 (đổi từ 20/03/2019); cột `sell` bằng 0 suốt (giả định không bán điện ngược lưới).",
              "- Cột `price` gốc **không** chứa biểu giá 2026; kịch bản zero-shot 2026 được dựng riêng trong `scripts/run_robustness.py` bằng QĐ 2892/QĐ-BCT và khung giờ QĐ 963/QĐ-BCT (xem mục 3).\n"]
    open(out, "w", encoding="utf-8").write("\n".join(L))
    print("đã ghi", out)


if __name__ == "__main__":
    main()
