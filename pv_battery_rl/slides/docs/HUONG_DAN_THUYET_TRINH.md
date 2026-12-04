# Hướng dẫn thuyết trình — Đề tài 15

> Tài liệu này là **kịch bản nói + cheat sheet** khi trình bày.  
> Đọc kèm: [`TALK_TRACK.md`](TALK_TRACK.md) (script chi tiết), [`FAQ.md`](FAQ.md) (hỏi đáp), [`DEMO_CHECKLIST.md`](DEMO_CHECKLIST.md) (demo), [`GIOI_THIEU_DASHBOARD.md`](GIOI_THIEU_DASHBOARD.md) (8 tab dashboard).

## 1. Thông tin nhanh

- **Đề tài**: Điều khiển hệ pin – PV cho tòa nhà văn phòng dưới biểu giá TOU bằng PPO/Actor–Critic có miền tin cậy.
- **File slide**: `slides/de_tai_15.pptx` (11 slide, 16:9, có speaker notes).
- **Thời lượng**: 10 phút (không demo) hoặc ~11 phút (có demo 20–30 giây).
- **Seed**: 5 seed cho mỗi thuật toán RL; test chỉ dùng một lần để báo cáo.

## 2. Ba câu chốt (phải nhớ)

1. **Dư địa nhỏ**: LP oracle biết trước tương lai chỉ giảm **7,9%** so với không pin (`4,485` vs `4,869 × 10^8 đ`); rule đã lấy **88,2%** dư địa đó.
2. **RL thuần chưa vượt rule**: Custom PPO `4,954 ± 0,241`, PPO/SB3 `4,744 ± 0,171`, SAC `4,608 ± 0,026` — đều cao hơn rule `4,530 × 10^8 đ`.
3. **Residual/BC là hậu kiểm, không phải chiến thắng**: Residual `4,540 ± 0,015` cao hơn rule **0,22%** và **thua rule 5/5 seed** (seed tốt nhất vẫn cao hơn rule **0,0017%**). BC `4,554 ± 0,016`. Hai biến thể được thêm **sau khi đã xem test**.

## 3. Số liệu cần thuộc

| Phương pháp | adj_cost (×10^8 đ) | Saving vs LP | Ghi chú |
|---|---:|---:|---|
| Không pin | 4,869 | 0,000 | Mốc xấu nhất |
| Rule-based | 4,530 | 0,882 | Baseline mạnh |
| MPC dự báo | 4,564 | 0,794 | Baseline nhân quả |
| LP oracle | 4,485 | 1,000 | Cận dưới lý thuyết, không công bằng |
| Custom PPO | 4,954 ± 0,241 | -0,222 | 3/5 seed kết thúc ở biên SoC |
| PPO/SB3 | 4,744 ± 0,171 | 0,325 | 2/5 seed gần như đứng yên |
| SAC/SB3 | 4,608 ± 0,026 | 0,679 | Ổn định nhất nhóm RL thuần |
| Residual PPO | 4,540 ± 0,015 | 0,857 | Hậu kiểm, thua rule 5/5 seed |
| PPO + BC | 4,554 ± 0,016 | 0,821 | Hậu kiểm |

## 4. Script theo slide (10 phút)

| Slide | Thời lượng | Nói gì | Câu chuyển |
|---|---:|---|---|
| 1. Tiêu đề | 0:20 | Chào hội đồng, nêu đề tài. Nhấn mạnh: RL thuần chưa vượt rule; prior giúp ổn định hơn nhưng residual là hậu kiểm. | “Dư địa kinh tế của bài toán nhỏ đến mức nào?” |
| 2. Bài toán & dư địa | 1:00 | PV + pin + phụ tải văn phòng + TOU. Không pin 4,869; rule 4,530; MPC 4,564; LP 4,485. LP chỉ tiết kiệm 7,9%, rule lấy 88,2% dư địa. | “Dư địa nhỏ đó đến từ dữ liệu và giả định nào?” |
| 3. Dữ liệu & giả định | 1:00 | CU-BEMS Bangkok là **proxy**, không phải case study Việt Nam. Open-Meteo 2017–2019. 12.669h hợp lệ / 13.176h; thiếu 3,85%. Giá VN: QĐ 4495/648; 2026 zero-shot QĐ 2892/963. Split 60/20/20 theo thời gian, test dùng 1 lần. Train có 9 gap >1h (lớn nhất 469h); test liên tục. | “Bài toán RL được đặt như thế nào?” |
| 4. Bài toán RL | 1:30 | Obs 19 chiều: SoC, sin/cos giờ, cuối tuần, giá, load, PV, 6h dự báo load/PV. Action [-1,1]=±100kW. Pin 300kWh, SoC 10–90%, η=0.95, hao mòn 500đ/kWh. Reward = -chi phí hiệu chỉnh / scale. **Caveat**: `pv_hat` là **oracle forecast có nhiễu** (log-normal, σ=0.15, từ thời tiết thực tương lai), nên kết quả là **upper bound**; `load_hat` nhân quả. | “So sánh những tác tử nào, chống thiên vị seed ra sao?” |
| 5. Chuẩn so sánh & tác tử | 1:30 | Baseline: no_battery/rule/MPC/LP. RL: custom PPO, PPO/SB3, SAC/SB3; hậu kiểm: residual PPO, PPO+BC. 5 seed, tuning nhẹ trên val, test không dùng chọn config. Ghi ngân sách: PPO 300k bước, SAC 150k bước nhưng 150k lần cập nhật gradient. | “Kết quả 5 seed ra sao?” |
| 6. Hình theo seed | 1:15 | Mỗi chấm là 1 seed. PPO tự cài trải rộng, có seed tệ hơn không pin. SAC ổn định hơn nhưng trên rule. Residual/BC bám rule nhưng không seed nào vượt rule. | “Ba điểm rút ra?” |
| 7. Ba điểm chính | 1:15 | (1) Dư địa nhỏ. (2) PPO lưỡng cực/không ổn định. (3) Residual gần rule nhưng thua 5/5 seed; SAC thua rule ~1,72%. Nhấn mạnh residual/BC là hậu kiểm. | “Vì sao PPO lưỡng cực?” |
| 8. Chẩn đoán | 1:00 | Seed đứng yên: PPO/SB3 seed 0,3 chỉ 0,19 chu kỳ. Seed bão hòa: custom PPO 3/5 seed kết thúc ở biên 30/270 kWh. Clip fraction 0,49–0,87. Phạt cuối kỳ ~0,3×10^6 đ nhỏ so với 4,8×10^8. Đây là **giả thuyết**, chưa ablation. Custom PPO có xấp xỉ GAE truncation giữa buffer → baseline tham khảo. | “Khi điều kiện thay đổi thì sao?” |
| 9. Độ bền & giới hạn | 1:30 | Nhiễu σ 0→0.3: SAC saving 0,693→0,642; residual/BC gần phẳng vì bám rule. Hoán vị `pv_hat` làm SAC tăng ~12,3% → SAC có dùng dự báo. Giá 2026 zero-shot: chi phí tăng ~26,8%; **MPC 0,909 > BC 0,780 > rule 0,769 > residual 0,759 > SAC 0,612**. Caveat hiển thị trên slide: oracle `pv_hat` (upper bound), train 9 gap>1h (469h), custom PPO GAE truncation xấp xỉ. | “Kết luận?” |
| 10. Kết luận / demo | 1:00 | RL thuần chưa vượt rule trong bài toán dư địa nhỏ này. Residual ổn định hơn nhưng hậu kiểm, thua 5/5 seed. Đóng góp: pipeline tái lập, PPO tự cài, cận LP, 5 seed, chẩn đoán, robustness. Nếu còn 20–30s: demo dashboard theo `DEMO_CHECKLIST.md`. | Mở Q&A. |
| 11. Backup | Q&A | Chỉ mở khi hỏi số liệu chi tiết. Có caveat hiển thị. | — |

## 5. Phiên bản rút gọn

### 5 phút
- Slide 1 (20s): 3 câu chốt.
- Slide 2 (45s): LP 7,9%, rule 88,2%.
- Slide 5 (30s): 5 seed, test không dùng chọn config, residual/BC là hậu kiểm.
- Slide 7 (90s): PPO lưỡng cực, SAC ổn định nhưng thua rule, residual thua 5/5 seed.
- Slide 9 (60s): giá 2026 zero-shot + caveat oracle `pv_hat`.
- Slide 10 (35s): kết luận + hạn chế.

### 2 phút
- “Bài toán có dư địa rất nhỏ: LP chỉ giảm 7,9%, rule đã lấy 88,2%.”
- “RL thuần chưa vượt rule: SAC tốt nhất nhóm thuần nhưng vẫn 4,608 vs 4,530; PPO lưỡng cực.”
- “Residual gần rule nhưng là hậu kiểm và thua 5/5 seed; `pv_hat` trong mô phỏng là oracle có nhiễu nên kết quả là upper bound, chưa phải hiệu quả triển khai thực tế.”

## 6. Câu hỏi dễ gặp (trả lời ngắn)

| Câu hỏi | Trả lời ngắn |
|---|---|
| Vì sao không dùng dữ liệu Việt Nam? | Chưa có bộ phụ tải tòa nhà VN đủ dài, sạch, có consent. CU-BEMS Bangkok là proxy để kiểm tra transferability, không phải case study VN. |
| LP có công bằng không? | Không. LP biết trước toàn bộ tương lai, chỉ là cận dưới lý thuyết. MPC dự báo và rule mới là baseline công bằng. |
| Vì sao residual vẫn gọi là chưa vượt rule? | Trung bình 4,540 cao hơn rule 4,530 (0,22%) và **5/5 seed đều thua rule**; nó được thêm sau khi xem test nên là hậu kiểm. |
| SAC 150k vs PPO 300k có công bằng? | Không hoàn toàn về số gradient: SAC cập nhật mỗi bước (150k lần), PPO cập nhật theo batch 2048. Bảng ghi rõ ngân sách. |
| `pv_hat` là gì? | **Oracle forecast có nhiễu**: lấy thời tiết thực tương lai + nhiễu log-normal σ=0.15. Không phải dự báo nhân quả. Kết quả là upper bound. |
| `load_hat` thì sao? | Persistence theo tuần `t-168h`, dùng dữ liệu quá khứ nên nhân quả. |
| GAE truncation là lỗi gì? | Custom PPO chưa xử lý bootstrap khi episode bị cắt giữa buffer; test OK 7 chỉ che bước cuối. Kết quả custom PPO chỉ là baseline tham khảo. |
| Vì sao train có gap dữ liệu? | 9 khoảng trống >1h, lớn nhất 469h; index vẫn đơn điệu, test liên tục. Episode train có thể bắc qua gap. |
| Giá 2026 có retrain không? | Không. Đây là đánh giá zero-shot với QĐ 2892/963 (biểu giá đã công bố, không phải dự đoán giá). |
| Có nên thêm slide dự đoán giá 2026? | Không. Đề không yêu cầu; repo không có mô hình dự báo giá. Slide 9 đã có kịch bản **biểu giá 2026 zero-shot**. |
| Nếu triển khai thật cần gì? | Dữ liệu VN có consent, dự báo nhân quả/rolling-origin, hiệu chuẩn PV/inverter, ràng buộc an toàn pin/BMS, hardware-in-the-loop, fallback rule. |

## 7. Những câu không nên nói

- “RL vượt rule”, “residual là phương pháp chính”, “đã chứng minh triển khai thực tế”.
- “SAC tiết kiệm 67,9% hóa đơn” — phải nói **67,9% dư địa so với LP**.
- “Bangkok đại diện cho Việt Nam”.
- “LP là baseline công bằng”.
- “`pv_hat` là dự báo thật/nhân quả”.
- “Custom PPO đã xử lý đúng mọi truncation”.

## 8. Checklist trước khi nói

- [ ] Mở `slides/de_tai_15.pptx` bằng Presenter View.
- [ ] Thuộc 3 câu chốt và bảng số liệu mục 3.
- [ ] Nhấn mạnh 3 caveat: **oracle `pv_hat`**, **residual/BC hậu kiểm**, **GAE truncation custom PPO**.
- [ ] Nếu demo: kiểm tra dashboard không bị login/sleep; nếu lỗi, dùng slide 6/7/9.
- [ ] Đặt mốc thời gian: 5 phút phải xong slide 7, 9 phút phải vào slide 10.

## 9. Nguồn số liệu

- `results/baselines_metrics.csv`
- `results/custom_ppo_metrics.csv`, `results/ppo_metrics.csv`, `results/sac_metrics.csv`
- `results/residual_ppo_metrics.csv`, `results/bc_ppo_metrics.csv`
- `results/robustness_summary.csv`, `results/robustness.csv`
- `results/diagnose_policy.csv`
- `docs/MODEL_CARD.md`, `report/main.tex`
