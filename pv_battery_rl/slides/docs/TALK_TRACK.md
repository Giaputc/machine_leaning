# Talk track — Đề tài 15

> Script dùng khi thuyết trình **10–11 phút**. Mục tiêu: giữ mạch lập luận  
> **dư địa nhỏ → rule mạnh → RL thuần chưa vượt rule → residual ổn định hơn nhưng là hậu kiểm**.

## 0. Ba câu chốt

1. **Dư địa chỉ 7,9%**: LP biết trước tương lai chỉ giảm 7,9% so với không pin; rule đã lấy 88,2% dư địa đó.
2. **PPO lưỡng cực**: có seed đứng yên gần như không dùng pin, có seed bão hòa ở biên SoC; trung bình custom PPO còn tệ hơn không pin.
3. **Residual sát rule nhưng chưa vượt**: residual thua rule **5/5 seed**, trung bình cao hơn khoảng **0,22%**; đây là biến thể thêm **sau khi đã xem test**, không phải kết quả chính.

## 1. Phân bổ thời gian

| Phần | Slide | Nội dung | Thời lượng |
|---|---|---|---|
| Mở đầu | 1 | Tiêu đề, câu chốt | 0:20 |
| Bài toán | 2 | Pin, PV, TOU; LP chỉ tiết kiệm 7,9% | 1:00 |
| Dữ liệu | 3 | Proxy Bangkok; QĐ 4495/648; chia thời gian; gap train | 1:00 |
| RL | 4 | Obs, action, reward; PPO; caveat `pv_hat` oracle | 1:30 |
| Chuẩn so sánh | 5 | Baseline, PPO, SAC, 5 seed, tuning, hậu kiểm | 1:30 |
| Kết quả | 6 | Hình theo seed | 1:15 |
| Kết quả | 7 | Ba điểm: dư địa, PPO lưỡng cực, residual | 1:15 |
| Chẩn đoán | 8 | Seed đứng yên, bão hòa, phạt cuối kỳ, caveat GAE | 1:00 |
| Độ bền | 9 | Nhiễu dự báo; giá 2026 zero-shot; giới hạn | 1:30 |
| Kết luận | 10 | RL thuần chưa vượt rule; residual ổn định hơn | 1:00 |
| Q&A | 11 | Backup số liệu | dự phòng |

Tổng ~10:20. Nếu bắt buộc 10 phút, bỏ demo ở slide 10 và rút slide 9 còn ~1 phút.

## 2. Script từng slide

### Slide 1 — Tiêu đề (20–30 giây)

> Chào thầy cô và các bạn. Nhóm em làm Đề tài 15: điều khiển hệ pin – PV cho tòa nhà văn phòng dưới biểu giá điện theo giờ. Nhóm so sánh RL với quy tắc kinh nghiệm, MPC và cận LP. Thông điệp chính không phải “RL luôn thắng”, mà là: trong bài toán có dư địa nhỏ này, **RL thuần chưa vượt được rule**; điều giúp RL ổn định hơn là đưa rule làm prior.

**Chuyển:** “Để thấy vì sao, em bắt đầu từ quy mô dư địa kinh tế.”

### Slide 2 — Bài toán và dư địa (1 phút)

> Bài toán gồm PV mái nhà, pin và phụ tải văn phòng. Giá điện có cao điểm, thấp điểm và bình thường; mục tiêu là giảm chi phí điện nhưng vẫn tính hao mòn pin.
> 
> Trên tập test, nếu không có pin, chi phí hiệu chỉnh là **4,869 × 10⁸ đ**. Quy tắc kinh nghiệm còn **4,530**, MPC dự báo **4,564**, và LP biết trước tương lai là **4,485**.
> 
> Điểm quan trọng: LP là **cận dưới lý tưởng**, vậy mà chỉ giảm **7,9%** so với không pin. Rule đã lấy **88,2%** dư địa đó. Nói cách khác, bài toán này không còn nhiều “đất” cho một policy học từ đầu.

| Mốc | `adj_cost` (×10⁸ đ) | Tỷ lệ tiết kiệm / LP |
|---|---:|---:|
| Không pin | 4,869 | 0,000 |
| Rule | 4,530 | 0,882 |
| MPC dự báo | 4,564 | 0,794 |
| LP oracle | 4,485 | 1,000 |

**Chuyển:** “Vậy dư địa nhỏ như thế đến từ dữ liệu và giả định nào?”

### Slide 3 — Dữ liệu và giả định (1 phút)

> Nhóm dùng phụ tải CU-BEMS của một tòa nhà ở Bangkok làm **proxy** cho phụ tải văn phòng, ghép với thời tiết Open-Meteo. Sau làm sạch còn **12.669 giờ hợp lệ trên 13.176 giờ**, tức thiếu khoảng **3,85%**.
> 
> Lý do dùng Bangkok: nhóm chưa có bộ phụ tải tòa nhà Việt Nam đủ dài và có consent. Đây **không phải case study đo đạc tại Việt Nam**; nhóm gọi đúng là **proxy + transferability**.
> 
> Giá lịch sử áp theo **QĐ 4495/QĐ-BCT** đến 19/03/2019 và **QĐ 648/QĐ-BCT** từ 20/03/2019. Kịch bản 2026 chỉ dùng zero-shot với **QĐ 2892/QĐ-BCT** và khung giờ **QĐ 963/QĐ-BCT**, không huấn luyện lại. Đây là **biểu giá đã công bố**, không phải dự đoán giá.
> 
> Chia thời gian 60/20/20: train **7.601 giờ**, validation **2.534 giờ**, test **2.534 giờ**. Test chỉ dùng một lần để báo cáo. Train có **9 khoảng trống > 1 giờ**, lớn nhất **469 giờ** (468 giờ thiếu dữ liệu); index vẫn đơn điệu, test liên tục.

**Chuyển:** “Với dữ liệu đó, bài toán RL được phát biểu như thế nào?”

### Slide 4 — Bài toán RL (1,5 phút)

> Quan sát có **19 chiều**: SoC, giờ dạng sin/cos, cuối tuần, giá hiện tại, phụ tải hiện tại, PV hiện tại, và **6 giờ dự báo** của phụ tải và PV.
> 
> **Caveat quan trọng**: `load_hat` là persistence theo tuần từ quá khứ nên **nhân quả**; còn `pv_hat` là **oracle forecast có nhiễu** — lấy thời tiết thực của giờ tương lai rồi thêm nhiễu log-normal (`σ=0,15` mặc định), **không phải** dự báo nhân quả. Tương quan với PV tương lai khoảng **0,985**, MAE khoảng **1,7 kW** so với PV trung bình **15,1 kW**. Vì vậy kết quả là **upper bound theo chất lượng dự báo**.
> 
> Hành động là công suất pin chuẩn hóa trong **[-1, 1]**, tương ứng **±100 kW**. Pin 300 kWh, SoC 10–90%, hiệu suất 0,95, hao mòn 500 đ/kWh. Reward là âm chi phí điện, trừ hao mòn pin, cộng điều chỉnh giá trị cuối kỳ để tránh xả cạn pin.
> 
> PPO là bản nhóm tự cài: GAE, clipped surrogate, khởi tạo trực giao, chuẩn hóa value target; ratio/log-prob nhất quán với action thực thi. LP ở B.6 là cận dưới biết trước tương lai, không phải baseline công bằng.

**Nếu bị hỏi “`pv_hat` có phải dự báo thật không?”**: Không. Đây là oracle có nhiễu; muốn đánh giá triển khai thực tế cần dự báo nhân quả và rolling-origin.

**Chuyển:** “Nhóm so sánh những tác tử nào, và chống thiên vị seed bằng cách nào?”

### Slide 5 — Chuẩn so sánh và tác tử (1,5 phút)

> Baseline gồm: không pin, rule kinh nghiệm, MPC dự báo, và LP oracle. Tác tử RL gồm PPO tự cài, PPO/SB3, SAC/SB3; sau đó là hai biến thể dùng rule làm prior: PPO residual và PPO + BC.
> 
> Mỗi cấu hình chạy **5 seed**. Nhóm tuning nhẹ trên **validation** với 1 seed rồi huấn luyện lại 5 seed bằng đúng cấu hình đã chọn; **test không dùng để chọn cấu hình**. Kết quả báo cáo trung bình ± độ lệch chuẩn, không chọn seed đẹp.
> 
> **Caveat quan trọng**: residual và BC được thêm **sau khi nhóm đã xem test**. Vì vậy chúng chỉ là **phân tích hậu kiểm**, không phải ứng viên được chọn trước. Nhóm không dùng chúng để tuyên bố vượt rule.
> 
> Về ngân sách: PPO 300k bước tương tác; SAC 150k bước nhưng cập nhật một gradient mỗi bước (`train_freq=1`), tức 150k lần cập nhật gradient — không hoàn toàn cùng compute.

**Chuyển:** “Vậy kết quả 5 seed trông như thế nào?”

### Slide 6 — Kết quả: hình theo seed (1,25 phút)

> Mỗi chấm là một seed; đường ngang là trung bình 5 seed. Đường đứt là rule, đường chấm là LP, đường chấm-gạch là MPC, đường chấm-xám là no_battery.
> 
> PPO tự cài trải từ **4,673 đến 5,322 × 10⁸**, trung bình **4,954** – tệ hơn cả không pin. PPO/SB3 trung bình **4,744**, trải rộng **4,554–4,872**. SAC nằm sát nhau hơn: **4,608 ± 0,026**, nhưng vẫn cao hơn rule.
> 
> Residual và BC bám sát rule hơn, nhưng **không seed nào của residual nằm dưới rule**. Hình này là lý do nhóm không thể nói “RL tốt hơn rule” chỉ vì một seed đẹp.

| Tác tử | Trung bình `adj_cost` (×10⁸ đ) | Khoảng seed |
|---|---:|---|
| PPO tự cài | 4,954 ± 0,241 | 4,673–5,322 |
| PPO/SB3 | 4,744 ± 0,171 | 4,554–4,872 |
| SAC/SB3 | 4,608 ± 0,026 | 4,577–4,648 |
| Residual PPO | 4,540 ± 0,015 | 4,530–4,567 |
| Rule | 4,530 | — |
| LP oracle | 4,485 | — |

**Chuyển:** “Ba điểm rút ra từ hình này.”

### Slide 7 — Kết quả: ba điểm (1,25 phút)

> **Một, dư địa nhỏ.** LP chỉ tiết kiệm 7,9%; rule đã lấy 88,2%. Vì vậy mọi chênh lệch giữa các RL policy đều nằm trong khoảng rất hẹp.
> 
> **Hai, PPO lưỡng cực.** Có seed gần như không dùng pin, có seed bão hòa ở biên SoC. PPO tự cài trung bình **4,954**, tệ hơn không pin; PPO/SB3 trung bình **4,744**.
> 
> **Ba, residual gần rule nhưng vẫn thua.** Residual trung bình **4,540**, chỉ cao hơn rule **0,22%**, và tốt hơn MPC dự báo **4,564**. Nhưng seed tốt nhất vẫn cao hơn rule khoảng **0,0017%**, và **cả 5/5 seed đều thua rule**. SAC trung bình **4,608**, tức cao hơn rule khoảng **1,72%**.
> 
> Nhóm nhấn mạnh lại: residual/BC là **hậu kiểm**. Kết quả chính là RL thuần chưa vượt rule.

**Chuyển:** “Vì sao PPO lại lưỡng cực như vậy?”

### Slide 8 — Chẩn đoán (1 phút)

> Nhóm chẩn đoán trên `diagnose_policy.csv`. Có hai kiểu thất bại.
> 
> Một là **seed đứng yên**: PPO/SB3 seed 0 và 3 gần như không dùng pin, chỉ **0,19 chu kỳ**, chi phí xấp xỉ không pin.
> 
> Hai là **bão hòa ở biên SoC**: PPO tự cài có **3/5 seed** kết thúc ở biên 30 hoặc 270 kWh. Clip fraction của PPO lên **0,49–0,87**.
> 
> Phạt cuối kỳ chỉ khoảng **0,3 × 10⁶ đ**, rất nhỏ so với chi phí **4,8 × 10⁸**; có thể chưa đủ mạnh để kéo policy khỏi biên. Đây mới là **giả thuyết**: nhóm chưa làm ablation riêng cho clip, reward scale và hệ số phạt cuối kỳ.
> 
> Giới hạn cài đặt: custom PPO chỉ kiểm tra GAE bootstrap ở bước cuối rollout; khi episode bị cắt **giữa buffer**, giá trị trạng thái cuối chưa được bootstrap đúng. Đây là **xấp xỉ truncation** đã ghi nhận, nên custom PPO chỉ dùng làm **baseline tham khảo**.

**Chuyển:** “Khi điều kiện thay đổi, kết quả có bền không?”

### Slide 9 — Độ bền và giới hạn (1,5 phút)

> Với nhiễu dự báo, SAC giảm tỷ lệ tiết kiệm từ **0,693** ở σ=0 xuống **0,642** ở σ=0,3; chi phí từ **4,603** lên **4,622 × 10⁸**. Residual và BC gần như phẳng, nhưng phải đọc đúng: chúng bám rule nên ít phụ thuộc dự báo, **không phải** bằng chứng chúng dùng dự báo tốt hơn. Hoán vị `pv_hat` làm SAC tăng ~12,3%, cho thấy SAC có dùng tín hiệu dự báo.
> 
> Với biểu giá 2026 zero-shot (QĐ 2892/963, **đã công bố, không phải dự đoán giá**), chi phí tuyệt đối tăng khoảng **26,8%**. **MPC 0,909 > BC 0,780 > rule 0,769 > residual 0,759 > SAC 0,612**. SAC chưa huấn luyện lại nên tụt rõ.
> 
> Caveat cần nhắc (đã có trên slide): `pv_hat` là oracle có nhiễu (upper bound), train có 9 gap >1h (lớn nhất 469h), custom PPO dùng xấp xỉ GAE truncation giữa buffer. Ngoài ra: proxy Bangkok, 5 seed, chưa hardware; triển khai thật cần dữ liệu VN, dự báo nhân quả/rolling-origin, retrain với giá hiện hành.

**Chuyển:** “Từ đó, kết luận của nhóm là gì?”

### Slide 10 — Kết luận / demo (1 phút)

> Kết luận: trong bài toán này, **RL thuần chưa vượt rule**. Rule mạnh vì dư địa nhỏ và cấu trúc TOU khá rõ. Residual và BC cải thiện độ ổn định, nhưng là **hậu kiểm**; residual vẫn thua rule **5/5 seed**.
> 
> Đóng góp: pipeline đầy đủ, PPO tự cài từ Phần A, cận LP ở B.6, đánh giá 5 seed, chẩn đoán và robustness. Thông điệp cuối: **đừng hỏi RL có thắng không; hãy hỏi dư địa có đủ lớn để RL thắng hay không.**

Nếu còn 20–30 giây, demo dashboard theo `DEMO_CHECKLIST.md`; nếu không, kết thúc bằng câu trên.

### Slide 11 — Backup (chỉ Q&A)

Mở khi bị hỏi số liệu chi tiết. Nguồn: `results/summary_tables.txt`, `results/*_metrics.csv`, `results/diagnose_policy.csv`, `results/robustness_summary.csv`, `results/provenance.csv`.

## 3. Câu chuyển ý nhanh

| Từ | Sang | Câu nối |
|---|---|---|
| 2 | 3 | “Dư địa nhỏ như vậy đến từ dữ liệu và giả định nào?” |
| 3 | 4 | “Với dữ liệu đó, bài toán RL được phát biểu ra sao?” |
| 4 | 5 | “Nhóm so sánh với những gì, và chống thiên vị seed thế nào?” |
| 5 | 6 | “Vậy kết quả 5 seed trông như thế nào?” |
| 6 | 7 | “Ba điểm rút ra từ hình này.” |
| 7 | 8 | “Vì sao PPO lại lưỡng cực?” |
| 8 | 9 | “Khi điều kiện thay đổi, kết quả có bền không?” |
| 9 | 10 | “Từ đó, kết luận của nhóm là gì?” |

## 4. Nếu hết giờ

- **5 phút:** Slide 2 (30s) → 3 (30s) → 5 (30s) → 7 (1:30) → 9 (1:00) → 10 (30s). Bỏ 4,6,8,demo.
- **2 phút:** Slide 2 + 7 + 10. Đọc đúng ba câu chốt ở mục 0.
- **Bị ngắt giữa slide 6:** Nói ngay “PPO trải rộng, SAC ổn định hơn nhưng vẫn thua rule; residual thua 5/5 seed”.

## 5. Những câu không nên nói

- “RL vượt rule” / “Residual là phương pháp chính”.
- “Bangkok đại diện cho Việt Nam”.
- “LP là baseline công bằng”.
- “`pv_hat` là dự báo thật/nhân quả”.
- “Custom PPO đã xử lý đúng mọi truncation”.
- “SAC tiết kiệm 67,9% hóa đơn” — phải nói **67,9% dư địa so với LP**.
- “Giá 2026 là kết quả huấn luyện” hoặc “dự đoán giá 2026” — đây là **biểu giá đã công bố, zero-shot**.

## 6. Checklist trước giờ

- [ ] Mở `slides/de_tai_15.pptx`, **Presenter View**, kiểm tra speaker notes.
- [ ] Đọc `HUONG_DAN_THUYET_TRINH.md` để nắm 3 câu chốt và bảng số liệu.
- [ ] Mở sẵn `FAQ.md` trên điện thoại/tab ẩn.
- [ ] Nếu demo: kiểm tra dashboard, xem `DEMO_CHECKLIST.md`.
- [ ] Nhớ 3 caveat: oracle `pv_hat`, residual/BC hậu kiểm, GAE truncation custom PPO.
- [ ] Có backup PDF/PPTX và ảnh `slides/figures/seed_cost.png`, `robustness.png`.
- [ ] Tắt thông báo, ẩn bookmark, đặt đồng hồ im lặng (mốc 5 phút, 9 phút).
