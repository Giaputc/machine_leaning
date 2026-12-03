# Talk track — Đề tài 15

> Bản script dùng khi thuyết trình **10–11 phút**. Mục tiêu không phải đọc hết số liệu,
> mà là giữ được một mạch lập luận: **dư địa nhỏ → rule rất mạnh → RL thuần chưa vượt
> rule → residual ổn định hơn nhưng vẫn là hậu kiểm**.

## 0. Ba câu chốt

1. **Dư địa chỉ 7,9%**: LP biết trước tương lai chỉ giảm 7,9% so với không pin; rule đã lấy
   88,2% dư địa đó.
2. **PPO lưỡng cực**: có seed đứng yên gần như không dùng pin, có seed bão hòa ở biên SoC;
   trung bình PPO tự cài còn tệ hơn không pin.
3. **Residual sát rule nhưng chưa vượt**: residual thua rule **5/5 seed**, trung bình cao hơn
   khoảng **0,22%**; đây là biến thể thêm **sau khi đã xem test**, không phải kết quả chính.

## 1. Phân bổ thời gian

| Phần | Slide | Nội dung | Thời lượng |
|---|---|---|---|
| Mở đầu | 1 | Tiêu đề, câu chốt | 0,3 phút |
| Bài toán | 2 | Pin, PV, TOU; LP chỉ tiết kiệm 7,9% | 1 phút |
| Dữ liệu | 3 | Proxy Bangkok; QĐ 4495/648; chia thời gian | 1 phút |
| RL | 4 | Quan sát, hành động, reward; PPO; cận LP | 1,5 phút |
| Chuẩn so sánh | 5 | Baseline, PPO, SAC, 5 seed, tuning | 1,5 phút |
| Kết quả | 6 | Hình theo seed | 1,25 phút |
| Kết quả | 7 | Ba điểm: dư địa, PPO lưỡng cực, residual | 1,25 phút |
| Chẩn đoán | 8 | Seed đứng yên, bão hòa, phạt cuối kỳ | 1 phút |
| Độ bền | 9 | Nhiễu dự báo; giá 2026; giới hạn | 1,5 phút |
| Kết luận | 10 | RL thuần chưa vượt rule; residual ổn định hơn | 1 phút |
| Q&A | 11 | Backup số liệu | dự phòng |

Tổng theo outline khoảng **11 phút**. Nếu ban tổ chức yêu cầu đúng **10 phút**, bỏ phần demo
ở slide 10 và rút slide 9 còn khoảng 1 phút.

## 2. Script từng slide

### Slide 1 — Tiêu đề (20–30 giây)

**Nói:**

> Chào thầy cô và các bạn. Nhóm em làm Đề tài 15: điều khiển hệ pin – PV cho tòa nhà văn
> phòng dưới biểu giá điện theo giờ. Nhóm so sánh RL với quy tắc kinh nghiệm, MPC và cận
> LP. Thông điệp chính không phải “RL luôn thắng”, mà là: trong bài toán có dư địa nhỏ này,
> **RL thuần chưa vượt được rule**; điều giúp RL ổn định hơn là đưa rule làm prior.

**Chuyển:** “Để thấy vì sao, em bắt đầu từ quy mô dư địa kinh tế.”

### Slide 2 — Bài toán và dư địa (1 phút)

**Nói:**

> Bài toán gồm PV mái nhà, pin và phụ tải văn phòng. Giá điện có cao điểm, thấp điểm và
> bình thường; mục tiêu là giảm chi phí điện nhưng vẫn tính hao mòn pin.
>
> Trên tập test, nếu không có pin, chi phí hiệu chỉnh là **4,869 × 10⁸ đ**. Quy tắc kinh
> nghiệm còn **4,530**, MPC dự báo **4,564**, và LP biết trước tương lai là **4,485**.
>
> Điểm quan trọng: LP là **cận dưới lý tưởng**, vậy mà chỉ giảm **7,9%** so với không pin.
> Rule đã lấy **88,2%** dư địa đó. Nói cách khác, bài toán này không còn nhiều “đất” cho
> một policy học từ đầu.

**Số liệu phải khớp:**

| Mốc | `adj_cost` (×10⁸ đ) | Tỷ lệ tiết kiệm / LP |
|---|---:|---:|
| Không pin | 4,869 | 0,000 |
| Rule | 4,530 | 0,882 |
| MPC dự báo | 4,564 | 0,794 |
| LP oracle | 4,485 | 1,000 |

**Chuyển:** “Vậy dư địa nhỏ như thế đến từ dữ liệu và giả định nào?”

### Slide 3 — Dữ liệu và giả định (1 phút)

**Nói:**

> Nhóm dùng phụ tải CU-BEMS của một tòa nhà ở Bangkok làm **proxy** cho phụ tải văn phòng,
> ghép với thời tiết Open-Meteo. Sau làm sạch còn **12.669 giờ hợp lệ trên 13.176 giờ**,
> tức thiếu khoảng **3,85%**, tương đương **75,4 tuần**.
>
> Lý do dùng Bangkok: nhóm chưa có bộ phụ tải tòa nhà Việt Nam đủ dài và có consent. Đây
> **không phải case study đo đạc tại Việt Nam**; nhóm gọi đúng là **proxy + transferability**.
>
> Giá lịch sử áp theo **QĐ 4495/QĐ-BCT** đến 19/03/2019 và **QĐ 648/QĐ-BCT** từ 20/03/2019.
> Kịch bản 2026 chỉ dùng zero-shot với **QĐ 2892/QĐ-BCT** và khung giờ **QĐ 963/QĐ-BCT**,
> không huấn luyện lại.
>
> Chia thời gian 60/20/20: train **7.601 giờ**, validation **2.534 giờ**, test **2.534 giờ**.
> Test chỉ dùng một lần để báo cáo.
>
> Một chi tiết cần nói đúng: chuỗi train có **9 khoảng trống > 1 giờ**, lớn nhất kéo dài
> **469 giờ** (tức **468 giờ thiếu dữ liệu**). Index vẫn đơn điệu và không trùng, nhưng
> episode lấy mẫu ngẫu nhiên có thể bắc qua khoảng trống. Tập test liên tục, nên kết quả
> test không bị ảnh hưởng trực tiếp; đây là hạn chế của quá trình học, không phải của test.

**Chuyển:** “Với dữ liệu đó, bài toán RL được phát biểu như thế nào?”

### Slide 4 — Bài toán RL (1,5 phút)

**Nói:**

> Quan sát có **19 chiều**: SoC, giờ dạng sin/cos, cuối tuần, giá hiện tại, phụ tải hiện tại,
> PV hiện tại, và **6 giờ dự báo** của phụ tải và PV. Trong đó `load_hat` là persistence
> theo tuần từ quá khứ nên **nhân quả**; còn `pv_hat` là **oracle forecast có nhiễu** —
> lấy thời tiết thực của giờ tương lai rồi thêm nhiễu log-normal (`sigma=0,15` mặc định),
> **không phải** dự báo nhân quả. Vì vậy kết quả là **upper bound theo chất lượng dự báo**,
> không dùng để khẳng định hiệu quả triển khai thực tế.
>
> Hành động là công suất pin chuẩn hóa trong **[-1, 1]**, tương ứng **±100 kW**. Pin có dung
> lượng **300 kWh**, SoC giới hạn **10–90%**, hiệu suất **0,95**, hao mòn **500 đ/kWh**.
>
> Reward là âm chi phí điện, trừ hao mòn pin, cộng điều chỉnh giá trị cuối kỳ để tránh
> chuyện xả cạn pin rồi “ăn gian” chi phí.
>
> PPO là bản nhóm tự cài từ **Phần A**: có GAE, clipped surrogate, khởi tạo trực giao và
> chuẩn hóa value target. Cận LP ở **Phần B.6** là mốc lý thuyết biết trước tương lai, không
> phải baseline công bằng. MPC dự báo mới là baseline thực tế hơn.

**Nếu bị hỏi:** “Sao không dùng LP làm controller?” → LP cần biết trước cả chuỗi tương lai,
không nhân quả được; LP chỉ dùng làm cận dưới.

**Nếu bị hỏi:** “`pv_hat` có phải dự báo thật không?” → Không. Đây là **oracle có nhiễu**:
thời tiết tương lai thực được lấy trước rồi mới thêm nhiễu. Tương quan với PV tương lai
khoảng **0,985**, MAE khoảng **1,7 kW** so với PV trung bình **15,1 kW**. Vì vậy phải nói
kết quả là **upper bound**, và muốn đánh giá triển khai thực tế cần thay bằng dự báo nhân quả
(persistence/AR/Open-Meteo historical forecast) rồi đánh giá rolling-origin.

**Chuyển:** “Nhóm so sánh những tác tử nào, và chống thiên vị seed bằng cách nào?”

### Slide 5 — Chuẩn so sánh và tác tử (1,5 phút)

**Nói:**

> Baseline gồm: không pin, rule kinh nghiệm, MPC dự báo, MPC hoàn hảo để kiểm chứng, và LP
> oracle. Tác tử RL gồm PPO tự cài, PPO/SB3, SAC/SB3; sau đó là hai biến thể dùng rule làm
> prior: PPO residual và PPO + BC.
>
> Mỗi cấu hình chạy **5 seed**. Nhóm tuning nhẹ trên **validation** với 1 seed rồi huấn luyện
> lại 5 seed bằng đúng cấu hình đã chọn; **test không dùng để chọn cấu hình**. Kết quả báo
> cáo trung bình ± độ lệch chuẩn, không chọn seed đẹp.
>
> Một caveat rất quan trọng: **residual và BC được thêm sau khi nhóm đã xem test**. Vì vậy
> chúng chỉ là **phân tích hậu kiểm**, không phải ứng viên được chọn trước. Nhóm không dùng
> chúng để tuyên bố vượt rule.

**Nếu bị hỏi:** “SAC 150k còn PPO 300k có công bằng?” → Không hoàn toàn. PPO cập nhật theo
batch 2.048 bước; SAC cập nhật một gradient mỗi bước, tức 150k lần cập nhật. Bảng có ghi
ngân sách để không so sánh như cùng số gradient.

**Chuyển:** “Vậy kết quả 5 seed trông như thế nào?”

### Slide 6 — Kết quả: hình theo seed (1,25 phút)

**Nói:**

> Mỗi chấm là một seed; đường ngắn màu là trung bình 5 seed. Đường đứt là rule, đường chấm
> là LP.
>
> Ba nhóm đầu là PPO tự cài, PPO/SB3 và SAC. PPO tự cài trải từ **4,673 đến 5,322 × 10⁸**,
> trung bình **4,954** – tệ hơn cả không pin. PPO/SB3 đỡ hơn, trung bình **4,744**, nhưng vẫn
> trải rộng **4,554–4,872**. SAC nằm sát nhau hơn nhiều: trung bình **4,608 ± 0,026**, nhưng
> vẫn cao hơn rule.
>
> Hai nhóm cuối là residual và BC; chúng bám sát đường rule hơn, nhưng **không seed nào của
> residual nằm dưới rule**.
>
> Hình này là lý do nhóm không thể nói “RL tốt hơn rule” chỉ vì một seed đẹp.

**Số liệu nhớ nhanh:**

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

**Nói:**

> **Một, dư địa nhỏ.** LP chỉ tiết kiệm 7,9%; rule đã lấy 88,2%. Vì vậy mọi chênh lệch
> giữa các RL policy đều nằm trong một khoảng rất hẹp.
>
> **Hai, PPO lưỡng cực.** Có seed gần như không dùng pin, có seed bão hòa ở biên SoC. PPO
> tự cài trung bình **4,954**, tệ hơn không pin; PPO/SB3 trung bình **4,744**.
>
> **Ba, residual gần rule nhưng vẫn thua.** Residual trung bình **4,540**, chỉ cao hơn rule
> **0,22%**, và tốt hơn MPC dự báo **4,564**. Nhưng seed tốt nhất vẫn cao hơn rule khoảng
> **0,0017%**, và **cả 5/5 seed đều thua rule**. SAC trung bình **4,608**, tức cao hơn rule
> khoảng **1,72%**.
>
> Nhóm nhấn mạnh lại: residual/BC là **hậu kiểm**. Kết quả chính là RL thuần chưa vượt rule;
> residual chỉ cho thấy prior giúp ổn định hơn, không phải một chiến thắng.

**Chuyển:** “Vì sao PPO lại lưỡng cực như vậy?”

### Slide 8 — Chẩn đoán (1 phút)

**Nói:**

> Nhóm chẩn đoán trên `diagnose_policy.csv`. Có hai kiểu thất bại.
>
> Một là **seed đứng yên**: PPO/SB3 seed 0 và 3 gần như không dùng pin, chỉ **0,19 chu kỳ**,
> chi phí xấp xỉ không pin.
>
> Hai là **bão hòa ở biên SoC**: PPO tự cài có **3/5 seed** kết thúc ở biên 30 hoặc 270 kWh.
> Clip fraction của PPO lên **0,49–0,87**, tức hành động thường xuyên bị cắt.
>
> Phạt cuối kỳ chỉ khoảng **0,3 × 10⁶ đ**, rất nhỏ so với chi phí **4,8 × 10⁸**; có thể chưa
> đủ mạnh để kéo policy khỏi biên. Nhưng đây mới là **giả thuyết**: nhóm chưa làm ablation
> riêng cho clip, reward scale và hệ số phạt cuối kỳ. Những gì đã kiểm chứng là môi trường
> hợp lệ và ràng buộc được giữ, không phải “policy đã hội tụ”.
>
> Cần nói thêm một giới hạn cài đặt: custom PPO hiện chỉ kiểm tra GAE bootstrap ở **bước
> cuối rollout**; khi episode bị cắt **giữa buffer**, giá trị trạng thái cuối chưa được lưu
> riêng trước reset. Đây là **xấp xỉ truncation** đã ghi nhận, nên custom PPO chỉ dùng làm
> **baseline tham khảo**, không dùng cho kết luận chính. Sửa đầy đủ cần cắt GAE tại biên
> episode và huấn luyện lại custom PPO.

**Chuyển:** “Vậy khi điều kiện thay đổi, kết quả có bền không?”

### Slide 9 — Độ bền và giới hạn (1,5 phút)

**Nói:**

> Với nhiễu dự báo, SAC giảm tỷ lệ tiết kiệm từ **0,693** ở sigma 0 xuống **0,642** ở sigma
> 0,3; chi phí từ **4,603** lên **4,622 × 10⁸**. Residual và BC gần như phẳng, nhưng phải
> đọc đúng: chúng bám rule nên ít phụ thuộc dự báo, **không phải** bằng chứng chúng dùng dự
> báo tốt hơn. SAC có phản ứng khi hoán vị `pv_hat`, chi phí tăng khoảng **12,3%**, cho thấy
> policy có dùng tín hiệu dự báo.
>
> Với biểu giá 2026 zero-shot, chi phí tuyệt đối tăng khoảng **26,8%**. MPC dự báo vượt lên
> rõ với **5,752 × 10⁸** và tỷ lệ tiết kiệm **0,909**; rule là **5,817 / 0,769**; residual
> **5,822 / 0,759** vẫn dưới rule; BC **5,812 / 0,780** chỉ nhỉnh hơn rule rất nhẹ; SAC
> **5,890 / 0,612**.
>
> Giới hạn: proxy Bangkok, một tòa nhà, mô hình PV chưa hiệu chuẩn bằng inverter, 5 seed và
> chưa có thử nghiệm phần cứng. Quan trọng hơn, `pv_hat` là **oracle forecast có nhiễu**,
> không phải dự báo nhân quả, nên mọi kết quả là **upper bound theo chất lượng dự báo**.
> Chuỗi train cũng có **9 khoảng trống > 1 giờ** (lớn nhất 469 giờ, tức 468 giờ thiếu dữ liệu),
> dù test liên tục. Custom PPO còn dùng xấp xỉ GAE truncation giữa buffer, nên chỉ là baseline
> tham khảo. Nếu triển khai tại Việt Nam cần dữ liệu thật, dự báo nhân quả/rolling-origin,
> retrain với biểu giá hiện hành và kiểm tra an toàn pin.

**Chuyển:** “Từ đó, kết luận của nhóm là gì?”

### Slide 10 — Kết luận / demo (1 phút)

**Nói:**

> Kết luận: trong bài toán này, **RL thuần chưa vượt rule**. Rule mạnh vì dư địa nhỏ và cấu
> trúc TOU khá rõ. Residual và BC cải thiện độ ổn định, nhưng là **hậu kiểm**; residual vẫn
> thua rule **5/5 seed**.
>
> Đóng góp của nhóm nằm ở pipeline đầy đủ: PPO tự cài từ Phần A, cận LP ở B.6, đánh giá 5
> seed, chẩn đoán và robustness. Thông điệp cuối: **đừng hỏi RL có thắng không; hãy hỏi
> dư địa có đủ lớn để RL thắng hay không.**

Nếu còn thời gian, mở dashboard 20–30 giây theo `DEMO_CHECKLIST.md`; nếu không, bỏ demo và
kết thúc bằng câu trên.

### Slide 11 — Backup (chỉ Q&A)

Chỉ mở khi bị hỏi số liệu chi tiết. Các bảng cần nắm:

- Bảng đầy đủ 9 phương pháp trong `results/summary_tables.txt`.
- Per-seed trong `results/*_metrics.csv`, `results/diagnose_policy.csv`.
- Robustness trong `results/robustness_summary.csv`.
- Provenance 5 seed trong `results/provenance.csv`.

## 3. Câu chuyển ý nhanh

| Từ | Sang | Câu nối |
|---|---|---|
| Slide 2 | Slide 3 | “Dư địa nhỏ như vậy đến từ dữ liệu và giả định nào?” |
| Slide 3 | Slide 4 | “Với dữ liệu đó, bài toán RL được phát biểu ra sao?” |
| Slide 4 | Slide 5 | “Nhóm so sánh với những gì, và chống thiên vị seed thế nào?” |
| Slide 5 | Slide 6 | “Vậy kết quả 5 seed trông như thế nào?” |
| Slide 6 | Slide 7 | “Ba điểm rút ra từ hình này.” |
| Slide 7 | Slide 8 | “Vì sao PPO lại lưỡng cực?” |
| Slide 8 | Slide 9 | “Khi điều kiện thay đổi, kết quả có bền không?” |
| Slide 9 | Slide 10 | “Từ đó, kết luận của nhóm là gì?” |

## 4. Nếu hết giờ

- **Còn 5 phút:** slide 2 (30 giây) → slide 3 (30 giây) → slide 5 (30 giây) → slide 7
  (1,5 phút) → slide 9 (1 phút) → slide 10 (30 giây). Bỏ slide 4, 6, 8 và demo.
- **Còn 2 phút:** chỉ slide 2 + slide 7 + slide 10. Đọc đúng ba câu chốt ở mục 0.
- **Bị ngắt giữa slide 6:** bỏ qua hình, nói ngay “PPO trải rộng, SAC ổn định hơn nhưng vẫn
  thua rule; residual thua 5/5 seed”.

## 5. Những câu không nên nói

- “RL vượt rule” — không đúng với kết quả chính.
- “Residual là phương pháp chính” — sai; residual/BC là hậu kiểm.
- “Bangkok đại diện cho Việt Nam” — sai; chỉ là proxy + transferability.
- “PPO nói chung kém” — chỉ kết luận trong bài toán, ngân sách và cấu hình này.
- “LP là baseline công bằng” — LP biết trước tương lai; chỉ là cận dưới.
- “`pv_hat` là dự báo thật/nhân quả” — sai; đây là **oracle có nhiễu**, kết quả chỉ là upper bound.
- “Custom PPO đã xử lý đúng mọi truncation” — sai; truncation giữa buffer vẫn là xấp xỉ.
- “SAC tiết kiệm 67,9%” — phải nói **67,9% dư địa so với LP**, không phải 67,9% hóa đơn.
- “Giá 2026 là kết quả huấn luyện” — là zero-shot, chưa retrain.

## 6. Checklist trước giờ

- [ ] Mở `slides/de_tai_15.pptx`, vào **Presenter View**, kiểm tra speaker notes.
- [ ] Đọc trước `slides/docs/HUONG_DAN_THUYET_TRINH.md` để nắm 3 câu chốt và bảng số liệu.
- [ ] Mở sẵn `slides/docs/FAQ.md` trên điện thoại hoặc tab ẩn.
- [ ] Mở sẵn dashboard nếu định demo; xem `DEMO_CHECKLIST.md`.
- [ ] Nhớ 3 caveat: oracle `pv_hat`, residual/BC là hậu kiểm, GAE truncation của custom PPO.
- [ ] Có backup PDF/PPTX và ảnh `slides/figures/seed_cost.png`, `robustness.png`.
- [ ] Tắt thông báo, ẩn bookmark, để chế độ trình bày.
- [ ] Đồng hồ đặt ở chế độ im lặng; canh mốc 5 phút và 9 phút.
