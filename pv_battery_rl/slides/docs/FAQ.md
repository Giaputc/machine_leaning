# FAQ — Đề tài 15

> Các câu hỏi thường gặp khi bảo vệ. Trả lời ngắn trước, chỉ mở rộng nếu bị hỏi tiếp.
> Số liệu lấy từ `results/` tại commit hiện tại.

## A. Dữ liệu và phạm vi

### 1. Vì sao dùng dữ liệu Bangkok mà không dùng dữ liệu Việt Nam?

**Ngắn:** Vì chưa có bộ phụ tải tòa nhà Việt Nam đủ dài, đủ sạch và có consent để dùng
trong học thuật. CU-BEMS Bangkok là bộ công khai, có phụ tải văn phòng theo giờ, phù hợp để
làm **proxy** và kiểm tra **transferability**.

**Không nên nói:** “Việt Nam không có giá điện theo giờ” hoặc “Bangkok giống Việt Nam”.
Khác biệt về khí hậu, phụ tải, thiết bị và biểu giá vẫn còn; kết quả không phải chi phí thực
tế của một tòa nhà Việt Nam.

### 2. Đây có phải case study Việt Nam không?

**Không.** Đây là thực nghiệm trên **phụ tải proxy Bangkok** + **biểu giá TOU Việt Nam**.
Đóng góp là kiểm tra khả năng chuyển bối cảnh của thuật toán, không phải đo đạc hay kết luận
về một tòa nhà cụ thể tại Việt Nam.

### 3. Vì sao áp biểu giá Việt Nam lên dữ liệu Bangkok?

**Ngắn:** Để kiểm tra policy có học được cấu trúc TOU Việt Nam hay không, trong khi vẫn dùng
được bộ phụ tải đủ dài. Đây là bài toán **transferability**, không phải bài toán tính hóa đơn
thật.

### 4. Biểu giá nào được dùng?

- Huấn luyện/đánh giá lịch sử: **QĐ 4495/QĐ-BCT** đến 19/03/2019; **QĐ 648/QĐ-BCT** từ
  20/03/2019; khung giờ theo Thông tư 16/2014/TT-BCT.
- Kịch bản 2026 zero-shot: **QĐ 2892/QĐ-BCT** (hiệu lực 01/11/2026; bình thường 2.829,
  thấp điểm 1.577, cao điểm 4.924 đ/kWh) và khung giờ **QĐ 963/QĐ-BCT** (hiệu lực
  22/04/2026; cao điểm 17:30–22:30 T2–T7; thấp điểm 00:00–06:00; Chủ nhật không cao điểm).
- Giá chưa VAT, đối tượng kinh doanh phù hợp với phụ tải văn phòng.

### 5. Vì sao train chủ yếu dùng QĐ 4495 còn val/test dùng QĐ 648?

Vì chia tập **theo thời gian 60/20/20**, không chia ngẫu nhiên. Train kết thúc
`2019-06-03 10:00`, nên phần lớn train nằm trước mốc đổi giá 20/03/2019; val/test nằm hoàn
toàn sau mốc đó. Độ lệch này được dùng như một kịch bản **tariff shift** tự nhiên, nhưng phải
nêu rõ khi diễn giải.

### 6. Chia tập thế nào?

- Train: `2018-07-01 00:00` – `2019-06-03 10:00`, **7.601 giờ**.
- Validation: `2019-06-03 11:00` – `2019-09-17 09:00`, **2.534 giờ**.
- Test: `2019-09-17 10:00` – `2019-12-31 23:00`, **2.534 giờ**.

Test chỉ dùng một lần để báo cáo kết quả cuối; không dùng để chọn cấu hình.

## B. Phương pháp

### 7. LP oracle là gì, có phải baseline công bằng không?

**Không.** LP oracle giải bài toán tối ưu với **toàn bộ chuỗi tương lai đã biết**, nên chỉ là
**cận dưới lý thuyết**. Nó trả lời “nếu biết trước mọi thứ thì tiết kiệm tối đa bao nhiêu”,
không phải một controller nhân quả. Baseline công bằng hơn là **MPC dự báo** và **rule**.

### 8. Vì sao rule lại mạnh?

Vì bài toán có cấu trúc TOU rõ: giá cao điểm và thấp điểm lặp lại mỗi ngày, pin 300 kWh đủ
dịch chuyển một phần phụ tải, và dư địa tổng chỉ 7,9%. Một rule đơn giản dựa trên SoC, giờ
giá, PV và phụ tải hiện tại đã lấy **88,2%** dư địa của LP. Rule không cần dự báo dài, nên
khó bị lỗi do forecast.

### 9. Vì sao PPO lưỡng cực?

**Ngắn:** Policy rơi vào hai kiểu cực đoan: gần như không dùng pin, hoặc bão hòa ở biên SoC.
PPO tự cài có **3/5 seed** kết thúc ở biên 30 hoặc 270 kWh; PPO/SB3 có **2/5 seed** chỉ
**0,19 chu kỳ**. Clip fraction lên **0,49–0,87**, tức hành động thường xuyên bị cắt.

**Giả thuyết:** reward scale, hệ số phạt cuối kỳ còn nhỏ (khoảng **0,3 × 10⁶ đ** so với chi
phí **4,8 × 10⁸**), và tuning ngắn trên validation. Nhóm chưa ablation riêng từng yếu tố, nên
đây là **giả thuyết**, không phải kết luận nhân quả.

### 10. Vì sao SAC ổn định hơn PPO nhưng vẫn thua rule?

SAC là off-policy, cập nhật một gradient mỗi bước, giữ replay buffer, nên ít phụ thuộc seed
hơn: trung bình **4,608 ± 0,026 × 10⁸**, clip fraction thấp hơn PPO. Nhưng SAC vẫn học từ
đầu, không có prior rule, nên chỉ lấy **67,9%** dư địa; rule lấy **88,2%**.

### 11. SAC 150k bước còn PPO 300k có công bằng không?

**Không hoàn toàn về số gradient.** PPO dùng 300.000 bước tương tác, cập nhật theo batch
2.048 bước; SAC dùng 150.000 bước nhưng cập nhật một gradient **mỗi bước** (`train_freq=1`),
tức 150.000 lần cập nhật. Bảng có ghi rõ ngân sách; nhóm không tuyên bố “cùng compute”.
Cần đọc thứ hạng kèm caveat này.

### 12. Vì sao residual gần rule nhưng vẫn thua 5/5 seed?

Residual đặt `a_env = clip(a_rule + 0,25 · a_θ, -1, 1)`, nên policy chỉ học phần hiệu chỉnh
quanh rule. Nó tránh được kiểu “đứng yên/xả cạn”, nhưng trần cải thiện hẹp: trung bình
**4,540 × 10⁸** so với rule **4,530**, tức cao hơn khoảng **0,22%**; seed tốt nhất vẫn cao
hơn khoảng **0,0017%**. Cả 5/5 seed đều trên rule. Đây là **hậu kiểm**, không phải kết quả
được chọn trước.

### 13. Residual/BC có phải kết quả chính không?

**Không.** Cả hai được thêm **sau khi nhóm đã xem test**, nên chỉ là phân tích hậu kiểm.
Không dùng để chọn mô hình, không dùng để tuyên bố vượt rule. Kết quả chính là các tác tử
được chọn trước: PPO tự cài, PPO/SB3, SAC, cùng baseline rule/MPC/LP.

### 14. Vì sao dùng `adj_cost` thay vì `cost`?

Vì các policy có thể kết thúc với SoC khác nhau. `adj_cost = cost - v_term · (s_final - s_0)`
điều chỉnh giá trị pin còn lại, để không policy nào được lợi bằng cách xả cạn pin. Bảng kết
quả dùng `adj_cost`; `cost` thô được ghi riêng trong `results/*_metrics.csv`.

### 15. Vì sao reward có hao mòn pin?

Nếu không tính hao mòn, policy có thể sạc/xả liên tục để chênh giá, làm hỏng pin. Hao mòn
**500 đ/kWh** đưa chi phí chu kỳ vào reward, buộc policy cân bằng giữa tiết kiệm điện và tuổi
thọ pin.

### 16. Vì sao không dùng TRPO?

TRPO là nền lý thuyết ở Phần B; PPO là xấp xỉ trust-region thực dụng hơn, dễ cài, ổn định
với batch lớn và phù hợp không gian hành động liên tục. Trong phạm vi bài này, PPO là lựa
chọn hợp lý để cài từ đầu và đối chiếu với SB3.

## C. Kết quả và diễn giải

### 17. Kết quả có ý nghĩa thống kê không?

Nhóm báo cáo **5 seed**, trung bình ± độ lệch chuẩn, median và bootstrap CI trong
`results/robustness_summary.csv`. Chênh lệch residual–rule rất nhỏ nhưng **nhất quán 5/5
seed**; nhóm chưa chạy formal hypothesis test. Vì vậy nên nói “nhất quán qua 5 seed”, không
nên nói “khác biệt có ý nghĩa thống kê” nếu chưa test.

### 18. Vì sao nói “dư địa chỉ 7,9%”?

Vì LP oracle – cận dưới biết trước tương lai – chỉ giảm chi phí từ **4,869** xuống **4,485
× 10⁸ đ**, tức **7,9%** so với không pin. Đây là mức tiết kiệm tối đa lý thuyết; controller
thực tế sẽ thấp hơn. Rule đã lấy **88,2%** của mức tối đa đó.

### 19. Vì sao nói SAC tiết kiệm 67,9%?

Phải nói đầy đủ: **67,9% dư địa so với LP**, không phải 67,9% hóa đơn. Cụ thể SAC có
`saving_ratio_vs_LP = 0,679`; chi phí **4,608 × 10⁸** so với không pin **4,869** và LP
**4,485**.

### 20. Vì sao giá 2026 làm MPC vượt lên?

Đây là kịch bản **zero-shot**: áp biểu giá và khung giờ mới lên policy đã huấn luyện bằng giá
cũ, không retrain. MPC dự báo tận dụng được cấu trúc giá/khung giờ mới tốt hơn; các policy RL
không được cập nhật. Kết quả: MPC **5,752 / 0,909**, rule **5,817 / 0,769**, residual
**5,822 / 0,759**, BC **5,812 / 0,780**, SAC **5,890 / 0,612** (`× 10⁸ đ` / tỷ lệ tiết kiệm).
BC chỉ nhỉnh hơn rule rất nhẹ; residual vẫn dưới rule. Không nên suy ra “MPC luôn tốt hơn RL”
ngoài kịch bản này.

### 21. Vì sao residual/BC ít nhạy với nhiễu dự báo?

Vì chúng bám rule; rule chủ yếu dùng trạng thái hiện tại nên ít phụ thuộc `pv_hat`/`load_hat`.
Đây là **độ bền có chủ đích**, không phải bằng chứng policy khai thác dự báo tốt. Ngược lại,
SAC phản ứng rõ khi hoán vị `pv_hat` (chi phí tăng khoảng **12,3%**), cho thấy SAC có dùng
tín hiệu dự báo.

### 22. Vậy RL có thất bại không?

Không nên kết luận “RL vô dụng”. Kết luận đúng: trong bài toán **dư địa nhỏ, rule mạnh, ngân
sách huấn luyện ngắn**, RL thuần chưa vượt rule. RL vẫn đóng góp: PPO tự cài đúng, SAC ổn
định hơn PPO, residual/BC cho thấy prior giúp giảm phương sai, và pipeline đủ để chạy lại
khi có dữ liệu/ngân sách tốt hơn.

### 23. Nếu triển khai thật cần gì?

- Dữ liệu phụ tải tòa nhà Việt Nam đủ dài, có consent, và mô hình PV hiệu chuẩn bằng inverter.
- Retrain với biểu giá hiện hành và kiểm tra định kỳ khi giá đổi.
- Ràng buộc an toàn pin, dự phòng mất điện, giới hạn công suất, giao tiếp inverter/BMS.
- Đánh giá hardware-in-the-loop và fallback rule; không chạy RL mù trên thiết bị thật.

## D. Demo và vận hành

### 24. Dashboard Streamlit bị login thì sao?

App có thể đang để **private** hoặc yêu cầu đăng nhập. Khi demo, nếu URL trả về trang login,
không debug trực tiếp; chuyển sang slide 6/7/9 và nói “dashboard đọc trực tiếp từ `results/`,
hôm nay app đang yêu cầu đăng nhập”. Chi tiết fallback trong `DEMO_CHECKLIST.md`.

### 25. Nếu bị hỏi “sao không chọn seed đẹp nhất?”

Vì như vậy là cherry-pick. Nhóm báo cáo **trung bình ± độ lệch chuẩn qua 5 seed**, kèm hình
từng seed và bảng per-seed. Seed tốt nhất của residual vẫn thua rule, nên việc chọn seed đẹp
không cứu được kết luận.

## E. Caveat phương pháp

### 26. `pv_hat` có phải dự báo thật không? Có look-ahead không?

**Không phải dự báo nhân quả.** Trong môi trường mô phỏng, `pv_hat[t+k]` được tính từ **thời
tiết thực tại đúng giờ tương lai** `t+k`, sau đó nhân nhiễu log-normal (`sigma=0,15` mặc
định). Vì vậy có **yếu tố look-ahead** trong mô phỏng, nhưng không phải dữ liệu PV tương lai
thô; đúng hơn phải gọi là **oracle forecast có nhiễu**. Tương quan với PV tương lai khoảng
**0,985**, MAE khoảng **1,7 kW** so với PV trung bình **15,1 kW**. Hệ quả: kết quả là
**upper bound theo chất lượng dự báo**, không dùng để khẳng định hiệu quả triển khai thực tế.
Ngược lại, `load_hat` là persistence theo tuần (`t-168h`) nên **nhân quả**.

**Không nên nói:** “Agent nhìn thấy PV tương lai thật” hoặc “`pv_hat` là dự báo thật”.
**Nên nói:** “Đây là oracle có nhiễu; kết quả là upper bound, cần thay bằng dự báo nhân quả
(persistence/AR/Open-Meteo historical forecast) và đánh giá rolling-origin trước khi triển khai.”

### 27. GAE truncation ảnh hưởng đến kết quả chính không?

**Không ảnh hưởng trực tiếp.** Vấn đề chỉ nằm ở **custom PPO**: test OK 7 kiểm tra bootstrap
ở bước cuối rollout, nhưng khi episode bị cắt **giữa buffer**, giá trị `V(s_T)` chưa được lưu
riêng trước reset. Đây là **xấp xỉ truncation** đã ghi nhận; custom PPO chỉ dùng làm **baseline
tham khảo**, không dùng cho kết luận chính. Các kết luận chính dựa trên rule, MPC, LP, PPO/SB3
và SAC. Sửa đầy đủ cần lưu `V(s_T)` trước reset, cắt GAE tại biên episode và **huấn luyện lại**
custom PPO; nhóm không làm vì sẽ thay đổi kết quả đã báo cáo và không cần thiết cho kết luận.

**Không nên nói:** “Tất cả GAE đã được kiểm tra đầy đủ”. **Nên nói:** “Test đã phủ bước cuối
rollout; truncation giữa buffer là xấp xỉ và được ghi rõ là hạn chế.”

### 28. Train có khoảng trống dữ liệu thì kết quả test có đáng tin không?

**Test vẫn liên tục**, nên kết quả test không bị ảnh hưởng trực tiếp bởi gap. Tuy nhiên,
chuỗi train có **9 khoảng trống > 1 giờ**, lớn nhất kéo dài **469 giờ** (tức **468 giờ thiếu
dữ liệu**; `2018-08-22 01:00` → `2018-09-10 14:00`). Index vẫn đơn điệu và không trùng, nhưng
episode lấy mẫu ngẫu nhiên có thể bắc qua khoảng trống, làm quá trình học bị nhiễu. Đây là
hạn chế của train, không phải của test; không nên nói “dữ liệu liên tục hoàn toàn”.

### 29. Dashboard cảnh báo oracle `pv_hat` — có phải kết quả sai không?

**Không.** Cảnh báo là để nêu đúng **phạm vi diễn giải**: kết quả đúng trong mô phỏng với giả
định dự báo oracle có nhiễu, nhưng không phải bằng chứng hiệu quả ngoài thực tế. Dashboard vẫn
đọc trực tiếp từ `results/`; con số không đổi. Khi thuyết trình, nên chủ động nêu cảnh báo này
trước khi bị hỏi.

### 30. Vì sao không sửa GAE rồi train lại custom PPO?

Vì mục tiêu của đợt hoàn thiện là **giữ nguyên kết quả đã báo cáo** và không đổi logic huấn
luyện. Sửa GAE truncation sẽ làm custom PPO thay đổi, kéo theo bảng kết quả, hình, dashboard và
slide; trong khi custom PPO chỉ là baseline tham khảo. Nhóm chọn ghi rõ hạn chế thay vì che
giấu. Nếu có thêm thời gian, hướng đúng là sửa GAE, thêm test giữa buffer, train lại 5 seed và
cập nhật toàn bộ kết quả.
