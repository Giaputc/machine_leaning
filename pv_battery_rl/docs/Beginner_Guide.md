# Hướng dẫn Đề tài 15 phần D cho người chưa biết Machine Learning

> Tài liệu này giả định người đọc **chưa biết gì về học máy**. Mình dùng ví dụ đời thường trước, rồi mới nêu tên kỹ thuật. Sau khi đọc xong, bạn sẽ hiểu vì sao dự án cần học máy, tại sao có lúc pin “chạy” mà tiền điện vẫn không giảm, và cách đọc bảng kết quả.

---

## 0. Đọc cái này trước

Bạn không cần biết toán cao cấp hay lập trình để hiểu phần lớn tài liệu này. Có ba câu cần nhớ:

1. **Học máy là để máy tự học từ kinh nghiệm, thay vì mình viết sẵn mọi quy tắc.**
2. **Pin là cái bình nước: vặn vòi hết cỡ mà bình đã cạn thì vẫn không có nước chảy.**
3. **Tiền điện không giảm trong một số seed là lỗi học của chính sách, không phải lỗi thời tiết.**

---

## 1. Machine Learning là gì?

Machine Learning (học máy) là cách dạy máy **học từ kinh nghiệm**, thay vì viết sẵn mọi quy tắc.

Ví dụ: nếu bạn viết sẵn “nếu trời nắng thì sạc pin, nếu tối thì xả”, đó là **quy tắc do con người nghĩ ra**. Nếu bạn để máy tự thử nhiều cách, tự xem cách nào làm hóa đơn điện thấp nhất, đó là **học máy**.

Có ba loại học máy phổ biến:

| Loại | Ví dụ |
|---|---|
| Học có giám sát | Cho máy xem 1000 ảnh mèo, bảo “đây là mèo”, rồi nó nhận ảnh mới. |
| Học không giám sát | Cho máy xem nhiều hành vi người dùng, nó tự nhóm người giống nhau. |
| **Học tăng cường (RL)** | Để máy thử hành động trong môi trường, được thưởng/phạt, rồi học dần. |

Dự án này dùng **học tăng cường**.

---

## 2. Học tăng cường bằng ví dụ “dạy chó”

Tưởng tượng bạn dạy một chú chó ngồi:

1. Bạn ra lệnh “ngồi”.
2. Chó thử một động tác.
3. Nếu ngồi đúng, bạn cho bánh (thưởng). Nếu sai, không cho (phạt nhẹ).
4. Lặp lại nhiều lần. Chó dần hiểu động tác nào được bánh.

Trong học tăng cường:

| Từ kỹ thuật | Nghĩa đời thường |
|---|---|
| Agent (tác tử) | Chú chó / bộ não điều khiển pin |
| Environment (môi trường) | Thế giới xung quanh: tòa nhà, giá điện, thời tiết |
| State / Observation | Những gì tác tử “nhìn thấy”: giờ hiện tại, giá điện, tải, dự báo nắng |
| Action | Động tác tác tử làm: sạc, xả, hoặc không làm gì |
| Reward | Điểm thưởng/phạt sau mỗi động tác |
| Policy | Bộ luật trong đầu tác tử: “nhìn thấy thế này thì làm thế này” |
| Episode | Một đợt chạy, ở đây là 168 giờ = 1 tuần |

Điểm mấu chốt: tác tử **không biết trước đáp án**. Nó phải tự thử.

---

## 3. Bài toán thực tế của đề tài

Tòa nhà có:

- **Phụ tải**: lượng điện dùng mỗi giờ.
- **PV mái nhà**: điện mặt trời tạo ra mỗi giờ.
- **Pin lưu trữ**: có thể sạc/xả, nhưng có giới hạn.
- **Biểu giá TOU**: giờ cao điểm đắt, giờ thấp điểm rẻ.

Mục tiêu: làm sao **trả ít tiền điện nhất**, mà không làm pin hỏng nhanh.

Vì sao không phải lúc nào cũng xả pin?

- Xả pin lúc giá cao thì lời.
- Nhưng pin bị hao mòn mỗi lần sạc/xả.
- Và nếu cuối tập pin cạn, bạn phải “trả giá” cho năng lượng đã dùng của pin.

Nên bài toán là một bài **cân bằng**, không phải “cứ xả là tốt”.

### 3.1. Chiến thuật cụ thể đang dùng

Chiến thuật cốt lõi là **chênh lệch giá TOU**: mua điện lúc rẻ, dùng pin thay cho điện lưới lúc đắt. Với dữ liệu 2019 (QĐ 648):

| Khung | Giá | Giờ |
|---|---:|---|
| Thấp điểm | 1.361 đ/kWh | 22h–04h |
| Bình thường | 2.442 đ/kWh | còn lại |
| Cao điểm | 4.251 đ/kWh | 09h30–11h30, 17h–20h (T2–T7) |

Chênh lệch mua–dùng là `4.251 − 1.361 = 2.890 đ/kWh`; trừ hao mòn `500 đ/kWh` và tổn hao hiệu suất ~5% vẫn còn lãi. Đó là “động cơ” kinh tế của toàn bộ bài toán.

Quy tắc kinh nghiệm trong `src/baselines.py` dùng bốn nhánh, với hai ngưỡng tự tính từ giá:

- `lo = (giá nhỏ nhất + giá trung vị) / 2 ≈ 1.902 đ/kWh`
- `hi = (giá trung vị + giá lớn nhất) / 2 ≈ 3.347 đ/kWh`

| Tình huống mỗi giờ | Hành động |
|---|---|
| PV thừa (`load < pv`) | Sạc từ PV trước, vì bán lên lưới có `sell = 0` |
| Giá ≥ `hi` | Xả pin thay điện lưới đắt |
| Giá ≤ `lo` | Sạc từ lưới lúc rẻ |
| Giá ở giữa | Không làm gì, giữ pin cho cao điểm sau |

Vì giờ 9 và 11 có nửa giờ bình thường + nửa giờ cao điểm, giá trung bình đúng bằng `hi ≈ 3.347`, nên quy tắc tự động xả ở 9h, 10h, 11h và 17h–19h.

Các “phanh” không được bỏ qua:

- Pin `300 kWh`, công suất tối đa `100 kW`.
- SoC chỉ chạy trong `30–270 kWh` (10%–90%).
- Hiệu suất sạc/xả `0,95`.
- Hao mòn `500 đ` mỗi kWh thông qua.
- Cuối tập, năng lượng còn lại được định giá bằng `v_term = giá trung bình`, nên xả cạn pin sẽ bị trừ điểm.
- Không có doanh thu bán điện (`sell = 0`), nên tự dùng PV luôn tốt hơn đẩy lên lưới.

Nói cách khác: không phải “cứ xả là lời”, mà phải **xả đúng giờ, đúng lượng, chừa pin cho cao điểm sau**. PPO/SAC không được viết sẵn bốn nhánh này; chúng chỉ nhìn `obs` và học từ phần thưởng. Vì vậy có seed học được một phần, có seed rơi vào “xả cạn rồi đứng im” — đó là nội dung mục 8.

---

## 4. Tác tử “nhìn thấy” gì?

Mỗi giờ, tác tử nhận một dãy số gọi là `obs` (observation). Trong đề tài có 19 số, nhưng bạn chỉ cần hiểu nhóm chính:

- Giờ trong ngày: để biết đang sáng hay tối.
- Ngày cuối tuần hay không.
- Giá điện hiện tại.
- Phụ tải hiện tại.
- Sản lượng PV hiện tại.
- Dự báo 6 giờ tới của phụ tải (`load_hat`, persistence từ quá khứ).
- Dự báo 6 giờ tới của PV (`pv_hat`, oracle có nhiễu trong mô phỏng).
- Trạng thái sạc của pin (đang đầy hay cạn).

Lưu ý quan trọng: trong mô phỏng này, `pv_hat` là **oracle forecast có nhiễu**: tại mỗi giờ, giá trị PV tương lai được tính từ thời tiết thực của chính giờ đó rồi thêm nhiễu log-normal. Vì vậy tác tử thực chất thấy PV tương lai gần như chính xác; kết quả là **upper bound** theo chất lượng dự báo, không phải bằng chứng cho triển khai thực tế. Ngược lại, `load_hat` là persistence từ quá khứ nên là nhân quả.

---

## 5. Action: một số từ −1 đến 1

Tác tử không nói “sạc 37,5 kW”. Nó chỉ xuất một số `a` trong đoạn `[-1, 1]`:

| Giá trị `a` | Ý nghĩa |
|---|---|
| `+1` | Sạc mạnh nhất |
| `+0,5` | Sạc vừa phải |
| `0` | Không làm gì |
| `−0,5` | Xả vừa phải |
| `−1` | Xả mạnh nhất |

Con số này nhân với công suất tối đa 100 kW để thành lệnh công suất.

Quan trọng: **lệnh không phải lúc nào cũng thực hiện được**. Nếu pin đã đầy, lệnh sạc bị chặn. Nếu pin đã cạn, lệnh xả bị chặn. Đây là điểm gây hiểu lầm lớn nhất — mình sẽ quay lại ở mục 8.

---

## 6. Reward: tác tử được chấm điểm thế nào?

Mỗi giờ, sau khi tác tử hành động, môi trường tính:

```text
phần thưởng = −(chi phí điện trong giờ đó − giá trị năng lượng pin thay đổi) / hệ số
```

Nói đơn giản:

- Tiền điện càng cao → điểm càng thấp (xấu).
- Giữ được năng lượng trong pin → được cộng điểm.
- Hao mòn pin → bị trừ điểm.

Cộng dồn 168 giờ lại, tổng phần thưởng tương ứng với **âm chi phí hiệu chỉnh** của cả tuần.

---

## 7. Các thuật toán — giải thích bằng ví dụ dễ hiểu

### 7.1. Quy tắc kinh nghiệm (Rule)

**Ví dụ:** Bạn là người giữ pin và có một tờ giấy dán trên tủ:

> “Ban đêm điện rẻ thì sạc đầy. Buổi tối 17h–20h điện đắt thì xả ra dùng. Nếu mặt trời thừa thì sạc tiếp.”

Bạn không cần học, chỉ làm theo tờ giấy. Cách này ngây thơ nhưng hiệu quả, vì nó đúng với bản chất TOU: mua rẻ, dùng chỗ đắt. Trong đề tài, quy tắc này giảm tiền điện từ `4,869e8` xuống `4,307e8`.

### 7.2. MPC — nhìn trước 24 giờ

**Ví dụ:** Bạn định nấu ăn tối nay. Thay vì đoán, bạn mở lịch giá điện của **24 giờ tới**, thấy 18h là đắt nhất, 2h sáng là rẻ nhất. Bạn quyết định: “đêm nay sạc, 18h xả”.

Nhưng bạn **chỉ làm động tác ngay tại giờ hiện tại**, rồi sang giờ sau lại mở lịch mới và quyết định lại. Giống như đi xe vừa đi vừa nhìn đường phía trước, không phải lên lịch cứng cả ngày.

### 7.3. LP Oracle — có trước đáp án

**Ví dụ:** Bạn có lịch giá điện của **toàn bộ tương lai**, kể cả ngày mai, tuần sau. Bạn biết chắc giờ nào đắt nhất, giờ nào rẻ nhất. Vì vậy bạn sắp xếp hoàn hảo.

Đây là “đáp án bài thi”. Không ai làm tốt hơn được, nên mình dùng nó làm **cận dưới** — mức chi phí thấp nhất có thể. Nó không thực tế vì thực tế không ai biết trước tương lai.

### 7.4. PPO — học như tập bóng rổ với huấn luyện viên

**Ví dụ:** Bạn tập ném bóng. Huấn luyện viên nói:

> “Lần trước bạn ném hơi cao. Lần này chỉnh **nhẹ** xuống thôi, đừng đổi kiểu ném hoàn toàn.”

PPO làm y hệt:

- Thử một hành động.
- Nếu kết quả tốt, làm hành động đó thường xuyên hơn.
- Nếu kết quả xấu, làm ít đi.
- Nhưng **giới hạn mỗi lần chỉnh** để không bị giật cục.

Cái “giới hạn chỉnh” đó gọi là **clip** — giống như huấn luyện viên không cho bạn đổi tư thế quá đà sau một lần ném hỏng.

### 7.5. SAC — vừa ăn món ngon, vừa thử món mới

**Ví dụ:** Bạn đi ăn ở một thành phố lạ.

- Nếu lúc nào cũng ăn quán đã biết ngon → bạn không khám phá gì mới.
- Nếu lúc nào cũng thử quán lạ → bạn có khi ăn món dở.

SAC chọn cách trung tính: phần lớn thời gian ăn quán ngon đã biết, nhưng vẫn giữ một chút tò mò để thử quán mới. Trong đề tài, “quán ngon” là hành động từng cho chi phí thấp; “quán mới” là hành động ngẫu nhiên có thể mang lại cách tiết kiệm tốt hơn.

### 7.6. PPO tự cài — tự đóng huấn luyện viên bằng Lego

Thay vì dùng huấn luyện viên có sẵn trong thư viện (`stable-baselines3`), mình **tự lắp huấn luyện viên từ đầu** bằng PyTorch.

**Ví dụ:** Thay vì mua một cái máy pha cà phê, bạn tự lắp từ dây, bơm và đồng hồ. Nhờ vậy bạn thấy bên trong hoạt động ra sao — và phát hiện một đoạn dây nối nhầm.

Đoạn dây nối nhầm ở đây là **log-prob**: mình đo “xác suất cũ” trước khi lệnh bị cắt, nhưng đo “xác suất mới” sau khi cắt. Giống như so sánh tốc độ xe trước và sau khi phanh bằng hai cách đo khác nhau — tưởng xe tăng tốc trong khi thực tế không.

Đã sửa, và có test `OK 6` kiểm chứng.

### 7.7. Vì sao PPO hay SAC khác nhau?

| | PPO | SAC |
|---|---|---|
| Tính cách | Thận trọng, chỉnh nhẹ từng bước | Tò mò hơn, thử nhiều hơn |
| Sửa lỗi | Dễ ổn định | Cần nhiều bước hơn |
| Ở đề tài này | Có 2 seed dừng ở nghiệm “không dùng pin” | Ổn định hơn nhưng vẫn chưa thắng quy tắc |

### 7.8. Residual và behavior cloning — “học viên đứng cạnh huấn luyện viên”

Hai cách này xuất phát từ một quan sát: **quy tắc kinh nghiệm đã rất mạnh** (saving 0,882), còn RL học từ đầu dễ rơi vào hành vi xả cạn pin. Thay vì bắt RL học lại từ số 0, ta cho nó một “người thầy”.

- **PPO residual**: mỗi giờ, rule đưa ra lệnh cơ sở `a_rule`. RL chỉ học một **phần chỉnh nhỏ** `a_θ`, rồi cộng lại:
  `a_env = clip(a_rule + 0,25·a_θ, -1, 1)`.
  Giống như tài xế mới chạy theo lộ trình có sẵn, nhưng được phép đánh lái nhẹ khi thấy đường trống. Nếu RL chưa học được gì (`a_θ = 0`), xe vẫn đi đúng lộ trình rule.
- **PPO + BC**: behavior cloning là “học bằng cách bắt chước”. Ta cho policy xem 400 episode rule trên tập train (có thêm nhiễu nhẹ để thấy nhiều trạng thái), dạy nó bắt chước `obs → a_rule`, rồi dùng PPO tinh chỉnh tiếp. Giống như học viên lái theo video của huấn luyện viên trước, sau đó mới tự lái và điều chỉnh.

Kết quả trên test:

| Biến thể | `adj_cost` | Saving/LP |
|---|---:|---:|
| Rule (thầy) | 4,530e8 | 0,882 |
| **PPO residual** | **4,540e8** | **0,857** |
| PPO + BC | 4,554e8 | 0,821 |
| MPC dự báo | 4,564e8 | 0,794 |

Residual gần như bắt kịp rule và vượt MPC dự báo, trong khi vẫn là một policy RL. Tuy nhiên, trên test lịch sử 2019, **cả 5/5 seed residual và 5/5 seed BC đều vẫn thua rule**; seed tốt nhất của residual chỉ kém rule 0,0017%. Residual/BC được thêm **sau khi đã xem test**, nên chỉ là **hậu kiểm**, không dùng để chọn mô hình hay tuyên bố vượt rule. Đổi lại, vì rule cơ sở dùng phụ tải/PV **hiện tại**, residual và BC ít phụ thuộc vào dự báo tương lai — rất bền khi dự báo nhiễu, nhưng không chứng minh được việc “khai thác dự báo”.

---

## 8. Vì sao có seed “pin gần như không dùng”?

Đây là phần bạn đang thắc mắc. Có 3 lớp cần phân biệt:

### Lớp 1: Lệnh tác tử đưa ra

Trong một số seed, bộ não tác tử bị rơi vào trạng thái **luôn đưa lệnh cực đoan** `−1` (xả tối đa).

### Lớp 2: Công suất thật chạy trong pin

Bắt đầu pin có 150 kWh, đáy an toàn là 30 kWh. Xả 100 kW với hiệu suất 0,95 thì:

```text
(150 − 30) / (0,95 × 100) ≈ 1,3 giờ
```

Chỉ sau ~1,3 giờ, pin chạm đáy. Mọi lệnh xả sau đó bị chặn thành `p = 0`.

**Vòi đã vặn hết cỡ, nhưng bình đã cạn nên không có nước chảy.**

### Lớp 3: Hóa đơn điện

Vì 2.532 giờ còn lại `p = 0`, tiền điện y hệt trường hợp **không dùng pin**. Cuối tập pin lại nằm ở mức cạn, nên bị phạt thêm một khoản thế năng.

Kết quả: seed đó thua cả “không làm gì”.

### Vậy có phải do thời tiết xấu không?

**Không.**

Bằng chứng đơn giản: cùng một tập dữ liệu, cùng thời tiết:

- Quy tắc kinh nghiệm giảm **tiền điện** (`energy_cost`) từ `4,869e8` xuống `4,307e8`; `adj_cost` tương ứng là `4,530e8` vì còn cộng hao mòn pin và điều chỉnh thế năng cuối kỳ.
- LP oracle: `energy_cost` xuống `4,247e8`; `adj_cost` tương ứng `4,485e8`.
- Chỉ các seed RL xấu giữ nguyên `4,869e8`.

Nếu thời tiết là nguyên nhân, quy tắc và LP cũng phải thua. Chúng không thua, nên lỗi nằm ở **chính sách học chưa xong**, không phải thời tiết.

Ngoài ra, dù PV yếu, pin vẫn có thể **sạc từ lưới lúc thấp điểm** (`1.361 đ/kWh`) rồi xả lúc cao điểm (`4.251 đ/kWh`). Quy tắc làm chính điều đó mà không cần nắng.

---

## 9. Những lỗi mình đã sửa trong PPO tự cài

### Lỗi log-prob

PPO cần so sánh “xác suất hành động cũ” và “xác suất hành động mới”.

Lỗi là: mình tính xác suất cũ từ lệnh **trước khi bị cắt**, nhưng tính xác suất mới từ lệnh **sau khi bị cắt**. Vì lệnh hay bị cắt, hai con số không cùng một thước để so sánh. Hệ quả là bộ luật bị đẩy về hành động cực đoan.

Đã sửa: tính cả hai từ **cùng lệnh đã cắt**. Có test `OK 6` kiểm chứng.

### Value loss áp đảo

Mạng “đánh giá” (critic) xử lý con số lớn (~80), trong khi mạng “quyết định” (actor) xử lý con số nhỏ (~1). Critic dễ nuốt hết tín hiệu học.

**Ví dụ:** Hai người cùng nói chuyện, một người hét to hơn thì người kia không nghe được. Mình hạ giọng người hét xuống (chuẩn hóa value target) để hai người nói cùng độ to. Có test `OK 7` kiểm chứng truncation ở bước cuối; truncation giữa buffer hiện là xấp xỉ, xem `docs/MODEL_CARD.md` mục 6.

### Khởi tạo orthogonal

Khởi tạo mạng bằng cách đơn giản có thể làm các nơ-ron giống nhau.

**Ví dụ:** Nếu cả đội bóng cùng đứng một chỗ, họ không phủ được sân. Orthogonal init giúp họ đứng rải ra từ đầu.

### Không thêm “time-to-end”

Bạn đã quyết định **không** thêm đặc trưng “còn bao nhiêu giờ nữa” vào observations, vì hạng tử thế năng `v_term` đã định giá năng lượng cuối tập. Thêm đặc trưng đó sẽ bắt huấn luyện lại cả 5 tác tử và làm lệch kết quả độ bền. Mình tuân thủ.

---

## 10. Cách đọc bảng kết quả

| Cột | Ý nghĩa dễ hiểu |
|---|---|
| `adj_cost` | Tổng chi phí đã hiệu chỉnh theo năng lượng còn lại trong pin. Càng thấp càng tốt. |
| `cost` | Chi phí điện + hao mòn, chưa hiệu chỉnh SoC cuối. |
| `saving_ratio_vs_LP` | 0 = tệ như không pin; 1 = bằng đáp án lý thuyết; âm = thua không pin. |
| `cycles` | Pin đã chạy bao nhiêu chu kỳ. Quy tắc ~75 chu kỳ; seed xấu ~0,2. |
| `self_consumption` | Tỷ lệ điện mặt trời tự dùng, không đẩy lên lưới. |

Vì sao báo cáo dùng `adj_cost` mà không dùng `cost`?

Vì nếu tác tử xả sạch pin rồi kết thúc, `cost` có thể đẹp nhưng thực tế nó đã “ăn” năng lượng của pin. `adj_cost` tính lại khoản đó, nên công bằng hơn.

### Trung bình ± độ lệch chuẩn

Chạy 5 seed khác nhau. Trung bình cho biết xu hướng. Độ lệch chuẩn cho biết độ ổn định. `(4,75 ± 0,16)e8` nghĩa là kết quả dao động khá lớn giữa các lần chạy.

### Bootstrap CI

Tưởng tượng bạn bốc thăm lại 5 seed nhiều lần để xem trung bình thay đổi thế nào. Khoảng chứa 95% kết quả bốc thăm là **khoảng tin cậy 95%**. Nếu khoảng này rất rộng, kết quả chưa chắc chắn.

### Block bootstrap theo tuần

Thay vì bốc từng seed, bạn bốc cả **tuần** (168 giờ). Cách này phản ánh thực tế dữ liệu theo thời gian tốt hơn, vì các giờ trong cùng tuần giống nhau.

---

## 11. Kiểm tra tác tử có thực sự dùng dự báo không

Chỉ vì chi phí đổi ít khi tăng nhiễu dự báo, chưa thể kết luận “tác tử không dùng dự báo”.

**Ví dụ:** Bạn nghi ngờ một người không nhìn bản đồ. Bạn không hỏi, mà lén đổi bản đồ thành bản đồ khác rồi xem anh ta có đi sai đường không. Nếu vẫn đi đúng như cũ, có thể anh ta không nhìn bản đồ.

Mình làm tương tự:

- **Permutation**: xáo trộn ngẫu nhiên cột `pv_hat` hoặc `load_hat`.
- **Masking**: thay cột đó bằng giá trị trung bình.

Nếu hành động hoặc chi phí đổi rõ, tín hiệu đó có ích. Nếu không đổi, tác tử có thể đang bỏ qua nó. Với residual/BC, kết quả gần như không đổi là **dự kiến** vì rule cơ sở dùng phụ tải/PV hiện tại; đây là độ bền có chủ đích, không phải bằng chứng policy khai thác tốt dự báo.

Vì `pv_hat` là oracle có nhiễu, phép permutation/masking chỉ đo mức độ policy **dùng tín hiệu dự báo**, không đo chất lượng của một dự báo nhân quả. Muốn đánh giá triển khai thực tế, cần thay bằng dự báo nhân quả (persistence/AR/Open-Meteo historical forecast) rồi huấn luyện và đánh giá lại.

---

## 12. Chạy lại thế nào?

Từ thư mục `pv_battery_rl/`:

```powershell
python tests/test_pipeline.py
python scripts/tune_val.py
python scripts/train_sb3.py --algo custom_ppo --steps 300000 --seeds 5
python scripts/train_sb3.py --algo ppo --steps 300000 --seeds 5
python scripts/train_sb3.py --algo sac --steps 150000 --seeds 5
python scripts/behavior_clone.py --episodes 400 --epochs 40 --noise 0.05
python scripts/train_sb3.py --algo residual_ppo --steps 300000 --seeds 5
python scripts/train_sb3.py --algo bc_ppo --steps 300000 --seeds 5
python scripts/run_baselines.py
python scripts/diagnose_policy.py
python scripts/run_importance.py
python scripts/run_robustness.py --tariff-change
python scripts/plot_learning.py
```

Hoặc chạy toàn bộ bằng `.\scripts\reproduce.ps1`.

Không dùng cờ `--synthetic` cho kết quả báo cáo; cờ đó chỉ để thử mã bằng dữ liệu giả.

---

## 13. Bảng thuật ngữ nhanh

| Tiếng Anh | Tiếng Việt | Giải thích ngắn |
|---|---|---|
| Agent | Tác tử | Bộ não điều khiển pin |
| Environment | Môi trường | Tòa nhà + điện giá + thời tiết |
| State / Observation | Trạng thái | Những số tác tử nhìn thấy |
| Action | Hành động | Số từ −1 đến 1 |
| Reward | Phần thưởng | Điểm chấm mỗi giờ |
| Policy | Chính sách | Bộ luật quyết định |
| Episode | Tập | 168 giờ |
| Return | Tổng thưởng | Tổng điểm cả tập |
| Value function | Hàm giá trị | Ước lượng tương lai tốt/xấu |
| Advantage | Lợi thế | Hành động này tốt hơn mức kỳ vọng bao nhiêu |
| Bootstrap | Bootstrap | Ước lượng tương lai bằng mạng giá trị |
| Truncation | Cắt ngang | Tập bị cắt nhưng chưa thật sự kết thúc |
| Terminal | Kết thúc thật | Tập kết thúc hẳn |
| Clip | Cắt | Giữ giá trị trong khoảng cho phép |
| Baseline | Đường cơ sở | Mức so sánh, ví dụ không pin |
| Oracle | Biết trước tương lai | Đáp án lý thuyết |

---

## 14. Tài liệu liên quan

- `README.md`: thứ tự chạy và cấu hình hiện dùng.
- `docs/DATASHEET.md`: nguồn dữ liệu, biểu giá, quy trình làm sạch.
- `docs/MODEL_CARD.md`: kiến trúc, siêu tham số, kết quả định lượng, giới hạn.
- `report/main.tex`: báo cáo LaTeX đầy đủ.
- `scripts/diagnose_policy.py`: tách chi phí theo từng seed để giải thích seed xấu.
- `scripts/run_importance.py`: kiểm tra tác tử có dùng `pv_hat` / `load_hat` không.
