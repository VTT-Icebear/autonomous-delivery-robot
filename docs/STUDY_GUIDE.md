# Hướng dẫn Chi tiết & Tổng hợp Dự án (R1 – R4)

Tài liệu này tổng hợp đầy đủ **kiến trúc, toán học, thuật toán, quyết định kỹ thuật quan trọng** của từng phần trong dự án *Autonomous Delivery Robot* (Collective Robotics — VGU), bám sát toàn bộ yêu cầu và 5 câu hỏi vấn đáp trong đề bài [`capstone-revised.pdf`](../capstone-revised.pdf).

---

## 1. Bức tranh Tổng thể & Quy tắc Tách biệt

Bộ mô phỏng và robot giữ hai bản đồ riêng.

- [world.py](../world.py) lưu bản đồ thật, vị trí các thùng theo seed và tư thế thật. Bộ mô phỏng dùng chúng để tính chuyển động, va chạm và số đo. Giao diện và chương trình kiểm thử dùng dữ liệu thật để đối chiếu.
- [robot.py](../robot.py), [ekf.py](../ekf.py) và [planner.py](../planner.py) chỉ biết trước tư thế xuất phát, ô đích và tường. Mỗi bước, robot nhận số đo hai bánh, các tia và mức nhiễu encoder do người dùng đặt. Robot không biết giá trị nhiễu ngẫu nhiên vừa cộng vào mỗi bánh hay tọa độ thật của thùng.

---

## 2. Chi tiết Từng phần

### Phần 0 — Nền tảng: Hệ tọa độ, Lưới 2D & `seed`
*File:* [`config.py`](../config.py), [`world.py`](../world.py)

1. **Hệ tọa độ chuẩn toán học (mét & giây):**
   - Phòng $W = 10.0\text{ m}$, $H = 8.0\text{ m}$, bước thời gian cố định $\Delta t = 0.02\text{ s}$ ($50\text{ Hz}$).
   - Gốc $(0, 0)$ ở góc **dưới-trái**: $+x$ sang phải, $+y$ hướng lên, góc $\theta$ tăng **ngược chiều kim đồng hồ (CCW)** ($\theta = 0$ nhìn sang $+x$).
   - **Lý do:** Khớp 100% công thức sách giáo khoa ($\omega = \frac{v_R - v_L}{L} > 0 \Rightarrow$ rẽ trái).
   - **Đổi sang pixel chỉ nằm ở lớp hiển thị:**
     - 2D Pygame ([`renderer.py`](../renderer.py)): lật trục $Y$ bằng `py = (WORLD_H - y) * SCALE`.
     - 3D Ursina ([`main_3d.py`](../main_3d.py)): ánh xạ $(x, y) \to (x,\; \text{height},\; y)$ trên mặt $XZ$ và `rotation_y = -degrees(theta)`.
2. **Lưới 2D & chuyển đổi tọa độ:**
   - Ô vuông cạnh $c = 0.5\text{ m} \Rightarrow$ lưới `20 cột × 16 hàng`, lưu theo quy ước **`grid[row, col]`**.
   - `world_to_cell(x, y)` dùng `math.floor(x / c)` (tránh lỗi `int(-0.2) == 0` ở biên âm).
   - `cell_to_world(col, row)` trả về tâm ô `((col + 0.5) * c, (row + 0.5) * c)`.
3. **Bản đồ 2 lớp & `seed` tái lập:**
   - `wall_grid`: tường bao ngoài + 3 vách ngăn có nhiều cửa thông phòng (robot biết trước).
   - `obstacle_grid`: sinh `22` vật cản ngẫu nhiên bằng `random.Random(seed)` cục bộ (tách khỏi RNG nhiễu encoder), chừa vùng an toàn $3\times 3$ quanh **S** `(1, 1)` và **G** `(18, 14)`.

---

### Phần 1 (R1) — Động học Differential Drive, Điều khiển & Va chạm
*File:* [`kinematics.py`](../kinematics.py), [`world.py`](../world.py)

Thông số robot: khoảng cách 2 bánh $L = 0.30\text{ m}$, bán kính thân $R = 0.16\text{ m}$, tốc độ bánh tối đa $v_{\max} = 1.20\text{ m/s}$.

1. **Động học thuận (Forward Kinematics — `forward_kinematics`):**

$$v = \frac{v_R + v_L}{2}, \qquad \omega = \frac{v_R - v_L}{L}$$

Tích phân theo phương pháp điểm giữa (Midpoint / RK2):

$$\theta_{\text{mid}} = \theta_t + \frac{1}{2}\omega\,\Delta t$$

$$x_{t+1} = x_t + v\cos(\theta_{\text{mid}})\,\Delta t, \qquad y_{t+1} = y_t + v\sin(\theta_{\text{mid}})\,\Delta t, \qquad \theta_{t+1} = \text{wrap}(\theta_t + \omega\,\Delta t)$$

- $v_L = v_R \;\Rightarrow\; \omega = 0,\; v = v_L$: **đi thẳng** (hoặc đứng yên nếu $= 0$).
- $v_L = -v_R \;\Rightarrow\; v = 0,\; \omega = \frac{2v_R}{L}$: **xoay tại chỗ** quanh tâm.

2. **Động học nghịch (Inverse Kinematics — `inverse_kinematics`):**

$$v_L = v - \frac{\omega L}{2}, \qquad v_R = v + \frac{\omega L}{2}$$

Nếu $\max(|v_L|, |v_R|) > v_{\max}$, chia đều cả 2 bánh theo tỷ lệ $s = \frac{v_{\max}}{\max(|v_L|, |v_R|)}$ để **giữ nguyên bán kính cong $v/\omega$**.

3. **Bộ điều khiển bám điểm (`go_to_point_controller` — Rotate-then-Drive):**
   - Chuẩn hóa sai số góc $e_\theta = \text{wrap}(\operatorname{atan2}(\Delta y, \Delta x) - \theta) \in [-\pi, \pi)$.
   - Nếu $|e_\theta| > 0.35\text{ rad}$ (~$20^\circ$): xoay tại chỗ ($v = 0$, $\omega = \operatorname{clamp}(k_\omega e_\theta, -\omega_{\max}, \omega_{\max})$).
   - Nếu $|e_\theta| \le 0.35\text{ rad}$: vừa chạy vừa chỉnh hướng ($v = v_{\text{base}}\cos(e_\theta)$). Waypoint trung gian giữ tốc độ đều (`slow_down=False`); đích cuối giảm tốc mượt (`slow_down=True`).
4. **Va chạm hình tròn vs lưới (`collides` & `step`):**
   - Duyệt $3\times 3$ ô quanh tâm robot, dùng `clamp` tìm điểm gần nhất $(q_x, q_y)$ trên ô bị chặn và kiểm tra $(x - q_x)^2 + (y - q_y)^2 < R^2$.
   - Khi va chạm: chặn tịnh tiến $(x, y)$ nhưng vẫn cho phép xoay $\theta$ để thoát khỏi tường.

---

### Phần 2 (R2) — Từ encoder đến vị trí ước lượng

**Câu trả lời ngắn khi demo.** Từ tốc độ đo bằng encoder và thời gian mỗi bước, robot tính quãng đường hai bánh đã lăn để dự đoán vị trí và hướng. Nếu nhìn thấy một mặt tường đã biết, robot so sánh khoảng cách dự đoán với khoảng cách đo được. Bộ lọc Kalman mở rộng (EKF) dùng độ bất định của hai nguồn để tính mức điều chỉnh. A\* và bộ điều khiển dùng tư thế sau bước này.

R2 yêu cầu ước lượng từ encoder. Phần *Above and beyond* trong [đề bài, trang 1](../capstone-revised.pdf) cho phép dùng mốc để hiệu chỉnh. [Bài 6 trên Moodle](https://moodle.vgu.edu.vn/mod/resource/view.php?id=55974) minh họa đo khoảng cách tới tường ở trang 20, trình bày EKF ở trang 35–38 và tóm tắt công thức ở trang 37. Cách chọn mặt tường và các ngưỡng dưới đây là lựa chọn triển khai của nhóm.

#### 1. Encoder đo gì?

Trong [world.py](../world.py), `read_encoders()` sinh số đo từ tốc độ hai bánh. Mức nhiễu là $\alpha$. Bánh phải có thêm sai lệch hệ thống $b_R=0.01\alpha$.

$$\hat v_L=v_L+\mathcal{N}(0,\alpha^2v_L^2),\qquad
\hat v_R=v_R(1+b_R)+\mathcal{N}(0,\alpha^2v_R^2)$$

Khi cả hai bánh dừng, độ lệch chuẩn bằng 0. Khi đang chạy, một sai số nhỏ về hướng có thể làm vị trí lệch dần trên quãng đường tiếp theo.

#### 2. Tại sao dùng EKF?

Động học có $\sin$ và $\cos$, nên quan hệ giữa góc và vị trí là phi tuyến. EKF dùng đạo hàm tại tư thế đang xét để xấp xỉ sự thay đổi nhỏ. Xem [robot.py](../robot.py) và [ekf.py](../ekf.py) theo thứ tự sau.

1. **Dự đoán.** `update_odometry()` lấy hai tốc độ đo được nhân với $\Delta t$ để có quãng đường hai bánh. Hàm `forward_kinematics()` của R1 tính tư thế dự đoán $\bar\mu=(\bar x,\bar y,\bar\theta)$. Ma trận $P$ (ký hiệu $\Sigma$ trên slide) mô tả độ bất định của ba thành phần và tương quan giữa chúng. Robot biết điểm xuất phát chính xác nên bắt đầu với $P=0$.
2. **Cập nhật độ bất định.** `predict_covariance()` tính $\bar P=GPG^T+R$. Ma trận $G$ là đạo hàm của chuyển động theo tư thế, còn $V$ là đạo hàm theo quãng đường hai bánh. Nhóm dùng $R=V\,\mathrm{diag}(\sigma_L^2,\sigma_R^2)V^T$ với $\sigma_i^2=(\alpha^2+0.01^2)(\hat v_i\Delta t)^2$. Phần 1% là khoảng dự phòng sai số mô hình bánh xe. Khi bánh không lăn, phần này bằng 0.
3. **Chọn tia.** `_correct_from_walls()` chiếu từng tia từ tư thế dự đoán. Tia phải gặp một bức tường đã biết trước khi gặp bất kỳ ô bị chặn nào khác trên bản đồ robot. Bỏ qua tia lướt, điểm gần góc và trường hợp chênh lệch khoảng cách vượt 8 cm. Trên mỗi đường tường, giữ tối đa hai tia cách nhau ít nhất 25 cm dọc tường. Nếu các tia quá gần nhau thì lấy một tia. Nếu thiếu mốc, giữ nguyên dự đoán.
4. **Hiệu chỉnh.** Với góc tia $\phi=\bar\theta+a$, `wall_range()` tính khoảng cách dự đoán $h=(x_w-\bar x)/\cos\phi$ cho tường đứng $x=x_w$, hoặc $h=(y_w-\bar y)/\sin\phi$ cho tường ngang $y=y_w$. Ma trận $H$ chứa đạo hàm của các khoảng cách này theo tư thế. `correct()` cập nhật cùng lúc tất cả tia đã chọn bằng công thức trang 37.

$$K=\bar P H^T(H\bar P H^T+Q)^{-1}$$

$$\mu=\bar\mu+K\bigl(z-h(\bar\mu)\bigr),\qquad P=(I-KH)\bar P$$

Ở đây $z$ là khoảng cách đo được và $Q$ mô tả độ bất định của các khoảng cách. Mô phỏng đo tia theo hình học lý tưởng. Nhóm giả định độ lệch chuẩn mỗi phép đo phù hợp là **1 mm** để tính $Q$. Các tham số của bộ lọc trong [config.py](../config.py) không thêm nhiễu vào cảm biến. Ngưỡng 8 cm dùng để chọn mốc, còn ngưỡng 4 cm ở R3 dùng để lập bản đồ.

#### 3. Thử tính tay

Tường ở $x=0{,}50$ m. Robot ước lượng $x=0{,}77$ m và nhìn vuông góc sang trái. Khoảng cách dự đoán là $0{,}27$ m. Tia đo $0{,}25$ m, nên sai số đo là $-0{,}02$ m. Xét riêng trục $x$ độc lập, hệ số $K=P_{xx}/(P_{xx}+Q)$ dùng phương sai trước khi hiệu chỉnh.

| Độ bất định trước khi đo | Hệ số $K$ | Kết quả |
| --- | --- | --- |
| $P_{xx}=Q$ | 0,5 | $0{,}77-0{,}5\times0{,}02=0{,}760$ m |
| $P_{xx}=4Q$ | 0,8 | $0{,}77-0{,}8\times0{,}02=0{,}754$ m |

Khi dự đoán kém chắc chắn hơn, kết quả gần giá trị 0,75 m mà tia gợi ý hơn. Với nhiều tia, $K$ là ma trận. [test_ekf.py](../test_ekf.py) kiểm tra cả hai dòng trong bảng.

**Giới hạn trong hành lang.** Với tường đứng, một hàng của $H$ là $[-1/\cos\phi,\ 0,\ h\tan\phi]$. Số 0 ở giữa có nghĩa là đi dọc tường theo trục $y$ mà vẫn giữ hướng thì khoảng cách tới mặt tường không đổi. Hai tia ở xa nhau giúp ước lượng góc nhưng vẫn thiếu thông tin trực tiếp về $y$. Nếu trôi quá xa, robot còn có thể nhầm vật cản với tường. Tia bị thùng đã ghi nhận che khuất không được dùng làm mốc.

#### 4. Cách so sánh khi demo

Chạy `python main.py --seed 42 --noise 0.06 --odometry-only` và xem `Drift` (độ lệch hiện tại), `Peak` (độ lệch lớn nhất) cùng khoảng cách thật tới G. Bấm **F** để chạy lại với EKF. Nếu đã tạm dừng, nhấn **Space** để tiếp tục hoặc **Enter** để đi một bước.

- **F** giữ seed, mức nhiễu và trạng thái tạm dừng. Robot đặt lại bộ lọc, đường đi, bản đồ, lịch sử sai số và chuỗi số ngẫu nhiên của encoder.
- `EKF RAYS` cho biết bao nhiêu tia được chọn ở lần cập nhật gần nhất. Quét lặp y hệt khi đứng yên không làm giảm tiếp độ bất định.
- Ở `ODOM ONLY`, robot vẫn dùng tia để vẽ bản đồ và tránh vật cản. Chỉ phần hiệu chỉnh tư thế được tắt.

---

### Phần 3 (R3) — Cảm biến khoảng cách và bản đồ Occupancy Grid
Xem [grid.py](../grid.py), [world.py](../world.py) và [robot.py](../robot.py).

1. **Tia đi qua ô nào?** Mỗi lượt quét có 24 tia, tầm 2,50 m. `ray_cells()` tính khoảng cách vào và ra từng ô. Nếu một bước cắt hai đường lưới, so sánh `tx` và `ty` để biết ô nào được đi qua trước. Một tia lướt 1 mm trong thùng vẫn có thể chạm thùng. Tia qua đúng đỉnh ô không đi vào hai ô bên. Bước mặc định là 4 cm, giới hạn trên bằng nửa cạnh ô để tránh nhảy qua một ô do làm tròn.
2. **Tách hai bản đồ.** Bộ mô phỏng dò trên bản đồ thật tới điểm chạm đầu tiên. Robot chỉ nhận góc tương đối, khoảng cách và cờ chạm. Robot dùng lại phép tính hình học từ tư thế ước lượng, dừng ở tường đã biết và không đọc các thùng ẩn.
3. **Ô có vật.** Nếu hai tia kề nhau chạm gần cùng hoành độ và đủ cách nhau theo chiều dọc trong cùng một hàng, chúng gợi ý một mặt đứng. Lấy hoành độ trung bình rồi tìm vạch lưới gần nhất. Dấu của hướng tia cho biết ô ở phía nào của vạch. Đổi vai trò hai trục cho mặt ngang. Với tia đơn, chỉ chấp nhận điểm chạm gần một cạnh rõ ràng. Ngưỡng 4 cm đo độ lệch đầu tia tới vạch lưới. Sai số vị trí của robot còn phụ thuộc hướng lệch và góc quay.
4. **Ô trống.** Robot đánh dấu ô chứa tâm ước lượng hợp lệ. Với các ô khác, trung điểm đoạn tia đi trong ô phải cách mọi mép hơn 4 cm mới được tính là bằng chứng trống. Nếu đầu tia có chạm nhưng chưa rõ mặt, riêng tia đó không được xóa ô cuối. Quy tắc này tránh suy ra cả ô trống từ một lần quét lướt góc.
5. **Ghi điểm.** Mỗi lượt quét tính mỗi ô một lần. Ô trống giảm 1 điểm, ô trúng tăng 1 điểm. Nếu cả hai xảy ra thì ưu tiên điểm trúng. Điểm nằm trong [−10, 10]. Từ chưa biết, −1 chuyển sang trống và +3 chuyển sang có vật. Để đảo trạng thái đã biết cần +5 hoặc −5. Ô đang −10 cần 15 lần trúng liên tiếp để đạt +5.
6. **Giới hạn.** Khi ước lượng trôi quá xa, hai tia vẫn có thể cùng bị gán sai ô. Tường đã biết luôn được giữ nguyên. Các ngưỡng và cách kết hợp hai tia là lựa chọn triển khai của nhóm.

---

### Phần 4 (R4) — Thuật toán A\* Tự viết & Replanning
*File:* [`planner.py`](../planner.py), [`robot.py`](../robot.py)

1. **Thuật toán A\* (`astar_plan`):**
   - Slide 18, *Path Planning in AMR*, giới thiệu A\* với $f(n)=g(n)+h(n)$. Trong code, $g$ là chi phí đã đi và $h$ ước lượng phần còn lại. Công thức Octile dưới đây là cách triển khai trong dự án cho lưới 8 hướng. Với không gian trống, đi chéo cho đến khi hết chênh lệch ở một trục rồi đi thẳng sẽ cho chi phí này.
   - **Giả định lạc quan (*optimistic planning*):** đi qua cả `FREE` lẫn `UNKNOWN`, chỉ chặn `OCCUPIED`.
   - **8 hướng + chống cắt góc:** bước thẳng chi phí $1$, chéo $\sqrt{2}$; chỉ đi chéo khi cả 2 ô kề cạnh đều không phải `OCCUPIED`.
   - **Heuristic Octile (admissible & consistent):**

$$h(n) = \max(\Delta c, \Delta r) + (\sqrt{2} - 1)\min(\Delta c, \Delta r)$$

2. **Replanning & `NO_PATH`:**
   - Gọi lại A\* khi: chưa có đường (`Initial plan`), vật cản mới chặn phần đường **phía trước** (`start_idx = waypoint_idx`), hoặc robot lệch xa waypoint (`> 0.85 m`).
   - Xét cả đoạn chéo đi vào waypoint hiện tại. Ví dụ, từ (4, 3) tới (5, 4) phải kiểm tra (5, 3) và (4, 4). Nếu một trong hai ô bị chặn, robot phải tìm đường khác.
   - Khi lập đường, nếu cách tâm ô xuất phát của đường mới tối đa 14 cm, robot có thể bỏ qua tâm đó và nhắm tới ô tiếp theo. Nếu xa hơn, robot đi về tâm trước để giảm nguy cơ quẹt góc.
   - Nếu cảm biến chặn bước tiến ngay đoạn đầu sau khi bỏ qua tâm, robot kiểm tra lại vị trí. Khi vẫn ở ô xuất phát nhưng đã cách tâm hơn 14 cm, robot lập lại đường qua tâm ô. Lần này nó phải đi qua bước căn tâm nên cùng một đoạn không kích hoạt lặp lại cách xử lý này. Lưới giữ nguyên cho tới khi có bằng chứng từ cảm biến.
   - Khi A\* không tìm được đường trên bản đồ hiện tại, robot báo `NO_PATH`. Nếu bản đồ thay đổi, robot thử tìm đường lại.

3. **Tránh vật cản ở gần.** Slide 28 và 33 của *Path Planning in AMR* trình bày lực đẩy và việc dùng số đo hiện tại để tránh vật cản. Trong `_avoid_contact()`, nhóm dùng thành phần ngang của lực đẩy để điều chỉnh góc lái tự động. Với tia có góc tương đối $a$ và khoảng cách $d$ dưới 20 cm, lấy $d$ tối thiểu bằng bán kính 16 cm. Thành phần ngang tỉ lệ với $-\sin(a)(1/d - 1/0.20)/d^2$. Vật bên trái làm robot rẽ phải. Tốc độ quay vẫn bị giới hạn. Hệ số 0,10 và các khoảng cách là tham số nhóm chọn.

4. **Kiểm tra lệnh bánh xe.** Dùng động học thuận từ $(0,0,0)$ trong hệ tọa độ robot để dự đoán tâm robot sau 0,02 s. So với các điểm đo $(d\cos a, d\sin a)$ cùng hệ tọa độ. Robot có bán kính 16 cm và chừa thêm 1 cm. Nếu đã ở trong vùng đệm, robot được phép di chuyển ra xa. Chỉ có 24 tia nên vẫn có thể bỏ lọt góc vật cản.

| Trạng thái | Robot biết gì? | Xử lý |
| --- | --- | --- |
| `SCAN_STOP` | Có đường trên lưới nhưng bước kế tiếp quá sát một điểm đo. | Dừng lệnh này, tiếp tục quét. Đi tiếp khi an toàn hoặc lập lại đường khi đủ bằng chứng. Nếu kẹt, thử **F** để so sánh từ đầu. |
| `POSE_INVALID` | Tâm ước lượng rơi vào tường đã biết hoặc ra khỏi lưới. | Tạm ngừng ghi bản đồ và lái tự động. Bấm **R** hoặc lái tay ra bằng **WASD** rồi bấm **M**. |
| `NO_PATH` | A\* không tìm được đường trên lưới hiện tại. | Kiểm tra ô chặn trên bản đồ robot. Có thể vật cản là thật hoặc được ghi nhầm do drift. |

**Thử lại tình huống kẹt góc.** Chạy `python evaluate.py --first 395 --count 1 --noise 0.01`. Cột `scan_stop_ticks` bằng 1 vì một lệnh tiến bị chặn. Cột `hit_ticks` bằng 0 vì thân robot chưa chạm vật. Robot tìm đường qua tâm ô rồi tới đích. Hai chỉ số này trả lời hai câu hỏi khác nhau.

---

## 3. Luồng 1 Tick & Bộ Trả lời 5 Câu hỏi Vấn đáp Demo

### Theo dõi một bước trong [simulation.py](../simulation.py)

1. Lúc khởi hành, `observe()` đo encoder và quét tia từ vị trí xuất phát. Robot dự đoán tư thế, hiệu chỉnh nếu có tường phù hợp, cập nhật lưới và gọi A\*.
2. `advance()` gọi `compute_wheel_commands()` để lái tới waypoint theo tư thế ước lượng và kiểm tra lệnh với các tia gần. `world.step()` dùng tốc độ hai bánh để di chuyển và kiểm tra va chạm.
3. `observe()` đo lại ngay sau chuyển động, cập nhật tư thế và bản đồ, rồi lập lại đường nếu cần. Lần đo này cũng chuẩn bị cho bước tiếp theo. Nhờ vậy cả hai tư thế và các tia trên màn hình đều cùng thời điểm.
4. Khi ước lượng cách tâm G tối đa 6 cm, robot dừng. Khoảng cách thật chỉ dùng để hiển thị và kiểm thử với mốc 12 cm. Hai ngưỡng do nhóm chọn. Bấm Space để dừng và Enter để xem từng bước.

### 5 Câu hỏi Vấn đáp thường gặp
1. **Forward Kinematics & 2 trường hợp đặc biệt:** Viết công thức $v, \omega, x', y', \theta'$; $v_L = v_R \Rightarrow$ đi thẳng; $v_L = -v_R \Rightarrow$ xoay tại chỗ quanh tâm.
2. **Tại sao Drift & yếu tố làm trôi nhanh hơn:** Nếu chỉ dùng encoder, sai số tích lũy qua nhiều bước (đặc biệt sai số góc $\Delta\theta$); trôi nhanh hơn khi nhiễu/bias lớn, đi xa & xoay nhiều, $L$ nhỏ, hoặc trượt bánh khi va chạm.
3. **Tại sao biết ô `FREE`? Ô nào `UNKNOWN`?** Chỉ vào ô có đoạn tia đi qua đủ sâu trước điểm chạm. Các ô khuất sau tường, ngoài tầm, lọt giữa hai tia hoặc chưa đủ bằng chứng có thể còn `UNKNOWN`.
4. **Tại sao A\* chọn đường đó?** A\* ưu tiên tổng chi phí đã đi và chi phí ước tính còn lại. Robot xem ô chưa biết là có thể đi, kiểm tra cả hai ô kề khi đi chéo. Với `--seed 3 --noise 0`, vật cản thật chặn đường. Khi robot phát hiện chỗ chặn, A\* báo `NO_PATH`.
5. **Trình bày một lần thất bại.** Chạy `python main.py --seed 42 --noise 0.06 --odometry-only`. Trên lần kiểm thử 60 giây, robot lệch khoảng 19,45 cm và dừng ở `SCAN_STOP`, còn cách đích thật khoảng 5,36 m. Chỉ vào đường tím và các tia cạnh tường để giải thích vì sao A\* vẫn có đường nhưng bánh xe dừng. Bấm **F** để chạy lại từ đầu với EKF dùng tường làm mốc. Ở cùng mức nhiễu, robot đến cách tâm đích thật khoảng 6 cm. Bấm **Space** rồi **Enter** nếu muốn xem từng bước.
