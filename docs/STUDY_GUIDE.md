# Hướng dẫn Chi tiết & Tổng hợp Dự án (R1 – R4)

Tài liệu này tổng hợp đầy đủ **kiến trúc, toán học, thuật toán, quyết định kỹ thuật quan trọng** của từng phần trong dự án *Autonomous Delivery Robot* (Collective Robotics — VGU), bám sát toàn bộ yêu cầu và 5 câu hỏi vấn đáp trong đề bài [`capstone-revised.pdf`](../capstone-revised.pdf).

---

## 1. Bức tranh Tổng thể & Quy tắc Tách biệt

Nguyên tắc quan trọng nhất của bài lab là **tách biệt hoàn toàn giữa Thế giới thật (`TrueWorld`) và Niềm tin của Robot (`Robot`)**:

- [`world.py`](../world.py) (`TrueWorld`): sở hữu bản đồ thật (`wall_grid` + `obstacle_grid` sinh từ `seed`) và `true_pose`. Chỉ dùng để tính chuyển động vật lý, va chạm, nhiễu encoder và bắn tia cảm biến.
- [`robot.py`](../robot.py) & [`planner.py`](../planner.py): **không hề `import world`** và không biết `true_grid` hay `true_pose`. Lúc khởi tạo chỉ nhận bản sao `known_walls`, `start_pose`, `goal_cell`; mỗi tick chỉ nhận dữ liệu cảm biến (`v_l_enc, v_r_enc` và danh sách `RayReading`).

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

### Phần 2 (R2) — Ước lượng Vị trí (Odometry) & Drift
*File:* [`world.py`](../world.py) (`read_encoders`), [`robot.py`](../robot.py) (`update_odometry`)

1. **Mô hình nhiễu Wheel Encoder:**

$$\sigma_L = \alpha |v_L|, \qquad \sigma_R = \alpha |v_R|, \qquad b_R = 0.01\,\alpha$$

$$\hat{v}_L = v_L + \mathcal{N}(0, \sigma_L^2), \qquad \hat{v}_R = v_R(1 + b_R) + \mathcal{N}(0, \sigma_R^2)$$

- Khi đứng yên ($v_L = v_R = 0$) thì $\sigma = 0 \Rightarrow$ không tự trôi.
- RNG riêng `_encoder_rng` khởi tạo từ `seed + 100003` giúp tái hiện chính xác mọi kịch bản lỗi.
2. **Dead Reckoning:** Robot đưa $(\hat{v}_L, \hat{v}_R)$ vào chính hàm `forward_kinematics` để cập nhật `est_pose`. Toàn bộ Mapping, A\* và Controller chỉ đọc `est_pose`.
3. **4 yếu tố làm Drift nhanh hơn:** (1) nhiễu $\alpha$ / bias lớn hơn; (2) quãng đường dài và xoay nhiều; (3) khoảng cách 2 bánh $L$ nhỏ hơn (khuếch đại nhiễu vào $\omega = \frac{v_R-v_L}{L}$); (4) trượt bánh (*wheel slip*) khi đụng vật cản.

---

### Phần 3 (R3) — Cảm biến Tia & Bản đồ Occupancy Grid
*File:* [`world.py`](../world.py) (`cast_rays`), [`robot.py`](../robot.py) (`update_map`)

1. **`cast_rays` (ở `TrueWorld`):** Bắn **24 tia** $360^\circ$ từ `true_pose`, tầm đo tối đa $2.50\text{ m}$, bước $0.04\text{ m}$. Chỉ trả về `RayReading(rel_angle, distance, hit)` trong hệ quy chiếu robot.
2. **`update_map` (ở `Robot`):**
   - Lưới 3 trạng thái: `CELL_UNKNOWN (-1)`, `CELL_FREE (0)`, `CELL_OCCUPIED (1)` (khởi tạo sẵn `known_walls = OCCUPIED`).
   - Chiếu tia từ `est_pose`: các ô trước điểm chạm $\to$ `free_cells`; ô tại điểm chạm (`hit=True`) $\to$ `hit_cells`. Luôn giữ `known_walls = OCCUPIED` và không đánh dấu `OCCUPIED` lên ô robot đang đứng.
   - **Bộ lọc chứng cứ log-odds đối xứng (`_evidence` $\in [-10, +10]$):** `free: -1`, `hit: +1`, có độ trễ *hysteresis* (`UNKNOWN → FREE` ở `-1`, `UNKNOWN → OCCUPIED` ở `+3`, `FREE → OCCUPIED` ở `+5`, `OCCUPIED → FREE` ở `-5`) giúp chống nhấp nháy mép vật cản và chống ping-pong cửa hẹp.

---

### Phần 4 (R4) — Thuật toán A\* Tự viết & Replanning
*File:* [`planner.py`](../planner.py), [`robot.py`](../robot.py)

1. **Thuật toán A\* (`astar_plan`):**
   - **Giả định lạc quan (*optimistic planning*):** đi qua cả `FREE` lẫn `UNKNOWN`, chỉ chặn `OCCUPIED`.
   - **8 hướng + chống cắt góc:** bước thẳng chi phí $1$, chéo $\sqrt{2}$; chỉ đi chéo khi cả 2 ô kề cạnh đều không phải `OCCUPIED`.
   - **Heuristic Octile (admissible & consistent):**

$$h(n) = \max(\Delta c, \Delta r) + (\sqrt{2} - 1)\min(\Delta c, \Delta r)$$

2. **Replanning & `NO_PATH`:**
   - Gọi lại A\* khi: chưa có đường (`Initial plan`), vật cản mới chặn phần đường **phía trước** (`start_idx = waypoint_idx`), hoặc robot lệch xa waypoint (`> 0.85 m`).
   - Khi replan giữa khúc cua, nếu cách tâm `cells[0]` $> 0.14\text{ m}$ thì lái về tâm `cells[0]` trước để không quẹt góc tường.
   - Khi A\* trả về `None`: đặt `status = "NO_PATH"`, $v_L = v_R = 0$, hiển thị cảnh báo đỏ `NO PATH!`.

---

## 3. Luồng 1 Tick & Bộ Trả lời 5 Câu hỏi Vấn đáp Demo

### Luồng 1 tick trong [`main.py`](../main.py) (và [`main_3d.py`](../main_3d.py))
1. **STAGE 1 — SENSE:** `world.read_encoders(...)` và `world.cast_rays(true_pose)`.
2. **STAGE 2 — UPDATE BELIEF:** `robot.update_odometry(...)` *(R2)* và `robot.update_map(rays)` *(R3)*.
3. **STAGE 3 — PLAN:** `robot.check_replan_reason()` $\to$ `robot.plan_path(...)` *(R4)*.
4. **STAGE 4 — ACT:** `robot.compute_wheel_commands(...)` *(R1 IK trên `est_pose`)* $\to$ `world.step(...)` *(R1 FK + va chạm trên `true_pose`)*.
5. **STAGE 5 — RENDER:** Vẽ đồng thời True World, Robot's Map, cả 2 pose, tia cảm biến, đường A\* và `SEED`.

### 5 Câu hỏi Vấn đáp thường gặp
1. **Forward Kinematics & 2 trường hợp đặc biệt:** Viết công thức $v, \omega, x', y', \theta'$; $v_L = v_R \Rightarrow$ đi thẳng; $v_L = -v_R \Rightarrow$ xoay tại chỗ quanh tâm.
2. **Tại sao Drift & yếu tố làm trôi nhanh hơn:** Tích phân cộng dồn không có hiệu chỉnh ngoài (đặc biệt sai số góc $\Delta\theta$); trôi nhanh hơn khi nhiễu/bias lớn, đi xa & xoay nhiều, $L$ nhỏ, hoặc trượt bánh khi va chạm.
3. **Tại sao biết ô `FREE`? Ô nào `UNKNOWN`?** Ô `FREE` do tia cảm biến đi xuyên qua mà chưa chạm vật cản; ô `UNKNOWN` do ngoài tầm $2.5\text{ m}$, khuất sau tường/vật cản (*occlusion*), hoặc lọt khe giữa 2 tia ở xa.
4. **Tại sao A\* chọn đường đó? Không có đường thì sao?** Do tối ưu $f(n)=g(n)+h(n)$ với heuristic Octile admissible trên `robot_map` (coi `FREE` & `UNKNOWN` đi được, chống cắt góc); khi không có đường (`--seed 3 --noise 0`), robot dừng hẳn ($v_L=v_R=0$) và báo `NO PATH!`.
5. **Trình bày 1 Failure Case (`--seed 42 --noise 0.06`):** Do drift tích lũy làm lệch `est_pose`, robot chiếu các tia trúng tường/thùng hàng thật từ vị trí ước lượng sai $\to$ vẽ lệch vật cản vào hành lang/cửa ("tường ma"). A\* tin vào bản đồ méo đó nên quay đầu đi vòng hoặc dừng báo `NO PATH!` dù ngoài đời thật lối đi vẫn mở; hoặc với drift lớn hơn nữa, robot tin mình đang ở chỗ trống và lái thân thật đụng vào thùng hàng (`COLLISION`), gây trượt bánh làm drift càng nặng hơn.
