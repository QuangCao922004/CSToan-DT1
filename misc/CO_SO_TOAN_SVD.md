# Cẩm nang Cơ sở Toán học — Đề tài 1: SVD trong Nén ảnh & Khử nhiễu

> Tài liệu này giải thích **từ trực giác đến công thức chuẩn** cho toàn bộ phần toán học đã cài đặt trong `backend/app/math_core/`. Bạn có thể dùng để:
> 1. Tự học nhanh phần toán cốt lõi (không cần nền tảng sâu trước đó).
> 2. Đưa trực tiếp vào **Chương 2 (Cơ sở toán)** của báo cáo 30–40 trang.
> 3. Ôn tập để trả lời **vấn đáp cá nhân** (1 điểm).

---

## 1. Ảnh số dưới góc nhìn Đại số tuyến tính

Một ảnh xám kích thước $m \times n$ pixel thực chất là một ma trận số thực:

$$A \in \mathbb{R}^{m \times n}, \quad A_{ij} \in [0, 255]$$

Với ảnh màu RGB, ta có 3 ma trận độc lập $(A_R, A_G, A_B)$ hoặc chuyển sang hệ màu YCbCr (1 kênh độ sáng $Y$ + 2 kênh sắc độ $C_b, C_r$).

### Hai chuẩn ma trận (Matrix Norms) quan trọng
Để đo "độ lớn" của sai số $E = A - \hat{A}$ giữa ảnh gốc và ảnh tái tạo, ta dùng:

1. **Chuẩn Frobenius** (giống độ dài Euclid của toàn bộ pixel):
   $$\|A\|_F = \sqrt{\sum_{i=1}^{m}\sum_{j=1}^{n} A_{ij}^2} = \sqrt{\operatorname{tr}(A^T A)} = \sqrt{\sum_{i=1}^{r} \sigma_i^2}$$
   *(Lưu ý: $\text{MSE} = \frac{1}{mn}\|A - \hat{A}\|_F^2$).*

2. **Chuẩn phổ / Chuẩn 2** (độ phóng đại lớn nhất của ma trận lên một vector đơn vị):
   $$\|A\|_2 = \max_{\|x\|_2 = 1} \|Ax\|_2 = \sigma_1$$

---

## 2. Phân tích Giá trị Kỳ dị (SVD)

### Định lý tồn tại SVD
Mọi ma trận thực $A \in \mathbb{R}^{m \times n}$ (với $r = \min(m, n)$) đều phân tích được thành:

$$A = U \Sigma V^T = \sum_{i=1}^{r} \sigma_i u_i v_i^T$$

Trong đó:
- $U = [u_1, \dots, u_r] \in \mathbb{R}^{m \times r}$ có các cột **trực chuẩn**: $U^T U = I_r$ (vector kỳ dị trái).
- $V = [v_1, \dots, v_r] \in \mathbb{R}^{n \times r}$ có các cột **trực chuẩn**: $V^T V = I_r$ (vector kỳ dị phải).
- $\Sigma = \operatorname{diag}(\sigma_1, \sigma_2, \dots, \sigma_r)$ với $\sigma_1 \ge \sigma_2 \ge \dots \ge \sigma_r \ge 0$ là các **giá trị kỳ dị** (singular values).

### Hiểu bằng trực giác (không cần nhớ máy móc)
- Mỗi số hạng $\sigma_i u_i v_i^T$ là một **ảnh lớp (layer) hạng 1** cực kỳ đơn giản (tích ngoài của 1 vector cột và 1 vector hàng).
- $\sigma_i$ là **trọng số độ quan trọng** của lớp thứ $i$.
- Ảnh tự nhiên có rất nhiều vùng mượt và cấu trúc lặp lại nên vài giá trị $\sigma_1, \sigma_2, \dots, \sigma_k$ đầu tiên mang gần hết thông tin của ảnh, còn phần đuôi $\sigma_{k+1}, \dots, \sigma_r$ rất nhỏ (chủ yếu là chi tiết mịn hoặc nhiễu).

### Liên hệ với Trị riêng (Eigenvalues)
Ta có:
$$A^T A = V \Sigma^2 V^T, \qquad A A^T = U \Sigma^2 U^T$$

Do đó $v_i$ là vector riêng của $A^T A$, $u_i$ là vector riêng của $A A^T$, và $\sigma_i = \sqrt{\lambda_i(A^T A)}$.

> **Câu hỏi vấn đáp kinh điển:** *"Tại sao không tính $A^T A$ rồi tìm trị riêng cho nhanh?"*
>
> **Trả lời:** Vì phép nhân $A^T A$ làm **bình phương số điều kiện** (condition number):
> $$\kappa(A^T A) = \frac{\sigma_1^2}{\sigma_r^2} = \kappa(A)^2$$
> Các trị kỳ dị nhỏ sẽ bị mất chữ số có nghĩa do sai số dấu phẩy động (floating-point). Do đó thuật toán tốt phải làm việc trực tiếp trên $A$ (như Power Iteration bước $u = Av, v = A^T u$ hoặc One-Sided Jacobi).

---

## 3. Xấp xỉ hạng thấp & Định lý Eckart–Young–Mirsky

Giữ lại $k$ thành phần đầu tiên ($1 \le k \le r$):

$$A_k = \sum_{i=1}^{k} \sigma_i u_i v_i^T = U_k \Sigma_k V_k^T$$

### Phát biểu Định lý Eckart–Young–Mirsky
Trong tất cả các ma trận $B \in \mathbb{R}^{m \times n}$ có hạng $\operatorname{rank}(B) \le k$, ma trận $A_k$ là **xấp xỉ tốt nhất** theo cả chuẩn phổ và chuẩn Frobenius:

$$\min_{\operatorname{rank}(B) \le k} \|A - B\|_2 = \|A - A_k\|_2 = \sigma_{k+1}$$

$$\min_{\operatorname{rank}(B) \le k} \|A - B\|_F = \|A - A_k\|_F = \sqrt{\sum_{i=k+1}^{r} \sigma_i^2}$$

### Chứng minh đầy đủ (cho chuẩn phổ $\|\cdot\|_2$ — đưa thẳng vào báo cáo)
1. **Chiều dễ ($\|A - A_k\|_2 = \sigma_{k+1}$):**
   $$A - A_k = \sum_{i=k+1}^{r} \sigma_i u_i v_i^T$$
   Vì $\{u_i\}, \{v_i\}$ trực chuẩn và $\sigma_{k+1} \ge \sigma_{k+2} \ge \dots \ge \sigma_r \ge 0$, giá trị kỳ dị lớn nhất của $A - A_k$ chính là $\sigma_{k+1}$, suy ra $\|A - A_k\|_2 = \sigma_{k+1}$.

2. **Chiều bất đẳng thức ($\|A - B\|_2 \ge \sigma_{k+1}$ với mọi $\operatorname{rank}(B) \le k$):**
   - Xét không gian hạch $\ker(B) = \{x \in \mathbb{R}^n : Bx = 0\}$. Theo định lý hạng–số chiều (Rank–Nullity):
     $$\dim(\ker(B)) = n - \operatorname{rank}(B) \ge n - k$$
   - Xét không gian con $W = \operatorname{span}\{v_1, v_2, \dots, v_{k+1}\} \subset \mathbb{R}^n$, có $\dim(W) = k + 1$.
   - Vì $\dim(\ker(B)) + \dim(W) \ge (n - k) + (k + 1) = n + 1 > n$, giao của hai không gian con này **khác $\{0\}$**. Do đó tồn tại vector đơn vị $z \in \ker(B) \cap W$ với $\|z\|_2 = 1$.
   - Vì $z \in W$, ta viết được $z = \sum_{i=1}^{k+1} c_i v_i$ với $\sum_{i=1}^{k+1} c_i^2 = \|z\|_2^2 = 1$.
   - Vì $z \in \ker(B)$ nên $Bz = 0$. Do đó:
     $$\|A - B\|_2^2 \ge \|(A - B)z\|_2^2 = \|Az\|_2^2 = \left\|\sum_{i=1}^{k+1} \sigma_i c_i u_i\right\|_2^2 = \sum_{i=1}^{k+1} \sigma_i^2 c_i^2 \ge \sigma_{k+1}^2 \sum_{i=1}^{k+1} c_i^2 = \sigma_{k+1}^2$$
   - Lấy căn hai vế: $\|A - B\|_2 \ge \sigma_{k+1} = \|A - A_k\|_2$. $\blacksquare$

> Kiểm chứng số cho định lý này nằm ở hàm `eckart_young_errors()` trong `backend/app/math_core/svd.py`.

### Tỉ lệ năng lượng giữ lại
$$E(k) = \frac{\|A_k\|_F^2}{\|A\|_F^2} = \frac{\sum_{i=1}^{k} \sigma_i^2}{\sum_{i=1}^{r} \sigma_i^2} \in [0, 1]$$

---

## 4. Hai thuật toán tự cài đặt SVD (TV1)

Cả hai nằm trong `backend/app/math_core/svd.py`.

### 4.1. Power Iteration + Hotelling Deflation (`svd_power_iteration`)
- **Ý tưởng:** Tìm từng bộ $(\sigma_i, u_i, v_i)$ từ lớn đến nhỏ.
- Với ma trận phần dư $R^{(1)} = A$:
  1. Khởi tạo vector ngẫu nhiên $v$ (trực giao với các $v_1, \dots, v_{i-1}$ đã tìm).
  2. Lặp đến khi hội tụ:
     $$u \leftarrow \frac{R^{(i)} v}{\|R^{(i)} v\|_2}, \qquad v \leftarrow \frac{(R^{(i)})^T u}{\|(R^{(i)})^T u\|_2}$$
     Ở mỗi bước thực hiện **trực giao hóa Modified Gram–Schmidt**:
     $$w \leftarrow w - \sum_{j < i} (q_j^T w) q_j$$
     để chống sai số tích lũy làm mất tính trực giao.
  3. Tính $\sigma_i = u_i^T A v_i$ và **triệt tiêu (deflation)**:
     $$R^{(i+1)} = R^{(i)} - \sigma_i u_i v_i^T$$
- **Độ phức tạp:** $O(k \cdot T_{\text{iter}} \cdot mn)$. Rất phù hợp khi chỉ cần lấy $k \ll \min(m, n)$ thành phần đầu.

### 4.2. One-Sided Jacobi SVD (`svd_jacobi`)
- **Ý tưởng:** Nhân bên phải ma trận $B = A$ với chuỗi ma trận quay trực giao **Givens** $J(p, q, \theta)$ để làm các cặp cột $(b_p, b_q)$ trực giao với nhau: $b_p^T b_q = 0$.
- Với cặp cột $(p, q)$, đặt:
  $$\alpha = b_p^T b_p, \quad \beta = b_q^T b_q, \quad \gamma = b_p^T b_q$$
  Nếu $|\gamma| > \varepsilon \sqrt{\alpha\beta}$, tính góc quay ổn định số:
  $$\zeta = \frac{\beta - \alpha}{2\gamma}, \quad t = \frac{\operatorname{sign}(\zeta)}{|\zeta| + \sqrt{1 + \zeta^2}}, \quad c = \frac{1}{\sqrt{1 + t^2}}, \quad s = c \cdot t$$
  Cập nhật hai cột của $B$ (và ma trận tích lũy $V$):
  $$b_p' = c b_p - s b_q, \qquad b_q' = s b_p + c b_q$$
- Sau khi hội tụ, các cột của $B = AV$ trực giao đôi một: $\sigma_j = \|b_j\|_2$ và $u_j = b_j / \sigma_j$.
- **Độ phức tạp:** $O(S \cdot mn \min(m, n))$ với số lượt quét $S \approx 5\text{–}10$. Chậm hơn Power Iteration khi $k$ nhỏ nhưng **độ chính xác cực cao** (kể cả với các $\sigma_i$ rất nhỏ).

---

## 5. Nén ảnh & Các chỉ số đánh giá (TV2)

Cài đặt tại `backend/app/math_core/compression.py` và `backend/app/math_core/metrics.py`.

### 5.1. Tỉ lệ nén (Compression Ratio)
- **Nén toàn ảnh** ($m \times n$, $C$ kênh màu, giữ hạng $k$):
  - Số giá trị gốc: $N_{\text{orig}} = C \cdot m \cdot n$
  - Số giá trị cần lưu cho $(U_k, \Sigma_k, V_k^T)$: $N_{\text{comp}} = C \cdot k(m + n + 1)$
  - Tỉ lệ nén tham số:
    $$\text{CR} = \frac{m \cdot n}{k(m + n + 1)}$$
  - Điều kiện để có nén ($\text{CR} > 1$): $k < \frac{mn}{m + n + 1}$.
- **Nén theo khối** (chia ảnh thành $N_B$ khối kích thước $b \times b$, mỗi khối giữ hạng $k_b$):
  $$N_{\text{comp}} = C \cdot N_B \cdot k_b (2b + 1)$$

### 5.2. Chuyển hệ màu RGB ↔ YCbCr (ITU-R BT.601)
$$Y = 0.299 R + 0.587 G + 0.114 B$$
$$C_b = 128 - 0.168736 R - 0.331264 G + 0.5 B$$
$$C_r = 128 + 0.5 R - 0.418688 G - 0.081312 B$$

### 5.3. Chỉ số chất lượng ảnh
- **MSE (Mean Squared Error):**
  $$\text{MSE} = \frac{1}{mn}\sum_{i=1}^{m}\sum_{j=1}^{n} (I_{ij} - \hat{I}_{ij})^2$$
- **PSNR (Peak Signal-to-Noise Ratio, đơn vị dB):**
  $$\text{PSNR} = 10 \log_{10}\left(\frac{255^2}{\text{MSE}}\right)$$
  *(Thường $> 30\text{ dB}$ là mắt người khó nhận ra khác biệt).*
- **SSIM (Structural Similarity Index — Wang et al., 2004):**
  $$\text{SSIM}(x, y) = \frac{(2\mu_x \mu_y + C_1)(2\sigma_{xy} + C_2)}{(\mu_x^2 + \mu_y^2 + C_1)(\sigma_x^2 + \sigma_y^2 + C_2)}$$
  với $C_1 = (0.01 \times 255)^2$, $C_2 = (0.03 \times 255)^2$, và $\mu_x, \sigma_x^2, \sigma_{xy}$ được tính cục bộ bằng cửa sổ Gauss $11 \times 11$ ($\sigma_G = 1.5$). SSIM nằm trong $[-1, 1]$ (càng gần $1$ càng giống ảnh gốc về cấu trúc).

---

## 6. Khử nhiễu Gauss & Chọn hạng $k$ tự động (TV3)

Cài đặt tại `backend/app/math_core/denoise.py`.

### Mô hình nhiễu cộng Gauss (AWGN)
$$Y = X + E, \qquad E_{ij} \sim \mathcal{N}(0, \sigma_{\text{noise}}^2)$$
- Ảnh sạch $X$ thường xấp xỉ hạng thấp $\Rightarrow$ năng lượng tập trung vào vài trị kỳ dị lớn.
- Nhiễu trắng $E$ có phổ trị kỳ dị trải đều (theo định luật **Marchenko–Pastur** trong lý thuyết ma trận ngẫu nhiên) và bị chặn trên bởi ngưỡng tỉ lệ với $\sigma_{\text{noise}}\sqrt{n}$.
- Do đó cắt bỏ các trị kỳ dị nhỏ hơn ngưỡng $\tau$ sẽ loại bỏ phần lớn nhiễu trong khi giữ lại cấu trúc chính của ảnh.

### Ngưỡng cứng tối ưu Gavish–Donoho (2014) (`select_k_gavish_donoho`)
Đặt $m \le n$ và tỉ số khung hình $\beta = m / n \in (0, 1]$.

1. **Khi biết mức nhiễu $\sigma_{\text{noise}}$:**
   $$\tau = \lambda^*(\beta) \sqrt{n} \, \sigma_{\text{noise}}, \qquad \lambda^*(\beta) = \sqrt{2(\beta + 1) + \frac{8\beta}{(\beta + 1) + \sqrt{\beta^2 + 14\beta + 1}}}$$
   *(Khi ảnh vuông $\beta = 1$: $\lambda^*(1) = 4/\sqrt{3} \approx 2.3094$, đây là tiêu đề bài báo nổi tiếng của Gavish & Donoho).*

2. **Khi không biết $\sigma_{\text{noise}}$ (ước lượng từ trung vị phổ):**
   $$\tau = \omega(\beta) \cdot \operatorname{median}(\sigma_1, \dots, \sigma_m), \qquad \omega(\beta) \approx 0.56\beta^3 - 0.95\beta^2 + 1.82\beta + 1.43$$

Chọn $k = |\{i : \sigma_i > \tau\}|$.

---

## 7. Nguồn học nhanh & dễ hiểu (từ mất gốc đến chuẩn Cao học)

Bạn chỉ cần đi đúng thứ tự 4 bước này (mất khoảng 2–3 tiếng là nắm vững toàn bộ):

1. **Hiểu trực giác hình học (rất dễ, không khô khan):**
   - YouTube **3Blue1Brown** — series *Essence of Linear Algebra* (đặc biệt tập Eigenvectors & Eigenvalues).
   - YouTube **Steve Brunton** — playlist *Singular Value Decomposition (SVD)* (video đầu tiên dạy đúng bài **nén ảnh bằng SVD**, giải thích cực trực quan).
2. **Xem bài giảng chuẩn đại học:**
   - **MIT 18.06 (Gilbert Strang)** — Bài giảng *Singular Value Decomposition*.
3. **Tài liệu chuẩn trong đề cương (để trích dẫn trong báo cáo):**
   - **[1] Deisenroth, Faisal, Ong (2020)** — *Mathematics for Machine Learning*, **Chương 4 (Matrix Decompositions, mục 4.5 SVD & 4.6 Matrix Approximation)**. Sách miễn phí chính thức tại `https://mml-book.github.io/`.
   - **[2] Golub & Van Loan (2013)** — *Matrix Computations* (4th ed.), **Chương 2 & Chương 8** (Eckart–Young, One-Sided Jacobi).
   - **Gavish & Donoho (2014)** — *"The Optimal Hard Threshold for Singular Values is $4/\sqrt{3}$"*, *IEEE Transactions on Information Theory*, 60(8), 5040–5053.
