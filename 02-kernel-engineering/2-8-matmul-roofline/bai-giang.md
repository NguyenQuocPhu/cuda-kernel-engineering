# Bài giảng 2.8 — Nhân ma trận và Roofline

| | |
|---|---|
| **Nguồn** | Biên soạn mới cho lộ trình; dựa trên Williams et al. (Roofline, 2009), Simon Boehm *How to Optimize a CUDA Matmul Kernel*, CUDA C++ Best Practices Guide |
| **URL gốc** | https://siboehm.com/articles/22/CUDA-MMM |
| **Thời lượng gợi ý** | 120 phút lý thuyết + 4–6 giờ lab |
| **Đối tượng** | Đã làm bài 2.3 (coalescing, shared memory, reduction) |
| **Lab** | `labs/`: roofline, SGEMM 5 bậc so với cuBLAS, GEMV cho decode; đã chạy trên GTX 1650 |
| **Biên soạn** | 27/11/2026 |

---

## 1. Mục tiêu học tập

### 1.1. Mục tiêu

Sau bài này, người học có thể:

1. Tính **arithmetic intensity (AI)** của một kernel và đặt nó lên **roofline** của máy.
2. Phân biệt kernel **memory-bound** và **compute-bound**, và biết mỗi loại cần tối ưu gì.
3. Giải thích vì sao matmul ngây thơ chậm, và từng kỹ thuật (coalescing, shared memory tiling, register tiling) tăng AI ở tầng bộ nhớ nào.
4. Viết SGEMM đạt cỡ hiệu năng cuBLAS trên GPU consumer.
5. Viết GEMV đạt gần peak bandwidth, và ước lượng **token/s khi decode** của một LLM từ băng thông bộ nhớ.

### 1.2. Kế hoạch giảng dạy gợi ý (120 phút)

| Thời gian | Nội dung | Hình thức |
|---|---|---|
| 0–25' | Roofline, AI, ridge point | Giảng + Lab 1 |
| 25–45' | Matmul ngây thơ, coalescing | Phân tích + code |
| 45–75' | Shared memory tiling, register tiling | Vẽ tile trên bảng |
| 75–95' | GEMV và decode LLM | Giảng + ước lượng |
| 95–120' | Prefill vs decode, tổng kết | Thảo luận |
| Sau buổi học | Lab 1–3 (§11) | Tự làm |

---

## 2. Vì sao học riêng nhân ma trận?

Gần như toàn bộ FLOP trong một mạng neural là nhân ma trận:

- Mỗi lớp `Linear` là `Y = X · Wᵀ`.
- Attention là `Q · Kᵀ` rồi `softmax(·) · V`.
- Convolution cũng thường được chuyển thành GEMM (im2col).

Với một LLM, hơn 90% thời gian tính toán rơi vào GEMM (khi xử lý nhiều token cùng lúc) hoặc **GEMV** (khi sinh từng token). Hiểu hai phép này là hiểu được phần lớn hiệu năng của model.

Ngoài ra, matmul là **bài tập tối ưu kinh điển**: mọi kỹ thuật ở bài 2.3 đều xuất hiện, và có một mốc rõ ràng để so (cuBLAS).

---

## 3. Roofline: một hình để biết nên tối ưu gì

### 3.1. Hai giới hạn của mọi kernel

Một kernel chạy trên GPU bị chặn bởi hai thứ:

1. **Peak compute** π: số FLOP/s tối đa (GTX 1650 đo được ~2.45 TFLOP/s FP32).
2. **Peak bandwidth** β: số byte/s tối đa đọc-ghi DRAM (~176 GB/s đo được).

### 3.2. Arithmetic intensity

```text
AI = số FLOP / số byte phải đọc-ghi DRAM        [FLOP/byte]
```

Ví dụ với `c[i] = a[i] + b[i]` (float): 1 FLOP, 12 byte (đọc 8, ghi 4), nên AI = 0.083.

### 3.3. Công thức roofline

```text
P_max = min( π , AI × β )
```

```text
GFLOP/s
  ^
π |..................________________________  <- trần compute (phẳng)
  |                 /
  |               /   memory-bound | compute-bound
  |             /                  |
  |           /  dốc = β           |
  |         /                      |
  +--------+-----------------------+---------> AI (FLOP/byte, log)
                  ridge = π / β ≈ 14
```

- **AI < ridge:** kernel **memory-bound**. Muốn nhanh hơn thì giảm số byte: coalescing, dùng lại dữ liệu, kiểu dữ liệu nhỏ hơn (fp16, int8). Giảm FLOP không giúp gì.
- **AI > ridge:** kernel **compute-bound**. Muốn nhanh hơn thì tăng hiệu suất tính: ILP, register tiling, tensor core.

> **Quy tắc nhớ:** trước khi tối ưu bất kỳ kernel nào, hãy tính AI và đặt nó lên roofline. Nếu kernel đã đạt 85% trần thì đừng tối ưu tiếp; hãy đổi thuật toán hoặc đổi kiểu dữ liệu.

### 3.4. Ridge point của vài thiết bị

| Thiết bị | π (FP32) | β | Ridge |
|---|---|---|---|
| GTX 1650 (đo) | ~2.45 TFLOP/s | ~176 GB/s | ~14 |
| RTX 4090 | ~82 TFLOP/s | ~1000 GB/s | ~82 |
| Ryzen 5 5500U (6 core AVX2, ước lượng) | ~0.4 TFLOP/s | ~40 GB/s | ~10 |

GPU càng mạnh thì ridge càng cao: phần lớn kernel ngoài GEMM đều **memory-bound**.

---

## 4. AI của các phép trong LLM

| Phép | FLOP | Byte (fp32) | AI | Loại |
|---|---|---|---|---|
| vecAdd, residual add | n | 12n | 0.08 | memory |
| RMSNorm, softmax | ~5n | 8n | ~0.6 | memory |
| GEMV `y = W x` (W: N×K) | 2NK | 4NK | **0.5** | memory |
| GEMM `C = A B` (N×N×N, lý tưởng) | 2N³ | 12N² | **N/6** | compute khi N ≥ ~100 |

Hai dòng cuối là cốt lõi:

- **GEMV** (batch 1, tức mỗi lần sinh một token): mỗi phần tử weight đọc một lần, dùng cho đúng 1 FMA. AI = 0.5, thấp hơn ridge gần 30 lần.
- **GEMM** (nhiều token cùng lúc: prefill, batch lớn): mỗi phần tử dùng lại N lần, nên AI tăng tuyến tính theo N.

---

## 5. Matmul ngây thơ và coalescing

### 5.1. Một thread một phần tử C

```cpp
float acc = 0;
for (int k = 0; k < K; ++k) acc += A[row * K + k] * B[k * N + col];
C[row * N + col] = acc;
```

Mỗi phần tử C cần đọc một hàng A (K phần tử) và một cột B (K phần tử). Không dùng lại gì, nên tổng số byte đọc là `2·N³·4` và AI = 0.25. Kernel kiểu này bị memory-bound dù matmul *về lý thuyết* là compute-bound.

### 5.2. Ánh xạ thread → (row, col) quyết định coalescing

- **Nếu `threadIdx.x` chạy theo hàng** (k1): 32 thread trong warp đọc `A` ở 32 hàng khác nhau (stride K) và ghi `C` stride N. Không coalesced.
- **Nếu `threadIdx.x` chạy theo cột** (k2): 32 thread cùng hàng, nên đọc `A[row*K + k]` là **broadcast** và đọc `B[k*N + col]` là liên tiếp. Coalesced.

Chỉ đổi hai dòng code mà nhanh hơn ~14× (Lab 2). Đây là bài học coalescing của bài 2.3, áp vào bài toán thật.

---

## 6. Shared memory tiling: dùng lại dữ liệu trong block

### 6.1. Ý tưởng

Block tính một tile `C` 32×32. Nó cần 32 hàng của A và 32 cột của B. Thay vì mỗi thread tự đọc từ DRAM, cả block:

1. nạp một tile 32×32 của A và một tile 32×32 của B vào shared memory,
2. `__syncthreads()`,
3. mỗi thread làm 32 FMA từ shared memory,
4. trượt sang tile kế tiếp dọc theo K.

```cpp
for (int t = 0; t < K; t += 32) {
    As[ty][tx] = A[row * K + t + tx];
    Bs[ty][tx] = B[(t + ty) * N + col];
    __syncthreads();
    for (int k = 0; k < 32; ++k) acc += As[ty][k] * Bs[k][tx];
    __syncthreads();
}
```

### 6.2. AI đối với DRAM tăng 32 lần

Mỗi phần tử A, B giờ được đọc từ DRAM **một lần cho cả tile**, thay vì 32 lần. AI đối với DRAM tăng từ 0.25 lên ~8.

### 6.3. Vì sao vẫn chưa đủ?

Đến đây nút cổ chai dời từ DRAM sang **shared memory**: mỗi FMA cần 2 lần đọc shared (`As[ty][k]` và `Bs[k][tx]`). Băng thông shared memory tuy lớn nhưng không vô hạn, và lệnh load chiếm chỗ của lệnh FMA. Kết quả: chỉ nhanh thêm ~30% so với k2.

---

## 7. Register tiling: dùng lại dữ liệu trong thread

### 7.1. 1D block tiling (k4)

Mỗi thread tính **8 phần tử C cùng cột**. Với mỗi `d`, nó đọc `b = Bs[d][col]` **một lần vào register**, rồi dùng cho 8 FMA:

```cpp
for (int d = 0; d < BK; ++d) {
    float b = Bs[d * BN + threadCol];
    for (int r = 0; r < 8; ++r) acc[r] += As[(threadRow * 8 + r) * BK + d] * b;
}
```

Tỷ lệ đọc shared/FMA giảm từ 2 xuống ~1.1. Tốc độ tăng gần **2×** so với k3.

### 7.2. 2D block tiling (k5)

Mỗi thread tính một ô **8×8 phần tử C**. Với mỗi `d`, thread nạp 8 giá trị A và 8 giá trị B vào register, rồi làm **outer product** 8×8 = 64 FMA:

```cpp
for (int i = 0; i < 8; ++i) regM[i] = As[(threadRow * 8 + i) * BK + d];
for (int j = 0; j < 8; ++j) regN[j] = Bs[d * BN + threadCol * 8 + j];
for (int i = 0; i < 8; ++i)
    for (int j = 0; j < 8; ++j) acc[i][j] += regM[i] * regN[j];
```

Giờ là 16 lần đọc shared cho 64 FMA, tức tỷ lệ 0.25. Trên GTX 1650, k5 chạy ngang cuBLAS của CUDA 13.1.

### 7.3. Đánh đổi

- **Mỗi thread cần nhiều register hơn:** 64 accumulator + 16 giá trị tạm. Điều này làm giảm occupancy (bài 2.3 §10), nhưng **ILP cao** bù lại.
- **Tile lớn hơn thì code giả định kích thước chia hết:** cần thêm xử lý biên cho ma trận bất kỳ.

### 7.4. Các bước tiếp theo (đọc thêm)

| Kỹ thuật | Ý tưởng |
|---|---|
| Vectorized load (`float4`) | Nạp shared memory 16 byte/lệnh; transpose A khi nạp |
| Double buffering | Nạp tile kế tiếp trong khi tính tile hiện tại |
| Warp tiling | Thêm một tầng tile ở mức warp để khớp với cách phần cứng lập lịch |
| Tensor core (`mma`, WMMA) | FP16/BF16/TF32, nhanh hơn FP32 cỡ 8–16× trên GPU từ Volta trở lên (GTX 1650 là Turing **TU117, không có tensor core**) |
| Autotune | Thử nhiều kích thước tile và chọn cấu hình tốt nhất cho từng GPU |

---

## 8. GEMV: phép toán của decode

### 8.1. Vì sao GEMV quan trọng?

Khi LLM sinh **một** token, mỗi lớp `Linear` nhân weight `W [N×K]` với **một** vector `x [K]`. Toàn bộ weight phải đọc từ bộ nhớ **mỗi token**, và mỗi phần tử chỉ dùng cho 1 FMA (AI = 0.5).

### 8.2. Ánh xạ: một warp một hàng

- **Một thread một hàng** (g1): các thread trong warp đọc các hàng khác nhau, cách nhau K phần tử. Không coalesced, chỉ đạt ~17% peak.
- **Một warp một hàng** (g2): 32 lane đọc 32 phần tử liên tiếp của cùng hàng, rồi `warp_sum` bằng shuffle. Đạt ~97% peak.

### 8.3. Ước lượng token/s

Vì decode memory-bound:

```text
token/s  ≲  β × hiệu suất (~0.85) / kích thước weight (byte)
```

| Model | Kiểu | Weight | GTX 1650 (~165 GB/s) | Ryzen 5500U (~35 GB/s) |
|---|---|---|---|---|
| 0.5B | fp16 | 1 GB | ≤ 165 tok/s | ≤ 35 tok/s |
| 1.5B | fp16 | 3 GB | ≤ 55 tok/s | ≤ 12 tok/s |
| 7B | 4-bit | ~4 GB | không vừa VRAM | ≤ 9 tok/s |

> **Quy tắc nhớ:** khi decode, **giảm số byte của weight = tăng token/s gần như tỉ lệ thuận**. Đây là lý do quantization (bài 3.2) quan trọng hơn mọi kỹ thuật khác cho inference ở batch nhỏ, cả trên GPU lẫn CPU.

---

## 9. Prefill vs decode

| | Prefill (xử lý prompt) | Decode (sinh token) |
|---|---|---|
| Số token mỗi bước | cả prompt (vd. 500) | 1 |
| Phép chính | GEMM (M = số token) | GEMV |
| AI | cao, tăng theo số token | ~0.5 (fp32), ~1 (fp16), ~4 (int8) |
| Giới hạn bởi | compute | **băng thông bộ nhớ** |
| Đo bằng | TTFT (time to first token) | TPOT (time per output token) |
| Tối ưu | tensor core, tile tốt | quantization, fuse kernel, CUDA graph |

**Batching** khi serving biến nhiều GEMV thành một GEMM: 8 request decode cùng lúc thì mỗi lần đọc weight được dùng cho 8 token, nên AI tăng 8 lần. Đây là lý do server LLM gom request lại (continuous batching).

---

## 10. Liên hệ với CPU

Toàn bộ phân tích ở trên áp dụng y hệt cho CPU, chỉ đổi tên các tầng bộ nhớ:

| GPU | CPU |
|---|---|
| shared memory tile | cache blocking (L1/L2) |
| register tile 8×8 / thread | micro-kernel AVX2 (vd. 6×16 float trong 12 thanh ghi ymm) |
| warp shuffle reduce | horizontal add trong thanh ghi SIMD |
| nhiều block chạy song song | nhiều core với OpenMP |

Bài 3.1 sẽ viết lại đúng bậc thang này trên Ryzen 5 5500U.

---

## 11. Lab thực chiến

Ba lab trong `labs/`. Mỗi lab có file `.cu` sẵn dữ liệu, phần kiểm tra và phần đo; bạn viết code ở chỗ `// TODO`.

```powershell
cd labs
.\build.ps1 -Lab lab1 -Run                  # bản bài tập
.\build.ps1 -Src solutions -Lab lab1 -Run   # lời giải
```

Hướng dẫn chung và số tham chiếu: [labs/README.md](labs/README.md).

### 11.1. Lab 1 — Vẽ roofline cho GPU của bạn

**Bối cảnh**

Trước khi tối ưu một kernel, câu hỏi đầu tiên luôn là: nó đang bị chặn bởi **tính toán** hay bởi **bộ nhớ**? Tối ưu nhầm phía là phí công. Một kernel chờ dữ liệu thì có tính nhanh gấp đôi cũng chẳng nhanh thêm.

Mô hình **roofline** trả lời câu hỏi đó bằng một con số cho mỗi kernel: *arithmetic intensity* (AI), số phép tính trên mỗi byte phải đọc/ghi.

```text
hiệu năng tối đa = min( peak FLOP/s , AI × peak bandwidth )
ridge point      = peak FLOP/s / peak bandwidth        [FLOP/byte]
```

Kernel có AI nhỏ hơn ridge point thì bị chặn bởi bộ nhớ; lớn hơn thì bị chặn bởi tính toán. Decode LLM có AI cực thấp, và đó là lý do sâu xa khiến quantize weight lại làm model chạy nhanh hơn.

**Đề bài**

Chương trình tự đo hai "trần" của GPU:

- **Peak FLOP/s:** kernel `fma_peak` chỉ làm FMA (nhân-cộng) liên tục trong register, không đụng bộ nhớ.
- **Peak bandwidth:** kernel `copy_kernel` copy mảng lớn bằng `float4`.

Bạn viết hai hàm:

- **Subtask 1 — `arithmetic_intensity(k)`** (TODO 1a). `k` mô tả một kernel bằng số FLOP và số byte trên mỗi phần tử. Trả về `AI = flops / bytes`.
- **Subtask 2 — `roofline_ceiling(ai, peak_gflops, peak_gbps)`** (TODO 1b). Trả về trần hiệu năng (GFLOP/s) theo công thức roofline ở trên.

Chương trình dùng hai hàm đó để in AI và trần cho 5 kernel quen thuộc (vecAdd, saxpy, poly64, GEMV, GEMM), kèm số đo thật của saxpy và poly64.

**Ví dụ**

saxpy `y = a·x + y`: mỗi phần tử 2 FLOP (một nhân, một cộng), đọc `x`, đọc `y`, ghi `y` = 12 byte. AI = 2 / 12 ≈ 0.17 FLOP/byte. Nếu peak bandwidth là 175 GB/s, trần của saxpy là `0.17 × 175 ≈ 29` GFLOP/s, dù GPU tính được hơn 2000 GFLOP/s.

**Cách chấm**

Nếu AI hoặc trần bằng 0 (chưa làm), chương trình in `FAIL -> TODO(1a)/(1b)`.

**Bắt tay làm:** **File bài làm:** [labs/exercises/lab1_roofline.cu](labs/exercises/lab1_roofline.cu) · **Chạy:** `.\build.ps1 -Lab lab1 -Run`

| | Máy bạn |
|---|---|
| Peak FP32 (GFLOP/s) | |
| Peak BW (GB/s) | |
| Ridge (FLOP/byte) | |

**Câu hỏi sau khi chạy:** saxpy đạt bao nhiêu % trần của nó? Một LLM 1B tham số ở fp16 (2 GB) decode được tối đa bao nhiêu token/s trên máy này?

### 11.2. Lab 2 — SGEMM: 5 bậc thang

**Bối cảnh**

Nhân ma trận chiếm phần lớn phép tính của mọi mạng neural: lớp Linear, attention, convolution, prefill của LLM. Thư viện cuBLAS của NVIDIA làm việc này cực nhanh. Vậy tự viết để làm gì? Vì leo từng bậc tối ưu một kernel matmul là cách tốt nhất để *thật sự hiểu* shared memory, register và roofline. Mỗi bậc tăng AI ở một tầng bộ nhớ: DRAM → shared memory → register.

Kết thúc lab, bạn sẽ có một kernel đạt cỡ cuBLAS trên GPU của mình, viết bằng chính tay bạn.

**Đề bài**

Tính `C = A · B`, với `A` kích thước `M × K`, `B` kích thước `K × N`, `C` kích thước `M × N`, đều là float32 row-major. `C[row][col] = Σ_k A[row][k] · B[k][col]`.

Có sẵn:

- `k1_naive`: mỗi thread tính một phần tử `C`, nhưng `threadIdx.x` chạy theo **hàng**, nên các thread trong warp đọc `B` ở các cột giống nhau còn ghi `C` theo cột: không coalesced.
- Mốc cuBLAS (`cublasSgemm`).

Bạn viết bốn kernel:

- **Subtask 1 — `k2_coalesced`** (TODO 2a). Như k1 nhưng đổi vai: `col` lấy từ chiều x, `row` từ chiều y. 32 thread trong warp có cùng `row`, `col` liền nhau: đọc `B[k][col]` coalesced, còn `A[row][k]` là cùng một địa chỉ (broadcast).
- **Subtask 2 — `k3_smem`** (TODO 2b). Block 32×32, mỗi thread một phần tử `C`. Duyệt `K` theo từng đoạn 32: cả block nạp một ô 32×32 của `A` và một ô 32×32 của `B` vào shared memory, `__syncthreads()`, mỗi thread làm 32 FMA đọc từ shared, `__syncthreads()` rồi nạp đoạn tiếp. Mỗi giá trị đọc từ DRAM được dùng lại 32 lần.
- **Subtask 3 — `k4_1d_tiling`** (TODO 2c). Block 512 thread tính ô `C` 64×64; mỗi thread tính **8** phần tử `C` cùng cột. Mỗi bước nạp `As` (64×8) và `Bs` (8×64) vào shared; với mỗi `d`, đọc `b = Bs[d][threadCol]` một lần vào register rồi dùng lại cho 8 phép FMA.
- **Subtask 4 — `k5_2d_tiling`** (TODO 2d, thử thách). Block 256 thread tính ô `C` 128×128; mỗi thread tính ô **8×8**. Với mỗi `d`, nạp 8 giá trị của `A` vào `regM` và 8 giá trị của `B` vào `regN`, rồi làm "outer product": 64 FMA từ 16 lần đọc shared.

**Dữ liệu vào**

`M = N = K = 2048`, giá trị ngẫu nhiên. Để code ngắn, đề đảm bảo `M`, `N` chia hết cho 128 và `K` chia hết cho 32, nên **không cần xử lý biên**.

**Kết quả cần có**

`C` của bạn khớp `C` của cuBLAS với sai số tương đối nhỏ.

**Ví dụ**

Với k3: mỗi phần tử `C` cần 2048 FMA. Ở k2, thread đọc 2 × 2048 giá trị từ bộ nhớ global (qua cache). Ở k3, cả block 1024 thread cùng nạp chung `2 × 32 × 32` giá trị mỗi đoạn, tức mỗi thread chỉ nạp 2 giá trị cho 32 FMA. Lượng đọc global giảm khoảng 32 lần.

**Cách chấm**

Mỗi kernel được so với cuBLAS (`OK`/`FAIL`), rồi đo GFLOP/s và % so với cuBLAS.

**Bắt tay làm:** **File bài làm:** [labs/exercises/lab2_sgemm.cu](labs/exercises/lab2_sgemm.cu) · **Chạy:** `.\build.ps1 -Lab lab2 -Run` (build.ps1 tự link cuBLAS nhờ dòng `// nvcc-flags: -lcublas` trong file)

| Kernel | Dự đoán % cuBLAS | GFLOP/s | % cuBLAS |
|---|---|---|---|
| k1 naive | | | |
| k2 coalesced | | | |
| k3 smem | | | |
| k4 1D tiling | | | |
| k5 2D tiling | | | |

**Câu hỏi sau khi chạy:** bước nào nhảy vọt nhiều nhất? Dùng roofline giải thích vì sao k3 vẫn còn xa trần, dù AI đối với DRAM đã đủ cao.

> **Ghi chú:** "% cuBLAS" phụ thuộc phiên bản thư viện. Trên máy soạn bài, cuBLAS của CUDA 13.1 đạt ~1.4 TFLOP/s cho 2048³, còn cuBLAS đi kèm PyTorch cu124 đạt ~2.35 TFLOP/s cho cùng phép. Hãy so thêm với **peak FMA đo ở Lab 1**: đó mới là trần thật.

### 11.3. Lab 3 — GEMV cho decode

**Bối cảnh**

Khi LLM sinh từng token một (batch = 1), mỗi lớp Linear không còn là nhân ma trận với ma trận, mà là **ma trận nhân vector**: `y = W · x` (GEMV). Mỗi phần tử của `W` chỉ được đọc **một lần** và dùng cho **một** phép FMA:

```text
AI = 2 FLOP / 4 byte = 0.5 FLOP/byte
```

Thấp hơn ridge point của GPU vài chục lần, nên GEMV hoàn toàn bị chặn bởi bộ nhớ. Hệ quả rất thực tế: **tốc độ sinh token ≈ băng thông bộ nhớ / kích thước weight**. Viết GEMV tốt nghĩa là đọc `W` gần với peak bandwidth, và lab này đưa bạn tới đó.

**Đề bài**

Cho ma trận `W` kích thước `N × K` (float, row-major), vector `x` dài `K`. Tính `y[r] = Σ_k W[r][k] · x[k]` với `r = 0..N−1`.

Có sẵn:

- `g1_thread_per_row`: mỗi thread lo một hàng. Thread `t` và `t+1` đọc hai hàng khác nhau, cách nhau `K` phần tử: không coalesced.
- `warp_sum`: cộng trong warp bằng shuffle. Mốc cuBLAS `sgemv`.

Bạn viết:

- **Subtask 1 — `g2_warp_per_row`** (TODO 3a). Một **warp** lo một hàng; block 256 thread = 8 warp = 8 hàng. Lane `l` cộng các tích ở cột `l, l+32, l+64, …`, rồi `warp_sum`; lane 0 ghi `y[row]`.
- **Subtask 2 — `g3_warp_float4`** (TODO 3b). Như g2, nhưng mỗi lane đọc `float4` (4 float, 16 byte) mỗi lần thay vì 1 float. `K` chia hết cho 4 và con trỏ căn 16 byte.

**Dữ liệu vào**

`N = 8192`, `K = 4096` (W nặng 128 MB, lớn hơn cache rất nhiều). Grid cho g2/g3: `⌈N / 8⌉` block.

**Kết quả cần có**

`y` khớp kết quả cuBLAS với sai số nhỏ.

**Ví dụ**

Với g2, ở vòng lặp đầu tiên, 32 lane của warp lo hàng 5 đọc `W[5][0..31]`: 128 byte liền nhau, tức 4 sector, hoàn hảo. Với g1, 32 thread đọc `W[0][0], W[1][0], …, W[31][0]`: 32 địa chỉ cách nhau 16 KB, tức 32 sector cho 128 byte có ích.

**Cách chấm**

So với cuBLAS (`OK`/`FAIL`), in thời gian, GB/s và % peak.

**Bắt tay làm:** **File bài làm:** [labs/exercises/lab3_gemv.cu](labs/exercises/lab3_gemv.cu) · **Chạy:** `.\build.ps1 -Lab lab3 -Run`

**Câu hỏi sau khi chạy:** g2 đạt bao nhiêu % peak? Từ đó ước lượng token/s cho model 1 GB weight. Nếu weight là int8 thì sao? (Đây chính là câu hỏi của bài 3.2.)

### 11.4. Thử thêm

1. Lab 2: thêm xử lý biên cho k3, rồi chạy M = N = K = 2000.
2. Lab 2: đổi `BK5` thành 16 và `TM5 = TN5 = 4`. Số register và tốc độ thay đổi thế nào? (`-Flags "--resource-usage"`)
3. Lab 3: GEMV với batch 4 (`X` 4096×4 → `Y` 8192×4). Một lần đọc `W` dùng cho 4 vector; đo GFLOP/s tăng bao nhiêu? Đây là ý tưởng của batching khi serving.
4. So k5 với `torch.matmul` (bài 2.2 Lab 1): kernel của bạn đứng ở đâu?

---

## 12. Bẫy thường gặp

| Bẫy | Thực tế |
|---|---|
| Tối ưu FLOP cho kernel memory-bound | Không giúp gì; phải giảm byte. Tính AI trước. |
| So với "peak trên giấy" | Peak lý thuyết thường không đạt được; đo peak thật (Lab 1) rồi so. |
| Tin rằng cuBLAS luôn tối ưu | Phụ thuộc phiên bản và GPU; trên GPU cũ có thể còn chỗ để vượt. |
| Tile càng lớn càng tốt | Tile lớn tốn register/shared, giảm occupancy, khó xử lý biên. |
| Đo GEMM với ma trận nhỏ | N nhỏ thì AI thấp và chi phí launch chiếm phần lớn; kết luận sai. |
| Quên rằng decode là GEMV | Tối ưu GEMM không làm sinh token nhanh hơn ở batch 1. |

---

## 13. Tóm tắt

- **Roofline:** `P ≤ min(π, AI·β)`. Ridge point = π/β; trên GTX 1650 khoảng 14 FLOP/byte.
- **Matmul ngây thơ** có AI = 0.25, nên memory-bound. **Coalescing** cho ~14×, **shared memory tiling** cho thêm ~1.3×, **register tiling** cho thêm ~3.5×.
- **2D register tiling** là kỹ thuật cốt lõi của mọi GEMM nhanh, kể cả trên CPU.
- **GEMV** có AI = 0.5, nên luôn memory-bound. Một warp một hàng là đạt ~97% peak.
- **Decode LLM** gần như toàn GEMV: token/s ≈ băng thông / kích thước weight. Muốn nhanh thì giảm byte (quantization) hoặc gom batch.

---

## 14. Câu hỏi ôn tập

1. Viết công thức roofline. Ridge point là gì?
2. Tính AI của `y = a*x + y` (float). Memory-bound hay compute-bound?
3. Vì sao đổi `threadIdx.x` từ hàng sang cột làm matmul nhanh hơn hơn chục lần?
4. Shared memory tiling 32×32 làm AI đối với DRAM tăng bao nhiêu lần? Vì sao?
5. Sau tiling shared memory, nút cổ chai dời về đâu?
6. Register tiling 8×8 giảm tỷ lệ "đọc shared / FMA" xuống bao nhiêu?
7. Vì sao GEMV luôn memory-bound dù ma trận lớn tới đâu?
8. Ước lượng token/s decode của model 3 GB weight trên GPU 200 GB/s.
9. Prefill và decode khác nhau thế nào về AI và cách tối ưu?
10. Vì sao batching nhiều request làm server LLM hiệu quả hơn?

<details>
<summary><strong>Đáp án gợi ý</strong></summary>

1. `P ≤ min(π, AI·β)`. Ridge = π/β: AI tại đó kernel chuyển từ memory-bound sang compute-bound.
2. 2 FLOP / 12 byte ≈ 0.17. Memory-bound.
3. Warp có `threadIdx.x` liên tiếp; nếu chúng ứng với cột liên tiếp thì đọc `B` và ghi `C` coalesced, còn đọc `A` là broadcast. Ngược lại, mỗi thread đọc một hàng khác nhau, stride lớn.
4. Khoảng 32 lần: mỗi phần tử đọc từ DRAM một lần và dùng lại cho 32 phần tử C trong tile.
5. Băng thông shared memory và số lệnh load: 2 lần đọc shared cho mỗi FMA.
6. Từ 2 xuống 16/64 = 0.25.
7. Mỗi phần tử weight chỉ dùng cho 1 FMA, nên AI = 0.5 cố định, không phụ thuộc kích thước.
8. ≤ 200 × 0.85 / 3 ≈ 57 token/s.
9. Prefill là GEMM, AI cao, compute-bound: dùng tensor core, tile tốt. Decode là GEMV, AI thấp, memory-bound: giảm byte (quantization), fuse kernel, giảm overhead (CUDA graph).
10. B request decode cùng lúc thì mỗi lần đọc weight phục vụ B token, nên AI tăng B lần và tiến về compute-bound.

</details>

---

## 15. Thuật ngữ

| Thuật ngữ | Giải thích |
|---|---|
| **Arithmetic intensity (AI)** | Số FLOP trên mỗi byte truy cập bộ nhớ. |
| **Roofline** | Mô hình `min(peak compute, AI × bandwidth)`. |
| **Ridge point** | AI mà tại đó hai trần gặp nhau. |
| **GEMM / GEMV** | Nhân ma trận–ma trận / ma trận–vector. |
| **Tiling** | Chia bài toán thành khối vừa với một tầng bộ nhớ nhanh để dùng lại dữ liệu. |
| **Register tiling** | Mỗi thread giữ một khối kết quả trong register. |
| **ILP** | Instruction-level parallelism: nhiều lệnh độc lập trong một thread. |
| **Prefill / decode** | Giai đoạn xử lý prompt / sinh từng token. |
| **TTFT / TPOT** | Thời gian tới token đầu / thời gian mỗi token sau đó. |

---

## 16. Tài liệu tham khảo

1. S. Williams, A. Waterman, D. Patterson, *Roofline: An Insightful Visual Performance Model*, CACM 2009.
2. Simon Boehm, *How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance* — https://siboehm.com/articles/22/CUDA-MMM
3. NVIDIA, *CUTLASS: Efficient GEMM in CUDA* — https://github.com/NVIDIA/cutlass/blob/main/media/docs/efficient_gemm.md
4. NVIDIA, *CUDA C++ Best Practices Guide* — https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/
5. Horace He, *Making Deep Learning Go Brrrr From First Principles* — https://horace.io/brrr_intro.html
6. GPU MODE lectures — https://github.com/gpu-mode/lectures
