# Bài giảng 3.1 — Kernel trên CPU: SIMD, cache và đa luồng

| | |
|---|---|
| **Nguồn** | Biên soạn mới cho lộ trình; dựa trên Algorithmica *Algorithms for Modern Hardware* (S. Slotin), Intel Intrinsics Guide, U. Drepper *What Every Programmer Should Know About Memory* |
| **URL gốc** | https://en.algorithmica.org/hpc/ |
| **Thời lượng gợi ý** | 120 phút lý thuyết + 4–5 giờ lab |
| **Đối tượng** | Đã làm bài 2.3 và 2.8; biết C++ cơ bản |
| **Lab** | `labs/`: cache/RAM, matmul CPU 5 bậc, GEMV CPU; đã chạy trên Ryzen 5 5500U (MSVC, AVX2, OpenMP) |
| **Biên soạn** | 27/11/2026 |

---

## 1. Mục tiêu học tập

### 1.1. Mục tiêu

Sau bài này, người học có thể:

1. Ánh xạ từng khái niệm GPU đã học sang CPU: warp ↔ thanh ghi SIMD, shared memory ↔ cache, SM ↔ core.
2. Đo và đọc **hệ thống bộ nhớ** của CPU (L1/L2/L3/RAM) bằng chương trình của chính mình.
3. Viết code dùng **AVX2 intrinsics** (`_mm256_fmadd_ps`...), và biết khi nào compiler tự vector hóa được, khi nào không.
4. Áp dụng **loop reordering**, **cache blocking**, **register blocking** và **OpenMP** cho matmul trên CPU.
5. Ước lượng tốc độ **decode LLM trên CPU** từ băng thông RAM, và hiểu vì sao kernel GPU không "chuyển" sang CPU được.

### 1.2. Kế hoạch giảng dạy gợi ý (120 phút)

| Thời gian | Nội dung | Hình thức |
|---|---|---|
| 0–20' | Bảng ánh xạ GPU ↔ CPU | Giảng |
| 20–45' | Hệ thống bộ nhớ, cache line, prefetch | Lab 1 trực tiếp |
| 45–70' | SIMD: AVX2, intrinsics, auto-vectorization | Code |
| 70–100' | Matmul CPU: loop order, blocking, micro-kernel | Phân tích |
| 100–120' | OpenMP, GEMV và decode trên CPU | Thảo luận |

---

## 2. Từ GPU sang CPU: cùng ý tưởng, khác tầng

### 2.1. Vì sao không "chuyển" kernel CUDA sang CPU được?

Kernel CUDA mô tả **một thread** trong hàng nghìn thread, và trông cậy vào phần cứng để lập lịch warp, che latency, gộp truy cập bộ nhớ. CPU không có những thứ đó. Trên CPU, bạn tự mô tả:

- **Vector hóa:** một lệnh xử lý 8 float (AVX2).
- **Thứ tự duyệt:** sao cho dữ liệu nằm trong cache.
- **Chia việc:** cho vài đến vài chục core.

Thứ mang qua được là **thuật toán và tư duy về bộ nhớ**: tiling, tái sử dụng dữ liệu, roofline. Code thì phải viết lại.

### 2.2. Bảng ánh xạ

| GPU (CUDA) | CPU (x86 AVX2) |
|---|---|
| Thread trong warp (32 lane) | Lane trong thanh ghi `ymm` (8 float) |
| Warp | Một lệnh SIMD |
| SM | Core |
| Nhiều warp che latency | Out-of-order execution + **hardware prefetcher** |
| Shared memory (lập trình viên quản lý) | L1/L2 cache (phần cứng quản lý, bạn điều khiển gián tiếp qua thứ tự truy cập) |
| Register tiling | Register blocking trong micro-kernel |
| Coalescing | Truy cập tuần tự, dùng trọn cache line 64 byte |
| `__shfl_down_sync` reduce | Horizontal add trong `ymm` (`hsum256`) |
| Grid/block | `#pragma omp parallel for` |
| VRAM ~176 GB/s (GTX 1650) | RAM DDR4 ~39 GB/s (đo trên 5500U) |

---

## 3. Hệ thống bộ nhớ của CPU

### 3.1. Các tầng (Ryzen 5 5500U, Zen 2)

| Tầng | Dung lượng | Băng thông đọc 1 thread (đo, Lab 1) |
|---|---|---|
| L1d | 32 KB / core | ~156 GB/s |
| L2 | 512 KB / core | ~120 GB/s |
| L3 | 2 × 4 MB (mỗi CCX 4 MB) | ~52–87 GB/s |
| RAM DDR4-3200 | 16 GB | ~21 GB/s (1 thread), ~39 GB/s (3–6 thread) |

### 3.2. Cache line và prefetch

- **Cache line:** CPU luôn đọc theo **khối 64 byte**. Đọc 1 float thì cũng kéo về 16 float. Truy cập tuần tự dùng trọn khối, nên tương đương coalescing.
- **Hardware prefetcher:** phát hiện mẫu truy cập tuần tự hoặc có bước đều, rồi nạp trước dòng kế tiếp. Đây là "latency hiding" của CPU, thay cho việc GPU chuyển warp.
- **Write-allocate:** ghi một byte buộc CPU đọc cả dòng cache về trước. Vì vậy `a = b + s*c` thực chất di chuyển 4 mảng chứ không phải 3, và triad đo được thấp hơn băng thông chỉ đọc.

> **Quy tắc nhớ:** một thread CPU không đủ để bão hòa RAM (Lab 1: 21 so với 39 GB/s). Kernel memory-bound trên CPU vẫn cần đa luồng.

---

## 4. SIMD với AVX2

### 4.1. Thanh ghi và kiểu dữ liệu

- `__m256`: 8 float. `__m256d`: 4 double. `__m256i`: số nguyên 8/16/32/64 bit.
- AVX2 có 16 thanh ghi `ymm`. Zen 2 có 2 cổng FMA 256-bit, nên mỗi chu kỳ làm được tối đa 2 × 8 FMA = 32 FLOP/core.

### 4.2. Intrinsics thường dùng

```cpp
#include <immintrin.h>
__m256 v = _mm256_loadu_ps(p);            // nạp 8 float (không cần căn chỉnh)
__m256 b = _mm256_set1_ps(x);             // broadcast 1 giá trị ra 8 lane
__m256 r = _mm256_fmadd_ps(a, b, c);      // r = a*b + c
_mm256_storeu_ps(q, r);                   // ghi 8 float
```

Tra cứu đầy đủ: Intel Intrinsics Guide.

### 4.3. Che độ trễ: nhiều accumulator

FMA trên Zen 2 có độ trễ 5 chu kỳ và 2 cổng, nên cần **≥ 10 chuỗi FMA độc lập** mới giữ đầy pipeline. Với dot product:

```cpp
__m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
for (int k = 0; k < K; k += 32) {
    a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + k),      _mm256_loadu_ps(x + k),      a0);
    a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w + k + 8),  _mm256_loadu_ps(x + k + 8),  a1);
    a2 = _mm256_fmadd_ps(_mm256_loadu_ps(w + k + 16), _mm256_loadu_ps(x + k + 16), a2);
    a3 = _mm256_fmadd_ps(_mm256_loadu_ps(w + k + 24), _mm256_loadu_ps(x + k + 24), a3);
}
float s = hsum256(a0 + a1 + a2 + a3);   // horizontal sum = "warp_sum" của CPU
```

Đây là ILP, giống 8 chuỗi FMA trong kernel đo peak ở bài 2.8.

### 4.4. Auto-vectorization: được và không được

Compiler tự sinh lệnh SIMD cho vòng lặp đơn giản, **nếu chứng minh được là an toàn**. Ba lý do thường gặp khiến nó bỏ cuộc (MSVC: `/Qvec-report:2`):

| Lý do | Ví dụ | Cách sửa |
|---|---|---|
| Aliasing | `c[j] += a*b[j]` mà không biết `c`, `b` có trùng vùng nhớ | `__restrict` (MSVC: chỉ có tác dụng trên tham số hàm) |
| Reduction float | `s += x[i]*y[i]` | Trình biên dịch giữ thứ tự cộng (`/fp:precise`); dùng intrinsics hoặc `/fp:fast` |
| Cận vòng lặp phức tạp | `j < std::min(jj + BJ, N)` | Tính cận ra biến trước vòng lặp |

Lab 2 cho bạn gặp cả ba lý do này.

---

## 5. Matmul trên CPU: bậc thang song song với bài 2.8

### 5.1. Thứ tự vòng lặp (≈ coalescing)

`ijk` đọc `B[k][j]` theo cột, mỗi bước nhảy cả một hàng, nên mỗi lần là một cache line mới. Đổi sang `ikj`:

```cpp
for i: for k: { float a = A[i][k]; for j: C[i][j] += a * B[k][j]; }
```

Vòng trong cùng chạy tuần tự trên hàng `B[k]` và `C[i]`, nên compiler vector hóa được. Riêng bước này đã nhanh hơn **~60–80×** (Lab 2).

### 5.2. Cache blocking (≈ shared memory tiling)

Chia `i, k, j` thành khối `BI × BK × BJ` sao cho khối `B` (256 × 256 float = 256 KB) nằm gọn trong L2. Mỗi phần tử của khối được dùng lại `BI` lần trước khi bị đẩy khỏi cache.

### 5.3. Micro-kernel và register blocking (≈ register tiling 2D)

Tính khối **4 × 16** của `C` trong **8 thanh ghi** `ymm`. Với mỗi `k`:

- nạp 2 vector `B[k][j..j+15]`,
- broadcast 4 giá trị `A[i..i+3][k]`,
- làm 8 FMA.

Như vậy 6 lần nạp cho 8 FMA (128 FLOP). Đây chính là outer product của k5 ở bài 2.8, thu nhỏ cho vừa 16 thanh ghi.

Thư viện BLAS thật (OpenBLAS, BLIS, MKL) làm thêm **packing**: copy khối A, B sang vùng nhớ liên tục theo đúng thứ tự micro-kernel đọc, và dùng micro-kernel 6×16 hoặc 8×12 viết tay bằng assembly. Nhờ vậy chúng đạt 80–90% peak.

### 5.4. OpenMP (≈ nhiều block trên nhiều SM)

```cpp
#pragma omp parallel for schedule(static)
for (int ii = 0; ii < N; ii += BI) block_row(ii);   // mỗi thread một dải hàng C
```

Các dải hàng ghi vào vùng `C` khác nhau, nên không có race và không cần atomic.

---

## 6. GEMV và decode LLM trên CPU

Như bài 2.8 §8: decode là GEMV, và GEMV memory-bound. Trên CPU:

```text
token/s  ≲  băng thông RAM đo được / kích thước weight
```

| Model | Weight | Ryzen 5500U (~30–39 GB/s) |
|---|---|---|
| 0.5B fp32 | 2 GB | ~15 tok/s |
| 0.5B fp16 | 1 GB | ~30 tok/s |
| 1.5B Q8 | ~1.6 GB | ~19 tok/s |
| 1.5B Q4 | ~0.9 GB | ~34 tok/s |
| 7B Q4 | ~3.9 GB | ~8 tok/s |

Đây là câu trả lời cho câu hỏi ban đầu "**vì sao model quantize chạy chậm trên CPU**":

1. Tốc độ decode do **số byte weight** quyết định. Quantize đúng cách sẽ giảm byte và tăng token/s gần tỉ lệ thuận.
2. Nhưng nếu định dạng quantize **không có kernel CPU** (GPTQ, AWQ, bitsandbytes), runtime phải **giải nén toàn bộ weight về fp32 rồi mới nhân**. Khi đó số byte đi qua RAM còn *lớn hơn* model gốc, nên chậm hơn cả không quantize.
3. Kernel CPU đúng nghĩa (llama.cpp Q4_K, Q8_0) **giải nén ngay trong thanh ghi** khi tính dot product, nên chỉ đọc số byte đã nén. Bài 3.2 sẽ viết đúng kernel đó.

---

## 7. Lab thực chiến

Ba lab trong `labs/`, viết bằng C++ (file `.cpp`). `build.ps1` tự gọi `cl.exe` với `/O2 /arch:AVX2 /openmp`, và tự nạp môi trường Visual Studio nếu cần.

```powershell
cd labs
.\build.ps1 -Lab lab1 -Run                  # bản bài tập
.\build.ps1 -Src solutions -Lab lab1 -Run   # lời giải
```

Hướng dẫn chung và số tham chiếu: [labs/README.md](labs/README.md).

### 7.1. Lab 1 — Thấy tận mắt L1, L2, L3 và RAM

**Bối cảnh**

CPU cũng có "shared memory" và "global memory" như GPU, chỉ là tên khác: các tầng **cache** L1, L2, L3 nhỏ mà nhanh nằm ngay trên chip, và **RAM** lớn mà chậm nằm ngoài. Dữ liệu vừa trong tầng nào thì được đọc với tốc độ của tầng đó; vượt qua là tụt xuống tầng dưới.

Khi chạy LLM trên CPU, weight lớn hơn cache hàng trăm lần, nên mỗi token đều phải kéo toàn bộ weight từ RAM. Con số quyết định tốc độ sinh token vì vậy là **băng thông RAM**, và đặc biệt là băng thông khi dùng **nhiều core** cùng lúc, vì một core không đủ sức kéo hết. Lab này đo đúng con số đó trên laptop của bạn.

**Đề bài**

Chương trình có ba phần:

- **Phần A** (có sẵn): đọc lặp đi lặp lại một mảng có kích thước từ 16 KB tới 256 MB (bằng AVX2, 4 accumulator), in GB/s theo kích thước. Các "bậc thang" trên đồ thị chính là ranh giới các tầng cache.
- **Phần B — `triad(a, b, c, s, n, threads)`** (TODO 1a, bạn viết). Tính `a[i] = b[i] + s · c[i]` với `i = 0..n−1` (bài toán STREAM triad, thước đo băng thông RAM chuẩn), song song bằng OpenMP với **đúng** `threads` thread. Chương trình gọi hàm với 1, 2, 3, … thread và in GB/s mỗi lần.
- **Phần C** (có sẵn): chỉ đọc, nhiều thread. Đây chính là mẫu truy cập của GEMV khi decode.

**Dữ liệu vào**

Phần B: ba mảng, mỗi mảng `32 · 2^20` float (128 MB), lớn hơn L3 rất nhiều.

**Kết quả cần có**

`a` đúng bằng `b + s · c` ở mọi vị trí; GB/s tăng khi thêm thread rồi bão hòa.

**Ràng buộc**

MSVC chỉ hỗ trợ OpenMP 2.0: biến lặp của `#pragma omp parallel for` phải là kiểu **có dấu** (dùng `long long`, không dùng `size_t`). Dùng `num_threads(threads)` để ép đúng số thread.

**Ví dụ**

Với `n = 4` và 2 thread, `schedule(static)` chia: thread 0 tính `i = 0, 1`; thread 1 tính `i = 2, 3`. Triad đọc 2 mảng, ghi 1 mảng, nên mỗi phần tử là 12 byte lưu thông qua RAM.

**Cách chấm**

Chương trình kiểm tra kết quả triad (`OK`/`FAIL`) và in GB/s theo số thread.

**Bắt tay làm:** **File bài làm:** [labs/exercises/lab1_memory.cpp](labs/exercises/lab1_memory.cpp) · **Chạy:** `.\build.ps1 -Lab lab1 -Run`

**Dự đoán trước khi chạy:** tra dung lượng cache trong Task Manager → Performance → CPU. Đoán vị trí các bậc ở phần A, và cần bao nhiêu thread để bão hòa RAM ở phần B.

**Câu hỏi sau khi chạy:** 1 thread đạt bao nhiêu % băng thông tối đa? Dùng 12 thread (có SMT) có hơn 6 thread không? Vì sao?

### 7.2. Lab 2 — Matmul CPU: 5 bậc

**Bối cảnh**

Ở bài 2.8 bạn đã leo bậc thang tối ưu matmul trên GPU. Tin vui: CPU có **đúng những bậc đó**, chỉ đổi tên.

| GPU (bài 2.8) | CPU (lab này) |
|---|---|
| coalescing: thread liền nhau đọc ô liền nhau | đọc liền mạch theo cache line (64 byte) |
| shared memory tiling | cache blocking: chia khối vừa L1/L2 |
| register tiling 2D | micro-kernel SIMD: giữ một khối C trong thanh ghi ymm |
| nhiều block trên nhiều SM | nhiều thread OpenMP trên nhiều core |

Đây chính là cách các thư viện BLAS, oneDNN và llama.cpp làm matmul trên CPU. Bạn sẽ thấy vòng `for` ba lớp ngây thơ chậm hơn bản tối ưu hàng trăm lần, dù cùng số phép tính.

**Đề bài**

Tính `C = A · B`, ba ma trận vuông `N × N`, float32, row-major. Chương trình đo trước **peak FMA** của 1 thread và của cả CPU để bạn biết trần.

Có sẵn:

- `m0_ijk`: ba vòng `i → j → k`. Vòng trong cùng đọc `B[k][j]` với `k` thay đổi, tức nhảy `N` phần tử mỗi bước, mỗi lần một cache line mới.

Bạn viết:

- **Subtask 1 — `m1_ikj`** (TODO 2a). Đổi thứ tự vòng thành `i → k → j`. Vòng trong cùng thành `C[i][j] += A[i][k] · B[k][j]` với `j` chạy: đọc `B` và ghi `C` liền mạch, compiler tự vector hóa được. Nhớ xóa `C` về 0 trước.
- **Subtask 2 — `m2_blocked`** (TODO 2b). Như m1 nhưng duyệt theo khối `BI × BK × BJ` (64 × 256 × 256) để dữ liệu của khối nằm gọn trong cache. Vòng trong cùng gọi hàm có sẵn `row_axpy`. Đọc kỹ hai **BẪY** ghi trong file: đó là hai lý do MSVC không chịu vector hóa.
- **Subtask 3 — `micro_4x16`** (TODO 2c). Micro-kernel AVX2: tính khối 4 hàng × 16 cột của `C` (64 float) giữ trong **8 thanh ghi ymm**. Với mỗi `k`: nạp 16 float của hàng `B[k]` vào 2 thanh ghi, rồi với mỗi hàng `i` trong 4 hàng, phát `A[i][k]` ra cả thanh ghi (`_mm256_broadcast_ss`) và làm 2 lệnh `_mm256_fmadd_ps`.
- **Subtask 4 — `m4_omp`** (TODO 2d). Song song hóa m3 bằng OpenMP: mỗi thread lo một dải hàng.

**Dữ liệu vào**

`N = 1024`, giá trị ngẫu nhiên.

**Kết quả cần có**

`C` của mỗi hàm khớp kết quả tham chiếu với sai số tương đối nhỏ.

**Ví dụ**

Đếm cache line cho `m0` với `N = 1024`: tính một phần tử `C[i][j]` đọc 1024 giá trị `B[0][j], B[1][j], …`, mỗi giá trị nằm trên một cache line khác nhau, tức 1024 cache line (64 KB) để lấy 4 KB có ích. Với `m1`, vòng trong cùng đọc `B[k][0..1023]` liền nhau: 64 cache line cho 4 KB, dùng hết.

**Cách chấm**

Mỗi hàm được so với kết quả tham chiếu (`OK`/`FAIL`), in GFLOP/s và % peak.

**Bắt tay làm:** **File bài làm:** [labs/exercises/lab2_cpu_matmul.cpp](labs/exercises/lab2_cpu_matmul.cpp) · **Chạy:** `.\build.ps1 -Lab lab2 -Run`

| Hàm | Dự đoán GFLOP/s | Đo được | % peak |
|---|---|---|---|
| m0 ijk | | | |
| m1 ikj | | | |
| m2 blocked | | | |
| m3 AVX2 4×16 | | | |
| m4 + OpenMP | | | |

**Câu hỏi sau khi chạy:** so với SGEMM trên GTX 1650 (bài 2.8), CPU chậm hơn bao nhiêu lần? Tỷ lệ đó có gần tỷ lệ peak FLOP của hai thiết bị không?

> **Mẹo:** xem compiler đã vector hóa vòng lặp nào chưa: `.\build.ps1 -Lab lab2 -Flags "/Qvec-report:2" -Out vec`. Dòng `info C5001: loop vectorized` là thành công; `C5002 ... reason 'xxxx'` là thất bại, kèm mã lý do.

### 7.3. Lab 3 — GEMV CPU và ước lượng decode

**Bối cảnh**

Đây là lab trả lời câu hỏi thực tế nhất của bài: **model của tôi chạy trên CPU laptop được bao nhiêu token/s?**

Như bài 2.8 Lab 3 đã chỉ ra, khi sinh từng token, mỗi lớp Linear là phép GEMV `y = W · x`, với AI = 0.5 FLOP/byte. Nó bị chặn hoàn toàn bởi băng thông bộ nhớ, và trên CPU đó là băng thông RAM bạn vừa đo ở Lab 1. Viết GEMV đạt gần băng thông RAM, rồi chia cho kích thước weight, là ra tốc độ tối đa.

**Đề bài**

Cho `W` kích thước `N × K` (float, row-major), `x` dài `K`. Tính `y[r] = Σ_k W[r][k] · x[k]`.

Có sẵn:

- `v0_scalar`: vòng `for` đơn giản, 1 thread.
- `hsum256(v)`: cộng 8 float trong một thanh ghi ymm thành một số.

Bạn viết:

- **Subtask 1 — `dot_avx2(w, x, K)`** (TODO 3a). Tích vô hướng hai mảng dài `K` (chia hết cho 32) bằng AVX2: mỗi lệnh xử lý 8 float, dùng **4 accumulator** độc lập (mỗi vòng lặp xử lý 32 float), cuối cùng cộng 4 accumulator lại và `hsum256`. Hàm `v1_avx2` (1 thread) gọi nó cho từng hàng.
- **Subtask 2 — `v2_omp`** (TODO 3b). Như `v1_avx2` nhưng song song hóa vòng hàng `r` bằng OpenMP.

**Dữ liệu vào**

`N = 8192`, `K = 4096` (W nặng 128 MB, lớn hơn L3 nhiều lần).

**Kết quả cần có**

`y` khớp bản scalar với sai số tương đối nhỏ.

**Ví dụ**

Vì sao cần 4 accumulator: lệnh FMA trên Zen 2 có độ trễ 5 chu kỳ. Với một accumulator, lệnh FMA thứ hai phải chờ lệnh thứ nhất xong mới cộng tiếp được, nên CPU chỉ chạy 1 FMA mỗi 5 chu kỳ. Với 4 accumulator, 4 chuỗi FMA độc lập chạy đan xen nhau.

**Cách chấm**

Mỗi bản được kiểm tra (`OK`/`FAIL`), in GB/s. Sau đó chương trình dùng GB/s của bản nhanh nhất để ước lượng token/s cho các model 0.5B đến 7B ở fp32, fp16, Q8, Q4.

**Bắt tay làm:** **File bài làm:** [labs/exercises/lab3_cpu_gemv.cpp](labs/exercises/lab3_cpu_gemv.cpp) · **Chạy:** `.\build.ps1 -Lab lab3 -Run`

**Dự đoán trước khi chạy:** v1 nhanh hơn v0 bao nhiêu? v2 nhanh hơn v1 bao nhiêu (có được 6× với 6 core không)?

**Câu hỏi sau khi chạy:** v2 đạt bao nhiêu % so với phần C của Lab 1? Vì sao giảm số bit của weight là cách gần như *duy nhất* để decode nhanh hơn trên máy này?

### 7.4. Thử thêm

1. Lab 2: thêm **packing** cho khối B trước micro-kernel (copy sang vùng liên tục theo thứ tự đọc). Tăng được bao nhiêu?
2. Lab 2: đổi micro-kernel sang 6×16 (12 accumulator). Có nhanh hơn 4×16 không? Thanh ghi còn đủ không?
3. Lab 3: thử `-Flags "/fp:fast"` cho bản scalar. Compiler có tự vector hóa được reduction không?
4. Lab 1: chạy khi cắm sạc và khi dùng pin. Băng thông RAM thay đổi thế nào?

---

## 8. Bẫy thường gặp

| Bẫy | Thực tế |
|---|---|
| Nghĩ `-O2` sẽ tự vector hóa mọi thứ | Aliasing, reduction float và cận phức tạp đều chặn vector hóa. Kiểm tra bằng báo cáo của compiler. |
| Dùng 1 thread cho kernel memory-bound | 1 thread chỉ đạt ~half băng thông RAM. |
| Dùng tất cả 12 thread (SMT) | Với kernel memory-bound hoặc FMA-bound, 6 thread vật lý thường bằng hoặc hơn 12. |
| Bỏ qua write-allocate | Ghi cũng tốn băng thông đọc; triad thấp hơn "chỉ đọc". |
| So GFLOP/s với số quảng cáo | Đo peak FMA thật (Lab 2): laptop còn bị giới hạn bởi nhiệt và nguồn. |
| Tin rằng chạy model GPU-format trên CPU sẽ ổn | Không có kernel CPU thì sẽ giải nén ra fp32, chậm hơn cả model gốc. |

---

## 9. Tóm tắt

- Kernel CPU và GPU **cùng tư duy** (roofline, tiling, tái sử dụng dữ liệu) nhưng **khác cách viết**: SIMD tường minh, thứ tự duyệt, OpenMP.
- **Thứ tự vòng lặp** là "coalescing" của CPU; **cache blocking** là "shared memory tiling"; **micro-kernel** là "register tiling".
- **AVX2:** 8 float/lệnh, 16 thanh ghi, cần nhiều accumulator để che độ trễ FMA.
- **Decode trên CPU** bị giới hạn bởi băng thông RAM (~30–39 GB/s trên laptop này): token/s ≈ băng thông / kích thước weight.
- Model quantize chỉ nhanh trên CPU khi runtime có **kernel giải nén trong thanh ghi** (bài 3.2).

---

## 10. Câu hỏi ôn tập

1. Ánh xạ warp, shared memory, SM sang khái niệm tương ứng trên CPU.
2. Vì sao `ijk` chậm hơn `ikj` hàng chục lần?
3. Cache line là gì? Nó liên quan gì tới coalescing?
4. Vì sao dot product cần nhiều accumulator?
5. Ba lý do khiến compiler không tự vector hóa một vòng lặp?
6. Micro-kernel 4×16 dùng bao nhiêu thanh ghi accumulator? Tỷ lệ nạp/FMA là bao nhiêu?
7. Vì sao triad đo được thấp hơn "chỉ đọc"?
8. Ước lượng token/s của model 2 GB trên CPU 35 GB/s.
9. Vì sao model GPTQ/AWQ chạy trên CPU có thể chậm hơn model fp16 gốc?

<details>
<summary><strong>Đáp án gợi ý</strong></summary>

1. Warp ↔ lệnh SIMD (lane ↔ phần tử trong `ymm`); shared memory ↔ L1/L2 cache; SM ↔ core.
2. `ijk` đọc `B` theo cột, mỗi bước một cache line mới, và không vector hóa được. `ikj` đọc tuần tự và vector hóa được.
3. Khối 64 byte mà CPU luôn đọc/ghi cùng nhau. Truy cập tuần tự dùng trọn cache line, giống warp coalesced dùng trọn sector.
4. FMA có độ trễ ~5 chu kỳ; một accumulator thì mỗi FMA phải chờ FMA trước. Nhiều accumulator độc lập giúp lấp đầy pipeline (ILP).
5. Aliasing con trỏ; reduction float (thứ tự cộng); cận vòng lặp hoặc điều khiển phức tạp.
6. 8 thanh ghi (4 hàng × 2 vector). 6 lần nạp/broadcast cho 8 FMA.
7. Write-allocate: ghi `a` cần đọc dòng cache của `a` trước, nên thực tế di chuyển 4 mảng.
8. ≲ 35 × 0.85 / 2 ≈ 15 token/s.
9. Không có kernel CPU cho định dạng đó, nên weight bị giải nén về fp32 rồi mới nhân: số byte đi qua RAM gấp đôi fp16, cộng thêm chi phí giải nén.

</details>

---

## 11. Thuật ngữ

| Thuật ngữ | Giải thích |
|---|---|
| **SIMD** | Single Instruction Multiple Data: một lệnh xử lý nhiều phần tử. |
| **AVX2 / FMA** | Tập lệnh SIMD 256-bit của x86 / phép nhân-cộng gộp `a*b+c`. |
| **Intrinsics** | Hàm C ánh xạ 1-1 sang lệnh SIMD. |
| **Cache line** | Khối 64 byte, đơn vị truyền giữa cache và RAM. |
| **Cache blocking** | Chia vòng lặp để dữ liệu của khối vừa cache. |
| **Micro-kernel** | Đoạn mã trong cùng của GEMM, tính một khối nhỏ C trong thanh ghi. |
| **Packing** | Copy khối ma trận sang vùng nhớ liên tục theo thứ tự micro-kernel đọc. |
| **Write-allocate** | Ghi vào dòng chưa có trong cache thì phải đọc dòng đó về trước. |
| **OpenMP** | Chuẩn `#pragma` để song song hóa vòng lặp trên CPU. |

---

## 12. Tài liệu tham khảo

1. Sergey Slotin, *Algorithms for Modern Hardware* — https://en.algorithmica.org/hpc/
2. Intel, *Intrinsics Guide* — https://www.intel.com/content/www/us/en/docs/intrinsics-guide/
3. Ulrich Drepper, *What Every Programmer Should Know About Memory* — https://people.freebsd.org/~lstewart/articles/cpumemory.pdf
4. F. Van Zee, R. van de Geijn, *BLIS: A Framework for Rapidly Instantiating BLAS Functionality* — https://github.com/flame/blis
5. Microsoft, *Auto-Vectorizer messages (C5001/C5002)* — https://learn.microsoft.com/en-us/cpp/error-messages/tool-errors/vectorizer-and-parallelizer-messages
6. llama.cpp `ggml-cpu` — https://github.com/ggml-org/llama.cpp/tree/master/ggml/src/ggml-cpu
