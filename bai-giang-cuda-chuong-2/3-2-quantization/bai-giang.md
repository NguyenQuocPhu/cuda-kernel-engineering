# Bài giảng 3.2 — Quantization kernel: vì sao model nén lại có thể chạy chậm hơn

| | |
|---|---|
| **Nguồn** | Biên soạn mới cho lộ trình; dựa trên định dạng Q8_0/Q4_0 của ggml (llama.cpp), Jacob et al. 2018 (integer inference), NVIDIA `__dp4a` |
| **URL gốc** | https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-quants.c |
| **Thời lượng gợi ý** | 90 phút lý thuyết + 4 giờ lab |
| **Đối tượng** | Đã làm bài 2.8 (GEMV, roofline) và 3.1 (AVX2) |
| **Lab** | `labs/`: quantize Q8/Q4, GEMV quantized trên CPU (có "bẫy fallback"), GEMV quantized trên GPU với `__dp4a` |
| **Biên soạn** | 27/11/2026 |

---

## 1. Mục tiêu học tập

### 1.1. Mục tiêu

Sau bài này, người học có thể:

1. Giải thích **block quantization** (scale theo khối), và vì sao nó chịu được outlier tốt hơn scale theo hàng.
2. Tự cài đặt quantize/dequantize **Q8** và **Q4** theo kiểu ggml.
3. Viết GEMV **giải nén trong thanh ghi** trên CPU (AVX2) và GPU (`__dp4a`).
4. Giải thích bằng số đo vì sao **chạy định dạng quantize không có kernel phù hợp** lại chậm hơn cả model gốc.
5. Chọn định dạng và runtime phù hợp cho CPU hoặc GPU của mình.

### 1.2. Kế hoạch giảng dạy gợi ý (90 phút)

| Thời gian | Nội dung | Hình thức |
|---|---|---|
| 0–20' | Quantize là gì, scale, block, outlier | Giảng + Lab 1 |
| 20–45' | Ba cách nhân với weight đã nén | Phân tích |
| 45–70' | Int8 dot product: `maddubs`, `__dp4a` | Code |
| 70–90' | Định dạng thật: GGUF, GPTQ, AWQ; chọn runtime | Thảo luận |

---

## 2. Quantize là gì?

### 2.1. Ý tưởng

Thay mỗi số thực `x` bằng một số nguyên nhỏ `q` và một hệ số chung `d`:

```text
x ≈ d · q          q ∈ [-127, 127] (8 bit)   hoặc   q ∈ [-8, 7] (4 bit)
```

- `d` (scale) được chọn sao cho phần tử lớn nhất vừa khít dải của `q`.
- Weight của model không cần chính xác tuyệt đối: sai số vài phần trăm thường chỉ làm chất lượng giảm nhẹ.

### 2.2. Vì sao chia khối?

Weight thật có **outlier**: vài phần tử lớn gấp hàng chục lần phần còn lại. Nếu cả hàng 4096 phần tử dùng chung một scale, outlier kéo `d` lên, và các giá trị bình thường đều bị làm tròn về 0.

Chia hàng thành **khối 32 phần tử**, mỗi khối một scale: outlier chỉ làm hỏng khối của nó.

| Cách | Sai số Q4 (Lab 1) |
|---|---|
| 1 scale / hàng 4096 | ~52% |
| 1 scale / khối 32 | ~10% |

Cái giá: mỗi khối tốn thêm byte cho scale. Q8 với scale float tốn 36 byte cho 32 phần tử (9 bit/phần tử); ggml lưu scale ở fp16 nên Q8_0 là 8.5 bit, Q4_0 là 4.5 bit.

### 2.3. Bố cục Q4 của ggml

Một khối Q4 gồm scale `d` và 16 byte `qs`. Byte `qs[j]` chứa `q[j]` ở 4 bit thấp và `q[j+16]` ở 4 bit cao. Cách xếp này giúp tách nibble bằng **một phép AND và một phép dịch** cho cả 16 byte cùng lúc, và cho ra 32 giá trị đúng thứ tự (§4.3).

---

## 3. Ba cách nhân với weight đã nén

Tình huống: lớp `Linear` khi decode là GEMV `y = W x`, và `W` đang ở Q4.

### 3.1. Cách 1 — Fallback: giải nén toàn bộ rồi nhân fp32

```text
Q4 (21 MB) ──giải nén──► fp32 tạm (134 MB) ──GEMV fp32──► y
```

Số byte đi qua RAM: đọc 21 MB + **ghi 134 MB + đọc lại 134 MB**. Nhiều gấp đôi so với chạy fp32 thẳng. Đây là điều xảy ra khi bạn chạy định dạng sinh ra cho GPU (GPTQ, AWQ, bitsandbytes) trên CPU: không có kernel CPU cho định dạng đó, nên runtime đi đường dự phòng.

**Lab 2 đo được:** chậm hơn fp32 **~4.5×** dù weight nhỏ hơn 6 lần.

### 3.2. Cách 2 — Giải nén trong thanh ghi (weight-only quantization)

Đọc khối Q8/Q4 nén từ RAM vào thanh ghi, đổi sang float **ngay trong thanh ghi**, rồi FMA với `x` fp32. Chỉ đọc đúng số byte đã nén.

```cpp
__m128i q = _mm_loadl_epi64((const __m128i*)(w[b].qs + j));     // 8 byte int8
__m256  f = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q));         // -> 8 float
s = _mm256_fmadd_ps(f, _mm256_loadu_ps(x + b * 32 + j), s);
...
acc = _mm256_fmadd_ps(_mm256_set1_ps(w[b].d), s, acc);           // nhân scale 1 lần / khối
```

### 3.3. Cách 3 — Quantize luôn activation, nhân số nguyên

Quantize `x` sang Q8 **một lần cho cả lớp** (rẻ, vì `x` chỉ có K phần tử). Sau đó nhân int8 × int8, cộng dồn int32, và chỉ nhân scale `d_w · d_x` một lần mỗi khối. Đây là cách llama.cpp làm trên CPU, và là cách hầu hết engine int8 làm trên GPU.

Lợi ích: lệnh số nguyên xử lý **32 cặp/lệnh** (AVX2) thay vì 8, và không cần đổi sang float từng phần tử.

---

## 4. Int8 dot product trên phần cứng

### 4.1. AVX2: `maddubs` và mẹo dấu

AVX2 không có lệnh nhân int8 × int8. Nó chỉ có `_mm256_maddubs_epi16(u8, s8)`: nhân **không dấu × có dấu** từng cặp, rồi cộng hai tích liền kề thành int16. Mẹo của ggml:

```text
a · b = |a| · (b · sign(a))
```

```cpp
__m256i ax  = _mm256_sign_epi8(a, a);                        // |a|, coi như u8
__m256i sb  = _mm256_sign_epi8(b, a);                        // b mang dấu của a
__m256i p16 = _mm256_maddubs_epi16(ax, sb);                  // 16 tổng cặp (int16)
__m256i p32 = _mm256_madd_epi16(p16, _mm256_set1_epi16(1));  // 8 tổng (int32)
```

Vì `|q| ≤ 127`, tổng hai tích tối đa 2·127² = 32258, vừa int16 và không bị bão hòa. Đó là lý do Q8 dùng dải [-127, 127] chứ không dùng -128.

> **Ghi chú:** CPU có **AVX-VNNI / AVX512-VNNI** (Intel từ Ice Lake/Alder Lake, AMD từ Zen 4) làm được cả chuỗi trên bằng một lệnh `vpdpbusd`. Ryzen 5500U (Zen 2) không có, nên dùng cách trên.

### 4.2. GPU: `__dp4a`

Từ CC 6.1, GPU có lệnh

```cpp
int __dp4a(int a, int b, int c);   // c + a.byte0*b.byte0 + ... + a.byte3*b.byte3
```

Một lệnh làm 4 tích int8 và cộng dồn int32. Một khối 32 phần tử cần đúng 8 lệnh `__dp4a`.

### 4.3. Tách nibble Q4

CPU (16 byte → 32 int8):

```cpp
__m128i raw = _mm_loadu_si128((const __m128i*)qs);
__m128i lo  = _mm_and_si128(raw, _mm_set1_epi8(0x0F));                    // q[0..15]
__m128i hi  = _mm_and_si128(_mm_srli_epi16(raw, 4), _mm_set1_epi8(0x0F)); // q[16..31]
__m256i q   = _mm256_sub_epi8(_mm256_set_m128i(hi, lo), _mm256_set1_epi8(8));
```

GPU (1 int = 4 byte → 8 giá trị):

```cpp
int lo = __vsub4(v & 0x0F0F0F0F, 0x08080808);          // q[4i .. 4i+3]
int hi = __vsub4((v >> 4) & 0x0F0F0F0F, 0x08080808);   // q[16+4i .. 16+4i+3]
```

---

## 5. Kết quả trên máy thật

GEMV 8192×4096, cùng một weight:

| Cách | CPU 5500U (ms) | × so fp32 | GPU 1650 (ms) | × so fp32 |
|---|---:|---:|---:|---:|
| fp32 | 5.9 | 1.0 | 0.72–0.78 | 1.0 |
| Q4 fallback (giải nén toàn bộ) | 26.8 | **0.22** | — | — |
| Q8 giải nén trong thanh ghi | 1.7 | 3.5 | 0.41 | 1.8 |
| Q8 × Q8 (int8 dot) | 1.8 | 3.2 | 0.25–0.29 | 2.5–3.1 |
| Q4 × Q8 | 0.97 | **6.1** | 0.13–0.15 | **4.9–6.1** |

Hai điều rút ra:

1. **Cùng một file weight**, kernel đúng hay sai làm tốc độ chênh nhau **~28×** (0.97 ms so với 26.8 ms trên CPU).
2. Q4 nhanh hơn fp32 cỡ **6×** trên cả hai thiết bị, gần đúng tỷ lệ số byte (134 / 21 ≈ 6.4). Decode memory-bound nên **byte là tất cả**.

---

## 6. Bản đồ định dạng quantize ngoài đời

| Định dạng | Sinh ra cho | Kernel CPU tốt? | Ghi chú |
|---|---|---|---|
| **GGUF (Q4_K_M, Q5_K_M, Q8_0...)** | llama.cpp, CPU + GPU | ✅ AVX2/AVX-512/NEON | Super-block có scale con 6 bit (K-quants); Ollama, LM Studio dùng định dạng này |
| **GPTQ, AWQ** | GPU (CUDA kernel riêng) | ❌ thường fallback | Rất nhanh trên GPU NVIDIA |
| **bitsandbytes NF4/int8** | GPU, tiết kiệm VRAM khi train/finetune | ❌ (CPU backend còn hạn chế) | Ưu tiên vừa VRAM, không ưu tiên tốc độ |
| **OpenVINO int8/int4** | Intel CPU/iGPU/NPU | ✅ | Dùng VNNI/AMX trên CPU Intel |
| **ONNX Runtime int8 (dynamic quant)** | CPU đa nền tảng | ✅ | Hợp cho model encoder (BERT, Whisper encoder) |
| **PyTorch `quantize_dynamic`** | CPU (oneDNN/FBGEMM) | ✅ cho `nn.Linear` | Dễ thử nhất nếu đang dùng PyTorch |

> **Quy tắc nhớ:** chọn định dạng theo **phần cứng sẽ chạy**, không theo độ phổ biến. CPU thì dùng GGUF (hoặc OpenVINO trên Intel). GPU NVIDIA thì dùng AWQ/GPTQ, hoặc GGUF với backend CUDA.

---

## 7. Lab thực chiến

Ba lab trong `labs/`. Lab 1 viết các hàm trong `quant.h`; Lab 2 và 3 dùng lại chúng, nên **làm Lab 1 trước**.

```powershell
cd labs
.\build.ps1 -Lab lab1 -Run                  # bản bài tập
.\build.ps1 -Src solutions -Lab lab1 -Run   # lời giải
```

Hướng dẫn chung và số tham chiếu: [labs/README.md](labs/README.md).

### 7.1. Lab 1 — Quantize Q8 và Q4

**Bối cảnh**

Một model 7B tham số lưu ở fp32 nặng 28 GB; ở fp16 là 14 GB. Laptop của bạn không chứa nổi trong VRAM, và kể cả chứa được thì mỗi token phải đọc hết chừng ấy byte. **Quantization** nén mỗi weight xuống 8 bit hay 4 bit: model 7B ở Q4 chỉ còn khoảng 4 GB. Ít byte hơn thì vừa bộ nhớ hơn, và vì decode bị chặn bởi băng thông (bài 2.8, 3.1), cũng **nhanh hơn**.

Cái giá là sai số. Ý tưởng then chốt để giữ sai số nhỏ là quantize **theo khối**: chia mỗi hàng thành các khối 32 phần tử, mỗi khối có một hệ số scale riêng. Một giá trị ngoại lai (outlier) chỉ làm hỏng khối của nó, không phá cả hàng. Đây chính là định dạng Q8_0 và Q4_0 của llama.cpp, thứ bạn đang dùng mỗi khi tải file `.gguf`.

**Đề bài**

Định dạng (chi tiết ở đầu `quant.h`):

- Mỗi khối `QK = 32` phần tử, có một scale `d` (float). Giá trị gốc ≈ `d · q`, với `q` là số nguyên nhỏ.
- `BlockQ8`: `q ∈ [−127, 127]`, mỗi `q` 1 byte. Tổng 36 byte cho 32 phần tử, tức 9 bit/phần tử.
- `BlockQ4`: `q ∈ [−8, 7]`, mỗi `q` 4 bit, hai `q` chung một byte. Tổng 20 byte cho 32 phần tử, tức 5 bit/phần tử. Bố cục giống ggml: byte `qs[j]` chứa `q[j]` ở 4 bit thấp và `q[j+16]` ở 4 bit cao.

Bạn viết bốn hàm trong `quant.h`:

- **Subtask 1 — `quantize_row_q8(x, y, k)`** (TODO 1a). Với mỗi khối: `d = max|x| / 127`, `q = round(x / d)`. Khối toàn số 0 thì `d = 0` và mọi `q = 0` (không chia cho 0).
- **Subtask 2 — `dequantize_row_q8(x, y, k)`** (TODO 1b). `y = d · q`.
- **Subtask 3 — `quantize_row_q4(x, y, k)`** (TODO 1c). Cách của ggml Q4_0: tìm phần tử có trị tuyệt đối lớn nhất **giữ nguyên dấu** (gọi là `max`), `d = max / −8`, `q = min(15, (int)(x / d + 8.5))` cho ra `q ∈ [0, 15]`, rồi gói hai `q` vào một byte theo bố cục ở trên.
- **Subtask 4 — `dequantize_row_q4(x, y, k)`** (TODO 1d). Tách hai nibble, trừ 8, nhân `d`.

Lab 2 và Lab 3 dùng lại bốn hàm này, nên **làm lab này trước**.

**Dữ liệu vào**

Weight giả lập 1024 hàng × 4096 cột, giống weight thật: phân phối chuẩn `N(0, 0.02)` cộng 0.1% outlier lớn gấp 10 lần.

**Kết quả cần có**

Quantize rồi giải nén cho sai số tương đối (RMSE / RMS) trong ngưỡng của từng định dạng.

**Ví dụ**

Khối Q4 (thu nhỏ còn 4 phần tử): `x = [0.4, −0.8, 0.1, 0.0]`. Phần tử có trị tuyệt đối lớn nhất là `−0.8`, nên `d = −0.8 / −8 = 0.1`. `q = x / d + 8.5` rồi lấy phần nguyên: `[12, 0, 9, 8]`. Giải nén: `(q − 8) · d = [0.4, −0.8, 0.1, 0.0]`. Giá trị lớn nhất rơi đúng vào mức −8, mức có trị tuyệt đối lớn nhất của Q4; đó là lý do chia cho −8 chứ không phải 7.

**Cách chấm**

Chương trình chạy ba thí nghiệm: (A) sai số và bit/phần tử của Q8, Q4; (B) Q4 theo khối so với Q4 một scale cho cả hàng; (C) in một khối trước/sau quantize. Hai dòng Q8 và Q4 ở thí nghiệm A có `OK`/`FAIL` theo ngưỡng: sai số tương đối Q8 dưới 1%, Q4 dưới 20%.

**Bắt tay làm:** **File bài làm:** [labs/exercises/quant.h](labs/exercises/quant.h) · **Chạy:** [labs/exercises/lab1_quantize.cpp](labs/exercises/lab1_quantize.cpp) (`.\build.ps1 -Lab lab1 -Run`)

| | bit/phần tử | Sai số tương đối |
|---|---|---|
| Q8 | | |
| Q4 (khối 32) | | |
| Q4 (1 scale/hàng) | | |

**Câu hỏi sau khi chạy:** Q4 theo hàng tệ hơn theo khối bao nhiêu lần? Vì sao outlier là thủ phạm?

### 7.2. Lab 2 — GEMV quantized trên CPU: cái bẫy và lối ra

**Bối cảnh**

Đây là lab trả lời câu hỏi mở đầu của cả chương: **vì sao model quantize lại chạy chậm trên CPU?**

Nhiều định dạng quantize (GPTQ, AWQ, bitsandbytes) được thiết kế cho GPU. Chạy chúng trên CPU, thư viện thường không có kernel cho định dạng đó, nên rơi vào đường "fallback": giải nén **cả ma trận** về fp32 vào một bộ đệm tạm, rồi mới nhân như thường. Kết quả: vừa tốn thời gian giải nén, vừa phải đọc ghi nhiều byte hơn cả bản fp32 gốc. Model nhỏ đi 6 lần mà lại chạy chậm hơn.

Lối ra là cách llama.cpp làm: **không bao giờ giải nén ra bộ nhớ**. Hoặc giải nén ngay trong thanh ghi rồi nhân luôn, hoặc tốt hơn, quantize cả vector `x` và nhân **số nguyên với số nguyên**.

**Đề bài**

Tính `y = W · x` với `W` kích thước `N × K` (một lớp Linear lúc decode), theo 5 cách:

- `f32` (có sẵn): weight fp32, AVX2 + OpenMP như bài 3.1 Lab 3.
- `q4_trap` (có sẵn): weight Q4, mỗi lần gọi giải nén **toàn bộ** `W` về fp32 vào bộ đệm tạm, rồi chạy GEMV fp32. Đây là đường fallback.

Bạn viết ba hàm, mỗi hàm tính tích vô hướng của **một hàng** `W` với `x`:

- **Subtask 1 — `dot_q8_f32(w, x, nb)`** (TODO 2a). Hàng Q8 nhân với `x` fp32. Với mỗi khối: nạp 8 byte `q` một lần, đổi sang 8 int32 (`_mm256_cvtepi8_epi32`), sang 8 float (`_mm256_cvtepi32_ps`), FMA với 8 float của `x`; cuối khối nhân với `d`. Giải nén chỉ diễn ra **trong thanh ghi**.
- **Subtask 2 — `dot_q8_q8(w, xq, nb)`** (TODO 2b). `x` đã được quantize sang Q8 một lần (trước vòng lặp hàng). Với mỗi khối: nạp 32 byte `q` của `w` và 32 byte của `x`, tính tích vô hướng số nguyên bằng hàm có sẵn `mul_sum_i8` (dùng `_mm256_maddubs_epi16`), nhân với `d_w · d_x`.
- **Subtask 3 — `unpack_q4(qs)`** (TODO 2c). Tách 16 byte Q4 thành 32 số int8 trong `[−8, 7]` trong **một** thanh ghi, đúng thứ tự `q[0..31]`: 4 bit thấp của 16 byte cho `q[0..15]`, 4 bit cao cho `q[16..31]`, rồi trừ 8. Hàm có sẵn `dot_q4_q8` dùng nó rồi làm như subtask 2.

**Dữ liệu vào**

`N = 8192`, `K = 4096` (fp32: 128 MB; Q8: 36 MB; Q4: 20 MB).

**Kết quả cần có**

`y` của mỗi cách khớp kết quả tính bằng `double` với sai số tương đối trong ngưỡng của định dạng đó.

**Ví dụ**

Đếm byte đi qua RAM cho một lần GEMV: `f32` đọc 128 MB. `q4_trap` đọc 20 MB Q4, **ghi** 128 MB fp32 vào bộ đệm, rồi **đọc lại** 128 MB đó: gần 280 MB, chưa kể thời gian giải nén. `q4_q8` chỉ đọc 20 MB.

**Cách chấm**

Mỗi cách được kiểm tra sai số (`OK`/`FAIL`), in thời gian, GB/s và tốc độ so với `f32`.

**Bắt tay làm:** **File bài làm:** [labs/exercises/lab2_cpu_qgemv.cpp](labs/exercises/lab2_cpu_qgemv.cpp) · **Chạy:** `.\build.ps1 -Lab lab2 -Run`

**Dự đoán trước khi chạy:** xếp hạng 5 cách từ nhanh tới chậm. `q4_trap` có chậm hơn `f32` không?

**Câu hỏi sau khi chạy:** vì sao `q4_trap` chậm hơn cả fp32 dù weight nhỏ hơn 6 lần? Liên hệ: đây có phải lý do model của bạn chạy chậm trên CPU?

### 7.3. Lab 3 — GEMV quantized trên GPU với `__dp4a`

**Bối cảnh**

Cùng bài toán Lab 2, giờ trên GPU. Lý thuyết nói: weight Q4 nhỏ hơn fp32 khoảng 6 lần, GEMV bị chặn bởi băng thông, vậy phải nhanh hơn gần 6 lần. Thực tế chỉ đúng khi hai điều kiện cùng thỏa: kernel vẫn đọc bộ nhớ **liền mạch** (coalesced), và phần giải nén không biến thành nút cổ chai mới.

Công cụ chính là lệnh `__dp4a` (có từ compute capability 6.1): nhân 4 cặp số int8 và cộng dồn vào một int32, tất cả trong **một** lệnh. Đây là nền tảng của các kernel int8 trong llama.cpp và TensorRT trên GPU không có Tensor Core int8.

**Đề bài**

`W` kích thước `N × K`, mỗi **warp** lo một hàng (block 256 thread = 8 hàng). `x` đã được quantize sang Q8 sẵn trên host (`xq`), cùng với bản fp32 (`x`).

Có sẵn: `k_f32`, GEMV fp32 warp-per-row như bài 2.8 Lab 3.

Bạn viết ba kernel:

- **Subtask 1 — `k_q8_f32`** (TODO 3a). Weight Q8 nhân `x` fp32, giải nén int8 → float trong register. Cách chia việc: **cả warp cùng làm một khối**: lane `l` lo phần tử thứ `l` của khối (32 lane = 32 phần tử), rồi chuyển sang khối tiếp theo. Đừng chia "mỗi lane một khối": khi đó các lane đọc `x` cách nhau 32 phần tử, không coalesced.
- **Subtask 2 — `k_q8_dp4a`** (TODO 3b). Weight Q8 nhân `xq` Q8. Ở đây **mỗi lane lo trọn một khối** (`b = lane, lane+32, …`): đọc 32 byte `q` của `W` và của `xq` dưới dạng 8 số `int`, gọi 8 lần `__dp4a(a, b, c)` (`= c + Σ` của 4 tích int8 trong `a` và `b`), rồi nhân `d_w · d_x`.
- **Subtask 3 — `k_q4_dp4a`** (TODO 3c). Weight Q4 nhân `xq` Q8. 16 byte `qs` của một khối là 4 số `int`. Với mỗi `int v`, `v & 0x0F0F0F0F` cho 4 nibble thấp, `(v >> 4) & 0x0F0F0F0F` cho 4 nibble cao; trừ 8 ở từng byte bằng `__vsub4(…, 0x08080808)`; rồi `__dp4a` với phần tương ứng của `xq` (nibble thấp ứng với `q[0..15]`, nibble cao ứng với `q[16..31]`).

**Dữ liệu vào**

`N = 8192`, `K = 4096`, như Lab 2.

**Kết quả cần có**

`y` khớp kết quả tham chiếu với sai số trong ngưỡng của định dạng.

**Ví dụ**

`__dp4a(0x01020304, 0x01010101, 10)`: các byte của `a` là 4, 3, 2, 1 và của `b` là 1, 1, 1, 1, nên kết quả `= 10 + 4 + 3 + 2 + 1 = 20`.

**Cách chấm**

Mỗi kernel được kiểm tra sai số (`OK`/`FAIL`), in thời gian, GB/s và tốc độ so với `k_f32`.

**Bắt tay làm:** **File bài làm:** [labs/exercises/lab3_gpu_qgemv.cu](labs/exercises/lab3_gpu_qgemv.cu) · **Chạy:** `.\build.ps1 -Lab lab3 -Run`

**Dự đoán trước khi chạy:** Q4 nhanh hơn fp32 tối đa bao nhiêu lần trên GPU? Có đạt không?

**Câu hỏi sau khi chạy:** kernel nào đạt gần peak bandwidth (vẫn memory-bound)? Kernel nào bắt đầu bị giới hạn bởi phần giải nén?

### 7.4. Thử thêm

1. Lab 1: đổi `QK` thành 16 và 64. Vẽ đồ thị sai số theo số bit/phần tử.
2. Lab 1: viết Q4 **bất đối xứng** (scale + min, như Q4_1): `x ≈ d·q + m`. Sai số giảm bao nhiêu?
3. Lab 2: lưu scale ở fp16 (`_mm_cvtph_ps`, F16C có trên Zen 2), để Q4 còn 4.5 bit. Tốc độ tăng bao nhiêu?
4. Lab 3: thử `k_q8_dp4a` với cách chia "cả warp một khối" như 3a. Nhanh hơn hay chậm hơn? Vì sao?

---

## 8. Bẫy thường gặp

| Bẫy | Thực tế |
|---|---|
| "Quantize thì tự nhanh hơn" | Chỉ khi runtime có kernel cho đúng định dạng và phần cứng đó. Không có thì fallback, có thể chậm hơn gốc. |
| Đánh giá quantize chỉ bằng dung lượng file | Phải đo cả **tốc độ** (token/s) và **chất lượng** (perplexity, bài kiểm tra thực tế). |
| Dùng 1 scale cho cả hàng | Outlier phá hỏng độ chính xác; dùng khối 32–128. |
| Dùng q = -128 với mẹo `sign` | `_mm256_sign_epi8(-128)` tràn; giữ dải [-127, 127]. |
| Quên quantize activation một lần | Quantize `x` trong vòng lặp từng hàng sẽ lặp lại N lần. |
| Mỗi lane một khối trên GPU | Đọc activation không coalesced; kiểm tra mẫu truy cập của *cả hai* toán hạng. |

---

## 9. Tóm tắt

- **Block quantization:** `x ≈ d·q`, mỗi khối 32 phần tử một scale. Q8 sai số ~0.6%, Q4 ~10% trên weight có outlier.
- Decode memory-bound, nên **ít byte hơn = nhanh hơn**, nhưng chỉ khi kernel **đọc đúng số byte đã nén**.
- **Fallback** (giải nén toàn bộ rồi nhân fp32) làm số byte *tăng* thay vì giảm: chậm hơn cả fp32.
- **Int8 dot:** AVX2 dùng `maddubs` + mẹo dấu; GPU dùng `__dp4a`.
- Chọn định dạng theo phần cứng: CPU dùng GGUF/OpenVINO; GPU NVIDIA dùng AWQ/GPTQ hoặc GGUF-CUDA.

---

## 10. Câu hỏi ôn tập

1. Viết công thức quantize Q8 cho một khối.
2. Vì sao Q4 của ggml chia `max` cho -8 chứ không phải 7?
3. Vì sao chia khối giúp chịu outlier?
4. Đếm số byte đi qua RAM của cách fallback với W 134 MB fp32 / 21 MB Q4.
5. Vì sao quantize activation chỉ tốn rất ít?
6. Mẹo `|a| · (b · sign(a))` giải quyết vấn đề gì của AVX2?
7. `__dp4a` làm gì? Một khối 32 phần tử cần bao nhiêu lệnh?
8. Bạn có model GPTQ và chỉ có CPU. Nên làm gì?

<details>
<summary><strong>Đáp án gợi ý</strong></summary>

1. `amax = max|x|`, `d = amax/127`, `q = round(x/d)`; lưu `d` và 32 giá trị `q`.
2. Dải 4 bit có dấu là [-8, 7]; mức -8 có trị tuyệt đối lớn nhất. Chia cho -8 (giữ dấu phần tử lớn nhất) để phần tử đó rơi đúng vào -8, tận dụng hết dải.
3. Mỗi khối có scale riêng, nên outlier chỉ làm thô các giá trị trong khối của nó.
4. Đọc 21 MB Q4 + ghi 134 MB fp32 + đọc lại 134 MB (cộng write-allocate) ≈ 290–420 MB, so với 134 MB của fp32 thẳng.
5. `x` chỉ có K phần tử (vài KB), quantize một lần rồi dùng cho cả N hàng.
6. AVX2 chỉ có nhân u8 × s8 (`maddubs`). Chuyển dấu của `a` sang `b` để `|a|` không dấu mà tích vẫn đúng.
7. 4 tích int8 cộng dồn vào int32 trong một lệnh. 8 lệnh cho 32 phần tử.
8. Chuyển sang GGUF (llama.cpp có script convert từ HF safetensors; nhiều model đã có sẵn bản GGUF), chọn Q4_K_M hoặc Q5_K_M, chạy bằng llama.cpp/Ollama. Hoặc dùng OpenVINO nếu là CPU Intel.

</details>

---

## 11. Thuật ngữ

| Thuật ngữ | Giải thích |
|---|---|
| **Quantization** | Biểu diễn số thực bằng số nguyên ít bit + scale. |
| **Scale (d)** | Hệ số nhân để khôi phục giá trị: `x ≈ d·q`. |
| **Block quantization** | Mỗi khối phần tử dùng chung một scale. |
| **Outlier** | Giá trị lớn bất thường so với phần còn lại. |
| **Weight-only quantization** | Chỉ nén weight, activation giữ fp16/fp32. |
| **W8A8 / W4A8** | Weight 8 bit + activation 8 bit / weight 4 bit + activation 8 bit. |
| **Fallback** | Đường chạy dự phòng khi không có kernel tối ưu (thường: giải nén ra fp32). |
| **`maddubs` / `__dp4a`** | Lệnh int8 dot product của AVX2 / CUDA. |
| **GGUF, K-quants** | Định dạng file và họ kiểu quantize của llama.cpp. |

---

## 12. Tài liệu tham khảo

1. llama.cpp — `ggml-quants.c`, `ggml-cpu/arch/x86/quants.c` — https://github.com/ggml-org/llama.cpp
2. B. Jacob et al., *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference*, CVPR 2018.
3. NVIDIA, *CUDA Math API — `__dp4a`, SIMD intrinsics (`__vsub4`)* — https://docs.nvidia.com/cuda/cuda-math-api/
4. Intel, *Intrinsics Guide — `_mm256_maddubs_epi16`* — https://www.intel.com/content/www/us/en/docs/intrinsics-guide/
5. Lin et al., *AWQ: Activation-aware Weight Quantization*, MLSys 2024; Frantar et al., *GPTQ*, ICLR 2023.
6. Hugging Face, *Overview of quantization methods* — https://huggingface.co/docs/transformers/quantization/overview
