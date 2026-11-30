# Project cuối khóa — mini-LLM: inference engine tự viết, chạy trên GPU và CPU

Bạn sẽ tự viết một **engine chạy LLM** bằng C++/CUDA, từ kernel tới vòng sinh token. Engine có:

- 5 backend: `ref` (CPU vô hướng, dùng làm chuẩn đối chiếu), `cpu` (AVX2 + OpenMP), `cpu-q8` (int8), `gpu` (fp32), `gpu-q8` (int8 + `__dp4a`), cộng tùy chọn **CUDA graph**.
- Đọc model kiến trúc **Llama** (RMSNorm, RoPE, grouped-query attention, SwiGLU, KV cache) ở định dạng `.bin` của llama2.c.
- Bốn chế độ: `test` (kiểm từng kernel), `check` (so cả model với ref), `bench` (token/s, GB/s), `generate` (sinh văn bản).

Mọi kiến thức trong khóa đều được dùng ở đây:

| Mốc | File | Bạn viết | Dùng kiến thức |
|---|---|---|---|
| M1 | — | đọc `model.h`, `cpu_backend.h` (`forward`) | kiến trúc Llama |
| M2 | `cpu_backend.h` | `matvec_fast` (AVX2 + OpenMP) | 3.1 Lab 3 |
| M3 | `cpu_backend.h` | `matvec_q8` (int8 dot) | 3.2 Lab 2 |
| M4 | `gpu_backend.cuh` | `k_rmsnorm` | 2.3 Lab 7, 2.2 Lab 2 |
| M5 | `gpu_backend.cuh` | `k_matvec_f32` (warp per row) | 2.8 Lab 3 |
| M6 | `gpu_backend.cuh` | `k_quantize_q8`, `k_matvec_q8` (`__dp4a`) | 3.2 Lab 3 |
| M7 | `gpu_backend.cuh` | `k_rope` | — |
| M8 | `gpu_backend.cuh` | `k_attention` (softmax trong block) | 2.3 Lab 3, 7 |
| M9 | `gpu_backend.cuh` | `k_swiglu`, `k_add` | 2.1 |
| M10 | (cho sẵn, đọc hiểu) | CUDA graph cho bước decode | 2.5 Lab 3 |
| M11 | (mở rộng) | xem cuối file | 2.8, 3.2 |

## 1. Build và chạy

> **Mẹo:** có thể làm cả project trong trình duyệt. Chạy `node tools/serve.js` ở thư mục chương, mở `http://127.0.0.1:4173/runner/?lecture=project-minillm`, chọn file (`gpu_backend.cuh`...) và mục chạy ("Build + test từng kernel"), rồi bấm Ctrl+Enter.

```powershell
cd project-minillm
.\build.ps1                       # build bản bạn làm  -> bin\exercises\minillm.exe
.\build.ps1 -Src solutions        # build lời giải     -> bin\solutions\minillm.exe
```

### Bước 1 — kiểm tra từng kernel (chạy đầu tiên, chạy sau mỗi mốc)

```powershell
.\bin\exercises\minillm.exe test
```

```text
[CPU]
  M2 matvec_fast (AVX2+OMP)    rel err  1.10e-06   OK
  M3 matvec_q8 (int8 dot)      rel err  7.43e-03   OK
[GPU]
  M4 k_rmsnorm                 rel err  1.55e-07   OK
  ...
Tat ca kernel deu dung. (0 FAIL)
```

Lúc mới bắt đầu, cả 10 dòng đều `FAIL`. Làm từng mốc cho tới khi hết.

### Bước 2 — kiểm tra cả model so với `ref`

Không cần tải gì: `random:tiny|small|medium` tạo weight ngẫu nhiên với đúng kiến trúc.

```powershell
.\bin\exercises\minillm.exe random:tiny --backend gpu    --mode check
.\bin\exercises\minillm.exe random:tiny --backend gpu-q8 --mode check
```

- fp32 phải khớp `ref` tới ~1e-6 và trùng top-1 16/16.
- Q8 được phép lệch ~4% và trùng top-1 ≥ 12/16.

### Bước 3 — đo tốc độ

```powershell
.\bin\exercises\minillm.exe random:medium --backend gpu-q8 --mode bench -n 64
.\bin\exercises\minillm.exe random:medium --backend gpu-q8 --mode bench -n 64 --graph 1
```

### Bước 4 — sinh văn bản thật

Cần model và tokenizer. Script dưới đây tải **stories15M** (~58 MB, kiến trúc Llama, huấn luyện trên TinyStories, nên chỉ viết truyện thiếu nhi tiếng Anh) và `tokenizer.bin` từ repo llama2.c của Andrej Karpathy:

```powershell
.\get_model.ps1                   # hoặc -Size 42M / 110M
.\bin\solutions\minillm.exe models\stories15M.bin -z models\tokenizer.bin --backend gpu -p "Once upon a time" -n 200
```

## 2. Kết quả tham chiếu (GTX 1650 4 GB, Ryzen 5 5500U)

<details>
<summary>Chỉ mở sau khi đã có số của riêng bạn</summary>

**Model thật stories15M** (decode 200 token, token/s). `check`: cả 4 backend trùng top-1 16/16 với `ref`; fp32 lệch 2e-6, Q8 lệch 2.7%.

| ref | cpu | cpu-q8 | gpu | gpu + graph | gpu-q8 | gpu-q8 + graph |
|---:|---:|---:|---:|---:|---:|---:|
| 88 | 333 | 661 | 778 | 1406 | 653 | **1711** |

Mẫu (`--backend gpu -t 0`, prompt "Once upon a time"):

```text
Once upon a time, there was a little girl named Lily. She loved to play outside in the sunshine.
One day, she saw a big, red ball in the sky. It was the sun! She thought it was so pretty. ...
```

Decode, weight ngẫu nhiên, 64 token (token/s):

| preset | tham số | cpu | cpu-q8 | gpu | gpu + graph | gpu-q8 | gpu-q8 + graph |
|---|---:|---:|---:|---:|---:|---:|---:|
| tiny (dim 288, 6 lớp) | ~15M | 288 | 643 | 820 | 1347 | 528 | 1414 |
| small (dim 768, 12 lớp) | ~110M | 45 | 118 | 283 | 326 | 314 | **681** |
| medium (dim 1536, 12 lớp, GQA) | ~350M | 15 | 44 | 115 | 118 | 241 | **287** |

Đọc bảng bằng roofline (bài 2.8):

- **gpu, medium:** 1405 MB weight / 8.5 ms = 166 GB/s, tức ~95% peak. Đã chạm trần bandwidth, nên graph gần như không giúp.
- **gpu-q8, medium:** weight giảm 3.6× (395 MB), tốc độ tăng 2.1–2.4×. Chưa đạt 3.6× vì kernel quantize activation và attention chiếm phần còn lại.
- **gpu-q8, small:** không có graph thì chỉ đạt 39 GB/s, vì ~280 lệnh × ~7 µs ≈ 2 ms/token chỉ cho launch (bài 2.5 Lab 3). Có graph thì nhanh hơn **2.2×**.
- **CPU:** cpu-q8 nhanh hơn cpu 2.2–2.9×. Medium Q8 đạt 44 token/s trên laptop không cần GPU, đúng như ước lượng của bài 3.1 Lab 3.

</details>

## 3. Kiến trúc mã

```text
solutions/
├── model.h          Config, đọc checkpoint, weight ngẫu nhiên, tokenizer BPE, sampler (top-p)
├── cpu_backend.h    CpuEngine::forward (dùng chung cho ref/cpu/cpu-q8), matvec_*  [TODO M2, M3]
├── gpu_backend.cuh  các kernel + GpuEngine (enqueue_step, CUDA graph)              [TODO M4–M9]
├── minillm.cu       CLI: test / check / bench / generate
└── common.cuh       CUDA_CHECK, HostTimer... (đồng bộ từ tools/labkit)
```

Một bước decode trên GPU (`GpuEngine::enqueue_step`):

```text
copy {token,pos} -> embed -> [ rmsnorm -> Q,K,V matvec -> rope(Q,K) -> ghi KV cache -> attention
                               -> Wo matvec -> +residual -> rmsnorm -> W1,W3 matvec -> SwiGLU
                               -> W2 matvec -> +residual ] x L -> rmsnorm -> classifier matvec -> copy logits
```

> **Vì sao `pos` nằm trên GPU?** Nếu truyền `pos` làm tham số kernel, chuỗi lệnh mỗi token sẽ khác nhau và không thể ghi lại một lần thành CUDA graph. Đọc `pos` từ một ô nhớ trên GPU thì chuỗi lệnh giống hệt nhau mọi token; mỗi lần chỉ cần cập nhật ô nhớ đó rồi `cudaGraphLaunch`.

## 4. Mốc M11 — mở rộng thành product

Chọn một hoặc nhiều hướng. Mỗi hướng đều có cách đo rõ ràng.

1. **Q4 backend** (bài 3.2): thêm `BlockQ4` và `k_matvec_q4` (tách nibble + `__dp4a`). Kỳ vọng: medium nhanh hơn Q8 thêm ~1.5×.
2. **Prefill bằng GEMM** (bài 2.8): xử lý cả prompt trong một lượt (ma trận token × dim) thay vì từng token. Đo TTFT trước và sau.
3. **Gộp kernel (fusion):** gộp `rmsnorm` vào quantize, gộp Q/K/V thành một matvec, gộp W1/W3 + SwiGLU. Đếm số launch và đo lại.
4. **Attention nhanh hơn cho ngữ cảnh dài:** một warp mỗi key thay vì một thread; hoặc chia `t` cho nhiều block (flash-decoding).
5. **KV cache fp16** (`__half`): giảm một nửa bộ nhớ KV, đo ở `seq_len` lớn.
6. **Đưa ra Python** (bài 2.2 Lab 2): build `minillm` thành DLL với hàm C `minillm_forward(token, pos, float* logits)`, gọi bằng `ctypes`.
7. **Serve qua HTTP:** viết server FastAPI (giống `capstone/serve.py`) gọi DLL ở mục 6, stream token qua SSE; load test bằng `capstone/load_test.py`.

## 5. Bẫy thường gặp

| Bẫy | Triệu chứng |
|---|---|
| Dùng `__sinf`/`__cosf` trong RoPE | `check` lệch dần khi `pos` tăng |
| Quên `__syncthreads` giữa ghi `score[]` và đọc lại | `k_attention` sai ngẫu nhiên |
| Đọc KV head sai trong GQA (`h` thay vì `h / group`) | Đúng với `tiny`/`small` (không GQA), sai với `medium` |
| Quantize activation sai khối | `M6a` FAIL, `gpu-q8` `check` sai top-1 |
| Benchmark lần đầu (chưa warmup, chưa capture graph) | Số token/s thấp bất thường ở vài token đầu |
