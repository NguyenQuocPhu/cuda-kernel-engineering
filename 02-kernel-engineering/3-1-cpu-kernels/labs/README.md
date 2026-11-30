# Lab thực chiến — Bài 3.1 Kernel trên CPU

| Lab | Bạn viết | Câu hỏi chính |
|---|---|---|
| 1 memory | STREAM triad bằng OpenMP | Các tầng cache nằm ở đâu? Bao nhiêu thread thì bão hòa RAM? |
| 2 cpu matmul | ikj, blocking, micro-kernel AVX2 4×16, OpenMP | Mỗi bậc nhanh thêm bao nhiêu? |
| 3 cpu gemv | `dot_avx2`, OpenMP | Decode LLM trên CPU này tối đa bao nhiêu token/s? |

```powershell
.\build.ps1 -Lab lab2 -Run                                  # bản bài tập
.\build.ps1 -Src solutions -Lab lab2 -Run                   # lời giải
.\build.ps1 -Lab lab2 -Flags "/Qvec-report:2" -Out vec      # xem compiler có vector hóa không
```

`build.ps1` tự nạp môi trường Visual Studio (`vcvars64.bat`) nếu bạn đang ở PowerShell thường. Trên Linux/WSL: `./build.sh exercises lab2` (dùng g++ `-O3 -mavx2 -mfma -fopenmp`).

Đề bài nằm trong phần 7 của [bài giảng](../index.html).

## Số tham chiếu (Ryzen 5 5500U, 6C/12T, DDR4-3200, MSVC 19.44)

<details>
<summary>Chỉ mở sau khi đã có số của riêng bạn</summary>

**Lab 1 — đọc lặp, 1 thread (GB/s):**

| Kích thước | 16–32 KB | 64–512 KB | 1–2 MB | 4 MB | ≥ 8 MB |
|---|---:|---:|---:|---:|---:|
| GB/s | 156 | ~120 | ~86 | 52 | ~20 |

- Triad: ~16–18 GB/s với mọi số thread (bị chặn bởi ghi + write-allocate).
- Chỉ đọc: 22 GB/s (1 thread), 31 GB/s (2), **38–39 GB/s (3–6 thread)**, rồi giảm còn 29 GB/s (12 thread).

**Lab 2 — matmul 1024³** (peak FMA đo được 128 GFLOP/s/thread, 660–750 cả CPU):

| Hàm | ms | GFLOP/s |
|---|---:|---:|
| m0 ijk | 6600 | 0.3 |
| m1 ikj | 87–109 | 20–25 |
| m2 blocked | 87 | 25 |
| m3 AVX2 4×16 | 46 | 47 |
| m4 + OpenMP | 10–13 | 160–220 |

- Riêng đổi thứ tự vòng lặp đã nhanh hơn **~70×**.
- Bản m2 *chưa* có `__restrict` trên tham số hàm thì chỉ đạt 3.5–6.8 GFLOP/s (chậm hơn cả m1): MSVC báo `reason 1204` và không vector hóa.
- So với GPU: k5 trên GTX 1650 đạt 1500 GFLOP/s, tức **gấp ~7–9 lần** m4.

**Lab 3 — GEMV 134 MB:** scalar 5.2 GB/s, AVX2 1 thread 21 GB/s, AVX2 + OpenMP **30 GB/s**. Ước lượng: 0.5B fp16 ~30 tok/s, 1.5B Q4 ~34 tok/s, 7B Q4 ~8 tok/s.

</details>
