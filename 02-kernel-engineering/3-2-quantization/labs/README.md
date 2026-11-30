# Lab thực chiến — Bài 3.2 Quantization kernel

| Lab | Bạn viết | Câu hỏi chính |
|---|---|---|
| 1 quantize | 4 hàm trong `quant.h` | Q8/Q4 mất bao nhiêu độ chính xác? Vì sao cần khối? |
| 2 cpu qgemv | `dot_q8_f32`, `dot_q8_q8`, `unpack_q4` | Vì sao fallback chậm hơn fp32? Kernel đúng nhanh hơn bao nhiêu? |
| 3 gpu qgemv | `k_q8_f32`, `k_q8_dp4a`, `k_q4_dp4a` | `__dp4a` + Q4 nhanh hơn fp32 bao nhiêu trên GPU? |

**Làm Lab 1 trước**: Lab 2 và 3 dùng các hàm trong `quant.h` mà bạn viết ở Lab 1.

```powershell
.\build.ps1 -Lab lab1 -Run                  # bản bài tập
.\build.ps1 -Src solutions -Lab lab2 -Run   # lời giải
```

Đề bài nằm trong phần 7 của [bài giảng](../index.html).

## Số tham chiếu (Ryzen 5 5500U + GTX 1650)

<details>
<summary>Chỉ mở sau khi đã có số của riêng bạn</summary>

**Lab 1** (weight N(0, 0.02) + 0.1% outlier ×10):

| | bit/phần tử | sai số |
|---|---:|---:|
| Q8 | 9.0 | 0.63% |
| Q4 (khối 32) | 5.0 | 10.0% |
| Q4 (1 scale/hàng) | 4.0 | 51.8% |

**Lab 2 — CPU, 12 thread** (W 8192×4096):

| cách | weight MB | ms | × fp32 |
|---|---:|---:|---:|
| f32 | 134 | 5.9 | 1.00 |
| q4_trap | 21 | 26.8 | **0.22** |
| q8_f32 | 38 | 1.7 | 3.5 |
| q8_q8 | 38 | 1.8 | 3.2 |
| q4_q8 | 21 | 0.97 | **6.1** |

Cùng một weight Q4: fallback 26.8 ms, kernel đúng 0.97 ms, chênh nhau **~28×**.

**Lab 3 — GPU** (dao động ±15% giữa các lần chạy vì clock laptop):

| kernel | ms | × fp32 | GB/s (nén) |
|---|---:|---:|---:|
| f32 | 0.72–0.78 | 1.0 | 171–185 |
| q8_f32 (cả warp một khối) | 0.41 | 1.8 | 92 |
| q8_f32 (mỗi lane một khối, bẫy) | 3.6 | 0.22 | 10 |
| q8_dp4a | 0.25–0.29 | 2.5–3.1 | 130–150 |
| q4_dp4a | 0.13–0.15 | 4.9–6.1 | 140–160 |

</details>
