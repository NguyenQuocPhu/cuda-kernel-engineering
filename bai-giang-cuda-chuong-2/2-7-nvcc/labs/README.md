# Lab thực chiến — Bài 2.7 NVCC và công cụ biên dịch

| Lab | Bạn làm | Câu hỏi chính |
|---|---|---|
| 1 flags | viết `gelu`, build với 4 bộ cờ | `-use_fast_math`, `-G` đổi tốc độ và sai số thế nào? |
| 2 sepcomp | lệnh build trong `lab2_sepcomp/build.ps1` | Vì sao cần `-dc`? LTO lợi gì? |

Đề bài nằm trong phần 10 của [bài giảng](../index.html).

## Số tham chiếu (GTX 1650, CUDA 13.1)

<details>
<summary>Chỉ mở sau khi đã có số của riêng bạn</summary>

**Lab 1** (GELU, 16M float):

| Cờ | ms | GB/s | max rel err |
|---|---:|---:|---:|
| `-O3` | 0.94 | 142 | 5.1e-05 |
| `-use_fast_math` | 0.90 | 149 | 3.2e-03 |
| `-G` | 2.74 | 49 | 5.1e-05 |

- Kernel memory-bound, nên fast math chỉ nhanh hơn ~4% mà sai số tăng ~60×.
- `-G` chậm **2.9×**.
- `--resource-usage`: `gelu_kernel` dùng 12 register.

**Lab 2:**
- Bước 0 báo `ptxas fatal : Unresolved extern function '_Z4siluf'`.
- Với `-dc` + link thì OK.
- `apply_silu` dùng **37 register** khi không LTO, chỉ **14 register** với `-dlto`, vì `silu` được inline qua biên file.

</details>
