# Lab thực chiến — Bài 2.8 Nhân ma trận và Roofline

| Lab | Bạn viết | Câu hỏi chính |
|---|---|---|
| 1 roofline | `arithmetic_intensity`, `roofline_ceiling` | Ridge point của máy bạn là bao nhiêu? |
| 2 sgemm | k2 coalesced, k3 smem, k4 1D tiling, k5 2D tiling | Mỗi bậc nhanh thêm bao nhiêu, vì sao? |
| 3 gemv | warp per row, float4 | Decode đạt được bao nhiêu % peak bandwidth? |

```powershell
.\build.ps1 -Lab lab2 -Run                  # bản bài tập
.\build.ps1 -Src solutions -Lab lab2 -Run   # lời giải
```

Lab 2 và 3 link cuBLAS: dòng `// nvcc-flags: -lcublas` ở đầu file được build.ps1 tự đọc.

Đề bài nằm trong phần 11 của [bài giảng](../index.html).

## Số tham chiếu (GTX 1650 4 GB, CUDA 13.1)

<details>
<summary>Chỉ mở sau khi đã có số của riêng bạn</summary>

**Lab 1:** peak FMA đo được 2452 GFLOP/s, copy 175.6 GB/s, nên ridge ≈ **14 FLOP/byte**.
- saxpy (AI 0.17): trần 29 GFLOP/s, đo được 30.
- poly64 (AI 16): trần 2452, đo được 1811.

**Lab 2** (2048³):

| kernel | ms | GFLOP/s | % cuBLAS 13.1 |
|---|---:|---:|---:|
| k1_naive | 710.6 | 24 | 2% |
| k2_coalesced | 51.9 | 331 | 23% |
| k3_smem | 40.2 | 427 | 30% |
| k4_1d_tiling | 18.6 | 923 | 65% |
| k5_2d_tiling | 11.5 | 1500 | 105% |
| cuBLAS (CUDA 13.1) | 12.1 | 1423 | 100% |

`torch.matmul` (PyTorch 2.6 cu124) đạt ~2350 GFLOP/s cho cùng phép: cuBLAS phiên bản đó chọn kernel tốt hơn trên Turing. So với peak FMA, k5 đạt **61%**, vẫn còn chỗ: vectorized load, double buffering, warp tiling.

**Lab 3** (W 8192×4096, 134 MB):

| kernel | GB/s | % peak |
|---|---:|---:|
| g1 thread/row | 34 | 17% |
| g2 warp/row | 186 | 97% |
| g3 warp + float4 | 186 | 97% |
| cuBLAS sgemv | 183 | 95% |

Ở đây g2 đã chạm trần bandwidth, nên `float4` không giúp thêm. Đúng như roofline dự báo: muốn nhanh hơn chỉ có cách giảm byte.

</details>
