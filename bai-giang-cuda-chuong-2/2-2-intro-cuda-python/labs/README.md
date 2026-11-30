# Lab thực chiến — Bài 2.2 CUDA Python nhập môn

| Lab | Bạn viết | Câu hỏi chính |
|---|---|---|
| 1 torch first | `time_gpu`, `to_gpu`, `to_cpu` | Phép nào đáng đưa lên GPU khi tính cả copy? |
| 2 own kernel | kernel RMSNorm + khai báo `ctypes` | Kernel fused tự viết so với PyTorch thế nào? |

Cần Python có PyTorch bản CUDA. Trên máy soạn bài: `py -3.11` (Python 3.11, torch 2.6.0+cu124).

```powershell
cd exercises
py -3.11 lab1_torch_first.py
cd lab2_own_kernel
nvcc -O3 -arch=native -shared -Xcompiler /utf-8 -o rmsnorm.dll rmsnorm.cu
py -3.11 run.py
```

Đề bài nằm trong phần 8 của [bài giảng](../index.html).

## Số tham chiếu (GTX 1650, Ryzen 5 5500U)

<details>
<summary>Chỉ mở sau khi đã có số của riêng bạn</summary>

**Lab 1:**

| | NumPy CPU | GPU tính | GPU + copy |
|---|---:|---:|---:|
| cộng vector 16M | 21–28 ms | 1.2 ms | 33–36 ms |
| matmul 2048² | 46–49 ms | 6.1 ms (~2.8 TFLOP/s) | 14.5 ms |

`x @ x` (4096²) không synchronize: 0.56 ms; có synchronize: 95 ms.

**Lab 2** (512 × 2048):
- PyTorch 199 µs (42 GB/s).
- Kernel fused 77 µs (109 GB/s), tức **nhanh hơn 2.6×**.
- Sai số 9.5e-07.

</details>
