# Lab thực chiến — Bài 2.1 CUDA C++ nhập môn

| Lab | Bạn viết | Câu hỏi chính |
|---|---|---|
| 1 vecAdd | kernel, số block, cudaMalloc/Memcpy/Free | Tính cả copy thì GPU có nhanh hơn CPU? |
| 2 matAdd 2D | kernel 2D, `dim3 grid` | Cùng 256 thread, hình dạng block có quan trọng? |
| 3 debug | sửa 3 bug cài sẵn | Công cụ nào bắt được lỗi nào? |

```powershell
.\build.ps1 -Lab lab1 -Run                  # bản bài tập
.\build.ps1 -Src solutions -Lab lab1 -Run   # lời giải
```

Cấu trúc thư mục và quy trình giống mọi bộ lab của chương: `exercises/` là bản bạn sửa, `solutions/` là lời giải. Đề bài nằm trong phần 11.4 của [bài giảng](../index.html).

## Số tham chiếu (GTX 1650 4 GB, Ryzen 5 5500U)

<details>
<summary>Chỉ mở sau khi đã có số của riêng bạn</summary>

**Lab 1** (16M float):

| Chặng | ms |
|---|---:|
| cudaMalloc ×3 (lần đầu, có khởi tạo context) | ~104 |
| Copy lên A, B (pageable, ~5 GB/s) | 26.4 |
| Kernel (~179 GB/s) | 1.13 |
| Copy về C | 10.5 |
| CPU `for` | 12.9 |

Kernel nhanh hơn CPU **11×**. Tính cả copy thì GPU mất 38 ms, **chậm hơn CPU 3×**.

**Lab 2:** `256×1`, `32×8`, `16×16`, `8×32` đều đạt ~165–178 GB/s; riêng `1×256` chỉ còn **29 GB/s (chậm hơn ~6×)**. Với `1×256`, 32 thread trong một warp nằm trên 32 *hàng* khác nhau, nên địa chỉ cách nhau cả một hàng.

**Lab 3:**
- BUG 1 (thiếu bounds check): kết quả vẫn đúng, chỉ compute-sanitizer bắt được.
- BUG 2 (`cudaMemcpy` theo số phần tử thay vì số byte): chỉ 1/4 mảng được copy.
- BUG 3 (block 2048 thread): kernel không chạy, và chỉ `CUDA_CHECK_KERNEL()` mới báo `invalid configuration argument`.

</details>
