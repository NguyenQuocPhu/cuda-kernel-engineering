# Lab thực chiến — Bài 2.3 Viết kernel SIMT

8 lab, mỗi lab là **một file `.cu` chạy được ngay**: có sẵn dữ liệu, phần kiểm tra đúng/sai và phần đo thời gian. Bạn chỉ phải viết kernel ở các chỗ `// TODO`.

```text
labs/
├── exercises/        # bản bạn làm (TODO trống) — sửa ở đây
├── solutions/        # lời giải đầy đủ — chỉ mở khi đã thử xong
│   └── common.cuh    # CUDA_CHECK, bench() đo bằng CUDA Events, peak bandwidth
├── build.ps1         # build trên Windows
├── build.sh          # build trên Linux/WSL
└── make-exercises.js # sinh lại exercises/ từ solutions/ (dành cho người soạn)
```

## Chuẩn bị

- CUDA Toolkit 12.x/13.x (`nvcc --version`)
- Windows: Visual Studio Build Tools (có `cl.exe`). Nếu nvcc báo không tìm thấy `cl.exe`, hãy mở **Developer PowerShell for VS** rồi chạy lại.
- GPU NVIDIA bất kỳ từ CC 7.5 (Turing) trở lên. Các số tham chiếu bên dưới được đo trên **GTX 1650 4 GB (CC 7.5, 14 SM, 192 GB/s)**.

## Build và chạy

```powershell
cd labs
.\build.ps1 -Lab lab0 -Run           # chạy lab 0 trước để biết máy mình
.\build.ps1 -Lab lab2 -Run           # build + chạy bản bài tập của lab 2
.\build.ps1 -Src solutions -Lab lab2 -Run   # chạy lời giải để so sánh
```

Linux/WSL: `./build.sh exercises lab2 && ./bin/exercises/lab2_transpose`

Mỗi lab in ra một bảng có cột `check`. Nếu một dòng ra **`FAIL`** thì kernel đó sai (hoặc chưa viết). Khi đó cột thời gian và GB/s **vô nghĩa**: kernel trống chạy "nhanh" vì không làm gì cả.

## Quy trình cho mỗi lab (đừng bỏ bước 1)

1. **Dự đoán**: đọc phần đầu file `.cu`, ghi con số bạn đoán vào bảng.
2. **Viết** kernel ở chỗ TODO.
3. **Chạy** cho tới khi mọi dòng đều `OK`.
4. **Ghi số** vào bảng, so với dự đoán.
5. **Giải thích** chỗ lệch. Phần học thật nằm ở bước này.

---

## Danh sách lab

| Lab | Chủ đề (mục bài giảng) | Bạn viết | Câu hỏi chính |
|---|---|---|---|
| 0 | Biết máy mình | — | Peak lý thuyết và peak thực tế là bao nhiêu? |
| 1 | Coalescing (§6) | `copy_strided`, `copy_offset` | Stride làm mất bao nhiêu băng thông? |
| 2 | Transpose, shared memory, bank conflict (§7) | 3 kernel transpose | Padding `[32][33]` đáng giá bao nhiêu? |
| 3 | Reduction (§4, §8) | 3 kernel tính tổng | Vì sao bản "cây" chưa chắc đã nhanh hơn? |
| 4 | Warp divergence (§2) | `branch_by_warp` | Rẽ nhánh theo lane tốn bao nhiêu? |
| 5 | Occupancy (§10) | `theoretical_occupancy` | Occupancy thấp tới mức nào thì bắt đầu chậm? |
| 6 | Atomics, privatization (§8) | `hist_shared` | Tranh chấp atomic tốn bao nhiêu? |
| 7 | **Mini-project: softmax** | `block_reduce`, `softmax_block_per_row` | Gộp tất cả lại thành một kernel LLM thật |

## Số tham chiếu (GTX 1650, lời giải)

Chỉ mở sau khi đã có số của riêng bạn. GPU khác sẽ ra số khác, nhưng **tỷ lệ giữa các dòng** thường tương tự.

<details>
<summary>Lab 0–2</summary>

**Lab 0:** peak lý thuyết 192 GB/s, `cudaMemcpy` D2D đạt ~174 GB/s (91%).

**Lab 1 — stride** (byte hữu ích / giây)

| stride | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---:|---:|---:|---:|---:|---:|
| GB/s | 109 | 55 | 27 | 14 | 10 | 9 |

Băng thông giảm gần đúng 1/stride cho tới stride 8 (= 32 byte = 1 sector), sau đó gần như đi ngang. Từ đó trở đi, mỗi thread đã tốn trọn một sector riêng.
Dòng stride 1 thấp hơn peak vì lượng dữ liệu nhỏ (16 MB), nên chi phí launch chiếm phần đáng kể.

**Lab 1 — offset:** mọi offset đều ~171 GB/s. Lệch căn chỉnh chỉ làm warp chạm thêm 1 sector trên tổng số 4–5 sector, và L2 hấp thụ phần đó.

**Lab 2 — transpose 4000×4000**

| kernel | ms | GB/s | % so với copy |
|---|---:|---:|---:|
| copy_2d (trần) | 0.93 | 138 | 100% |
| transpose_naive | 3.15 | 41 | 29% |
| transpose_smem `[32][32]` | 2.08 | 62 | 45% |
| transpose_smem_pad `[32][33]` | 1.09 | 117 | 85% |
| transpose_smem_pad_4x (block 32×8) | 0.99 | 130 | 94% |

Thêm một cột padding nhanh gần **2 lần**: 32-way bank conflict đắt hơn bạn nghĩ.

</details>

<details>
<summary>Lab 3–7</summary>

**Lab 3 — reduction 16M float**

| kernel | ms | GB/s | % peak |
|---|---:|---:|---:|
| r0_atomic_each | 29.5 | 2.3 | 1% |
| r1_block_serial | 0.92 | 73 | 38% |
| r2_tree_interleaved | 2.34 | 29 | 15% |
| r3_tree_sequential | 1.64 | 41 | 21% |
| r4_warp_shuffle | 0.50 | 135 | 71% |

Điều bất ngờ: **r1 (thread 0 cộng tuần tự) nhanh hơn r2 và r3**. Cây cần 8 lần `__syncthreads()` cho mỗi 256 phần tử, và hầu hết warp ngồi không ở các tầng cuối. Bài học: đừng tin "thuật toán đẹp hơn thì nhanh hơn" mà chưa đo. r4 thắng vì mỗi thread cộng ~600 phần tử trong register trước khi đụng tới shared memory hay sync.

**Lab 4:** `branch_by_lane` chậm **1.99×**, còn `branch_by_warp` bằng đúng `no_branch` (1.00×).

**Lab 5 — occupancy (copy memory-bound)**

- Block 32 → 50% occupancy (bị chặn bởi 16 block/SM) → 80 GB/s, chỉ còn một nửa.
- Block 64–512 → 100% → ~170 GB/s.
- Shared 24 KB/block → 50% → 105 GB/s; 48 KB/block → 25% → 58 GB/s.

Với kernel *memory-bound đơn giản* này, occupancy thấp thì chậm thật, vì nó không có cách nào khác để che latency. Kernel có ILP cao (mỗi thread nhiều load độc lập, như transpose_4x) có thể chạy tốt ở occupancy thấp hơn.

**Lab 6 — histogram 64 MB**

| data | hist_global | hist_shared |
|---|---:|---:|
| uniform | 19.5 ms | 1.7 ms |
| skewed (1 bin) | 39.6 ms | 5.6 ms |

**Lab 7 — softmax 4096×2048:** thread-per-row 4.1 ms (9% peak) → block-per-row 0.61 ms (57% peak), nhanh hơn **~6.7×**. Bản block-per-row đọc dữ liệu 3 lần (max, sum, ghi); online softmax gộp được 2 lần đọc đầu.

</details>

---

## Nsight Compute: nhìn thấy sector và bank conflict

Thời gian chỉ cho biết *chậm*. Nsight Compute cho biết *vì sao*.

```powershell
ncu --metrics l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum,l1tex__t_requests_pipe_lsu_mem_global_op_st.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum -k regex:transpose bin\solutions\lab2_transpose.exe
```

Cách đọc:

- `sectors / requests` cho lệnh ghi global: **4** là coalesced hoàn hảo (32 thread × 4 B = 4 sector). Bản naive sẽ ra gần **32**.
- `bank_conflicts` khi đọc shared: bản `[32][32]` rất lớn, bản `[32][33]` gần 0.

Muốn xem toàn bộ: `ncu --set full -o report bin\solutions\lab2_transpose.exe`, rồi mở `report.ncu-rep` bằng Nsight Compute GUI.

> **Lỗi `ERR_NVGPUCTRPERM`:** mặc định Windows chỉ cho admin đọc performance counter. Cách sửa: mở **NVIDIA Control Panel → Desktop → Enable Developer Settings**, rồi vào **Developer → Manage GPU Performance Counters → Allow access to the GPU performance counters to all users**. Cách khác là chạy terminal bằng *Run as administrator*. Trên Linux, xem https://developer.nvidia.com/ERR_NVGPUCTRPERM.

## Sửa lời giải (dành cho người soạn)

Chỉ sửa trong `solutions/`. Đoạn nằm giữa `//>>>` và `//<<<` là lời giải. Sau khi sửa, chạy:

```bash
node make-exercises.js
```

Script sẽ sinh lại `exercises/` với các đoạn đó được thay bằng `// TODO`.
