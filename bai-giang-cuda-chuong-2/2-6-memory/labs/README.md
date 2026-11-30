# Lab thực chiến — Bài 2.6 Bộ nhớ hợp nhất và hệ thống

| Lab | Bạn viết | Câu hỏi chính |
|---|---|---|
| 1 pinned | `alloc_pinned`, `free_pinned` | PCIe máy mình nhanh cỡ nào? Pinned hơn pageable bao nhiêu? |
| 2 unified | `query_um` | Máy thuộc mô hình UM nào? Managed memory tốn ở đâu? |
| 3 zero-copy | mapped memory | Khi nào đọc thẳng RAM qua PCIe là hợp lý? |

```powershell
.\build.ps1 -Lab lab1 -Run                  # bản bài tập
.\build.ps1 -Src solutions -Lab lab1 -Run   # lời giải
```

Đề bài nằm trong phần 12 của [bài giảng](../index.html).

## Số tham chiếu (GTX 1650 laptop, Windows 11)

<details>
<summary>Chỉ mở sau khi đã có số của riêng bạn</summary>

**Lab 1:**
- Pageable 4.7–6.4 GB/s, pinned 6.0–6.7 GB/s.
- Link là PCIe Gen3 **x8** (`nvidia-smi` báo max x16, current x8), trần ~7.9 GB/s, nên pinned đạt 85% trần. Pinned chỉ hơn pageable rõ rệt ở gói nhỏ.
- VRAM 192 GB/s, tức PCIe **chậm hơn ~29×**.
- `cudaMallocHost` 256 MB mất ~50 ms.

**Lab 2:**
- Mô hình: `pageable=0 concurrent=0 hostAtomic=0`, tức **Limited UM**.
- Copy tường minh 256 MB mất 49 ms, kernel 3.5 ms.
- Managed: kernel lần đầu (có migrate) **257 ms**, chậm hơn copy tường minh **~5×**. Kernel lần 2 mất 5 ms.
- CPU chạm 1 phần tử rồi chạy kernel: 5 ms, tức không migrate lại cả mảng.
- Không hỗ trợ prefetch.

**Lab 3** (64 MB):

| | đọc 1 lần | đọc 10 lần |
|---|---:|---:|
| memcpy + VRAM | 10.7 ms | 15.1 ms |
| zero-copy | 10.1 ms | **100.5 ms** |

</details>
