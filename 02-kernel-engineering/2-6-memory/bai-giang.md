# Bài giảng 2.6 — Bộ nhớ hợp nhất và bộ nhớ hệ thống

| | |
|---|---|
| **Nguồn** | NVIDIA CUDA Programming Guide v13.5 — §2.6 *Unified and System Memory* |
| **URL gốc** | https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/understanding-memory.html |
| **Hình ảnh** | 1 hình: cây quyết định các mô hình Unified Memory |
| **Dữ liệu crawl** | `data/source.html`, `data/source.txt`, `data/metadata.json` |
| **Bản trình bày** | `index.html` |
| **Thời lượng gợi ý** | 90 phút (55 phút lý thuyết + 35 phút thực hành) |
| **Đối tượng** | Đã biết `cudaMalloc`/`cudaMallocManaged` (bài 2.1), muốn hiểu sâu bộ nhớ |
| **Biên soạn** | 22/11/2026 |

---

## 1. Mục tiêu học tập

### 1.1. Mục tiêu

Sau bài giảng này, người học có thể:

1. Giải thích **Unified Virtual Address Space (UVA)** và lợi ích của nó.
2. Phân biệt **unified memory**, **managed memory**, **mapped memory** và **page-locked memory**.
3. Xác định **bốn mô hình Unified Memory** bằng các device attribute.
4. Hiểu **ATS/HMM**: khi nào toàn bộ system memory là unified, khi nào cần cấp phát tường minh.
5. Nhận diện giới hạn của Unified Memory trên **Windows/WSL/Tegra**.
6. Dùng **`cudaMemAdvise`** và **`cudaMemPrefetchAsync`** để tối ưu.
7. Chọn giữa **unified memory**, **explicit memory** và **mapped memory** cho từng workload.

### 1.2. Kế hoạch giảng dạy gợi ý (90 phút)

| Thời gian | Nội dung | Hình thức |
|---|---|---|
| 0–10' | Bối cảnh bộ nhớ không đồng nhất | Thuyết giảng |
| 10–25' | UVA và các mô hình UM | Giảng + hình |
| 25–45' | ATS, HMM, limited UM | So sánh |
| 45–60' | Hints, prefetch | Demo |
| 60–75' | Page-locked, mapped memory | Giảng + code |
| 75–90' | Bài tập, bẫy, tổng kết | Thảo luận |

---

## 2. Bối cảnh: nhiều bộ nhớ vật lý

Hệ không đồng nhất có nhiều vùng nhớ vật lý:

- **CPU** có DRAM riêng.
- **Mỗi GPU** có DRAM riêng.
- Các bộ xử lý kết nối qua **PCIe** hoặc **NVLink**.

Hiệu năng tốt nhất đạt được khi dữ liệu nằm trong bộ nhớ **gần bộ xử lý đang truy cập**. Nhưng việc di chuyển dữ liệu thủ công rất dài dòng và dễ sai. CUDA cung cấp các cơ chế để giảm gánh nặng này.

Các khái niệm chính:

| Khái niệm | Ý nghĩa ngắn |
|---|---|
| **UVA** | Một không gian địa chỉ ảo chung cho CPU và mọi GPU |
| **Unified Memory** | Bộ nhớ managed, driver tự migrate giữa CPU/GPU |
| **Limited UM** | UM có giới hạn (Windows, WSL, Tegra) |
| **Full UM** | UM đầy đủ tính năng |
| **Full UM + hardware coherency** | UM dùng ATS, coherence bằng phần cứng |
| **UM hints** | `cudaMemAdvise`, `cudaMemPrefetchAsync` |
| **Page-locked memory** | Host memory không bị swap |
| **Mapped memory** | Host memory được map để kernel truy cập trực tiếp |

---

## 3. Unified Virtual Address Space (UVA)

Trong một process, **tất cả host memory và global memory của mọi GPU** nằm trong **một không gian địa chỉ ảo** duy nhất.

Điều này đúng bất kể cấp phát bằng:

- CUDA API (`cudaMalloc`, `cudaMallocHost`),
- hay system API (`new`, `malloc`, `mmap`).

Mỗi CPU/GPU có một **dải địa chỉ riêng** trong không gian đó.

### 3.1. Hệ quả

1. Có thể xác định một pointer trỏ tới CPU hay GPU nào bằng `cudaPointerGetAttributes()`.
2. `cudaMemcpy` có thể dùng `cudaMemcpyDefault` để tự suy ra hướng copy từ pointer.

```cpp
cudaPointerAttributes attr;
cudaPointerGetAttributes(&attr, ptr);

// attr.type: host, device, managed, ...
```

> **Lợi ích:** code bớt phụ thuộc vào việc "đang copy từ đâu tới đâu"; giảm lỗi dùng sai `cudaMemcpyKind`.

---

## 4. Unified Memory

**Unified Memory** cho phép allocation **managed memory** được truy cập từ cả CPU và GPU. Driver đảm bảo dữ liệu accessible tại thời điểm truy cập.

### 4.1. Cách cấp phát

Trên hệ cần cấp phát tường minh:

```cpp
cudaMallocManaged(&ptr, bytes);
// ...
cudaFree(ptr);
```

Hoặc:

- `cudaMallocFromPoolAsync` với pool có `allocType = cudaMemAllocationTypeManaged`.
- Biến toàn cục `__managed__`.

Trên hệ có **HMM** hoặc **ATS**, toàn bộ system memory **mặc định** là managed memory; không cần cấp phát đặc biệt.

### 4.2. Đặc điểm

- Có trên mọi hệ điều hành/GPU được CUDA hỗ trợ.
- Cơ chế và hiệu năng **khác nhau** theo OS, driver, GPU, interconnect.
- Có thể oversubscribe (cấp phát nhiều hơn VRAM) trên full UM.
- Migration theo **page** (software coherence) hoặc **cache line** (hardware coherence).

---

## 5. Bốn mô hình Unified Memory

### 5.1. Query device attribute

Dùng `cudaDeviceGetAttribute` với ba attribute:

| Attribute | Ý nghĩa |
|---|---|
| `cudaDevAttrConcurrentManagedAccess` | 1 = full UM; 0 = limited |
| `cudaDevAttrPageableMemoryAccess` | 1 = mọi system memory là UM; 0 = chỉ managed allocation |
| `cudaDevAttrPageableMemoryAccessUsesHostPageTables` | 1 = hardware coherence (ATS); 0 = software (HMM) |

### 5.2. Cây quyết định

![Các mô hình Unified Memory](images/web/unified-memory-explainer.png)

*Hình: Cây quyết định xác định mô hình Unified Memory từ device attribute. (Nguồn: CUDA Programming Guide, §2.6)*

Bốn mô hình:

1. **Limited UM** — `ConcurrentManagedAccess = 0` (Windows, WSL, một số Tegra).
2. **Full UM cho managed allocation** — `ConcurrentManagedAccess = 1`, `PageableMemoryAccess = 0`.
3. **Full UM cho mọi allocation, software coherence** — `ConcurrentManagedAccess = 1`, `PageableMemoryAccess = 1`, `UsesHostPageTables = 0` (HMM).
4. **Full UM cho mọi allocation, hardware coherence** — `ConcurrentManagedAccess = 1`, `PageableMemoryAccess = 1`, `UsesHostPageTables = 1` (ATS).

### 5.3. Code kiểm tra

```cpp
void queryDevices()
{
    int n = 0;
    cudaGetDeviceCount(&n);

    for (int i = 0; i < n; ++i) {
        cudaSetDevice(i);

        int concurrent = -1, pageable = -1, hostTables = -1;
        cudaDeviceGetAttribute(&concurrent,
            cudaDevAttrConcurrentManagedAccess, i);
        cudaDeviceGetAttribute(&pageable,
            cudaDevAttrPageableMemoryAccess, i);
        cudaDeviceGetAttribute(&hostTables,
            cudaDevAttrPageableMemoryAccessUsesHostPageTables, i);

        printf("Device %d: ", i);
        if (!concurrent) {
            printf("limited UM\n");
        } else if (!pageable) {
            printf("full UM, managed allocations only\n");
        } else if (hostTables) {
            printf("full UM, hardware coherence\n");
        } else {
            printf("full UM, software coherence\n");
        }
    }
}
```

> **Mẹo:** đừng giả định máy nào cũng có full UM. Code thư viện nên query và có fallback.

---

## 6. Full Unified Memory, ATS và HMM

### 6.1. Full UM cơ bản

Khi `PageableMemoryAccess = 1`:

- Mọi system memory (kể cả `mmap` file-backed) là UM.
- Managed memory thường được cấp phát ở nơi **chạm lần đầu** (first touch).
- Khi bộ xử lý khác dùng, dữ liệu được migrate.
- Cho phép oversubscription.

Khi `PageableMemoryAccess = 0`:

- Chỉ memory cấp phát bằng CUDA managed mới là UM.
- System memory thường không accessible từ kernel.

### 6.2. ATS — hardware coherence

Trên hệ dùng CPU NVIDIA (Grace Hopper, Grace Blackwell) với **NVLink Chip-to-Chip (C2C)**, có **Address Translation Services (ATS)**:

- `cudaDevAttrPageableMemoryAccessUsesHostPageTables = 1`.
- Managed allocation nằm trên GPU có thể được CPU truy cập **không cần migrate** (`cudaDevAttrDirectManagedMemAccessFromHost = 1`).
- Link CPU–GPU hỗ trợ **native atomics** (`cudaDevAttrHostNativeAtomicSupported = 1`).
- Coherence bằng phần cứng, hiệu năng tốt hơn software coherence.

ATS cung cấp **tất cả** khả năng của HMM; khi ATS có mặt, HMM tự động bị tắt.

> **Lưu ý:** hardware coherence **không** làm cho allocation GPU-only (`cudaMalloc`) truy cập được từ host.

### 6.3. HMM — software coherence

**Heterogeneous Memory Management (HMM)** là tính năng Linux kernel, cung cấp full UM với software coherence cho GPU kết nối PCIe.

- Cần kernel Linux **6.1.24+, 6.2.11+, hoặc 6.3+**.
- Kiểm tra:

```bash
nvidia-smi -q | grep Addressing
# Addressing Mode : HMM
```

- Khi HMM bật, mọi system allocation là UM.
- Nếu có ATS, HMM bị tắt để dùng ATS.

---

## 7. Limited Unified Memory

Trên **Windows**, **WSL** và một số **Tegra**, chỉ một tập con tính năng UM hoạt động:

- Managed memory được cấp phát **trong physical memory của CPU trước**.
- Migration có **granularity lớn hơn** page ảo.
- Dữ liệu được migrate sang GPU khi GPU bắt đầu thực thi.
- **CPU không được truy cập** managed memory trong khi GPU đang active.
- Dữ liệu được migrate về CPU khi GPU được synchronize.
- **Không cho oversubscription** VRAM.
- Chỉ memory cấp phát tường minh bằng CUDA managed mới là UM.

> **Cảnh báo:** code chạy tốt trên Linux full UM có thể sai/không hiệu quả trên Windows/WSL. Nếu cần portable, hãy test trên cả hai và/hoặc dùng explicit memory.

---

## 8. Memory advise và prefetch

### 8.1. `cudaMemAdvise`

Gợi ý cho driver về cách xử lý allocation:

```cpp
cudaMemAdvise(ptr, bytes, cudaMemAdviseSetReadMostly, device);
cudaMemAdvise(ptr, bytes, cudaMemAdviseSetPreferredLocation, device);
cudaMemAdvise(ptr, bytes, cudaMemAdviseSetAccessedBy, device);
```

Các hint thường dùng:

| Hint | Ý nghĩa |
|---|---|
| `SetReadMostly` | Dữ liệu chủ yếu đọc; có thể duplicate |
| `SetPreferredLocation` | Ưu tiên đặt tại device/CPU |
| `SetAccessedBy` | Cho biết device nào sẽ truy cập |
| `Unset*` | Bỏ hint |

### 8.2. `cudaMemPrefetchAsync`

Gợi ý migrate bất đồng bộ:

```cpp
cudaMemPrefetchAsync(ptr, bytes, device, stream);
```

Dùng phổ biến: prefetch dữ liệu cho kernel tiếp theo **trong khi** kernel hiện tại đang chạy, để copy trùng với compute.

> **Mẹo:** hint/prefetch là **gợi ý**, không phải mệnh lệnh. Driver có thể bỏ qua. Luôn đo lại hiệu năng.

---

## 9. Page-locked host memory

### 9.1. Vì sao cần?

Host memory cấp phát bằng `malloc`/`new` có thể bị **swap** hoặc **di chuyển vật lý**. Page-locked (pinned) memory:

- Không bị swap.
- Cần cho **asynchronous copy**.
- Tăng tốc copy đồng bộ.
- Có thể map cho GPU truy cập trực tiếp.

### 9.2. API

| API | Công dụng |
|---|---|
| `cudaMallocHost` | Cấp phát page-locked memory |
| `cudaHostAlloc` | Như trên + flags |
| `cudaFreeHost` | Giải phóng |
| `cudaHostRegister` | Pin vùng memory có sẵn (từ `malloc`/`mmap`) |

```cpp
float* h;
cudaMallocHost(&h, bytes);
// ...
cudaFreeHost(h);
```

`cudaHostRegister` hữu ích khi memory do thư viện bên thứ ba cấp phát.

> **Cảnh báo:** page-lock quá nhiều làm giảm hiệu năng hệ thống (không đủ page cho OS). Chỉ pin buffer trao đổi với GPU.

---

## 10. Mapped memory

### 10.1. Khái niệm

**Mapped memory** cho phép kernel truy cập **host memory** trực tiếp, không cần copy sang device.

- Luôn là page-locked.
- Trên hệ có HMM/ATS, mọi host memory đã truy cập được bằng host pointer.
- Trên hệ không có HMM/ATS, phải map.

### 10.2. Ba cách

**1. `cudaMallocHost`** — tự động mapped:

```cpp
float *a, *b;
cudaMallocHost(&a, bytes);
cudaMallocHost(&b, bytes);

copyKernel<<<blocks, threads>>>(a, b); // dùng host pointer trực tiếp
```

**2. `cudaHostAlloc` với `cudaHostAllocMapped`:**

```cpp
cudaHostAlloc(&a, bytes, cudaHostAllocMapped);
```

**3. `cudaHostRegister`** — cần lấy device pointer:

```cpp
float* h = (float*)malloc(bytes);
cudaHostRegister(h, bytes, 0);

float* d;
cudaHostGetDevicePointer((void**)&d, h, 0);

copyKernel<<<blocks, threads>>>(d, ...);
```

Với memory do CUDA cấp phát, host pointer dùng trực tiếp được. Với memory register từ system allocator, phải dùng device pointer.

### 10.3. Hiệu năng

Mapped memory vẫn nằm trong **CPU memory**. Mọi truy cập từ GPU phải đi qua **PCIe/NVLink**:

- Latency cao hơn nhiều so với device memory.
- Bandwidth thấp hơn.
- Không phù hợp cho toàn bộ nhu cầu bộ nhớ của kernel.

Chỉ dùng cho dữ liệu nhỏ, truy cập không thường xuyên, hoặc streaming.

### 10.4. Atomic và alignment

- Atomic trên mapped host memory **không atomic** từ góc nhìn của host hoặc GPU khác.
- CUDA runtime bảo đảm load/store **1, 2, 4, 8, 16 byte** naturally aligned từ device được giữ nguyên như một truy cập duy nhất từ góc nhìn host/device khác.
- Một số platform có thể tách atomic thành load + store; các thành phần này vẫn tuân thủ alignment.

> **Ghi chú:** mapped memory từng được gọi là **zero-copy memory**. Các API `cudaSetDeviceFlags(cudaDeviceMapHost)` không còn cần thiết.

---

## 11. So sánh Unified Memory và Mapped Memory

| Tiêu chí | Unified Memory | Mapped Memory |
|---|---|---|
| Dữ liệu nằm ở đâu | Có thể migrate sang GPU | Luôn ở CPU memory |
| Truy cập GPU | Sau migrate, bandwidth GPU | Qua PCIe/NVLink, chậm |
| Atomic | Hỗ trợ đầy đủ | Không atomic xuyên host/GPU |
| Oversubscription | Có (full UM) | Không |
| Phù hợp | Dữ liệu lớn, tái sử dụng | Dữ liệu nhỏ, streaming |
| Độ phức tạp | Thấp | Trung bình |

> **Quy tắc chọn:** dữ liệu lớn, kernel dùng nhiều lần → unified/explicit. Dữ liệu nhỏ, chỉ đọc một lần, hoặc cần host thấy ngay → mapped.

---

## 12. Thực hành

Ba lab trong `labs/`, mỗi lab trả lời một câu hỏi "nên đặt dữ liệu ở đâu" bằng số đo trên chính máy bạn.

```powershell
cd labs
.\build.ps1 -Lab lab1 -Run                  # bản bài tập
.\build.ps1 -Src solutions -Lab lab1 -Run   # lời giải
```

Hướng dẫn chung và số tham chiếu: [labs/README.md](labs/README.md).

### 12.1. Lab 1 — Pageable vs pinned: băng thông PCIe thật

**Bối cảnh**

Bộ nhớ bạn xin bằng `malloc`, `new` hay `std::vector` là bộ nhớ **pageable**: hệ điều hành có quyền dời các trang nhớ đi chỗ khác, thậm chí đẩy xuống ổ đĩa. Bộ phận chở dữ liệu của GPU (DMA) không thể làm việc với vùng nhớ có thể "biến mất" giữa chừng, nên driver phải chép dữ liệu sang một vùng đệm cố định trước, rồi mới gửi lên GPU. Tức là chở hai lần.

Bộ nhớ **pinned** (khóa trang) thì được hứa là đứng yên một chỗ, nên DMA chở thẳng được: nhanh hơn, và là điều kiện bắt buộc để `cudaMemcpyAsync` thật sự chạy song song với kernel (bài 2.5 Lab 2). Trong PyTorch, đó là tham số `pin_memory=True` của DataLoader.

Lab này còn cho bạn biết một con số thực tế: tốc độ PCIe thật của máy bạn, quyết định bạn nạp model lên GPU mất bao lâu.

**Đề bài**

Bạn viết hai hàm:

- **Subtask 1 — `alloc_pinned(bytes)`** (TODO 1a). Cấp phát `bytes` byte host memory pinned, trả về con trỏ `float*`.
- **Subtask 2 — `free_pinned(p)`** (TODO 1b). Giải phóng vùng nhớ do `alloc_pinned` cấp. Không dùng `free` hay `delete` cho vùng nhớ này.

Chương trình đo tốc độ copy H2D và D2H với kích thước từ 1 MB tới 256 MB, cho cả bộ nhớ pageable lẫn pinned, rồi đo thời gian cấp phát pinned.

**Kết quả cần có**

`alloc_pinned` trả về con trỏ khác `nullptr`; bảng tốc độ in đủ.

**Cách chấm**

Nếu `alloc_pinned` trả về `nullptr`, chương trình in `FAIL -> TODO(1a)` và dừng. Ngược lại nó in bảng GB/s.

**Bắt tay làm:** **File:** [labs/exercises/lab1_pinned.cu](labs/exercises/lab1_pinned.cu) · **Chạy:** `.\build.ps1 -Lab lab1 -Run`

**Dự đoán trước khi chạy:** tra thế hệ và số lane PCIe của máy (`nvidia-smi -q | findstr /i "link"`), rồi đoán GB/s tối đa. (PCIe Gen3 mỗi lane khoảng 1 GB/s mỗi chiều.)

**Câu hỏi sau khi chạy:** PCIe chậm hơn VRAM bao nhiêu lần? Một model 7B ở 4-bit (~4 GB) mất bao lâu để nạp lên GPU? Vì sao không nên pin *mọi* vùng nhớ?

### 12.2. Lab 2 — Unified Memory: mô hình nào, cái giá ẩn ở đâu

**Bối cảnh**

`cudaMallocManaged` cho bạn một con trỏ dùng được ở cả CPU lẫn GPU, không cần `cudaMemcpy`. Nghe như phép màu, nhưng dữ liệu vẫn phải **di chuyển** giữa RAM và VRAM; chỉ là driver làm việc đó âm thầm. Âm thầm nghĩa là bạn không thấy cái giá, cho tới khi chương trình chậm một cách khó hiểu.

Cách driver di chuyển dữ liệu phụ thuộc vào hệ thống. Trên Linux với GPU mới, nó di chuyển từng trang khi cần ("Full UM"). Trên Windows với GPU rời (như laptop của bạn), nó thường rơi vào chế độ "Limited UM": mỗi lần launch kernel, **toàn bộ** vùng managed được chở lên GPU, và CPU không được đụng vào lúc kernel đang chạy. Biết máy mình thuộc loại nào thì mới đoán được cái giá.

**Đề bài**

- **Subtask duy nhất — `query_um(dev)`** (TODO 2a). Đọc ba thuộc tính của GPU bằng `cudaDeviceGetAttribute(&v, attr, dev)`: `cudaDevAttrPageableMemoryAccess`, `cudaDevAttrConcurrentManagedAccess`, `cudaDevAttrHostNativeAtomicSupported`. Ghi chúng vào struct trả về, rồi đặt tên mô hình theo cây quyết định §5.2 (cây này cũng chép sẵn trong comment của TODO).

Sau đó chương trình chạy cùng một kernel `touch` (đọc và ghi mọi phần tử) trên mảng 256 MB, qua các kịch bản:

1. `cudaMalloc` + `cudaMemcpy` tường minh (mốc).
2. Managed, CPU vừa ghi dữ liệu xong → chạy kernel lần 1 (dữ liệu phải chuyển lên GPU).
3. Managed, chạy kernel lần 2 (dữ liệu đã nằm trên GPU).
4. Managed, CPU chạm vào **một** phần tử → chạy kernel lại.
5. Prefetch (chỉ khi máy hỗ trợ `concurrentManagedAccess = 1`).

**Kết quả cần có**

Chương trình in đúng mô hình UM của máy bạn (khớp với cây quyết định khi bạn tự tra tay ba thuộc tính).

**Ví dụ**

Nếu `pageableMemoryAccess = 0` và `concurrentManagedAccess = 0`, máy rơi vào nhánh "Limited UM". Khi đó ở kịch bản 4, dù CPU chỉ chạm một phần tử, lần launch sau vẫn có thể phải chở lại cả 256 MB.

**Cách chấm**

Lab này không có dòng OK/FAIL. Mỗi kịch bản in thời gian kernel; phần chấm là bạn giải thích được vì sao các con số chênh nhau như vậy.

**Bắt tay làm:** **File:** [labs/exercises/lab2_unified.cu](labs/exercises/lab2_unified.cu) · **Chạy:** `.\build.ps1 -Lab lab2 -Run`

**Dự đoán trước khi chạy:** kịch bản 2 chậm hơn kịch bản 3 bao nhiêu lần? Kịch bản 4 gần với kịch bản 2 hay 3?

**Câu hỏi sau khi chạy:** managed lần đầu chậm hơn copy tường minh bao nhiêu lần? Vì sao trên Windows + GPU rời, `cudaMemPrefetchAsync` và `cudaMemAdvise` gần như không có tác dụng? (§7)

### 12.3. Lab 3 — Zero-copy: khi nào khỏi cần cudaMemcpy?

**Bối cảnh**

Có một cách để GPU dùng dữ liệu trong RAM mà **không copy**: *mapped pinned memory* (zero-copy). Kernel đọc thẳng RAM của CPU qua cổng PCIe, từng byte một khi cần. Không tốn bước copy, nhưng mỗi lần đọc đều phải đi qua PCIe, chậm hơn VRAM cỡ 10–30 lần.

Vậy khi nào đáng dùng? Khi dữ liệu chỉ được đọc **một lần** (copy rồi đọc cũng phải đi qua PCIe một lần, nên chẳng mất gì), hoặc khi dữ liệu không vừa VRAM. Một số engine LLM dùng ý tưởng này để chạy model lớn hơn VRAM.

**Đề bài**

Tính tổng một mảng float, theo hai cách:

- **A.** Copy mảng lên VRAM, rồi chạy kernel reduce trên VRAM.
- **B.** Chạy kernel reduce thẳng trên mapped memory (đọc RAM qua PCIe).

Mỗi cách chạy với "đọc 1 lần" và "đọc 10 lần" (kernel chạy lặp 10 lần trên cùng dữ liệu).

Bạn viết:

- **Subtask duy nhất** (TODO 3a, trong `main`). Cấp phát mảng `host` bằng `cudaHostAlloc(…, cudaHostAllocMapped)`, rồi lấy con trỏ phía GPU `dev_view` trỏ tới **cùng vùng nhớ** đó bằng `cudaHostGetDevicePointer`. Con trỏ host và con trỏ device là hai giá trị khác nhau; kernel phải dùng `dev_view`.

**Dữ liệu vào**

`n = 16 · 2^20` float (64 MB), mọi phần tử bằng `1.0f`.

**Kết quả cần có**

Tổng bằng đúng `n` ở cả hai cách.

**Cách chấm**

Nếu `host` hoặc `dev_view` còn là `nullptr`, chương trình in `FAIL -> TODO(3a)`. Ngược lại, nó in thời gian của 4 tổ hợp (A/B × 1 lần/10 lần), mỗi dòng kèm `OK`/`FAIL` của tổng.

**Bắt tay làm:** **File:** [labs/exercises/lab3_zero_copy.cu](labs/exercises/lab3_zero_copy.cu) · **Chạy:** `.\build.ps1 -Lab lab3 -Run`

**Dự đoán trước khi chạy:** đọc 1 lần thì cách nào thắng? Đọc 10 lần thì sao?

> **Quy tắc nhớ:** dữ liệu **đọc một lần** (stream qua) thì zero-copy ngang hoặc hơn memcpy. Dữ liệu **đọc nhiều lần** (weight của model, đọc ở mỗi token) thì phải nằm trong VRAM. Đây là lý do khi model không vừa VRAM, các framework "offload" một số layer sang CPU thay vì để GPU đọc RAM qua PCIe.

### 12.4. Thử thêm

1. Lab 2 (Linux/WSL, nếu có): chạy lại để xem mô hình UM thay đổi; thử `cudaMemAdvise(SetReadMostly)` và prefetch.
2. Lab 2: cấp phát managed **lớn hơn VRAM** (ví dụ 6 GB trên card 4 GB). Windows báo gì? (§7)
3. Viết lab 4: so sánh `cudaMemcpyAsync` từ pinned memory với `cudaMemcpy` từ pageable trong pipeline của bài 2.5 Lab 2.

---

## 13. Bẫy thường gặp

| Bẫy | Thực tế |
|---|---|
| Nghĩ mọi máy có full UM | Windows/WSL/Tegra chỉ limited; phải query. |
| Dùng managed memory trên Windows như Linux | CPU không được truy cập khi GPU active; không oversubscribe. |
| Quên `cudaMemPrefetchAsync` | Dữ liệu migrate đồng bộ, kernel chờ. |
| Nghĩ hint là bắt buộc | Driver có thể bỏ qua; phải đo. |
| Dùng mapped memory cho toàn bộ kernel | Chậm vì đi qua PCIe; chỉ dùng cho dữ liệu nhỏ. |
| Nghĩ atomic trên mapped memory an toàn | Không atomic xuyên host/GPU. |
| Page-lock quá nhiều | Giảm hiệu năng hệ thống. |
| Dùng `cudaHostRegister` rồi dùng host pointer trong kernel | Phải lấy device pointer bằng `cudaHostGetDevicePointer`. |

---

## 14. Tóm tắt

- **UVA**: một không gian địa chỉ ảo cho CPU và mọi GPU; hỗ trợ `cudaMemcpyDefault` và `cudaPointerGetAttributes`.
- **Unified Memory**: managed memory, driver tự migrate; cấp phát bằng `cudaMallocManaged`, pool managed, hoặc `__managed__`.
- **Bốn mô hình UM** xác định bằng `ConcurrentManagedAccess`, `PageableMemoryAccess`, `UsesHostPageTables`.
- **ATS** (Grace Hopper/Blackwell, NVLink C2C): hardware coherence, truy cập managed memory không cần migrate, native atomics.
- **HMM** (Linux kernel mới): software coherence, mọi system memory là UM; ATS sẽ tắt HMM.
- **Limited UM** (Windows/WSL/Tegra): managed memory migrate thô, không oversubscribe, CPU không truy cập khi GPU active.
- **Hint**: `cudaMemAdvise`, `cudaMemPrefetchAsync`.
- **Page-locked memory**: cần cho async copy, tăng tốc copy, có thể map.
- **Mapped memory**: host memory truy cập trực tiếp từ kernel, chậm hơn device memory, atomic hạn chế.

---

## 15. Câu hỏi ôn tập

1. UVA là gì? Nêu hai lợi ích.
2. Unified Memory khác explicit memory ở điểm nào?
3. Kể tên ba attribute dùng để phân loại mô hình UM.
4. Khi nào toàn bộ system memory là UM?
5. ATS là gì? Nó khác HMM thế nào?
6. Nêu ba giới hạn của UM trên Windows/WSL.
7. `cudaMemAdvise` và `cudaMemPrefetchAsync` khác nhau thế nào?
8. Vì sao cần page-locked memory cho async copy?
9. Mapped memory phù hợp với loại dữ liệu nào?
10. Vì sao atomic trên mapped memory không an toàn?

<details>
<summary><strong>Đáp án gợi ý</strong></summary>

1. Một không gian địa chỉ ảo chung cho CPU/GPU; cho phép `cudaMemcpyDefault` và xác định vị trí pointer.
2. UM do driver quản lý migration; explicit yêu cầu `cudaMalloc`/`cudaMemcpy` thủ công, kiểm soát tốt hơn.
3. `cudaDevAttrConcurrentManagedAccess`, `cudaDevAttrPageableMemoryAccess`, `cudaDevAttrPageableMemoryAccessUsesHostPageTables`.
4. Khi `PageableMemoryAccess = 1` (full UM) hoặc trên hệ HMM/ATS.
5. ATS là hardware coherence qua NVLink C2C (Grace); HMM là software coherence trên Linux PCIe. ATS đầy đủ hơn và tắt HMM.
6. Managed memory cấp phát ở CPU trước; migrate thô; CPU không được truy cập khi GPU active; không oversubscribe; chỉ managed allocation.
7. Advise đặt thuộc tính/placement; Prefetch gợi ý migrate bất đồng bộ.
8. Vì DMA cần bộ nhớ không bị swap/relocate; nếu không pinned, copy có thể đồng bộ.
9. Dữ liệu nhỏ, ít truy cập, streaming, hoặc cần host thấy ngay.
10. Vì atomic có thể bị tách thành load/store và không được bảo đảm nguyên tử xuyên host/GPU khác.

</details>

---

## 16. Thuật ngữ

| Thuật ngữ | Giải thích |
|---|---|
| **UVA** | Unified Virtual Address Space. |
| **Managed memory** | Allocation của Unified Memory. |
| **HMM** | Heterogeneous Memory Management (Linux). |
| **ATS** | Address Translation Services (NVLink C2C). |
| **Pinned memory** | Page-locked host memory. |
| **Mapped memory** | Host memory map cho GPU truy cập. |
| **Oversubscription** | Cấp phát managed memory vượt VRAM. |
| **Prefetch** | Gợi ý migrate trước. |

---

## 17. Tài liệu tham khảo

1. NVIDIA, *CUDA Programming Guide v13.5*, §2.6 Unified and System Memory — https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/understanding-memory.html
2. NVIDIA, *CUDA Programming Guide*, §2.1 Intro to CUDA C++ — https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/intro-to-cuda-cpp.html
3. NVIDIA, *CUDA Runtime API: Memory Management* — https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__MEMORY.html
4. NVIDIA, *Unified Memory* — https://developer.nvidia.com/unified-memory
