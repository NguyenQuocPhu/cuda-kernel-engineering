# Bài giảng 1.3 — Nền tảng CUDA (The CUDA Platform)

| | |
|---|---|
| **Nguồn** | NVIDIA CUDA Programming Guide v13.5 — mục 1.3 *The CUDA platform* |
| **URL gốc** | https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/cuda-platform.html |
| **Hình ảnh** | Đã tải về `images/` (fatbin, sơ đồ CPU–GPU, lưới thread block) |
| **Dữ liệu crawl** | `data/source.html`, `data/source.md`, `data/metadata.json` |
| **Bản trình bày** | `index.html` (mở trực tiếp bằng trình duyệt, hỗ trợ in/PDF) |
| **Thời lượng gợi ý** | 90 phút (60 phút lý thuyết + 30 phút thực hành/thảo luận) |
| **Đối tượng** | Sinh viên HPC, lập trình viên C++/Python muốn hiểu bản chất nền tảng CUDA |
| **Biên soạn** | 22/11/2026 |

---

## Mục lục

1. Mục tiêu học tập
2. Bối cảnh: tính toán trên hệ không đồng nhất
3. Bức tranh tổng thể nền tảng CUDA
4. Compute Capability và phiên bản Streaming Multiprocessor
5. NVIDIA Driver — "hệ điều hành" của GPU
6. CUDA Toolkit và CUDA Runtime
7. PTX — kiến trúc tập lệnh ảo
8. Cubin và Fatbin
9. Tương thích nhị phân (Binary Compatibility)
10. Tương thích PTX và biên dịch Just-in-Time
11. Binary Finalization (từ Compute Capability 10.0)
12. Lazy Function Finalization (LFF)
13. Tổng hợp: đường đi của một kernel
14. Thực hành
15. Những bẫy thường gặp
16. Tóm tắt bài giảng
17. Câu hỏi ôn tập
18. Thuật ngữ
19. Tài liệu tham khảo

---

## 1. Mục tiêu học tập

### 1.1. Mục tiêu

Sau bài giảng này, người học có thể:

1. Giải thích **nền tảng CUDA gồm những thành phần nào** (phần cứng, driver, toolkit, runtime, PTX, cubin/fatbin).
2. Đọc và hiểu **Compute Capability (CC)** dạng `X.Y`, ánh xạ sang **SM version** (`sm_XY`) và biết cách truy vấn CC của GPU.
3. Phân biệt rõ **NVIDIA Driver**, **CUDA Toolkit**, **CUDA Runtime**, **Runtime API** và **Driver API**.
4. Mô tả **quy trình biên dịch** CUDA C++ → PTX → cubin/fatbin và cách GPU chọn mã để chạy.
5. Phân tích **hai loại tương thích**: tương thích nhị phân (cubin) và tương thích PTX (JIT), cùng hệ quả thực tế khi phát hành phần mềm.
6. Hiểu **Binary Finalization**, **off-target execution** và **Lazy Function Finalization** trên kiến trúc mới (CC 10.0+).
7. Chọn đúng **cờ biên dịch `nvcc`** cho mục tiêu triển khai (chạy trên một GPU, nhiều GPU, hay GPU tương lai).

### 1.2. Kế hoạch giảng dạy gợi ý (90 phút)

| Thời gian | Nội dung | Hình thức |
|---|---|---|
| 0–10' | Khởi động: CPU vs GPU, hệ không đồng nhất | Thuyết giảng, đặt vấn đề |
| 10–25' | Compute Capability và SM version | Giảng + demo `nvidia-smi` |
| 25–40' | Driver, Toolkit, Runtime API vs Driver API | Giảng + sơ đồ ngăn xếp |
| 40–55' | PTX, cubin, fatbin và quy trình biên dịch | Giảng + hình fatbin |
| 55–70' | Tương thích nhị phân và PTX JIT | Bài tập tình huống |
| 70–80' | Binary finalization và LFF | Thảo luận nhóm |
| 80–90' | Tổng kết, quiz, giao bài tập | Hỏi đáp |

> **Mẹo tổ chức:** với lớp 45–60 phút, gộp mục 4–6 thành một phần "phần cứng và phần mềm nền tảng", dành 15 phút cuối cho bài tập chọn cờ `nvcc`.

---

## 2. Bối cảnh: tính toán trên hệ không đồng nhất

CUDA là nền tảng tính toán song song cho **hệ không đồng nhất (heterogeneous system)**: CPU và GPU là hai bộ xử lý riêng biệt, có bộ nhớ riêng, được kết nối qua PCIe/NVLink và **hợp tác** để giải quyết bài toán.

- **CPU (host)**: điều khiển luồng chương trình, xử lý logic phức tạp, tuần tự.
- **GPU (device)**: hàng nghìn lõi đơn giản, xử lý song song dữ liệu lớn (SIMT).

![Sơ đồ hệ thống CPU–GPU](images/gpu-cpu-system-diagram.png)

*Hình: CPU (System DRAM, L3) và GPU (GPU DRAM, L2, các SM với register file và unified data cache) là hai bộ xử lý riêng, kết nối qua PCIe/NVLink. (Nguồn: CUDA Programming Guide, mục 1.2)*

Điểm mấu chốt: **lập trình CUDA không chỉ là viết kernel**, mà còn là hiểu toàn bộ "ngăn xếp" phần mềm/phần cứng bên dưới để chương trình biên dịch đúng, nạp đúng và chạy đúng trên GPU mục tiêu. Đó chính là nội dung mục 1.3.

---

## 3. Bức tranh tổng thể nền tảng CUDA

Nền tảng CUDA gồm nhiều mảnh ghép phần mềm và phần cứng. Có thể hình dung theo ngăn xếp sau (từ trên xuống):

```text
┌──────────────────────────────────────────────────────────────┐
│  Ứng dụng: CUDA C++, CUDA Python, DSL, thư viện bên thứ ba   │
├──────────────────────────────────────────────────────────────┤
│  CUDA Toolkit                                                │
│   ├─ CUDA Runtime (API + language extensions)                │
│   ├─ Thư viện: cuBLAS, cuFFT, cuDNN, Thrust, CUB, ...        │
│   └─ Công cụ: nvcc, NVRTC, Nsight, cuobjdump, ...            │
├──────────────────────────────────────────────────────────────┤
│  CUDA Driver API  (thư viện libcuda, do driver cung cấp)      │
├──────────────────────────────────────────────────────────────┤
│  NVIDIA Driver  (ví dụ r580) — "hệ điều hành" của GPU        │
├──────────────────────────────────────────────────────────────┤
│  Phần cứng GPU: các SM thế hệ sm_XX                          │
└──────────────────────────────────────────────────────────────┘
```

Mỗi tầng có vai trò riêng; nhầm lẫn giữa các tầng là nguồn gốc của rất nhiều lỗi cấu hình thực tế (ví dụ: cài Toolkit mới nhưng driver quá cũ).

### 3.1. Nhắc lại nhanh: mã GPU được tổ chức thế nào?

Mã GPU chạy theo mô hình **SIMT**: một kernel được launch với một **lưới các thread block**; mỗi block gồm nhiều thread. Các block được phân phối cho các SM để thực thi song song.

![Lưới thread block](images/grid-of-thread-blocks.png)

*Hình: Grid gồm nhiều thread block; mỗi block được gán vào một SM, và một SM có thể chứa nhiều block cùng lúc. (Nguồn: CUDA Programming Guide, mục 1.2)*

Chi tiết mô hình lập trình nằm ở mục 1.2; ở bài này ta chỉ cần nhớ: **kernel → grid → block → thread**, còn **SM version** (mục 4) quyết định binary nào chạy được trên phần cứng nào.

---

## 4. Compute Capability và phiên bản Streaming Multiprocessor

### 4.1. Định nghĩa

Mỗi GPU NVIDIA có một số **Compute Capability (CC)**, cho biết:

- **Tính năng** mà GPU hỗ trợ (ví dụ: kiểu dữ liệu, tính năng đồng bộ, tensor core, ...).
- Một số **tham số phần cứng** của GPU (số thanh ghi, bộ nhớ chia sẻ, ...).

CC được ghi dạng **`X.Y`**:

- `X` = major version
- `Y` = minor version

Ví dụ: **CC 12.0** có major = 12, minor = 0.

### 4.2. Ánh xạ sang SM version

CC **tương ứng trực tiếp** với phiên bản SM (Streaming Multiprocessor) trong GPU:

> GPU có CC 12.0 chứa các SM phiên bản **`sm_120`**.

Chính phiên bản này được dùng để **dán nhãn binary** (cubin) sau khi biên dịch. Khi lập trình viên nói "build cho `sm_86`", nghĩa là "build cho GPU Compute Capability 8.6".

### 4.3. Bảng tham khảo nhanh

| Compute Capability | SM version | Ví dụ GPU (tham khảo) |
|---|---|---|
| 8.0 | `sm_80` | NVIDIA A100 |
| 8.6 | `sm_86` | RTX 30 series, A10 |
| 8.9 | `sm_89` | RTX 40 series, L4, L40S |
| 9.0 | `sm_90` | H100, H200 |
| 10.0 | `sm_100` | B200 (Blackwell data center) |
| 12.0 | `sm_120` | RTX 50 series (Blackwell) |

> **Lưu ý:** bảng GPU chỉ mang tính tham khảo. Danh sách đầy đủ luôn được NVIDIA cập nhật tại trang *CUDA GPU Compute Capability*.

### 4.4. Truy vấn Compute Capability

Có nhiều cách:

```bash
# Cách nhanh nhất với driver mới
nvidia-smi --query-gpu=name,compute_cap --format=csv
```

```cpp
// C++ với CUDA Runtime API
#include <cuda_runtime.h>
#include <cstdio>

int main() {
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    std::printf("GPU       : %s\n", prop.name);
    std::printf("CC        : %d.%d\n", prop.major, prop.minor);
    std::printf("SM count  : %d\n", prop.multiProcessorCount);
    return 0;
}
```

```bash
nvcc query_cc.cu -o query_cc && ./query_cc
```

Ngoài ra có thể dùng **deviceQuery** trong CUDA Samples, hoặc API tương ứng của ngôn ngữ (ví dụ `torch.cuda.get_device_capability()` với PyTorch).

> **Ghi chú giảng dạy:** CC **không phải** số hiệu model GPU và cũng **không phải** phiên bản driver. Đây là lỗi nhận thức phổ biến của người mới.

---

## 5. NVIDIA Driver — "hệ điều hành" của GPU

**NVIDIA Driver** có thể coi như **hệ điều hành của GPU**. Đây là thành phần phần mềm **bắt buộc** phải cài trên hệ điều hành của host, cần thiết cho **mọi** mục đích sử dụng GPU, kể cả hiển thị và đồ họa.

Các điểm cần nhớ:

- Driver là **nền tảng** của CUDA platform.
- Ngoài CUDA, driver còn cung cấp mọi phương thức khác để dùng GPU: **Vulkan**, **Direct3D**, ...
- Driver có phiên bản riêng, ví dụ **r580**.
- Driver là sản phẩm **tách biệt** với CUDA Toolkit.

```text
Ứng dụng CUDA ──► CUDA Toolkit ──► Driver API ──► NVIDIA Driver ──► GPU
Ứng dụng Vulkan/D3D ─────────────────────────────► NVIDIA Driver ──► GPU
```

**Hệ quả thực tế:** nâng cấp CUDA Toolkit lên bản mới có thể yêu cầu driver tối thiểu mới hơn. Tài liệu **CUDA Compatibility** quy định chi tiết ma trận tương thích giữa GPU, driver và Toolkit.

---

## 6. CUDA Toolkit và CUDA Runtime

### 6.1. CUDA Toolkit

**CUDA Toolkit** là tập hợp **thư viện, header và công cụ** để viết, build và phân tích phần mềm tận dụng GPU:

- Trình biên dịch **`nvcc`**.
- Thư viện toán học và tính toán: **cuBLAS, cuFFT, cuDNN, Thrust, CUB**, ...
- Công cụ phân tích/profiling: **Nsight Systems, Nsight Compute**, ...
- Công cụ kiểm tra binary: **`cuobjdump`**, **`nvdisasm`**, ...
- **CUDA Runtime** và các header đi kèm.

Đây là **sản phẩm phần mềm riêng**, không nằm trong driver.

### 6.2. CUDA Runtime

**CUDA Runtime** là một thư viện đặc biệt của Toolkit, cung cấp:

- **API** (gọi là **CUDA Runtime API**) để làm các việc thường gặp: cấp phát bộ nhớ, sao chép dữ liệu giữa GPU ↔ GPU/CPU, khởi chạy kernel.
- **Language extensions** cho C++ (ví dụ cú pháp `<<<...>>>` để launch kernel, các từ khóa `__global__`, `__device__`).

### 6.3. Runtime API vs Driver API

**CUDA Runtime API được hiện thực bên trên một API cấp thấp hơn** gọi là **CUDA Driver API** — API do NVIDIA Driver cung cấp.

| Tiêu chí | CUDA Runtime API | CUDA Driver API |
|---|---|---|
| Thư viện | `cudart` (trong Toolkit) | `libcuda` (trong Driver) |
| Header | `cuda_runtime.h` | `cuda.h` |
| Mức trừu tượng | Cao, tiện dụng | Thấp, chi tiết |
| Khởi tạo | Tự động (implicit) | Tường minh: `cuInit`, context |
| Cấp phát bộ nhớ | `cudaMalloc` | `cuMemAlloc` |
| Sao chép | `cudaMemcpy` | `cuMemcpyHtoD`, ... |
| Launch kernel | `kernel<<<grid, block>>>()` | `cuLaunchKernel(...)` |
| Liên kết | `-lcudart` | `-lcuda` |
| Tính năng | Đa số tính năng phổ biến | **Một số tính năng chỉ có ở Driver API** |

Điểm quan trọng:

- **Mọi chức năng của Runtime API đều có thể làm được bằng Driver API** (vì Runtime được xây trên Driver API).
- **Một số tính năng chỉ tồn tại ở Driver API** (ví dụ một số điều khiển cấp context/module/JIT).
- Ứng dụng có thể dùng **một trong hai**, hoặc **cả hai xen kẽ** (interoperability).

Tài liệu tham chiếu:

- Runtime API: https://docs.nvidia.com/cuda/cuda-runtime-api/index.html
- Driver API: https://docs.nvidia.com/cuda/cuda-driver-api/index.html

> **Ví dụ trực quan:** Runtime API giống "thư viện bậc cao" (như `std::vector`), Driver API giống "system call" (như `mmap`). Dùng Runtime API cho hầu hết công việc; hạ xuống Driver API khi cần kiểm soát chi tiết.

---

## 7. PTX — kiến trúc tập lệnh ảo

### 7.1. PTX là gì?

**Parallel Thread Execution (PTX)** là **kiến trúc tập lệnh ảo (virtual ISA)** — một lớp "vô hình" nhưng nền tảng của CUDA platform.

- PTX là **hợp ngữ bậc cao** (high-level assembly) cho GPU NVIDIA.
- PTX tạo **lớp trừu tượng** trên **ISA vật lý** của phần cứng GPU thật.
- Có thể viết ứng dụng **trực tiếp bằng PTX**, nhưng thường **không cần thiết** và làm tăng độ phức tạp.
- Các DSL và compiler của ngôn ngữ bậc cao có thể **sinh PTX như IR** (intermediate representation), rồi dùng công cụ **offline** hoặc **JIT** của NVIDIA để tạo binary GPU thực thi.

Nhờ vậy, nền tảng CUDA có thể được lập trình từ **nhiều ngôn ngữ khác ngoài các ngôn ngữ mà công cụ NVIDIA hỗ trợ trực tiếp** (như `nvcc`).

### 7.2. Phiên bản PTX

PTX là ISA ảo **có phiên bản**, tương ứng với Compute Capability:

> PTX hỗ trợ đầy đủ tính năng của CC 8.0 được gọi là **`compute_80`**.

Tài liệu đầy đủ: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html

### 7.3. Ẩn dụ

| Khái niệm CUDA | Tương tự |
|---|---|
| PTX | Bytecode Java (`.class`) — chạy được trên nhiều nền tảng qua JIT |
| Cubin | Mã máy native của từng kiến trúc (như `.so`/`.dll` đã biên dịch) |
| Fatbin | "Universal binary" chứa nhiều biến thể cho nhiều kiến trúc |

---

## 8. Cubin và Fatbin

### 8.1. Quy trình biên dịch

Ứng dụng CUDA thường viết bằng ngôn ngữ bậc cao như C++:

```text
Mã C++ CUDA
    │  nvcc (front-end)
    ▼
PTX (compute_XX)
    │  ptxas (assembler, offline hoặc JIT)
    ▼
Cubin (sm_XX)  ← binary thật cho GPU vật lý
```

- **Cubin** = **CUDA binary**: binary thật cho một **SM version cụ thể**, ví dụ `sm_120`.
- Executable/library chứa **cả mã CPU lẫn mã GPU**.
- Mã GPU được lưu trong một container gọi là **fatbin**.

### 8.2. Fatbin chứa gì?

Fatbin có thể chứa:

- **Nhiều cubin** cho nhiều kiến trúc khác nhau (nhiều SM version).
- **Một hoặc nhiều phiên bản PTX** (dùng cho JIT — xem mục 10).

Khi ứng dụng chạy, mã GPU được nạp lên GPU cụ thể và **binary tốt nhất cho GPU đó trong fatbin** được sử dụng.

![Fatbin trong executable/library](images/fatbin.png)

*Hình 10 (nguồn NVIDIA): Binary của executable/library chứa cả mã CPU và container fatbin cho mã GPU. Fatbin có thể chứa **cubin** (binary GPU) và **PTX** (ISA ảo). PTX có thể được **JIT compile** cho các kiến trúc tương lai.*

Ví dụ nội dung một fatbin:

```text
app (executable)
├── CPU code (x86-64)
└── fatbin
    ├── cubin sm_80
    ├── cubin sm_90
    └── PTX compute_90   ← dự phòng cho GPU tương lai
```

Có thể kiểm tra bằng công cụ:

```bash
cuobjdump -lelf app     # liệt kê các cubin
cuobjdump -lptx app     # liệt kê các PTX
cuobjdump -sass app     # xem mã SASS (assembly thật của GPU)
```

---

## 9. Tương thích nhị phân (Binary Compatibility)

NVIDIA **chỉ đảm bảo tương thích nhị phân trong những trường hợp nhất định**:

### 9.1. Quy tắc

1. **Trong cùng major version CC**: GPU có minor CC **lớn hơn hoặc bằng** phiên bản cubin được build thì **nạp và chạy được** cubin đó.
2. **Khác major version CC**: **KHÔNG** tương thích nhị phân.

### 9.2. Ví dụ

Cubin build cho **CC 8.6** (`sm_86`):

| GPU đích | Chạy được? | Lý do |
|---|---|---|
| CC 8.6 (`sm_86`) | ✅ | Cùng major, minor bằng |
| CC 8.9 (`sm_89`) | ✅ | Cùng major, minor lớn hơn |
| CC 8.0 (`sm_80`) | ❌ | Cùng major nhưng minor nhỏ hơn (0 < 6) |
| CC 9.0 (`sm_90`) | ❌ | Khác major (9 ≠ 8) |
| CC 12.0 (`sm_120`) | ❌ | Khác major |

> **Quy tắc nhớ:** *"Cùng họ thì tiến được, khác họ thì không."* (8.x chạy được 8.y với y ≥ x; 8.x không chạy trên 9.x).

> **Từ CC 10.0 trở đi:** trong cùng một GPU family, driver còn hỗ trợ **off-target finalization** cho cubin (mục 11), nên khả năng chạy thực tế có thể rộng hơn quy tắc minor ≥ nêu trên. Quy tắc nền tảng vẫn giữ nguyên: **khác major thì không tương thích nhị phân**.

### 9.3. Lưu ý quan trọng

- Tương thích nhị phân **chỉ được đảm bảo cho binary do công cụ NVIDIA tạo ra** (như `nvcc`).
- **Không hỗ trợ** việc tự chỉnh sửa hoặc tự sinh binary cho GPU NVIDIA.
- Mọi bảo đảm tương thích **mất hiệu lực nếu binary bị sửa đổi** dưới bất kỳ hình thức nào.

---

## 10. Tương thích PTX và biên dịch Just-in-Time

### 10.1. Tương thích PTX

Khi ứng dụng lưu **phiên bản PTX** của mã GPU, PTX đó có thể được **JIT compile tại runtime** cho **mọi Compute Capability bằng hoặc cao hơn** CC của PTX.

Ví dụ:

> Ứng dụng chứa PTX `compute_80` → có thể JIT compile cho các SM đời sau, như `sm_120`, ngay khi chạy.

Điều này mang lại **tương thích tiến (forward compatibility)** với GPU tương lai mà **không cần build lại** ứng dụng/thư viện.

### 10.2. Just-in-Time Compilation (JIT)

**JIT compilation** là việc **device driver biên dịch PTX → binary** tại thời điểm ứng dụng nạp PTX.

Ưu điểm:

- Chạy được trên thiết bị **chưa tồn tại** lúc biên dịch ứng dụng.
- Hưởng lợi từ **cải tiến compiler** trong driver mới.

Nhược điểm:

- **Tăng thời gian nạp ứng dụng**.

### 10.3. Compute cache

Khi driver JIT compile PTX, nó **tự động cache** bản binary sinh ra để tránh biên dịch lại ở các lần chạy sau:

- Cache gọi là **compute cache**.
- Cache **tự động bị vô hiệu hóa khi driver được nâng cấp**, để ứng dụng hưởng cải tiến của JIT compiler mới.

### 10.4. Kiểm soát JIT

- Cách thức và thời điểm JIT đã được **nới lỏng** so với các bản CUDA đầu tiên → linh hoạt hơn (xem **Lazy Loading**, mục 4.9 của guide).
- Có các **biến môi trường** điều khiển hành vi JIT (mục 5.2 *CUDA Environment Variables*).
- **NVRTC**: thư viện biên dịch runtime cho CUDA C++, cho phép biên dịch mã C++ device → PTX **ngay tại runtime** (thay vì dùng `nvcc` offline).

### 10.5. Bảng so sánh nhanh

| | Cubin (binary) | PTX (virtual ISA) |
|---|---|---|
| Bản chất | Mã máy cho SM cụ thể | Hợp ngữ ảo có phiên bản |
| Tương thích | Cùng major, minor ≥ | Mọi CC ≥ CC của PTX |
| Cần JIT? | Không (trừ CC 10.0+ off-target) | Có |
| Thời gian nạp | Nhanh | Chậm hơn (lần đầu) |
| Chạy GPU tương lai | Không | Có |
| Kích thước | Lớn hơn (mỗi kiến trúc) | Nhỏ, dùng chung |

---

## 11. Binary Finalization (từ Compute Capability 10.0)

### 11.1. Bối cảnh

Từ **Compute Capability 10.0**, tương thích nhị phân **trong cùng một GPU family** được **quản lý bởi phần mềm** (NVIDIA driver).

- Cubin cho CC 10.0+ dùng **định dạng mở rộng** để hỗ trợ tương thích trong family.
- Binary được **finalize** cho một kiến trúc đích có thể:
  - Chạy **trực tiếp** trên kiến trúc đó (**on-target**), hoặc
  - Được **re-finalize tại runtime** cho GPU khác **được đảm bảo tương thích nhị phân**.
- Cubin cho **CC 9.x trở về trước KHÔNG** đủ điều kiện re-finalize tại runtime.

### 11.2. Off-target finalization / off-target execution

Khi cubin CC 10.0+ được tạo cho kiến trúc A nhưng nạp trên kiến trúc B **tương thích trong cùng GPU family**:

- Driver thực hiện **just-in-time finalization** để "buộc" cubin vào kiến trúc GPU đích.
- Quá trình này gọi là **off-target finalization**.
- Kết quả: **off-target execution** — cubin chạy trên kiến trúc khác trong cùng family.

Khi cubin nạp đúng kiến trúc đã tạo → **on-target execution**, **không cần finalization thêm**.

### 11.3. Phân biệt với PTX JIT

| | PTX JIT compilation | Off-target finalization |
|---|---|---|
| Đầu vào | PTX (ISA ảo) | Cubin đã finalize cho kiến trúc khác |
| Công việc | Biên dịch PTX → binary hoàn chỉnh | Re-finalize cubin cho kiến trúc đích |
| Chi phí | **Đắt** | **Rẻ hơn đáng kể**, nhưng vẫn tăng thời gian nạp so với on-target |
| Áp dụng | Mọi CC ≥ CC của PTX | CC 10.0+ |

> **Cảnh báo:** đừng nhầm **just-in-time finalization** với **PTX JIT compilation**. Đây là hai cơ chế khác nhau.

### 11.4. Chi phí và cache

Chi phí off-target finalization phụ thuộc vào:

- **Lượng code** cần finalize.
- **Tài nguyên CPU host** sẵn có khi nạp module.
- **Mối quan hệ** giữa kiến trúc nguồn và kiến trúc đích.

Ứng dụng nạp **module lớn** hoặc **nhiều module** có thể thấy **thời gian khởi động tăng** khi cubin được finalize off-target.

Tương tự PTX JIT, driver **có thể cache** kết quả off-target finalization để tránh lặp lại ở các lần chạy sau. Cache được điều khiển bởi **cùng nhóm biến môi trường cache** của CUDA (mục 5.2.2 của guide).

---

## 12. Lazy Function Finalization (LFF)

### 12.1. Cơ chế

**Lazy Function Finalization (LFF)** được **bật mặc định** cho off-target finalization.

- Thay vì finalize **toàn bộ cubin** ngay khi nạp, driver **chờ đến khi kernel được launch**.
- Khi đó driver chỉ finalize **kernel đó** và **các device function mà nó có thể gọi**.

### 12.2. Khi nào có lợi?

**Có lợi** khi:

- Ứng dụng nạp **module lớn** nhưng chỉ dùng **một tập nhỏ kernel**.
- Ví dụ: link với thư viện lớn nhưng chỉ launch vài kernel.

**Không có lợi** khi:

- Ứng dụng dùng **hầu hết** các function trong module.

Lý do: **eager finalization** có thể dùng **nhiều CPU thread** và **kết quả được lưu vào compute cache**. Khi LFF hoạt động:

- **Finalization song song bị tắt**.
- **Caching bị tắt**.

### 12.3. So sánh LFF với eager finalization song song

```bash
# Tắt LFF → finalize eager (có thể song song + cache)
CUDA_DISABLE_FUNCTION_LAZY_FINALIZATION=1
# Số thread finalize (ví dụ 8)
CUDA_BINARY_LOADER_THREAD_COUNT=8
```

Tùy chọn tương đương ở **Driver API**:

```c
CU_JIT_BINARY_LOADER_THREAD_COUNT
```

Xem thêm **CUDA Environment Variables** (mục 5.2) để biết các điều khiển khác.

> **Mẹo thực hành:** nếu ứng dụng khởi động chậm do nạp module lớn, hãy thử đo với LFF bật (mặc định) và tắt (`CUDA_DISABLE_FUNCTION_LAZY_FINALIZATION=1` + tăng thread) để chọn cấu hình tốt hơn cho workload của bạn.

---

## 13. Tổng hợp: đường đi của một kernel

```mermaid
flowchart LR
    A["Mã CUDA C++ (.cu)"] -->|nvcc front-end| B["PTX compute_XX"]
    B -->|ptxas| C["Cubin sm_XX"]
    B -->|nhúng| D["Fatbin"]
    C -->|nhúng| D
    D --> E["Executable / Library<br/>(CPU code + fatbin)"]
    E --> F{"Nạp trên GPU nào?"}
    F -->|"Cubin khớp / tương thích"| G["Chạy trực tiếp"]
    F -->|"Không có cubin phù hợp,<br/>có PTX"| H["JIT compile từ PTX"]
    F -->|"CC 10.0+, khác kiến trúc<br/>cùng family"| I["Off-target finalization"]
    H --> J["Compute cache"]
    I --> J
```

Tóm tắt bằng lời:

1. `nvcc` biên dịch C++ → **PTX**.
2. `ptxas` (offline hoặc JIT) biên dịch PTX → **cubin**.
3. Cả cubin và PTX được đóng gói vào **fatbin**, nằm trong executable/library.
4. Khi chạy, driver chọn mã phù hợp:
   - Có **cubin** khớp/tương thích → chạy ngay.
   - Không có → **JIT compile PTX** (nếu có PTX).
   - CC 10.0+ cùng family → có thể **off-target finalization**.
5. Kết quả JIT/finalization có thể được **cache** để tái sử dụng.

---

## 14. Thực hành

### 14.1. Build cho một GPU cụ thể (chỉ cubin)

```bash
# Chỉ nhúng cubin sm_86
nvcc app.cu -gencode arch=compute_86,code=sm_86 -o app
```

Kết quả: chạy trên CC 8.6 và 8.9; **không** chạy trên 8.0 hay 9.x.

### 14.2. Build "an toàn" cho hiện tại + tương lai

```bash
# Nhúng cubin sm_86 + PTX compute_86
nvcc app.cu \
  -gencode arch=compute_86,code=sm_86 \
  -gencode arch=compute_86,code=compute_86 \
  -o app
```

Kết quả: chạy native trên 8.6/8.9; JIT cho GPU mới hơn (9.x, 10.x, 12.x, ...).

> `-arch=sm_86` là dạng viết tắt tương đương `-gencode arch=compute_86,code=sm_86` (chỉ cubin). Vì vậy nếu cần tương thích tiến, hãy chỉ định **cả PTX** bằng `-gencode` như trên.

### 14.3. Build cho nhiều kiến trúc

```bash
nvcc app.cu \
  -gencode arch=compute_80,code=sm_80 \
  -gencode arch=compute_90,code=sm_90 \
  -gencode arch=compute_90,code=compute_90 \
  -o app
```

### 14.4. Build cho GPU đang có trên máy

```bash
nvcc app.cu -arch=native -o app
```

### 14.5. Kiểm tra fatbin

```bash
cuobjdump -lelf app   # danh sách cubin
cuobjdump -lptx app   # danh sách PTX
```

### 14.6. Bài tập

1. Biên dịch một chương trình "Hello, CUDA" với 3 cấu hình: chỉ cubin, cubin + PTX, nhiều kiến trúc. Dùng `cuobjdump` để chỉ ra sự khác biệt trong fatbin.
2. Chạy `nvidia-smi --query-gpu=compute_cap` và xác định cờ `-gencode` phù hợp cho máy của bạn.
3. Giải thích vì sao một binary build `sm_86` không chạy được trên GPU CC 8.0 nhưng **cùng một binary** lại chạy được trên CC 8.9.

---

## 15. Những bẫy thường gặp

| Bẫy | Thực tế |
|---|---|
| "CC là số model GPU" | CC là phiên bản kiến trúc/tính năng, không phải model. |
| "Build `sm_86` là chạy mọi GPU mới" | Chỉ chạy cùng major với minor ≥ 6. Muốn chạy GPU mới cần PTX hoặc build thêm cubin. |
| "Cứ cài Toolkit mới là đủ" | Cần **driver** đủ mới; Toolkit và driver là hai sản phẩm riêng. |
| "Có PTX là không cần cubin" | PTX phải JIT → tăng thời gian nạp; cubin native vẫn nhanh nhất. |
| "Off-target finalization = PTX JIT" | Hai cơ chế khác nhau; off-target finalization rẻ hơn nhiều. |
| "Sửa binary cho tương thích" | Làm mất hiệu lực mọi bảo đảm tương thích; chỉ dùng công cụ NVIDIA. |
| "Runtime API và Driver API là một" | Runtime API nằm **trên** Driver API; một số tính năng chỉ có ở Driver API. |

---

## 16. Tóm tắt bài giảng

- **Nền tảng CUDA** = phần cứng GPU + NVIDIA Driver + CUDA Toolkit + Runtime + PTX + cubin/fatbin.
- **Compute Capability `X.Y`** xác định tính năng và tham số phần cứng; tương ứng **SM version `sm_XY`**.
- **NVIDIA Driver** là "hệ điều hành" của GPU, cần cho mọi ứng dụng GPU; **CUDA Toolkit** là bộ SDK riêng.
- **CUDA Runtime API** được xây trên **CUDA Driver API**; Runtime tiện dụng, Driver chi tiết và có thêm một số tính năng.
- **PTX** là ISA ảo có phiên bản (`compute_XY`), đóng vai trò lớp trung gian và cho phép **forward compatibility**.
- **Cubin** là binary cho một SM cụ thể; **fatbin** là container chứa nhiều cubin + PTX.
- **Tương thích nhị phân**: cùng major, minor ≥; **không** khác major.
- **PTX JIT**: biên dịch PTX tại runtime cho CC ≥; có **compute cache**.
- **CC 10.0+**: **off-target finalization** cho phép cubin chạy trên kiến trúc tương thích cùng family; **LFF** giảm thời gian nạp khi chỉ dùng ít kernel.
- Chọn cờ `nvcc` theo chiến lược triển khai: cubin cho hiệu năng, PTX cho tương thích tiến.

---

## 17. Câu hỏi ôn tập

1. **Compute Capability là gì?** Nêu ví dụ ánh xạ CC sang SM version.
2. **Cubin `sm_86`** chạy được trên những GPU nào? Vì sao không chạy trên `sm_90`?
3. **PTX `compute_80`** có chạy trên `sm_120` không? Cơ chế nào giúp điều đó?
4. Phân biệt **CUDA Runtime API** và **CUDA Driver API**. API nào nằm trên API nào?
5. **Fatbin** là gì? Nó có thể chứa những loại mã nào?
6. **JIT compilation** tăng/giảm điều gì? **Compute cache** hoạt động thế nào khi nâng cấp driver?
7. **Off-target finalization** là gì? Áp dụng từ CC nào? Khác gì PTX JIT?
8. **LFF** mặc định bật hay tắt? Khi nào nó có lợi, khi nào không?
9. Vì sao nên nhúng **cả cubin lẫn PTX** khi phát hành thư viện?
10. Nêu 3 biến môi trường/tùy chọn liên quan đến finalization và JIT trong bài.

<details>
<summary><strong>Đáp án gợi ý</strong></summary>

1. CC là số `X.Y` mô tả tính năng và tham số phần cứng của GPU; CC 12.0 ↔ các SM `sm_120`.
2. Chạy trên CC 8.6 và 8.9 (cùng major 8, minor ≥ 6). Không chạy `sm_90` vì khác major → không tương thích nhị phân.
3. Có, nhờ **PTX JIT**: driver biên dịch PTX `compute_80` cho kiến trúc đích `sm_120` tại runtime (CC đích ≥ CC của PTX).
4. Runtime API (`cudart`, `cuda_runtime.h`) cấp cao, tự động khởi tạo; Driver API (`libcuda`, `cuda.h`) cấp thấp, tường minh. Runtime API được hiện thực **trên** Driver API.
5. Fatbin là container mã GPU trong executable/library; chứa **cubin** cho nhiều SM version và/hoặc **PTX**.
6. JIT tăng thời gian nạp nhưng cho phép chạy GPU mới và hưởng cải tiến compiler; compute cache lưu binary đã JIT và **tự vô hiệu khi driver nâng cấp**.
7. Là việc driver re-finalize cubin (CC 10.0+) cho kiến trúc khác cùng GPU family; rẻ hơn PTX JIT nhưng vẫn tăng thời gian nạp; không áp dụng cho CC 9.x trở về trước.
8. LFF **bật mặc định** cho off-target finalization. Có lợi khi module lớn nhưng dùng ít kernel; không có lợi khi dùng hầu hết function (vì tắt finalization song song và caching).
9. Cubin cho hiệu năng và thời gian nạp nhanh trên GPU hiện có; PTX đảm bảo chạy được trên GPU tương lai mà không cần build lại.
10. `CUDA_DISABLE_FUNCTION_LAZY_FINALIZATION`, `CUDA_BINARY_LOADER_THREAD_COUNT`, `CU_JIT_BINARY_LOADER_THREAD_COUNT` (ngoài ra nhóm biến cache của CUDA).

</details>

---

## 18. Thuật ngữ

| Thuật ngữ | Giải thích |
|---|---|
| **Compute Capability (CC)** | Số `X.Y` mô tả tính năng và tham số phần cứng của GPU. |
| **SM (Streaming Multiprocessor)** | Đơn vị xử lý chính trong GPU; phiên bản gắn với CC (`sm_XY`). |
| **NVIDIA Driver** | Phần mềm nền tảng cho mọi sử dụng GPU; "hệ điều hành" của GPU. |
| **CUDA Toolkit** | Bộ thư viện, header, công cụ để phát triển ứng dụng CUDA. |
| **CUDA Runtime** | Thư viện cung cấp Runtime API + language extensions. |
| **CUDA Runtime API** | API cấp cao (`cudaMalloc`, `<<<>>>`, ...), xây trên Driver API. |
| **CUDA Driver API** | API cấp thấp do driver cung cấp (`cuInit`, `cuLaunchKernel`, ...). |
| **PTX** | Parallel Thread Execution — ISA ảo, hợp ngữ bậc cao có phiên bản. |
| **Cubin** | CUDA binary — mã máy cho một SM version cụ thể. |
| **Fatbin** | Container chứa nhiều cubin và/hoặc PTX trong executable/library. |
| **JIT** | Just-in-Time compilation — biên dịch PTX tại runtime. |
| **Compute cache** | Cache binary do JIT sinh ra; vô hiệu khi driver nâng cấp. |
| **Binary finalization** | Bước gắn cubin với kiến trúc đích; từ CC 10.0 có thể re-finalize tại runtime. |
| **On-target / Off-target** | Chạy đúng kiến trúc đã build / chạy trên kiến trúc tương thích khác cùng family. |
| **LFF** | Lazy Function Finalization — finalize từng kernel khi được launch. |
| **NVRTC** | Thư viện biên dịch CUDA C++ → PTX tại runtime. |

---

## 19. Tài liệu tham khảo

1. NVIDIA, *CUDA Programming Guide v13.5*, §1.3 The CUDA platform — https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/cuda-platform.html
2. NVIDIA, *CUDA Programming Guide*, §1.2 Programming Model — https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html
3. NVIDIA, *CUDA Programming Guide*, §5.1 Compute Capabilities — https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html
4. NVIDIA, *CUDA Programming Guide*, §5.2 Environment Variables — https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html
5. NVIDIA, *CUDA Runtime API* — https://docs.nvidia.com/cuda/cuda-runtime-api/index.html
6. NVIDIA, *CUDA Driver API* — https://docs.nvidia.com/cuda/cuda-driver-api/index.html
7. NVIDIA, *PTX ISA* — https://docs.nvidia.com/cuda/parallel-thread-execution/index.html
8. NVIDIA, *CUDA Compatibility* — https://docs.nvidia.com/deploy/cuda-compatibility/index.html
9. NVIDIA, *CUDA GPU Compute Capability* — https://developer.nvidia.com/cuda-gpus
10. NVIDIA, *CUDA Programming Guide*, §2.7 NVCC — https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/nvcc.html
