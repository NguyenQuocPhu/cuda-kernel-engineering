# Bài giảng 1.2 — Mô hình lập trình CUDA

| | |
|---|---|
| **Nguồn** | NVIDIA CUDA Programming Guide v13.5 — §1.2 *Programming Model* |
| **URL gốc** | https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html |
| **Hình ảnh** | 8 hình: hệ CPU–GPU, grid, lập lịch block, cluster, warp, tile |
| **Dữ liệu crawl** | `data/source.html`, `data/source.txt`, `data/metadata.json` |
| **Bản trình bày** | `index.html` |
| **Thời lượng gợi ý** | 90 phút (60 phút lý thuyết + 30 phút thảo luận) |
| **Đối tượng** | Người mới bắt đầu CUDA; chưa cần biết C++ CUDA |
| **Biên soạn** | 22/11/2026 |

---

## 1. Mục tiêu học tập

Sau bài giảng này, người học có thể:

1. Giải thích **host**, **device**, **host code**, **device code**, **kernel** và lý do CUDA dùng mô hình **hệ không đồng nhất**.
2. Mô tả phần cứng GPU ở mức khái niệm: **SM**, **GPC**, **register file**, **unified data cache**, **global memory**.
3. Phân biệt **thread**, **thread block**, **grid**, **warp** và **cluster**; đọc được **execution configuration**.
4. Giải thích vì sao **các block không được phụ thuộc thứ tự** và điều đó ảnh hưởng gì đến thuật toán.
5. Hiểu **SIMT**, **warp divergence**, và vì sao block size nên là bội số của 32.
6. Nhận diện mô hình **tile**: array vs tile, tile space, load/store, quan hệ với SIMT.
7. Phân biệt các không gian bộ nhớ: **global, shared, register, local, constant, L1/L2**, **unified memory**.
8. Áp dụng mô hình vào một kernel vector add và một bài toán 2D.

> **Cách học:** bài này là “bản đồ”. Đừng cố nhớ hết thuật ngữ ngay. Hãy giữ ba câu hỏi: *việc gì chạy trên CPU? việc gì chạy trên GPU? dữ liệu nằm ở đâu?* Mọi khái niệm còn lại xoay quanh ba câu đó.

---

## 2. Hệ không đồng nhất: CPU và GPU là hai bộ xử lý riêng

CUDA được thiết kế cho **heterogeneous computing system** — hệ có cả CPU và GPU.

| Thuật ngữ | Ý nghĩa |
|---|---|
| **Host** | CPU và bộ nhớ gắn trực tiếp với nó |
| **Host memory** | DRAM của hệ thống, CPU truy cập trực tiếp |
| **Device** | GPU và bộ nhớ gắn trực tiếp với nó |
| **Device memory** | DRAM của GPU (global memory) |
| **Host code** | Code chạy trên CPU |
| **Device code** | Code chạy trên GPU |
| **Kernel** | Hàm được gọi để chạy trên GPU |
| **Launch** | Hành động khởi chạy kernel |

Điểm quan trọng:

- Ứng dụng CUDA **luôn bắt đầu trên CPU**.
- Host code dùng CUDA API để **copy dữ liệu**, **launch kernel**, **chờ**.
- CPU và GPU có thể **chạy đồng thời**; hiệu năng tốt thường đến từ việc dùng cả hai, không phải chỉ đẩy mọi thứ sang GPU.
- Kernel launch tạo ra **rất nhiều thread** chạy cùng một kernel code trên GPU.

![Sơ đồ hệ CPU–GPU](images/web/gpu-cpu-system-diagram.png)

*Hình 2: GPU gồm nhiều SM, mỗi SM có nhiều functional unit; các SM nhóm thành GPC. GPU nối với GPU DRAM; CPU có core và memory controller nối system DRAM. CPU–GPU nối qua PCIe hoặc NVLink. (Nguồn: CUDA Programming Guide, §1.2)*

> **Ẩn dụ:** CPU là người điều phối và xử lý các việc phức tạp, tuần tự; GPU là một đội ngũ rất đông người làm các việc giống nhau trên nhiều dữ liệu. Kernel là “bản hướng dẫn” cho cả đội.

---

## 3. Phần cứng GPU ở mức khái niệm

Với lập trình CUDA, có thể hình dung GPU như sau:

```text
GPU
├── GPC 0
│   ├── SM 0
│   │   ├── register file
│   │   ├── unified data cache (shared memory + L1)
│   │   └── functional units
│   ├── SM 1
│   └── ...
├── GPC 1
└── ...
└── GPU DRAM (global memory)
```

- **SM (Streaming Multiprocessor)**: đơn vị xử lý chính; chứa register file, unified data cache và các functional unit.
- **GPC (Graphics Processing Cluster)**: nhóm các SM.
- **Unified data cache**: chia sẻ vật lý giữa **shared memory** và **L1 cache**; có thể cấu hình tỷ lệ tại runtime.
- **GPU DRAM**: bộ nhớ toàn cục, dung lượng lớn, bandwidth cao nhưng latency cao hơn on-chip.

> **Ghi chú:** cách bố trí vật lý có thể khác giữa các kiến trúc, nhưng **mô hình lập trình** vẫn đúng. Code không nên phụ thuộc vào layout vật lý cụ thể.

---

## 4. Thread, thread block và grid

### 4.1. Ba mức tổ chức

- **Thread**: đơn vị thực thi nhỏ nhất.
- **Thread block**: nhóm thread; tất cả thread trong block chạy trên **cùng một SM**.
- **Grid**: tập hợp các thread block của một kernel launch.

Tất cả block trong một grid có **cùng kích thước**.

![Grid của thread block](images/web/grid-of-thread-blocks.png)

*Hình 3: Grid gồm nhiều thread block; mỗi mũi tên tượng trưng cho một thread (số lượng không theo tỷ lệ). (Nguồn: CUDA Programming Guide, §1.2)*

Grid và block có thể **1, 2 hoặc 3 chiều**. Số chiều giúp ánh xạ thread vào dữ liệu tự nhiên hơn (vector, ảnh, tensor).

### 4.2. Execution configuration

Khi launch, cần chỉ định:

```cpp
kernel<<<gridDim, blockDim>>>(...);
```

- `gridDim`: số block mỗi chiều.
- `blockDim`: số thread mỗi block.
- Có thể thêm cluster size, stream, shared memory, cấu hình SM (các phần sau).

Trong kernel, mỗi thread xác định vị trí qua các biến built-in:

| Biến | Ý nghĩa |
|---|---|
| `threadIdx` | Chỉ số thread trong block |
| `blockIdx` | Chỉ số block trong grid |
| `blockDim` | Kích thước block |
| `gridDim` | Kích thước grid |

Ví dụ 1D:

```cpp
int i = blockIdx.x * blockDim.x + threadIdx.x;
```

Ví dụ 2D:

```cpp
int col = blockIdx.x * blockDim.x + threadIdx.x;
int row = blockIdx.y * blockDim.y + threadIdx.y;
```

### 4.3. Block chạy trên một SM

- Mọi thread của một block chạy trên **một SM**.
- Nhờ vậy, các thread trong block có thể **chia sẻ shared memory** và **đồng bộ** hiệu quả.
- Một grid có thể có hàng triệu block, trong khi GPU chỉ có vài chục đến vài trăm SM.

---

## 5. Lập lịch block: quy tắc “không phụ thuộc thứ tự”

Khi kernel chạy, scheduler gán các block vào SM. **Không có bảo đảm** về thứ tự block nào lên SM nào, block nào chạy trước.

![Lập lịch thread block](images/web/thread-block-scheduling.png)

*Hình 4: Mỗi SM có một hoặc nhiều block active; không có bảo đảm thứ tự gán block từ grid vào SM. (Nguồn: CUDA Programming Guide, §1.2)*

Hệ quả lập trình:

1. **Không được giả định** block 0 chạy trước block 1.
2. **Không được đồng bộ** giữa các block trong cùng grid bằng `__syncthreads()` (chỉ trong block).
3. Một block **không được chờ** kết quả của block khác — vì block kia có thể chưa được schedule.
4. Thuật toán phải đúng khi các block chạy **song song hoặc tuần tự theo bất kỳ thứ tự nào**.

> **Đây là điểm khó nhất của tư duy CUDA.** Nếu thuật toán của bạn cần “block trước ghi xong thì block sau mới đọc”, bạn cần chia lại bài toán, dùng nhiều kernel launch, hoặc cơ chế đồng bộ cấp cao hơn (cluster/cooperative groups).

### 5.1. Hệ quả về thiết kế

- Chia dữ liệu thành các phần **độc lập** cho từng block.
- Nếu cần giảm nhiều bước, dùng **nhiều kernel** nối tiếp (mỗi kernel là một barrier toàn grid).
- Nếu cần trao đổi giữa các block, dùng **atomic** hoặc **cluster** (giới hạn trong một GPC).

---

## 6. Warp và SIMT

### 6.1. Warp là gì?

Trong một block, các thread được nhóm thành **warp**, thường **32 thread**.

- Mỗi thread trong warp có một **lane** (0–31).
- Cả warp thực thi **cùng một instruction** tại một thời điểm.
- Mỗi thread vẫn có **state riêng** (register, local memory) và có thể đi nhánh riêng.

### 6.2. Warp divergence

Nếu các thread trong warp rẽ nhánh khác nhau:

- Các lane đi nhánh A chạy trước; các lane đi nhánh B bị **mask** (tắt tạm thời).
- Sau đó nhánh B chạy; các lane A bị mask.
- Hiện tượng này gọi là **warp divergence**.

![Warp divergence](images/web/active-warp-lanes.png)

*Hình 7: Chỉ các thread có chỉ số chẵn chạy thân `if`; các thread còn lại bị mask trong lúc đó. (Nguồn: CUDA Programming Guide, §1.2)*

Hệ quả:

- Hiệu năng cao nhất khi các thread trong warp đi **cùng control flow**.
- Block size nên là **bội số của 32** để không có warp cuối bị lãng phí lane.
- SIMT khác SIMD: SIMT cho phép mỗi thread có control flow riêng; SIMD có một control flow chung.

> **Lưu ý:** không nên lợi dụng chi tiết hardware về cách mask lane. Hãy viết theo mô hình SIMT; tối ưu divergence bằng cách tổ chức dữ liệu và điều kiện.

---

## 7. Cluster: nhóm block trên một GPC (CC 9.0+)

Từ **Compute Capability 9.0**, CUDA có thêm **thread block cluster**:

- Cluster là nhóm các thread block, có thể 1/2/3 chiều.
- Tất cả block trong cluster được **schedule đồng thời trên một GPC**.
- Các block trong cluster có thể **đồng bộ** và **chia sẻ shared memory của nhau** (distributed shared memory).
- Kích thước cluster tối đa phụ thuộc phần cứng.

![Grid và cluster](images/web/grid-of-clusters.png)

*Hình 5: Các block giữ nguyên vị trí trong grid, đồng thời có vị trí trong cluster. (Nguồn: CUDA Programming Guide, §1.2)*

![Lập lịch cluster](images/web/thread-block-scheduling-with-clusters.png)

*Hình 6: Các block của cluster được xếp theo hình dạng cluster trong grid và chạy đồng thời trên SM của một GPC. (Nguồn: CUDA Programming Guide, §1.2)*

Cluster hữu ích khi thuật toán cần trao đổi dữ liệu giữa các block gần nhau, ví dụ histogram lớn hoặc stencil nhiều bước. Nhưng nó **không phải** cơ chế đồng bộ toàn grid.

---

## 8. Tile programming: nghĩ ở mức block

Ngoài SIMT, CUDA hỗ trợ **tile programming**:

- Lập trình viên viết code ở mức **cả block**, thao tác trên các **tile** đa chiều.
- Compiler ánh xạ thao tác tile xuống từng thread trong block.
- Grid vẫn là grid của các block; số thread/block do compiler quyết định dựa trên tile operations.

![SIMT và Tile](images/web/tile-simt.png)

*Hình 8: Góc nhìn của lập trình viên trong SIMT (viết theo từng thread) và Tile (viết theo block, thao tác trên tile). (Nguồn: CUDA Programming Guide, §1.2)*

### 8.1. Array và tile

| | Array | Tile |
|---|---|---|
| Nơi tồn tại | Device memory | Trong tile code, local với block |
| Tính chất | Mutable | Immutable (mỗi op tạo tile mới) |
| Shape | Có thể runtime | Phải biết compile-time |
| Kích thước chiều | Bất kỳ | Phải là lũy thừa của 2 |
| Truyền vào kernel | Có | Không |

### 8.2. Tile space và load/store

Array được “chia” thành grid các tile không chồng lấn. Một **tile-space index** xác định tile cần load/store.

![Tile space](images/web/tile-data-movement.png)

*Hình 9: Array (M,N) chia thành tile (tm,tn); load tại (i,j) trả về tile tương ứng; biên ngoài array có thể được zero-pad; store ghi tile trở lại. (Nguồn: CUDA Programming Guide, §1.2)*

- Load: array → tile.
- Store: tile → array.
- Biên: quy định cách xử lý phần tử ngoài array (ví dụ zero).
- Gather/scatter: đọc/ghi vị trí bất kỳ.

### 8.3. Quan hệ với SIMT

- Tile và SIMT **cùng tồn tại**; có thể dùng cả hai trong một ứng dụng.
- Tile không thay thế SIMT; SIMT vẫn cần cho điều khiển chi tiết.
- Cả hai dùng chung SM, block, grid và các không gian bộ nhớ.

> **Cảnh báo:** đừng nhầm **block** (đơn vị thực thi) với **tile** (đơn vị dữ liệu). Một block có thể tạo và xử lý nhiều tile khác shape/type.

---

## 9. Bộ nhớ GPU

### 9.1. Global memory và system memory

- **Global memory**: DRAM gắn với GPU, mọi SM truy cập được.
- **System/host memory**: DRAM gắn với CPU.
- Trong hệ nhiều GPU, mỗi GPU có DRAM riêng.

GPU dùng **virtual memory**; trên các hệ hiện nay, CPU và GPU chia sẻ **unified virtual address space**. Một địa chỉ ảo xác định được nó thuộc CPU hay GPU nào.

### 9.2. Locality domain

Một **locality domain** là tập con GPU memory + SM. GPU lớn có thể có nhiều locality domain. Đặt memory và compute trong cùng domain có thể tăng hiệu năng; đây là **tính năng hiệu năng**, không ảnh hưởng tính đúng đắn.

### 9.3. On-chip memory

- **Register file**: biến thread-local, compiler quản lý.
- **Shared memory**: dùng chung trong block/cluster; nằm trên SM; nhanh hơn global.
- **L1 cache**: một phần của unified data cache trên SM.
- **L2 cache**: dùng chung cho mọi SM.
- **Constant cache**: cache cho constant memory/ kernel parameters.

Nếu số register cần cho một block vượt quá register file của SM, kernel **không launch được**; phải giảm thread/block hoặc register/thread.

### 9.4. Unified memory

- Cho phép allocation truy cập từ CPU hoặc GPU.
- Runtime/hardware di chuyển dữ liệu khi cần.
- Hiệu năng tốt nhất khi **hạn chế migration** và truy cập dữ liệu từ bộ xử lý gắn trực tiếp.

> **Ẩn dụ bộ nhớ:** global memory là kho hàng lớn; shared memory là bàn làm việc chung của một nhóm; register là giấy nháp riêng của từng người. Bài toán tối ưu là giảm số lần chạy ra kho.

---

## 10. Ví dụ: vector add từ ý tưởng đến thread

### 10.1. Bài toán

`C[i] = A[i] + B[i]` với `n` phần tử.

### 10.2. Ánh xạ

- Mỗi thread xử lý một phần tử.
- Block 256 thread.
- Grid `ceil(n/256)` block.

```cpp
__global__ void vecAdd(const float* A, const float* B, float* C, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        C[i] = A[i] + B[i];
    }
}

int main()
{
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    vecAdd<<<blocks, threads>>>(A, B, C, n);
    cudaDeviceSynchronize();
}
```

### 10.3. Điều gì đang diễn ra?

1. CPU cấp phát/copy dữ liệu (nếu cần).
2. CPU launch kernel với `blocks × threads` thread.
3. GPU chia block cho các SM; mỗi block chạy trên một SM.
4. Trong mỗi block, thread được chia thành warp 32 lane.
5. Mỗi thread tính `i`, kiểm tra biên, đọc A/B, ghi C.
6. Host đồng bộ (nếu cần) rồi đọc kết quả.

### 10.4. Mở rộng 2D

Với ảnh/ma trận:

```cpp
int col = blockIdx.x * blockDim.x + threadIdx.x;
int row = blockIdx.y * blockDim.y + threadIdx.y;
if (row < rows && col < cols) {
    out[row * cols + col] = in[row * cols + col];
}
```

Chọn block `16×16` hoặc `32×8` để tổng thread là bội số của 32 và phù hợp dữ liệu.

---

## 11. Bẫy thường gặp

| Bẫy | Thực tế |
|---|---|
| Giả định block chạy theo thứ tự | Không có bảo đảm; thuật toán phải độc lập thứ tự. |
| Dùng `__syncthreads()` giữa các block | Chỉ đồng bộ trong một block. |
| Block size không phải bội số 32 | Warp cuối lãng phí lane; hiệu năng giảm. |
| Nghĩ block = tile | Block là đơn vị thực thi; tile là đơn vị dữ liệu. |
| Nghĩ shared memory là toàn grid | Shared memory thuộc block (hoặc cluster với DSMEM). |
| Nghĩ unified memory miễn phí | Migration/page fault vẫn tốn chi phí. |
| Tăng thread vô hạn | Bị giới hạn bởi register, shared memory, occupancy. |
| Quên kiểm tra biên | Grid thừa thread ở block cuối. |

---

## 12. Tóm tắt

- **Host** = CPU + host memory; **device** = GPU + device memory; ứng dụng bắt đầu trên CPU.
- **Kernel** là hàm chạy trên GPU, launch với **grid × block**.
- **Thread → block → grid**; block chạy trên một SM; không có thứ tự block.
- **Warp** = 32 thread; SIMT; divergence làm giảm hiệu năng; block size nên là bội số 32.
- **Cluster** (CC 9.0+) nhóm block trên một GPC; hỗ trợ DSMEM và sync cấp cluster.
- **Tile** là mô hình block-level: tile bất biến, shape compile-time, lũy thừa 2; array vs tile.
- **Bộ nhớ**: global, shared, register, local, constant, L1/L2; unified memory; locality domain.
- **Quy tắc vàng:** các block phải độc lập thứ tự; dữ liệu phải nằm đúng nơi; warp nên đi cùng nhánh.

---

## 13. Câu hỏi ôn tập

1. Host và device là gì? Vì sao ứng dụng CUDA luôn bắt đầu trên CPU?
2. Kernel là gì? Launch kernel tạo ra gì?
3. Phân biệt thread, block, grid, warp.
4. Một block chạy trên bao nhiêu SM? Vì sao?
5. Vì sao không được đồng bộ giữa các block trong cùng grid?
6. Warp divergence là gì? Nêu một cách giảm.
7. Vì sao block size nên là bội số của 32?
8. Cluster là gì? Nó khác grid ở đâu?
9. Phân biệt array và tile.
10. Kể tên 4 không gian bộ nhớ và phạm vi của chúng.

<details>
<summary><strong>Đáp án gợi ý</strong></summary>

1. Host = CPU + host memory; device = GPU + device memory. Ứng dụng bắt đầu trên CPU vì CPU điều khiển, cấp phát, launch và đồng bộ.
2. Kernel là hàm chạy trên GPU; launch tạo ra nhiều thread chạy kernel theo execution configuration.
3. Thread là đơn vị thực thi; block là nhóm thread trên một SM; grid là tập block; warp là nhóm 32 thread trong block.
4. Một SM. Điều này cho phép shared memory và đồng bộ trong block.
5. Vì scheduler có thể chạy block theo bất kỳ thứ tự; block khác có thể chưa được schedule.
6. Các thread trong warp rẽ nhánh khác nhau, lane không đi nhánh bị mask. Giảm bằng cách làm điều kiện đồng nhất trong warp hoặc sắp xếp dữ liệu.
7. Để không có warp cuối chỉ dùng một phần lane; tăng hiệu quả functional unit/memory.
8. Cluster là nhóm block chạy đồng thời trên một GPC, có DSMEM/sync; grid là tập toàn bộ block của kernel.
9. Array nằm device memory, mutable, shape runtime; tile local với block, immutable, shape compile-time, mỗi chiều lũy thừa 2, không truyền làm tham số.
10. Global (grid), shared (block/cluster), register (thread), local (thread), constant (grid, read-only), L1/L2 cache.

</details>

---

## 14. Thuật ngữ

| Thuật ngữ | Giải thích |
|---|---|
| **Host / device** | CPU + host memory / GPU + device memory. |
| **Kernel** | Hàm chạy trên GPU, được launch từ host. |
| **Thread / block / grid** | Đơn vị thực thi / nhóm thread trên một SM / tập block. |
| **Warp** | Nhóm 32 thread được thực thi theo SIMT. |
| **Divergence** | Các lane trong warp đi nhánh khác nhau. |
| **SM / GPC** | Streaming Multiprocessor / nhóm SM. |
| **Cluster** | Nhóm block chạy trên một GPC (CC 9.0+). |
| **Tile** | Mảng dữ liệu local với block, shape compile-time. |
| **Global memory** | DRAM của GPU, mọi SM truy cập. |
| **Shared memory** | Bộ nhớ on-chip dùng chung trong block/cluster. |
| **Unified memory** | Allocation truy cập được từ CPU/GPU, driver quản lý migration. |
| **Locality domain** | Tập con GPU memory + SM để tối ưu locality. |

---

## 15. Tài liệu tham khảo

1. NVIDIA, *CUDA Programming Guide v13.5*, §1.2 Programming Model — https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html
2. NVIDIA, *CUDA Programming Guide*, §1.3 The CUDA Platform — https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/cuda-platform.html
3. NVIDIA, *CUDA Programming Guide*, §2.1 Intro to CUDA C++ — https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/intro-to-cuda-cpp.html
4. NVIDIA, *CUDA Programming Guide*, §2.4 Writing Tile Kernels — https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-tile-kernels.html
5. NVIDIA, *CUDA C++ Programming Guide: Programming Model* — https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#programming-model
