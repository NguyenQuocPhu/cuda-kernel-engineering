# Bài giảng 2.3 — Viết kernel SIMT

| | |
|---|---|
| **Nguồn** | NVIDIA CUDA Programming Guide v13.5 — §2.3 *Writing SIMT Kernels* |
| **URL gốc** | https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html |
| **Hình ảnh** | 8 hình: thread grid, coalescing, transpose, shared memory, bank conflicts |
| **Dữ liệu crawl** | `data/source.html`, `data/source.txt`, `data/metadata.json` |
| **Bản trình bày** | `index.html` |
| **Thời lượng gợi ý** | 120 phút lý thuyết + 5–7 giờ lab (§11, 8 lab trong `labs/`) |
| **Đối tượng** | Đã hoàn thành bài 2.1/2.2, biết kernel và execution configuration |
| **Lab** | `labs/`: 8 file `.cu` có TODO, kiểm tra đúng/sai và đo GB/s; đã chạy thử trên GTX 1650 |
| **Biên soạn** | 22/11/2026 · cập nhật lab 26/11/2026 |

---

## 1. Mục tiêu học tập

### 1.1. Mục tiêu

Sau bài giảng này, người học có thể:

1. Giải thích **SIMT**, warp và ảnh hưởng của **divergence** đến hiệu năng.
2. Đọc/viết chỉ số thread trong grid 1–3 chiều và hiểu thứ tự linearize của block.
3. Dùng `__syncthreads()` / `cuda.syncthreads()` đúng chỗ để tránh race condition.
4. Phân biệt **global, shared, register, local, constant memory** và phạm vi/lifetime của chúng.
5. Đánh giá **coalesced access** qua số transaction 32 byte và tối ưu matrix transpose.
6. Hiểu **32 bank** của shared memory, bank conflict và kỹ thuật padding.
7. Dùng **atomic** đúng cách và biết khi nào nên tránh.
8. Tính **occupancy** từ giới hạn tài nguyên của SM.

### 1.2. Kế hoạch giảng dạy gợi ý (120 phút)

| Thời gian | Nội dung | Hình thức |
|---|---|---|
| 0–15' | SIMT, warp, divergence | Thuyết giảng |
| 15–30' | Thread hierarchy, đồng bộ block | Giảng + code |
| 30–50' | Các không gian bộ nhớ | Bảng + demo |
| 50–75' | Coalescing và matrix transpose | Phân tích hình + code |
| 75–95' | Shared memory, bank conflict, padding | Thực hành |
| 95–110' | Atomics, cooperative groups, occupancy | Giảng + bài tập |
| 110–120' | Tổng kết, quiz | Hỏi đáp |
| Sau buổi học | Lab 0–7 (§11), mỗi lab 30–60' | Tự làm, ghi số đo vào bảng |

> **Mẹo:** học xen kẽ. Đọc xong §6 thì làm Lab 1; §7 → Lab 2; §4 + §8 → Lab 3 và Lab 6; §2 → Lab 4; §10 → Lab 5. Lab 7 để cuối cùng.

---

## 2. SIMT và warp

### 2.1. SIMT là gì?

**SIMT** — *Single Instruction, Multiple Thread* — là mô hình thực thi của GPU NVIDIA:

- Mỗi thread có **state riêng** (register, local memory) và **control flow riêng**.
- Các thread được nhóm thành **warp**, thường **32 thread**.
- Các thread trong một warp thực thi **cùng một instruction** tại một thời điểm, nhưng trên dữ liệu khác nhau.

Về mặt chức năng, mỗi thread có thể đi một nhánh code khác nhau. Nhưng nếu các thread trong cùng warp rẽ nhánh khác nhau, warp phải thực thi lần lượt từng nhánh — gọi là **warp divergence**. Divergence làm giảm hiệu năng vì các lane không rẽ nhánh phải chờ.

```cpp
// Nếu điều kiện phụ thuộc threadIdx, các thread trong warp có thể rẽ nhánh
if (threadIdx.x % 2 == 0) {
    // nhánh A
} else {
    // nhánh B
}
```

> **Mẹo:** ưu tiên điều kiện **đồng nhất trong warp** (theo block, theo vùng dữ liệu lớn) thay vì điều kiện rẽ nhánh theo từng lane. Đôi khi chỉ cần đổi cách ánh xạ dữ liệu là giảm divergence đáng kể.

### 2.2. Warp và lập lịch

- Warp là đơn vị lập lịch của SM.
- Nhiều warp cùng nằm trên SM để che giấu latency (latency hiding).
- Khi một warp chờ bộ nhớ, scheduler có thể chuyển sang warp khác.
- Đây là lý do **occupancy** quan trọng: càng nhiều warp sẵn sàng, càng ít thời gian SM nhàn rỗi.

---

## 3. Thread hierarchy

### 3.1. Grid → block → thread

Thread được tổ chức thành **thread block**, các block tạo thành **grid**:

```text
Grid
├── Block (0,0)   ├── Block (1,0)   ├── ...
│   ├── Thread 0
│   ├── Thread 1
│   └── ...
├── Block (0,1)
└── ...
```

- Grid và block có thể 1, 2 hoặc 3 chiều.
- `gridDim`, `blockDim`, `blockIdx`, `threadIdx` cho biết kích thước và vị trí.
- Mỗi block được gán vào **một SM**; nhiều block có thể cùng nằm trên một SM.

![Grid của thread block](images/web/grid-of-thread-blocks.png)

*Hình: Grid gồm nhiều thread block; mỗi block được gán vào một SM. (Nguồn: CUDA Programming Guide, §2.3)*

### 3.2. Thứ tự linearize

Việc dùng grid/block nhiều chiều **chỉ để thuận tiện**, không ảnh hưởng hiệu năng. Các thread được linearize theo thứ tự:

- `threadIdx.x` thay đổi nhanh nhất,
- rồi `threadIdx.y` (stride `blockDim.x`),
- rồi `threadIdx.z` (stride `blockDim.x * blockDim.y`).

Điều này quyết định cách thread được gán vào warp, và do đó ảnh hưởng đến coalescing.

### 3.3. Global index cho 2D

Với ma trận:

```cpp
int col = blockDim.x * blockIdx.x + threadIdx.x;
int row = blockDim.y * blockIdx.y + threadIdx.y;

if (row < rows && col < cols) {
    out[row * cols + col] = in[row * cols + col];
}
```

> **Quan trọng:** `threadIdx.x` là chiều thay đổi nhanh nhất. Khi truy cập mảng row-major, thread có `threadIdx.x` liên tiếp nên truy cập các phần tử liên tiếp — đây là điều kiện để coalesce.

---

## 4. Đồng bộ trong block

### 4.1. Vì sao cần đồng bộ?

Khi các thread trong block **hợp tác** hoặc **dùng chung dữ liệu** (đặc biệt shared memory), cần bảo đảm thứ tự truy cập để tránh race condition.

Cơ chế cơ bản là **barrier**:

```cpp
__syncthreads();   // C++
cuda.syncthreads() // Python (Numba)
```

Tất cả thread trong block phải đến barrier trước khi bất kỳ thread nào được đi tiếp.

### 4.2. Ví dụ: tính tổng một block

```cpp
// giả sử blockDim.x == 128
__global__ void block_sum(const int* input, int* output)
{
    __shared__ int shared_data[128];

    shared_data[threadIdx.x] =
        input[blockDim.x * blockIdx.x + threadIdx.x];

    // Bảo đảm mọi write vào shared_data đã xong
    __syncthreads();

    // Chỉ thread 0 đọc toàn bộ shared memory
    if (threadIdx.x == 0) {
        int sum = 0;
        for (int i = 0; i < blockDim.x; ++i)
            sum += shared_data[i];
        output[blockIdx.x] = sum;
    }
}
```

Nếu bỏ `__syncthreads()`, thread 0 có thể đọc shared memory trước khi các thread khác ghi xong.

> **Cảnh báo:** `__syncthreads()` chỉ đồng bộ **trong một block**. Nó không đồng bộ giữa các block. Muốn đồng bộ cross-block phải dùng cluster (`cluster.sync()`) hoặc cooperative groups với điều kiện phù hợp.

---

## 5. Các không gian bộ nhớ

### 5.1. Bảng tổng hợp

| Loại bộ nhớ | Phạm vi | Lifetime | Vị trí vật lý |
|---|---|---|---|
| **Global** | Grid | Ứng dụng | Device DRAM |
| **Constant** | Grid | Ứng dụng | Device |
| **Shared** | Block | Kernel | SM (gần L1) |
| **Local** | Thread | Kernel | Device DRAM |
| **Register** | Thread | Kernel | SM |

### 5.2. Global memory

- Bộ nhớ chính, mọi thread trong grid truy cập được.
- Tương tự RAM của CPU.
- Cấp phát bằng `cudaMalloc`/`cudaMallocManaged`, copy bằng `cudaMemcpy`.
- Dữ liệu tồn tại đến khi `cudaFree` hoặc ứng dụng kết thúc.
- Vì mọi thread đều truy cập được, cần tránh **data race**.

Kernel trả về `void`, nên kết quả tính toán phải ghi ra global memory (hoặc unified memory) để host đọc.

### 5.3. Shared memory

- Nằm trên **mỗi SM**, dùng chung bởi các thread trong **một block**.
- Chia sẻ vật lý với **L1 cache** (unified data cache).
- Bandwidth cao, latency thấp hơn global memory.
- Là "scratchpad" do lập trình viên quản lý.
- Cần `__syncthreads()` khi có trao đổi dữ liệu.

Khai báo tĩnh:

```cpp
__shared__ float sharedArray[1024];
```

Khai báo động (C++):

```cpp
extern __shared__ float sharedArray[];
// launch: kernel<<<grid, block, sharedBytes>>>(...)
```

Chỉ được có **một** mảng shared động; muốn nhiều mảng phải tự chia vùng nhớ và bảo đảm alignment.

### 5.4. Registers

- Nằm trên SM, phạm vi thread.
- Compiler quản lý.
- Số register/thread ảnh hưởng trực tiếp đến occupancy.
- Giảm register bằng `-maxrregcount` có thể tăng số block/SM nhưng gây **spill** ra local memory.

### 5.5. Local memory

- Phạm vi thread, nhưng **vật lý nằm trong global memory**.
- Dùng cho mảng có index không biết at compile-time, struct lớn, hoặc khi register bị spill.
- Latency/bandwidth tương đương global memory.

### 5.6. Constant memory

- Read-only với kernel, phạm vi grid, lifetime ứng dụng.
- Kích thước nhỏ (thường 64 KB/device).
- Phù hợp với dữ liệu nhỏ, mọi thread đọc.
- C++: `__constant__ float coeffs[4];` và `cudaMemcpyToSymbol`.

### 5.7. Cache và texture

- GPU có L2 (dùng chung mọi SM) và L1 (trên từng SM, chia sẻ với shared memory).
- Có thể query `l2CacheSize`, `sharedMemPerMultiprocessor`, v.v.
- **Texture/surface memory** không còn lợi thế hiệu năng cho non-graphics trên GPU hiện đại; chỉ còn hữu ích cho rendering (ví dụ OptiX).

### 5.8. Distributed shared memory

Khi dùng **thread block cluster** (CC 9.0+):

- Các block trong cluster truy cập được shared memory của nhau.
- Vùng này gọi là **distributed shared memory (DSMEM)**.
- Địa chỉ DSMEM = tổng shared memory của các block trong cluster.
- Cần `cluster.sync()` trước khi truy cập remote shared memory, và phải bảo đảm block không thoát khi block khác còn đọc.

---

## 6. Coalesced global memory

### 6.1. Transaction 32 byte

Global memory được truy cập theo **transaction 32 byte**. Khi một warp phát sinh load, các request của 32 thread được gộp thành các transaction 32 byte.

- Nếu mỗi thread đọc 4 byte và các địa chỉ **liên tiếp**, warp cần 128 byte → **4 transaction** 32 byte.
- Tỷ lệ sử dụng: 128/128 = **100%**.

![Coalesced access](images/web/perfect_coalescing_32byte_segments.png)

*Hình: Truy cập coalesced — các thread trong warp dùng các phần tử liên tiếp, tối ưu transaction. (Nguồn: CUDA Programming Guide, §2.3)*

- Nếu các thread đọc cách nhau **32 byte hoặc hơn**, mỗi thread cần một transaction riêng: 32 thread × 32 byte = **1024 byte**, trong khi chỉ dùng 128 byte → hiệu suất **12.5%**.

![Uncoalesced access](images/web/no_coalescing_32byte_segments.png)

*Hình: Truy cập không coalesced — mỗi thread kéo theo một transaction riêng. (Nguồn: CUDA Programming Guide, §2.3)*

### 6.2. Cách đạt coalescing

Cách phổ biến nhất: **thread liên tiếp truy cập phần tử liên tiếp**.

```cpp
int idx = threadIdx.x + blockIdx.x * blockDim.x;
C[idx] = A[idx] + B[idx];
```

Không bắt buộc phải liên tiếp tuyệt đối: chỉ cần các thread trong warp cùng dùng các phần tử thuộc **cùng các segment 32 byte**, theo thứ tự bất kỳ hoặc hoán vị. Tối ưu là **tối đa tỷ lệ byte dùng / byte tải**.

> **Ghi chú:** coalescing là một trong những yếu tố hiệu năng quan trọng nhất của kernel global memory. Hãy kiểm tra nó trước khi tối ưu những thứ phức tạp hơn.

---

## 7. Matrix transpose: từ global đến shared

### 7.1. Phiên bản global memory

Bài toán: transpose ma trận `N×N` từ `a` sang `c`, dùng block 32×32 thread.

```cpp
#define INDX(row, col, ld) (((row) * (ld)) + (col))

__global__ void cuda_transpose(int m, const float* a, float* c)
{
    int myCol = blockDim.x * blockIdx.x + threadIdx.x;
    int myRow = blockDim.y * blockIdx.y + threadIdx.y;

    if (myRow < m && myCol < m) {
        c[INDX(myCol, myRow, m)] = a[INDX(myRow, myCol, m)];
    }
}
```

Phân tích:

- **Đọc `a`**: `myCol` là tham số thứ hai của `INDX`, nên `threadIdx.x` liên tiếp → đọc liên tiếp → **coalesced**.
- **Ghi `c`**: `myCol` là tham số thứ nhất, nên mỗi bước `threadIdx.x` nhảy `m` phần tử → **không coalesced**.

![Matrix transpose dùng global memory](images/web/global_transpose.png)

*Hình: Transpose dùng global memory; đọc coalesced nhưng ghi thì không. (Nguồn: CUDA Programming Guide, §2.3)*

### 7.2. Phiên bản shared memory

Ý tưởng: dùng shared memory làm bộ đệm trung gian cho từng tile 32×32.

```cpp
__global__ void smem_transpose(int m, const float* a, float* c)
{
    __shared__ float tile[32][32];

    int myRow = blockDim.y * blockIdx.y + threadIdx.y;
    int myCol = blockDim.x * blockIdx.x + threadIdx.x;

    int tileRow = blockDim.y * blockIdx.y;
    int tileCol = blockDim.x * blockIdx.x;

    if (myRow < m && myCol < m) {
        // Đọc global → shared: coalesced
        tile[threadIdx.y][threadIdx.x] =
            a[INDX(tileRow + threadIdx.y, tileCol + threadIdx.x, m)];
    }

    __syncthreads();

    if (myRow < m && myCol < m) {
        // Ghi shared → global: coalesced
        c[INDX(tileCol + threadIdx.y, tileRow + threadIdx.x, m)] =
            tile[threadIdx.x][threadIdx.y];
    }
}
```

Điểm mấu chốt:

1. **Đọc global → shared**: `threadIdx.x` là chỉ số thứ hai → liên tiếp → coalesced.
2. **`__syncthreads()`**: bảo đảm toàn bộ tile đã nạp xong trước khi đọc.
3. **Ghi shared → global**: đổi vai trò `threadIdx.x`/`threadIdx.y` và đổi tile index để vừa transpose vừa coalesced.

### 7.3. Bank conflict

Shared memory có **32 bank**, mỗi bank rộng 32 bit. Các word liên tiếp ánh xạ vào các bank liên tiếp.

- Nếu nhiều thread trong warp truy cập **các địa chỉ khác nhau trong cùng một bank** → **bank conflict**, truy cập bị serialize.
- Nếu nhiều thread đọc **cùng một địa chỉ** → **broadcast**, không conflict.
- Nếu nhiều thread ghi cùng địa chỉ → chỉ một thread thắng (không xác định), không conflict.

![Bank conflict](images/web/bank-conflicts-shared-mem.png)

*Hình: Truy cập cột trong mảng 32×32 gây 32-way bank conflict; truy cập hàng thì không. (Nguồn: CUDA Programming Guide, §2.3)*

Trong ví dụ transpose, nếu khai báo:

```cpp
__shared__ float tile[32][32];
```

- Lúc ghi vào shared theo `tile[threadIdx.y][threadIdx.x]`: `threadIdx.x` là chỉ số thứ hai → stride 1 → **không conflict**.
- Lúc đọc ra `tile[threadIdx.x][threadIdx.y]`: `threadIdx.x` là chỉ số thứ nhất → stride 32 → **32-way conflict**.

Cách sửa kinh điển: **padding thêm 1 cột**:

```cpp
__shared__ float tile[32][33];
```

![Không còn bank conflict](images/web/no-bank-conflicts-shared-mem.png)

*Hình: Mảng 32×33 — truy cập cột và hàng đều không còn conflict. (Nguồn: CUDA Programming Guide, §2.3)*

> **Mẹo:** padding là cách rẻ nhất để phá stride bằng bội số của 32. Nó đánh đổi một ít shared memory để lấy hiệu năng.

Các kiểu truy cập có stride khác:

![Strided shared memory access](images/web/examples-of-strided-shared-memory-accesses.png)

*Hình: Stride 1 (không conflict), stride 2 (2-way conflict), stride 3 (không conflict). (Nguồn: CUDA Programming Guide, §2.3)*

![Irregular shared memory access](images/web/examples-of-irregular-shared-memory-accesses.png)

*Hình: Truy cập bất quy tắc; broadcast và hoán vị vẫn có thể conflict-free. (Nguồn: CUDA Programming Guide, §2.3)*

---

## 8. Atomics

### 8.1. Vì sao cần atomic?

Ở cấp grid, không có cơ chế đồng bộ toàn bộ thread. Khi nhiều thread cùng đọc-sửa-ghi một địa chỉ global, cần **atomic operation** để tránh mất cập nhật.

Ví dụ: cộng dồn vào một biến `result`.

### 8.2. C++: `cuda::atomic_ref`

```cpp
__global__ void sumReduction(int n, const float* array, float* result)
{
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < n) {
        cuda::atomic_ref<float, cuda::thread_scope_device> ref(*result);
        ref.fetch_add(array[tid]);
    }
}
```

- `cuda::atomic_ref` tham chiếu tới một địa chỉ global.
- `thread_scope_device` bảo đảm atomic có hiệu lực trên toàn device.
- Cũng có `cuda::std::atomic`, `cuda::atomic` với scope tùy chọn.

### 8.3. Python: `cuda.atomic`

```python
@cuda.jit
def sum_reduce(a, s):
    shared = cuda.shared.array(shape=512, dtype=np.float32)
    shared[cuda.threadIdx.x] = a[cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x]
    cuda.syncthreads()

    if cuda.threadIdx.x == 0:
        local_sum = 0.0
        for i in range(cuda.blockDim.x):
            local_sum += shared[i]
        cuda.atomic.add(s, 0, local_sum)
```

Nếu thay `cuda.atomic.add` bằng `s[0] = s[0] + local_sum`, kết quả sẽ **nhỏ hơn** tổng đúng và thay đổi giữa các lần chạy.

> **Cảnh báo:** atomic rất hữu ích nhưng **tuần tự hóa** truy cập, có thể giảm hiệu năng. Chỉ dùng khi cần đúng đắn; với reduction hiệu năng cao, dùng primitive của CCCL (`cuda.coop`, `cuda.compute`) thay vì tự viết.

### 8.4. Chiến lược giảm contention

1. Mỗi block tính **partial sum** trong shared memory.
2. Mỗi block thực hiện **một** atomic add vào kết quả toàn cục.
3. Kết quả: số atomic giảm từ \(N\) xuống \(N/blockSize\).

---

## 9. Cooperative groups và cluster

### 9.1. Cooperative groups

**Cooperative groups** (C++) cho phép định nghĩa nhóm thread có thể đồng bộ với nhau, kể cả khi nhóm vượt qua biên block, grid hoặc nhiều GPU.

- Trong mô hình cơ bản, chỉ thread trong block/cluster mới đồng bộ hiệu quả.
- Cooperative groups mở rộng bằng phần mềm, nhưng có giới hạn ngữ nghĩa và chi phí hiệu năng.
- API này chủ yếu có trong C++; Python có `cuda.coop` cho các primitive CCCL, không phải toàn bộ cooperative groups.

### 9.2. Cluster và distributed shared memory

Với CC 9.0+:

```cpp
namespace cg = cooperative_groups;

cg::cluster_group cluster = cg::this_cluster();
int rank = cluster.block_rank();
cluster.sync();

// Lấy pointer tới shared memory của block khác trong cluster
int* remote = cluster.map_shared_rank(smem, dst_rank);
```

Ứng dụng: histogram lớn hơn shared memory của một block nhưng vẫn vừa DSMEM của cluster; giảm atomic vào global memory.

---

## 10. Launch và occupancy

### 10.1. Scheduler làm gì?

Khi kernel launch:

1. Thread được nhóm thành block theo execution configuration.
2. Scheduler gán block vào SM.
3. Block nào lên SM nào **không thể điều khiển** và **không có thứ tự bảo đảm**.
4. Nếu SM hết tài nguyên, scheduler chờ block cũ xong rồi gán block mới.

### 10.2. Giới hạn tài nguyên

Có thể query bằng `cudaGetDeviceProperties`:

| Thuộc tính | Ý nghĩa |
|---|---|
| `maxThreadsPerBlock` | Số thread tối đa mỗi block |
| `maxThreadsPerMultiProcessor` | Số thread resident tối đa mỗi SM |
| `maxBlocksPerMultiProcessor` | Số block resident tối đa mỗi SM |
| `sharedMemPerBlock` | Shared memory tối đa mỗi block |
| `sharedMemPerMultiprocessor` | Shared memory tối đa mỗi SM |
| `regsPerBlock` | Register tối đa mỗi block |
| `regsPerMultiprocessor` | Register tối đa mỗi SM |

### 10.3. Occupancy

**Occupancy** = số warp active / số warp tối đa mà SM hỗ trợ.

Ví dụ với CC 10.0: `maxThreadsPerMultiProcessor = 2048`, `maxBlocksPerMultiProcessor = 32`.

- Kernel `<<<512, 768>>>`: mỗi SM chứa tối đa `2048/768 = 2` block → 1536 thread → occupancy = 1536/2048 = **75%**.
- Kernel `<<<512, 32>>>`: giới hạn bởi 32 block/SM → 32×32 = 1024 thread → **50%**.
- Kernel dùng 100 KB shared/block: `233472/102400 = 2` block/SM (không thể 3) → occupancy phụ thuộc số thread/block.

Occupancy cao giúp che giấu latency, nhưng **không phải lúc nào cũng tốt hơn**. Một số kernel đạt hiệu năng cao nhất ở occupancy vừa phải vì tăng register/shared memory cho mỗi thread.

### 10.4. Công cụ

```bash
nvcc --resource-usage kernel.cu   # số register, shared memory mỗi kernel
```

Hoặc dùng `cuda::arch_traits` để query tại compile-time/runtime.

---

## 11. Lab thực chiến

Mười mục ở trên là lý thuyết. Phần này biến từng mục thành **một con số bạn tự đo trên máy mình**. Mỗi lab là một file `.cu` có sẵn dữ liệu, phần kiểm tra đúng/sai và phần đo bằng CUDA Events. Bạn chỉ viết kernel ở chỗ `// TODO`.

### 11.1. Chuẩn bị và quy trình

```text
labs/
├── exercises/     # bản bạn làm — sửa ở đây
├── solutions/     # lời giải — chỉ mở khi đã thử xong
├── build.ps1      # Windows      build.sh  # Linux/WSL
└── README.md      # hướng dẫn chi tiết + số tham chiếu GTX 1650
```

```powershell
cd labs
.\build.ps1 -Lab lab0 -Run      # chạy đầu tiên: biết peak bandwidth của máy
.\build.ps1 -Lab lab1 -Run      # build + chạy bản bài tập
.\build.ps1 -Src solutions -Lab lab1 -Run   # so với lời giải
```

> **Quy tắc nhớ:** trang này chỉ là **đề bài**. Code bạn viết nằm trong các file `labs/exercises/lab*.cu`. Bạn không viết từ đầu: khung chương trình, dữ liệu, phần kiểm tra và đo thời gian đã có sẵn, bạn chỉ điền **thân kernel** ở chỗ `// TODO`, thường 3–15 dòng.

Một chỗ TODO trông như sau (Lab 1):

```cpp
// TODO(1a): mỗi thread copy đúng MỘT phần tử ở vị trí i * stride.
//   - i là global index của thread (nhớ ép kiểu size_t trước khi nhân)
//   - nhớ bounds check với n
__global__ void copy_strided(const float* __restrict__ in, float* __restrict__ out,
                             size_t n, int stride)
{
    // TODO: viết code ở đây
}
```

> **Mẹo:** cách nhanh nhất là làm ngay trong trang. Chạy `node tools/serve.js` ở thư mục chương rồi mở bài này qua `http://127.0.0.1:4173/2-3-simt-kernels/`. Cạnh mỗi link file bài làm sẽ có nút **▶ Làm ngay**, mở khung soạn code: Ctrl+S lưu, Ctrl+Enter build + chạy trên GPU của bạn.

Hoặc làm bằng VS Code:

1. Mở thư mục `labs` bằng VS Code: `code labs`.
2. Đọc đề của lab ngay trong trang này, ghi dự đoán vào bảng của lab, rồi mở `exercises/labN_....cu`.
3. Tìm `TODO` (Ctrl+F), thay dòng `// TODO: viết code ở đây` bằng code của bạn. Nếu có dòng `return ...; // xóa dòng này khi đã viết xong` thì xóa nó.
4. Mở terminal ngay trong VS Code (Ctrl+`), chạy `.\build.ps1 -Lab labN -Run`.
5. Dòng nào còn `FAIL` thì sửa tiếp. Khi tất cả `OK`, ghi số vào bảng.
6. Bí quá thì mới mở `solutions/labN_....cu` để so sánh.

Mỗi lab đi qua 5 bước: **dự đoán → viết → chạy tới khi `OK` → ghi số → giải thích chỗ lệch**. Bước 1 và bước 5 mới là phần học. Dòng nào báo `FAIL` thì số GB/s của dòng đó vô nghĩa: kernel trống chạy "nhanh" vì không làm gì cả.

> **Quy tắc nhớ:** mọi lab trong bài này là **memory-bound**. Thước đo đúng là **GB/s so với peak bandwidth** (Lab 0), không phải thời gian tuyệt đối. Một kernel đạt 70–90% peak là đã tốt; 10% nghĩa là còn rất nhiều việc phải làm.

Hướng dẫn đầy đủ và bảng số tham chiếu nằm ở [labs/README.md](labs/README.md).

### 11.2. Lab 0 — Biết máy mình (§10)

**Bối cảnh**

Hãy hình dung bạn vừa viết xong một kernel và nó chạy hết 2 ms. Nhanh hay chậm? Bạn không trả lời được, vì 2 ms chẳng nói gì nếu không biết máy làm được tối đa bao nhiêu. Chạy bộ 100 m hết 15 giây thì tệ với vận động viên, nhưng ổn với người mới tập. Phải có **mốc so sánh**.

Gần như mọi kernel trong bài này (và phần lớn kernel trong LLM) đều *memory-bound*: thời gian chủ yếu dành để chở dữ liệu ra vào bộ nhớ, không phải để tính. Vì vậy mốc quan trọng nhất là **băng thông bộ nhớ tối đa** của GPU. Lab 0 đo mốc đó cho đúng chiếc máy bạn đang dùng, và mọi lab sau sẽ được chấm theo "% so với mốc này".

**Đề bài**

Lab này không có gì để viết. Bạn chỉ chạy chương trình, đọc và chép số vào bảng. Chương trình in ra:

1. **Peak lý thuyết**: tính từ thông số phần cứng (tần số bộ nhớ × độ rộng bus × 2, vì GDDR truyền 2 lần mỗi chu kỳ). Đây là con số trên giấy, không bao giờ đạt tới.
2. **Peak thực tế**: tốc độ `cudaMemcpy` từ device sang device với mảng lớn. Đây là con số mà driver của NVIDIA, viết bởi những người hiểu GPU nhất, đạt được. Coi nó là trần thực tế.
3. Các giới hạn tài nguyên của một SM: số thread tối đa, số block tối đa, dung lượng shared memory, số register. Lab 5 sẽ cần những số này để tính occupancy bằng tay.

**Cách chấm**

Không có OK/FAIL. Bạn "qua" lab khi đã điền đủ bảng dưới đây. Từ nay, kernel memory-bound đạt khoảng **70–90% peak thực tế** là tốt; đạt 10% nghĩa là còn rất nhiều việc phải làm.

**Bắt tay làm:** **File bài làm:** [labs/exercises/lab0_device.cu](labs/exercises/lab0_device.cu) · **Lời giải:** [labs/solutions/lab0_device.cu](labs/solutions/lab0_device.cu) · **Chạy:** `.\build.ps1 -Lab lab0 -Run`

| | Máy bạn |
|---|---|
| Peak lý thuyết (GB/s) | |
| Peak `cudaMemcpy` (GB/s) | |
| Max thread / SM, block / SM, shared / SM | |

**Câu hỏi sau khi chạy:** peak thực tế đạt bao nhiêu % peak lý thuyết? Phần chênh lệch đi đâu? (Gợi ý: làm tươi DRAM, chuyển hướng đọc/ghi, giao thức bus.)

### 11.3. Lab 1 — Cái giá của truy cập "nhảy cóc" (§6)

**Bối cảnh**

Bạn đi siêu thị mua 8 món. Nếu 8 món nằm cạnh nhau trên một kệ, bạn với tay một lần là xong. Nếu mỗi món nằm ở một dãy khác nhau, bạn phải đi 8 vòng, dù tổng số món mang về vẫn là 8.

Bộ nhớ GPU hoạt động y như vậy. Khi một warp (32 thread) đọc dữ liệu, phần cứng không lấy từng float lẻ mà chở về theo từng **sector 32 byte** (tức 8 float liền nhau). Nếu 32 thread đọc 32 float liền nhau, chỉ cần 4 sector, và mọi byte chở về đều có ích. Nếu các thread đọc cách xa nhau, mỗi thread kéo về nguyên một sector 32 byte nhưng chỉ dùng có 4 byte; 28 byte còn lại bị vứt đi. Băng thông thì có hạn, nên phí bao nhiêu byte là chậm bấy nhiêu.

Hiện tượng "thread liền nhau đọc ô liền nhau" gọi là **coalescing**. Đây là nguyên nhân số một khiến kernel tự viết chạy chậm, và lab này cho bạn đo chính xác cái giá của việc phá vỡ nó.

**Đề bài**

Cho mảng `in` gồm `n` số float trên GPU, và mảng `out` cùng kích thước đã được xóa về 0. Bạn viết hai kernel copy:

- **Subtask 1 — `copy_strided(in, out, n, stride)`** (TODO 1a). Thread có chỉ số toàn cục `i` copy **đúng một** phần tử, ở vị trí `i * stride`: `out[i*stride] = in[i*stride]`.
- **Subtask 2 — `copy_offset(in, out, n, offset)`** (TODO 1b). Thread `i` copy phần tử ở vị trí `i + offset`: `out[i+offset] = in[i+offset]`.

Ở subtask 1, các phần tử nằm *giữa* hai vị trí `i*stride` liên tiếp **cố ý bị bỏ qua**. Đây không phải bug của đề. Chương trình luôn launch đúng `n/32` thread cho mọi stride, nên lần nào cũng copy đúng `n/32` phần tử: lượng việc có ích giữ nguyên. Thứ duy nhất thay đổi là **khoảng cách** giữa các ô mà một warp chạm tới. Nhờ vậy, mọi khác biệt về tốc độ chỉ có thể đến từ cách truy cập bộ nhớ.

**Dữ liệu vào**

- `n = 2^26` (khoảng 67 triệu float, 256 MB). `in[k] = k % 1000`.
- Subtask 1: `stride` lần lượt là 1, 2, 4, 8, 16, 32. Số thread = `n / 32`, block 256 thread.
- Subtask 2: `offset` lần lượt là 0, 1, 2, 4, 8, 16, 32. Số thread = `n − 64`. Mảng `out` được cấp phát dư 64 phần tử để không tràn.

**Kết quả cần có**

Mỗi vị trí được copy phải có `out[k] == in[k]`. Mọi vị trí khác của `out` phải **giữ nguyên 0**.

**Ràng buộc**

- Mỗi thread copy đúng một phần tử; không dùng vòng lặp.
- Thread nào có chỉ số truy cập vượt quá giới hạn thì không được làm gì (bounds check).
- `i * stride` có thể vượt giới hạn của `int` khi `n` lớn, nên phải tính bằng `size_t`.

**Ví dụ**

Giả sử `n = 256`, nên chương trình launch `256 / 32 = 8` thread, và `stride = 4`.

| Thread `i` | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| Vị trí copy | 0 | 4 | 8 | 12 | 16 | 20 | 24 | 28 |

Sau kernel: `out[0] = in[0] = 0`, `out[4] = 4`, `out[8] = 8`, …, `out[28] = 28`. Các ô `out[1]`, `out[2]`, `out[3]`, `out[5]`, …, và toàn bộ từ `out[29]` trở đi vẫn bằng 0.

Nhìn theo sector: 8 thread chạm vào vùng từ byte 0 đến byte 115, tức 4 sector, nhưng chỉ dùng 32 byte trong 128 byte chở về. Hiệu suất 25%. Với `stride = 1`, cũng 8 thread đó chỉ chạm 1 sector và dùng trọn 32 byte.

**Cách chấm**

Chương trình chạy kernel của bạn, copy `out` về CPU và kiểm tra: các vị trí được copy đúng giá trị, ô ngay sau mỗi vị trí đó vẫn là 0. Đúng thì cột `check` ghi `OK`, sai ghi `FAIL`. Sau đó nó đo thời gian và in **băng thông hữu ích** = (số byte thật sự cần đọc + ghi) / thời gian. Dòng nào `FAIL` thì con số băng thông của dòng đó vô nghĩa.

**Bắt tay làm:** **File bài làm:** [labs/exercises/lab1_coalescing.cu](labs/exercises/lab1_coalescing.cu) · **Lời giải:** [labs/solutions/lab1_coalescing.cu](labs/solutions/lab1_coalescing.cu) · **Chạy:** `.\build.ps1 -Lab lab1 -Run`

**Dự đoán trước khi chạy:** với stride 1, 2, 4, 8, 32, băng thông *hữu ích* còn bao nhiêu? Vẽ phác đồ thị.

| stride | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| Dự đoán (GB/s) | | | | | | |
| Đo được (GB/s) | | | | | | |

**Câu hỏi sau khi chạy:** vì sao đồ thị gần như đi ngang từ stride 8? (8 float = bao nhiêu byte?) Vì sao offset lệch căn chỉnh gần như không ảnh hưởng trên GPU hiện đại?

**Liên hệ thực tế:** mảng struct `{x, y, z, w}` mà kernel chỉ đọc `x` chính là stride 4. Đây là lý do code GPU ưa layout **SoA** (struct of arrays) hơn **AoS** (array of structs).

### 11.4. Lab 2 — Transpose: global → shared → padding (§7)

**Bối cảnh**

Chuyển vị ma trận (transpose) nghe đơn giản: phần tử ở hàng `r` cột `c` chuyển sang hàng `c` cột `r`. Không có phép tính nào cả, chỉ là dời dữ liệu. Chính vì vậy, nó là bài kiểm tra thuần túy về **cách bạn truy cập bộ nhớ**.

Cái khó nằm ở chỗ: nếu thread đọc `a` theo hàng (coalesced, như Lab 1 dạy), thì khi ghi vào `c` chúng lại ghi theo **cột**, tức mỗi thread ghi cách nhau cả một hàng. Đó chính là stride = m, kiểu truy cập tệ nhất Lab 1 vừa cho bạn thấy. Đọc theo cột thì ngược lại. Có vẻ như kiểu gì cũng phải hy sinh một phía.

Lối ra là **shared memory**: một vùng nhớ nhỏ nằm ngay trên chip, nhanh gần bằng register, và quan trọng nhất là *không quan tâm tới coalescing*. Ý tưởng: cả block cùng đọc một ô vuông 32×32 của `a` theo hàng (coalesced) vào shared memory, "xoay" nó ngay trong shared memory, rồi ghi ra `c` cũng theo hàng (coalesced). Mẹo này xuất hiện ở khắp nơi: attention, convolution, đổi layout tensor từ NCHW sang NHWC.

Bạn sẽ đi ba bước, mỗi bước gỡ một nút thắt, và đo xem mỗi nút thắt tốn bao nhiêu.

**Đề bài**

Cho ma trận vuông `a` kích thước `m × m` (float, row-major) trên GPU. Tính `c = aᵀ`, nghĩa là `c[col][row] = a[row][col]` với mọi `row, col`.

Chương trình đã có sẵn hai kernel làm mốc:

- `copy_2d`: đọc `a` và ghi `c` *cùng vị trí*, không chuyển vị. Cả đọc lẫn ghi đều coalesced, nên đây là **trần** mà transpose có thể đạt.
- `transpose_naive`: đọc coalesced, nhưng ghi theo cột (không coalesced).

Bạn viết ba kernel:

- **Subtask 1 — `transpose_smem`** (TODO 2a). Block 32×32 thread. Khai báo `__shared__ float tile[32][32]`. Mỗi thread đọc một phần tử của ô 32×32 trong `a` vào `tile[threadIdx.y][threadIdx.x]`, cả block chờ nhau bằng `__syncthreads()`, rồi ghi ô đó ra `c` tại **block đối xứng** (vai trò của `blockIdx.x` và `blockIdx.y` đổi cho nhau), sao cho lúc ghi, các thread liền nhau theo `threadIdx.x` ghi vào các ô liền nhau của `c`.
- **Subtask 2 — `transpose_smem_pad`** (TODO 2b). Giống hệt subtask 1, chỉ đổi khai báo thành `tile[32][33]`. Cột thừa đó không chứa dữ liệu nào; nó chỉ làm lệch vị trí các hàng trong shared memory để tránh **bank conflict** khi đọc tile theo cột (§7.3).
- **Subtask 3 — `transpose_smem_pad_4x`** (TODO 2c, nâng cao). Block chỉ có 32×8 thread nhưng vẫn xử lý ô 32×32. Mỗi thread lo **4 hàng** của ô: hàng `threadIdx.y`, `threadIdx.y + 8`, `threadIdx.y + 16`, `threadIdx.y + 24` (vòng `for (j = 0; j < 32; j += 8)`), cả lúc đọc lẫn lúc ghi.

**Dữ liệu vào**

- `m = 4000`. `a[k] = k % 9973` (với `k` là chỉ số phẳng).
- Grid: `⌈m/32⌉ × ⌈m/32⌉` = 125 × 125 block. Subtask 1, 2 dùng block 32×32; subtask 3 dùng block 32×8.

**Kết quả cần có**

`c[col * m + row] == a[row * m + col]` cho **mọi** `0 ≤ row, col < m`.

**Ràng buộc**

- `__syncthreads()` phải nằm **ngoài** mọi câu `if`: nếu có thread không tới được barrier, cả block treo.
- Code phải đúng cả khi `m` không chia hết cho 32: thread nào rơi ra ngoài ma trận thì không đọc, không ghi. Lưu ý `4000 = 32 × 125` *chia hết* cho 32, nên chương trình mặc định **không bắt được** lỗi biên. Muốn chắc chắn, hãy đổi `m = 4001` trong `main()` và chạy lại.

**Ví dụ**

Để dễ hình dung, thu nhỏ: ô 2×2 thay vì 32×32, ma trận `a` 4×4:

| a | cột 0 | cột 1 | cột 2 | cột 3 |
|---|---|---|---|---|
| hàng 0 | 0 | 1 | 2 | 3 |
| hàng 1 | 4 | 5 | 6 | 7 |
| hàng 2 | 8 | 9 | 10 | 11 |
| hàng 3 | 12 | 13 | 14 | 15 |

Block `(blockIdx.x = 1, blockIdx.y = 0)` phụ trách ô ở hàng 0–1, cột 2–3 của `a`, tức các số `2, 3, 6, 7`. Trong `c = aᵀ`, bốn số này phải nằm ở hàng 2–3, cột 0–1, tức **block đối xứng** `(0, 1)`:

| c | cột 0 | cột 1 | cột 2 | cột 3 |
|---|---|---|---|---|
| hàng 0 | 0 | 4 | 8 | 12 |
| hàng 1 | 1 | 5 | 9 | 13 |
| hàng 2 | 2 | 6 | 10 | 14 |
| hàng 3 | 3 | 7 | 11 | 15 |

Block này nạp `2, 3, 6, 7` vào tile theo hàng, rồi lúc ghi, thread `(0,0)` và `(1,0)` (liền nhau theo `threadIdx.x`) ghi vào `c[2][0] = 2` và `c[2][1] = 6`: hai ô liền nhau trên cùng hàng của `c`. Đó là ghi coalesced.

**Cách chấm**

Với mỗi kernel, chương trình xóa `c` về 0, chạy kernel, copy về CPU và so **toàn bộ** `m × m` phần tử với `a` chuyển vị. Đúng hết thì `OK`, sai một phần tử là `FAIL`. Sau đó nó in thời gian, GB/s, % peak (so với Lab 0) và **% so với copy_2d**. Một kết quả trên 100% peak là dấu hiệu kernel làm thiếu việc, không phải kernel quá giỏi.

**Bắt tay làm:** **File bài làm:** [labs/exercises/lab2_transpose.cu](labs/exercises/lab2_transpose.cu) · **Lời giải:** [labs/solutions/lab2_transpose.cu](labs/solutions/lab2_transpose.cu) · **Chạy:** `.\build.ps1 -Lab lab2 -Run`

**Dự đoán trước khi chạy:** thứ tự nhanh → chậm của các kernel, và mỗi kernel đạt bao nhiêu % so với `copy_2d`.

| kernel | Dự đoán % so với copy | Đo được |
|---|---|---|
| transpose_naive | | |
| transpose_smem | | |
| transpose_smem_pad | | |
| transpose_smem_pad_4x | | |

**Câu hỏi sau khi chạy:** bản `[32][32]` đã sửa xong coalescing, vậy vì sao vẫn chậm? Thêm *đúng một cột* vào shared thì nhanh thêm bao nhiêu lần?

**Nhìn tận mắt bằng Nsight Compute:** đo `sectors/requests` của lệnh ghi global (4 = hoàn hảo, ~32 = tệ nhất) và số bank conflict khi đọc shared. Lệnh cụ thể và cách bật quyền đọc counter trên Windows có trong [labs/README.md](labs/README.md).

### 11.5. Lab 3 — Reduction: bậc thang tối ưu (§4, §8)

**Bối cảnh**

"Gộp N số thành một số" (cộng tổng, tìm max, tính trung bình) gọi là **reduction**. Nghe tầm thường, nhưng nó có mặt ở mọi nơi: softmax cần max và tổng, layernorm/RMSNorm cần trung bình, hàm loss cần tổng sai số, attention cần cả max lẫn tổng. Mỗi lần LLM sinh một token là hàng trăm lần reduction.

Trên CPU, reduction là một vòng `for` cộng dồn. Trên GPU, hàng chục nghìn thread cùng muốn cộng vào **một** biến, và đó là vấn đề: hoặc chúng phải xếp hàng (atomic), hoặc phải tổ chức thành "cây" để cộng song song từng tầng. Cách tổ chức cây quyết định bạn đạt 1 GB/s hay gần peak.

Lab này đi lại đúng con đường mà các thư viện như CUB hay PyTorch đã đi: từ cách ngây thơ nhất tới cách "production". Mỗi bậc sửa đúng một vấn đề.

**Đề bài**

Cho mảng `x` gồm `n` số float trên GPU. Tính `out = x[0] + x[1] + … + x[n−1]`. Biến `out` (một float trên GPU) đã được xóa về 0 trước mỗi lần chạy.

Chương trình đã có sẵn:

- `r0_atomic_each`: mỗi thread `atomicAdd` phần tử của mình thẳng vào `out`. Đúng, nhưng hàng chục triệu atomic dồn vào một địa chỉ.
- `r1_block_serial`: mỗi block chép phần của mình vào shared memory, rồi **thread 0 tự cộng tuần tự** 256 số và `atomicAdd` một lần.

Bạn viết ba kernel, đều dùng block 256 thread và một mảng `__shared__ float sdata[256]`:

- **Subtask 1 — `r2_tree_interleaved`** (TODO 3a). Cộng theo cây trong shared memory, chỉ số xen kẽ: ở vòng `s = 1, 2, 4, …, 128`, thread nào có `tid % (2*s) == 0` thì cộng `sdata[tid] += sdata[tid + s]`. Cuối cùng thread 0 `atomicAdd(out, sdata[0])`.
- **Subtask 2 — `r3_tree_sequential`** (TODO 3b). Vẫn là cây, nhưng địa chỉ tuần tự: ở vòng `s = 128, 64, …, 1`, thread nào có `tid < s` thì cộng `sdata[tid] += sdata[tid + s]`.
- **Subtask 3 — `r4_warp_shuffle`** (TODO 3c). Bản "production", gồm 4 bước:
  1. Grid-stride loop: mỗi thread tự cộng **nhiều** phần tử vào biến register của mình (grid nhỏ hơn hẳn số phần tử).
  2. Cộng trong warp bằng `__shfl_down_sync` (hàm `warp_sum` đã có sẵn); lane 0 của mỗi warp ghi kết quả vào shared memory.
  3. Sau `__syncthreads()`, warp 0 đọc 8 giá trị đó và cộng tiếp bằng `warp_sum`.
  4. Thread 0 `atomicAdd` **một lần** cho cả block.

**Dữ liệu vào**

- `n = 2^24 − 37` (số lẻ, không chia hết cho 256, nên block cuối thiếu thread).
- Mọi phần tử bằng `1.0f`. Do đó tổng đúng là `n`, biểu diễn chính xác tuyệt đối trong float (vì `n < 2^24`). Thiếu hay thừa một phần tử là thấy ngay.
- r0 đến r3: grid = `⌈n / 256⌉` block. r4: grid nhỏ, bằng `số SM × (thread tối đa mỗi SM / 256) × 2`.

**Kết quả cần có**

`out == n`, chính xác tuyệt đối.

**Ràng buộc**

- `__syncthreads()` sau mỗi vòng của cây, và **ngoài** mọi câu `if`.
- Thread rơi ra ngoài mảng (block cuối) phải đóng góp giá trị 0, không được bỏ trống ô `sdata` của nó.

**Ví dụ**

Thu nhỏ còn block 8 thread, `sdata = [1, 1, 1, 1, 1, 1, 1, 1]`.

Cây xen kẽ (subtask 1):

| Vòng | Thread làm việc | sdata sau vòng |
|---|---|---|
| s = 1 | 0, 2, 4, 6 | 2 1 2 1 2 1 2 1 |
| s = 2 | 0, 4 | 4 1 2 1 4 1 2 1 |
| s = 4 | 0 | 8 1 2 1 4 1 2 1 |

Cây tuần tự (subtask 2):

| Vòng | Thread làm việc | sdata sau vòng |
|---|---|---|
| s = 4 | 0, 1, 2, 3 | 2 2 2 2 1 1 1 1 |
| s = 2 | 0, 1 | 4 4 2 2 1 1 1 1 |
| s = 1 | 0 | 8 4 2 2 1 1 1 1 |

Cả hai đều cho `sdata[0] = 8`. Khác biệt nằm ở **ai** làm việc: ở cây xen kẽ, những thread làm việc rải rác (0, 2, 4, 6), nên trong một warp luôn có lane làm, lane nghỉ, và warp bị divergence. Ở cây tuần tự, những thread làm việc luôn dồn về đầu (0, 1, 2, 3).

**Cách chấm**

Mỗi kernel chạy một lần để kiểm tra: `out == n` thì `OK`, khác thì `FAIL` và in giá trị sai. Sau đó chương trình đo thời gian và in GB/s (số byte đọc / thời gian) cùng % peak.

**Bắt tay làm:** **File bài làm:** [labs/exercises/lab3_reduction.cu](labs/exercises/lab3_reduction.cu) · **Lời giải:** [labs/solutions/lab3_reduction.cu](labs/solutions/lab3_reduction.cu) · **Chạy:** `.\build.ps1 -Lab lab3 -Run`

| kernel | r0 | r1 | r2 | r3 | r4 |
|---|---|---|---|---|---|
| Dự đoán (GB/s) | | | | | |
| Đo được (GB/s) | | | | | |

**Câu hỏi sau khi chạy:** ở r2, vòng `s = 1`, mỗi warp có bao nhiêu lane thật sự làm việc? r1 so với r3, bản nào nhanh hơn, có khớp dự đoán không? Đếm số lần `__syncthreads()` của mỗi bản trên 256 phần tử. Vì sao r4 nhanh hơn hẳn dù cũng dùng cây?

### 11.6. Lab 4 — Warp divergence (§2)

**Bối cảnh**

32 thread trong một warp giống 32 người chèo chung một chiếc thuyền rồng: tất cả cùng làm **một động tác** tại một thời điểm. Nếu gặp câu `if` mà nửa đội muốn rẽ trái, nửa muốn rẽ phải, thuyền không tách đôi được. Nó đi nhánh trái trước (nửa đội kia ngồi chờ), rồi quay lại đi nhánh phải (nửa đầu ngồi chờ). Kết quả vẫn đúng, nhưng tốn gấp đôi thời gian.

Hiện tượng này gọi là **warp divergence**. Tin tốt: chỉ cần các thread rẽ khác nhau *giữa các warp* chứ không phải *trong một warp*, là không mất gì cả. Lab này cho bạn thấy cùng một lượng việc, chỉ đổi cách chia nhánh, tốc độ có thể chênh nhau gấp đôi.

**Đề bài**

Có hai hàm `work_a(v)` và `work_b(v)`, mỗi hàm là một vòng tính toán nặng (512 lần lặp). Cả ba kernel dưới đây đều làm cùng một việc: **đúng một nửa** số thread chạy `work_a`, nửa còn lại chạy `work_b`, rồi ghi kết quả vào `data[i]`.

Có sẵn:

- `no_branch`: mọi thread chạy cùng một nhánh. Đây là mốc tham chiếu.
- `branch_by_lane`: thread có `i` chẵn chạy `work_a`, `i` lẻ chạy `work_b`. Vì vậy **trong mọi warp**, 16 lane rẽ trái, 16 lane rẽ phải.

Bạn viết:

- **Subtask duy nhất — `branch_by_warp`** (TODO 4a). Vẫn đúng một nửa số thread chạy `work_a`, nửa kia chạy `work_b`, nhưng chọn điều kiện rẽ nhánh sao cho **cả 32 lane của một warp luôn đi cùng một nhánh**.

**Dữ liệu vào**

`n = 2^22` phần tử, block 256 thread (8 warp mỗi block), grid `⌈n / 256⌉`.

**Kết quả cần có**

Kernel phải thật sự gọi `work_a` hoặc `work_b` cho từng phần tử. Nếu bạn để trống, kernel sẽ chạy "nhanh bất thường" và chương trình báo `FAIL`.

**Ví dụ**

Thu nhỏ: warp 4 lane, block 8 thread (2 warp).

| Thread | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| Warp | 0 | 0 | 0 | 0 | 1 | 1 | 1 | 1 |
| branch_by_lane | a | b | a | b | a | b | a | b |
| branch_by_warp | a | a | a | a | b | b | b | b |

Cả hai cách đều có 4 thread chạy `a`, 4 thread chạy `b`. Nhưng với `branch_by_lane`, mỗi warp phải chạy cả `a` lẫn `b`; với `branch_by_warp`, warp 0 chỉ chạy `a`, warp 1 chỉ chạy `b`.

**Cách chấm**

Chương trình đo thời gian ba kernel và in tỉ lệ so với `no_branch`. Nếu `branch_by_warp` nhanh hơn hẳn `no_branch` (dấu hiệu chưa gọi `work_*`), nó in `FAIL`.

**Bắt tay làm:** **File bài làm:** [labs/exercises/lab4_divergence.cu](labs/exercises/lab4_divergence.cu) · **Lời giải:** [labs/solutions/lab4_divergence.cu](labs/solutions/lab4_divergence.cu) · **Chạy:** `.\build.ps1 -Lab lab4 -Run`

**Dự đoán trước khi chạy:** `branch_by_lane` chậm hơn `no_branch` bao nhiêu lần? `branch_by_warp` thì sao?

**Câu hỏi sau khi chạy:** nếu `work_a` rất nặng còn `work_b` gần như không làm gì, `branch_by_lane` sẽ chậm hơn `no_branch` bao nhiêu lần? Vì sao reduction kiểu xen kẽ ở Lab 3 cũng là một dạng divergence?

### 11.7. Lab 5 — Occupancy: tính tay, kiểm bằng API, đo bằng đồng hồ (§10)

**Bối cảnh**

Một lần đọc bộ nhớ global mất vài trăm chu kỳ. Trong lúc chờ, SM không ngồi không: nó chuyển sang chạy một warp khác đã có dữ liệu sẵn. Giống một đầu bếp nấu nhiều món cùng lúc: món này đang hầm thì quay sang thái rau cho món khác. Càng có nhiều warp "chờ sẵn" trên một SM, SM càng dễ che được thời gian chờ.

Tỉ lệ (số warp đang ở trên SM) / (số warp tối đa SM chứa được) gọi là **occupancy**. Nó bị chặn bởi bốn giới hạn: số thread mỗi SM, số block mỗi SM, shared memory mỗi SM và register mỗi SM. Block dùng nhiều shared memory quá thì SM chứa được ít block, nên occupancy tụt.

Nhưng occupancy không phải "càng cao càng tốt". Tới một mức nào đó, có thêm warp cũng không giúp gì. Lab này cho bạn tìm mức đó trên chính máy mình.

**Đề bài**

Kernel `scale_copy` là một phép copy có nhân hệ số (memory-bound), và có "chạm" vào vùng shared memory động để compiler không bỏ qua nó.

Bạn viết:

- **Subtask duy nhất — `theoretical_occupancy(block, smem, max_threads_per_sm)`** (TODO 5a). Trả về occupancy lý thuyết (số thực từ 0 đến 1) của `scale_copy` khi chạy với `block` thread mỗi block và `smem` byte shared memory động mỗi block. Dùng API `cudaOccupancyMaxActiveBlocksPerMultiprocessor` để hỏi xem một SM chứa được bao nhiêu block, rồi đổi ra tỉ lệ thread.

Chương trình sau đó chạy hai thí nghiệm, in occupancy cạnh GB/s đo được:

- **Thí nghiệm A:** đổi block size, không dùng shared memory.
- **Thí nghiệm B:** giữ block 256, tăng dần shared memory "chiếm chỗ" để ép occupancy giảm.

**Dữ liệu vào**

Mảng `n = 2^25` float. Các số giới hạn của SM lấy từ `device_report()` (chính là các số bạn đã ghi ở Lab 0).

**Kết quả cần có**

Hàm trả về `(số block mỗi SM × block) / max_threads_per_sm`.

**Ví dụ**

Giả sử SM chứa tối đa 1024 thread và 64 KB shared memory. Block 256 thread, mỗi block dùng 24 KB shared:

- Theo shared memory: `⌊64 / 24⌋ = 2` block.
- Theo số thread: `1024 / 256 = 4` block.
- Lấy giới hạn chặt nhất: 2 block, tức 512 thread. Occupancy = `512 / 1024 = 50%`.

**Cách chấm**

Nếu hàm trả về 0, chương trình in `FAIL` (chưa làm TODO). Ngoài ra không có OK/FAIL: phần chấm là bạn **tự tính trước** cột "Tính tay" rồi so với cột API.

**Bắt tay làm:** **File bài làm:** [labs/exercises/lab5_occupancy.cu](labs/exercises/lab5_occupancy.cu) · **Lời giải:** [labs/solutions/lab5_occupancy.cu](labs/solutions/lab5_occupancy.cu) · **Chạy:** `.\build.ps1 -Lab lab5 -Run`

**Trước khi chạy:** dùng số liệu của Lab 0, **tự tính bằng tay** occupancy cho từng cấu hình:

| Cấu hình | Tính tay | API | GB/s |
|---|---|---|---|
| block 32, smem 0 | | | |
| block 256, smem 0 | | | |
| block 1024, smem 0 | | | |
| block 256, smem 24 KB | | | |
| block 256, smem 48 KB | | | |

**Câu hỏi sau khi chạy:** occupancy giảm tới mức nào thì GB/s bắt đầu tụt? Câu "occupancy phải 100%" đúng hay sai với kernel này? Với transpose_4x ở Lab 2 thì sao?

Thêm: chạy `nvcc --resource-usage -arch=native exercises/lab5_occupancy.cu` để xem số register mỗi kernel dùng.

### 11.8. Lab 6 — Atomics và tranh chấp: histogram (§8)

**Bối cảnh**

Cả lớp 40 học sinh bỏ phiếu bằng cách lên bảng gạch vào ô của ứng viên mình chọn. Nếu phiếu rải đều cho 10 ứng viên, mọi người gạch ở 10 ô khác nhau và xong nhanh. Nếu cả lớp bầu cùng một người, 40 người chen nhau trước **một** ô, phải đứng xếp hàng.

Trên GPU, "gạch vào ô" là `atomicAdd`. Atomic đảm bảo không ai ghi đè lên ai, nên kết quả luôn đúng. Nhưng các thread chạm **cùng một địa chỉ** sẽ bị xếp hàng lần lượt, gọi là **tranh chấp** (contention). Kỹ thuật chữa là **privatization**: mỗi tổ có một tờ phiếu riêng, đếm xong trong tổ rồi mới cộng lên bảng. Ý tưởng này dùng trong histogram, top-k, sampling token, và gom gradient khi train.

**Đề bài**

Cho mảng `data` gồm `n` byte (giá trị 0..255) trên GPU. Đếm số lần xuất hiện của mỗi giá trị, ghi vào `hist[0..255]` (đã được xóa về 0).

Có sẵn:

- `hist_global`: grid-stride loop, mỗi byte một `atomicAdd(&hist[data[i]], 1)` thẳng vào global memory.

Bạn viết:

- **Subtask duy nhất — `hist_shared`** (TODO 6a). Privatization:
  1. Mỗi block có `__shared__ unsigned int local[256]`; các thread cùng nhau xóa nó về 0.
  2. `__syncthreads()`.
  3. Grid-stride loop: `atomicAdd(&local[data[i]], 1)` (atomic trên shared, rẻ hơn nhiều).
  4. `__syncthreads()`.
  5. Mỗi thread lo một bin: nếu `local[bin] > 0` thì `atomicAdd(&hist[bin], local[bin])`.

**Dữ liệu vào**

- `n = 2^26` byte (64 MB). Block 256 thread (đúng bằng số bin), grid = `số SM × (thread tối đa mỗi SM / 256) × 4`.
- Hai bộ dữ liệu: **uniform** (byte ngẫu nhiên, atomic rải đều 256 bin) và **skewed** (100% byte bằng 7, mọi atomic dồn vào một bin).

**Kết quả cần có**

`hist[b]` bằng đúng số byte có giá trị `b`, khớp với bản đếm trên CPU, cho cả hai bộ dữ liệu.

**Ví dụ**

`data = [3, 7, 7, 0, 7, 3]` cho kết quả `hist[0] = 1`, `hist[3] = 2`, `hist[7] = 3`, các bin khác bằng 0.

Với `hist_global`, ba thread đọc số 7 sẽ xếp hàng để cộng vào `hist[7]` trong global memory. Với `hist_shared`, nếu cả 6 phần tử thuộc cùng một block, block đó đếm trong `local` rồi chỉ cần **3** atomic lên global (cho bin 0, 3, 7), thay vì 6.

**Cách chấm**

Mỗi kernel, mỗi bộ dữ liệu: so toàn bộ 256 bin với bản CPU. Khớp thì `OK`. Sau đó in thời gian và GB/s.

**Bắt tay làm:** **File bài làm:** [labs/exercises/lab6_histogram.cu](labs/exercises/lab6_histogram.cu) · **Lời giải:** [labs/solutions/lab6_histogram.cu](labs/solutions/lab6_histogram.cu) · **Chạy:** `.\build.ps1 -Lab lab6 -Run`

**Dự đoán trước khi chạy:** `hist_global` chậm đi bao nhiêu lần khi chuyển uniform → skewed? `hist_shared` thì sao?

**Câu hỏi sau khi chạy:** uniform → skewed làm mỗi bản chậm đi bao nhiêu lần? Với skewed, `hist_shared` vẫn chậm hơn uniform, vì sao? Muốn giảm tiếp tranh chấp thì làm gì? (Gợi ý: mỗi warp một bản sao histogram.)

> **Ghi chú:** bài tập gốc dùng cluster + distributed shared memory cần CC 9.0+ (Hopper trở lên). Privatization qua shared memory là phiên bản chạy được trên mọi GPU, và cũng là ý tưởng nền của bản DSMEM.

### 11.9. Lab 7 — Mini-project: softmax theo hàng

**Bối cảnh**

Mỗi khi LLM quyết định token tiếp theo, nó có một dãy "điểm số" (logits) cho từng từ trong từ điển, và phải biến dãy điểm đó thành **xác suất**: số dương, cộng lại bằng 1. Phép biến đổi đó là softmax. Trong attention, mỗi token cũng tính softmax trên điểm tương đồng với các token khác. Softmax chạy hàng nghìn lần cho mỗi token sinh ra.

Công thức ổn định về số học:

```text
softmax(x)_j = exp(x_j − max(x)) / Σ_k exp(x_k − max(x))
```

Trừ `max(x)` để `exp` không bao giờ nhận số dương lớn (tránh tràn số); kết quả toán học không đổi.

Đây là lab tổng kết bài 2.3: một kernel softmax tốt cần **coalescing** (Lab 1), **reduction** bằng warp shuffle (Lab 3), và **shared memory + `__syncthreads()`** để gom kết quả giữa các warp (Lab 2).

**Đề bài**

Cho ma trận `x` kích thước `rows × cols` (float, row-major). Tính `y` cùng kích thước, với mỗi hàng của `y` là softmax của hàng tương ứng của `x`.

Có sẵn:

- `softmax_thread_per_row`: mỗi thread lo trọn một hàng. Kết quả đúng, nhưng thread `t` và thread `t+1` đọc hai **hàng** khác nhau, cách nhau `cols` phần tử. Đó là stride = 2048, không coalesced.
- `warp_max`, `warp_sum`: reduce trong một warp bằng `__shfl_down_sync` (kết quả đúng nằm ở lane 0).

Bạn viết:

- **Subtask 1 — `block_reduce(v, is_max, shared)`** (TODO 7a). Mỗi thread trong block đưa vào một giá trị `v`; hàm trả về max (nếu `is_max`) hoặc tổng của cả block, và **mọi thread** đều nhận được kết quả. Cách làm: reduce trong warp → lane 0 ghi `shared[warp]` → `__syncthreads()` → warp 0 reduce tiếp 8 giá trị (lane thừa dùng giá trị trung hòa: `-FLT_MAX` cho max, `0` cho tổng) → ghi `shared[0]` → `__syncthreads()` → mọi thread đọc `shared[0]`.
- **Subtask 2 — `softmax_block_per_row`** (TODO 7b). Một **block** lo một hàng (grid = `rows`). Ba lượt đi qua hàng, mỗi lượt dùng vòng `for (c = threadIdx.x; c < cols; c += blockDim.x)`:
  1. Tìm max cục bộ, rồi `m = block_reduce(…, true, …)`.
  2. Cộng `__expf(x − m)` cục bộ, rồi `s = block_reduce(…, false, …)`.
  3. Ghi `y = __expf(x − m) / s`.

**Dữ liệu vào**

`rows = 4096`, `cols = 2048`, giá trị ngẫu nhiên. Block 256 thread.

**Kết quả cần có**

Sai số tuyệt đối lớn nhất so với bản CPU tính bằng `double` phải nhỏ hơn `1e-5`.

**Ràng buộc**

`block_reduce` được gọi **hai lần liên tiếp** với cùng mảng `shared`. Lần gọi thứ hai không được ghi đè `shared[0]` trong khi còn thread chưa đọc kết quả lần một.

**Ví dụ**

Hàng `x = [1, 2, 3]`. `max = 3`. `exp(x − 3) = [e⁻², e⁻¹, 1] ≈ [0.135, 0.368, 1]`, tổng ≈ 1.503. Kết quả `y ≈ [0.090, 0.245, 0.665]`, cộng lại bằng 1.

Với block 256 thread và `cols = 2048`, thread 0 đọc cột 0, 256, 512, …; thread 1 đọc cột 1, 257, 513, …. Ở mỗi vòng lặp, 32 thread của một warp đọc 32 cột liền nhau của **cùng một hàng**.

**Cách chấm**

Mỗi kernel: so toàn bộ `y` với bản CPU, sai số < 1e-5 thì `OK`. In thời gian, GB/s và % peak.

**Bắt tay làm:** **File bài làm:** [labs/exercises/lab7_softmax.cu](labs/exercises/lab7_softmax.cu) · **Lời giải:** [labs/solutions/lab7_softmax.cu](labs/solutions/lab7_softmax.cu) · **Chạy:** `.\build.ps1 -Lab lab7 -Run`

**Dự đoán trước khi chạy:** bản có sẵn đạt bao nhiêu % peak? Bản của bạn nên đạt bao nhiêu?

**Câu hỏi sau khi chạy:** vì sao vòng lặp `c += blockDim.x` lại coalesced? Bản của bạn đọc `x` mấy lần? Có cách nào bớt một lần đọc không?

**Thử thách tiếp:**

- **Online softmax:** tính max và tổng trong *một* lần đọc (khi gặp max mới, nhân tổng cũ với `exp(m_cũ − m_mới)`). Đây là ý tưởng lõi của FlashAttention.
- Đọc bằng `float4` (16 byte mỗi thread). Đo lại GB/s sau mỗi bước.

### 11.10. Tự đánh giá

Bạn đã nắm bài 2.3 khi trả lời được, **bằng số đo của chính mình**:

1. Kernel memory-bound tốt nhất của bạn đạt bao nhiêu % peak?
2. Uncoalesced và bank conflict, mỗi thứ làm mất bao nhiêu lần tốc độ trên máy bạn?
3. Một ví dụ mà "thuật toán song song đẹp hơn" lại chậm hơn, và vì sao.
4. Khi nào occupancy thấp không làm chậm kernel?

### 11.11. Bài tập nâng cao (cần phần cứng mới hơn hoặc tự mở rộng)

1. Dùng `cuda::atomic_ref` với các scope khác nhau (`block`, `device`, `system`) trong Lab 6; đo và giải thích lựa chọn.
2. *(CC 9.0+)* Cài đặt histogram bằng distributed shared memory với cluster size 2, 4, 8.
3. Dùng `cuda::arch_traits` để viết kernel chọn cấu hình theo CC.
4. Viết matmul SIMT dùng shared memory tiling (32×32) cho ma trận 2048×2048, so GFLOPS với `cublasSgemm`. Đây là cầu nối sang bài matmul và roofline.

---

## 12. Bẫy thường gặp

| Bẫy | Thực tế |
|---|---|
| Quên `__syncthreads` sau khi ghi shared | Thread khác đọc dữ liệu chưa ghi xong. |
| Đặt `__syncthreads` trong nhánh điều kiện | Có thể deadlock nếu không phải mọi thread đều đến barrier. |
| Nghĩ shared memory là toàn grid | Shared memory chỉ trong một block (trừ DSMEM của cluster). |
| Dùng stride 32 khi truy cập shared | 32-way bank conflict; padding +1. |
| Coalescing chỉ dựa vào index | Cần kiểm tra thứ tự thread trong warp và địa chỉ thực tế. |
| Lạm dụng atomic | Serialize, giảm hiệu năng; dùng reduction cục bộ trước. |
| Đo occupancy chỉ bằng số thread | Còn bị giới hạn bởi register, shared memory, số block/SM. |
| Nghĩ block lên SM theo thứ tự | Không có bảo đảm; không được phụ thuộc. |
| Đo tốc độ trước khi kiểm tra kết quả | Kernel sai hoặc trống thường chạy "rất nhanh". Luôn kiểm tra đúng/sai trước (Lab 1–7). |
| Đo lần chạy đầu tiên | Lần đầu có chi phí khởi tạo; warmup rồi lấy median nhiều lần (`bench()` trong `common.cuh`). |
| Tin rằng thuật toán "cây" luôn nhanh hơn | Mỗi tầng một `__syncthreads()`; ở Lab 3, bản cộng tuần tự có thể thắng bản cây ngây thơ. |

---

## 13. Tóm tắt

- **SIMT**: thread có state riêng, warp chạy cùng instruction; divergence làm giảm hiệu năng.
- **Thread hierarchy**: grid → block → thread; `threadIdx.x` nhanh nhất.
- **`__syncthreads()`** đồng bộ trong block, là barrier bắt buộc khi chia sẻ dữ liệu.
- **Bộ nhớ**: global (grid), shared (block), register/local (thread), constant (grid, read-only).
- **Coalescing**: 32-byte transaction; thread liên tiếp → phần tử liên tiếp.
- **Shared memory**: 32 bank; bank conflict khi nhiều thread cùng bank khác địa chỉ; padding để tránh.
- **Matrix transpose**: global memory ghi không coalesced; shared memory + padding giải quyết cả hai.
- **Atomic**: cần cho read-modify-write toàn cục; dùng tiết kiệm, giảm contention bằng partial sum.
- **Occupancy**: phụ thuộc thread/block, register, shared memory, giới hạn block/SM.

---

## 14. Câu hỏi ôn tập

1. SIMT là gì? Warp là gì? Divergence ảnh hưởng thế nào?
2. Vì sao `threadIdx.x` được gọi là chiều nhanh nhất?
3. `__syncthreads()` làm gì? Nó có đồng bộ giữa các block không?
4. Kể tên 5 không gian bộ nhớ và phạm vi của chúng.
5. Shared memory nằm ở đâu và chia sẻ tài nguyên với gì?
6. Một warp đọc 32 phần tử 4 byte liên tiếp cần bao nhiêu transaction 32 byte?
7. Vì sao ghi trong transpose global memory không coalesced?
8. Bank conflict là gì? Nêu cách khắc phục.
9. Khi nào dùng atomic? Vì sao không nên lạm dụng?
10. Tính occupancy cho kernel 512 thread/block trên SM có 2048 thread tối đa.

<details>
<summary><strong>Đáp án gợi ý</strong></summary>

1. SIMT là mô hình nhiều thread chạy cùng instruction; warp là nhóm 32 thread; divergence là các lane rẽ nhánh khác nhau, buộc thực thi tuần tự các nhánh.
2. Vì khi linearize, `threadIdx.x` thay đổi nhanh nhất; các thread liên tiếp trong warp có `threadIdx.x` liên tiếp.
3. Barrier đồng bộ mọi thread trong block; không đồng bộ giữa các block.
4. Global (grid), constant (grid), shared (block), local (thread), register (thread).
5. Trên mỗi SM, chia sẻ vật lý với L1 cache.
6. 128 byte / 32 byte = **4 transaction**.
7. Vì `myCol` là chỉ số hàng của `c`, mỗi bước `threadIdx.x` nhảy `m` phần tử → stride lớn.
8. Nhiều thread trong warp truy cập các địa chỉ khác nhau trong cùng bank; khắc phục bằng padding hoặc đổi layout.
9. Khi cần read-modify-write nguyên tử trên global; lạm dụng gây serialize và giảm hiệu năng.
10. 2048/512 = 4 block/SM → 2048 thread → occupancy 100% (nếu không bị giới hạn khác).

</details>

---

## 15. Thuật ngữ

| Thuật ngữ | Giải thích |
|---|---|
| **SIMT** | Single Instruction, Multiple Thread. |
| **Warp** | Nhóm 32 thread được lập lịch cùng nhau. |
| **Divergence** | Các thread trong warp đi các nhánh khác nhau. |
| **Coalescing** | Gộp truy cập bộ nhớ của warp thành ít transaction 32 byte. |
| **Bank conflict** | Nhiều thread truy cập cùng bank khác địa chỉ, gây serialize. |
| **Shared memory** | Bộ nhớ Scratchpad trên SM, phạm vi block. |
| **DSMEM** | Distributed shared memory trong cluster. |
| **Atomic** | Phép read-modify-write nguyên tử. |
| **Occupancy** | Tỷ lệ warp active / warp tối đa của SM. |
| **Register spill** | Register tràn ra local memory. |

---

## 16. Tài liệu tham khảo

1. NVIDIA, *CUDA Programming Guide v13.5*, §2.3 Writing SIMT Kernels — https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html
2. NVIDIA, *CUDA Programming Guide*, §1.2 Programming Model — https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html
3. NVIDIA, *CUDA C++ Best Practices Guide* — https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/
4. NVIDIA, *Nsight Compute* — https://developer.nvidia.com/nsight-compute
5. NVIDIA, *Cooperative Groups* — https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#cooperative-groups
