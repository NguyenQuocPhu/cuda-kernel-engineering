# Bài giảng 2.1 — CUDA C++ nhập môn

| | |
|---|---|
| **Nguồn** | NVIDIA CUDA Programming Guide v13.5 — §2.1 *Intro to CUDA C++* |
| **URL gốc** | https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/intro-to-cuda-cpp.html |
| **Hình ảnh** | `images/` (lưới thread block minh hoạ mô hình thực thi) |
| **Dữ liệu crawl** | `data/source.html`, `data/source.txt`, `data/metadata.json` |
| **Bản trình bày** | `index.html` |
| **Thời lượng gợi ý** | 90 phút (60 phút lý thuyết + 30 phút thực hành) |
| **Đối tượng** | Sinh viên đã biết C++ cơ bản, chưa từng viết kernel CUDA |
| **Biên soạn** | 22/11/2026 |

---

## 1. Mục tiêu học tập

### 1.1. Mục tiêu

Sau bài giảng này, người học có thể:

1. Viết và launch một **kernel CUDA C++** bằng cú pháp triple-chevron.
2. Tính **global thread index**, thêm **bounds check** và chọn **grid size** đúng.
3. Phân biệt **unified memory** và **explicit memory management**; biết khi nào dùng `cudaMallocManaged`, `cudaMalloc`, `cudaMemcpy`, `cudaMallocHost`.
4. Giải thích vì sao kernel launch **bất đồng bộ** và cách đồng bộ bằng `cudaDeviceSynchronize`.
5. Kiểm tra lỗi CUDA đúng cách với `cudaError_t`, `cudaGetLastError`, `cudaPeekAtLastError` và `CUDA_LOG_FILE`.
6. Phân biệt các specifier `__global__`, `__device__`, `__host__`, `__shared__`, `__constant__`, `__managed__`.
7. Hiểu **thread block cluster** (CC 9.0+) và khi nào cần đến nó.

### 1.2. Kế hoạch giảng dạy gợi ý (90 phút)

| Thời gian | Nội dung | Hình thức |
|---|---|---|
| 0–10' | Ôn mô hình CUDA, kernel và grid | Thuyết giảng |
| 10–30' | Kernel, launch, index, bounds check | Giảng + code trực tiếp |
| 30–50' | Unified vs explicit memory | So sánh + demo |
| 50–65' | Đồng bộ, runtime init, báo lỗi | Giảng + bài tập nhỏ |
| 65–80' | Specifier, cluster, ví dụ vecAdd | Thực hành |
| 80–90' | Bẫy thường gặp, quiz, tổng kết | Hỏi đáp |

> **Mẹo:** bài này nên dạy ngay sau bài 1.3. Học viên đã biết PTX/cubin/fatbin sẽ hiểu vì sao `nvcc` cần `-arch` và vì sao lỗi launch lại xuất hiện muộn.

---

## 2. CUDA C++ trong bức tranh tổng thể

CUDA C++ là cách phổ biến nhất để lập trình GPU NVIDIA. Chương này dùng **CUDA Runtime API** — API bậc cao, được xây trên **CUDA Driver API** cấp thấp hơn.

```text
Ứng dụng C++ của bạn
        │  gọi cudaMalloc, cudaMemcpy, kernel<<<...>>>
        ▼
CUDA Runtime API  (cudart, cuda_runtime.h)
        │  được hiện thực bên trên
        ▼
CUDA Driver API   (libcuda, cuda.h)
        ▼
NVIDIA Driver  →  GPU
```

Điều kiện để chạy: đã cài **NVIDIA Driver**, **CUDA Toolkit** và có GPU NVIDIA được hỗ trợ. Toolkit cung cấp `nvcc`, header và các thư viện; driver là thứ thực sự nói chuyện với phần cứng.

> **Ghi chú:** mã C++ thuần (host-only) vẫn có thể biên dịch bằng compiler thường. Chỉ file `.cu` chứa device code mới cần `nvcc` — hoặc cần được biên dịch theo quy trình tách host/device.

---

## 3. Kernel và execution configuration

### 3.1. Kernel là gì?

**Kernel** là hàm chạy trên GPU, được gọi từ host, thực thi bởi rất nhiều thread song song. Kernel được khai báo bằng specifier `__global__` và **luôn trả về `void`**.

```cpp
// Kernel definition
__global__ void vecAdd(float* A, float* B, float* C)
{
    // mỗi thread sẽ xử lý một phần tử
}
```

### 3.2. Launch kernel

Số thread chạy kernel được quy định trong **execution configuration** — phần nằm trong ba dấu ngoặc nhọn `<<< >>>`:

```cpp
int main()
{
    // grid 1 block, mỗi block 256 thread
    vecAdd<<<1, 256>>>(A, B, C);
}
```

Hai tham số đầu là:

1. **Grid dimensions** — số thread block trong grid.
2. **Thread block dimensions** — số thread trong mỗi block.

Với grid/block 1 chiều, có thể truyền số nguyên. Với 2 hoặc 3 chiều, dùng `dim3`:

```cpp
dim3 grid(16, 16);
dim3 block(8, 8);
MatAdd<<<grid, block>>>(A, B, C);
```

Mỗi block tối đa **1024 thread** trên các GPU hiện nay, vì toàn bộ thread của block phải nằm trên cùng một SM và chia sẻ tài nguyên của SM. Nếu tài nguyên cho phép, nhiều block có thể cùng nằm trên một SM.

> **Điểm quan trọng:** kernel launch **bất đồng bộ** với host. Lệnh launch trả về ngay, có thể trước khi kernel bắt đầu chạy. Muốn biết kernel đã xong, phải đồng bộ (mục 7).

![Lưới thread block](images/web/grid-of-thread-blocks.png)

*Hình: Grid gồm nhiều thread block; mỗi block được gán vào một SM, một SM có thể chứa nhiều block. (Nguồn: CUDA Programming Guide, §2.3)*

### 3.3. `cudaLaunchKernelEx`

Ngoài triple-chevron, có thể launch bằng `cudaLaunchKernelEx` khi cần cấu hình mở rộng (cluster, attribute, dynamic shared memory...). Triple-chevron là cách viết phổ biến và được dùng xuyên suốt bài này.

---

## 4. Chỉ số thread, bounds checking và grid sizing

### 4.1. Các biến built-in

Trong kernel, mỗi thread xác định vị trí của mình qua bốn biến:

| Biến | Ý nghĩa |
|---|---|
| `threadIdx` | Chỉ số thread **trong block** |
| `blockDim` | Kích thước block (số thread mỗi chiều) |
| `blockIdx` | Chỉ số block **trong grid** |
| `gridDim` | Kích thước grid (số block mỗi chiều) |

Cả bốn đều có ba thành phần `.x`, `.y`, `.z`. Chiều nào không chỉ định khi launch sẽ mặc định là **1**. `threadIdx` và `blockIdx` đánh số từ **0**.

### 4.2. Global index

Với grid/block 1 chiều, chỉ số toàn cục của thread là:

```cpp
int workIndex = threadIdx.x + blockDim.x * blockIdx.x;
```

Ví dụ vector 1024 phần tử, launch `<<<4, 256>>>`:

- Block 0: `workIndex = threadIdx.x` (0…255)
- Block 1: `workIndex = threadIdx.x + 256` (256…511)
- Block 2: `workIndex = threadIdx.x + 512`
- Block 3: `workIndex = threadIdx.x + 768`

### 4.3. Bounds check

Nếu độ dài vector không chia hết cho block size, phải kiểm tra biên:

```cpp
__global__ void vecAdd(float* A, float* B, float* C, int vectorLength)
{
    int workIndex = threadIdx.x + blockDim.x * blockIdx.x;

    if (workIndex < vectorLength)
    {
        C[workIndex] = A[workIndex] + B[workIndex];
    }
}
```

Thread vượt biên thoát ra mà không truy cập bộ nhớ. Launch thừa một ít thread trong block không tốn kém; nhưng **launch thừa cả block mà không thread nào làm việc** là lãng phí và nên tránh.

### 4.4. Tính số block

Cần làm tròn lên:

```cpp
int threads = 256;
int blocks = (vectorLength + threads - 1) / threads;
vecAdd<<<blocks, threads>>>(devA, devB, devC, vectorLength);
```

Hoặc dùng tiện ích `cuda::ceil_div` của CCCL:

```cpp
#include <cuda/cmath>

int threads = 256;
int blocks = cuda::ceil_div(vectorLength, threads);
```

`256` thread/block là lựa chọn khởi đầu hợp lý, không phải quy tắc cố định. Block size ảnh hưởng đến occupancy và hiệu năng; sẽ bàn kỹ ở bài 2.3.

---

## 5. Quản lý bộ nhớ: Unified Memory

Để kernel đọc/ghi được mảng, dữ liệu phải nằm trong bộ nhớ mà GPU truy cập được. Có hai cách phổ biến: **unified memory** và **explicit memory management**.

### 5.1. Cấp phát bằng `cudaMallocManaged`

Unified memory để **NVIDIA Driver** tự quản lý việc di chuyển dữ liệu giữa CPU và GPU. Cấp phát bằng `cudaMallocManaged`, giải phóng bằng `cudaFree`:

```cpp
void unifiedMemExample(int vectorLength)
{
    float* A = nullptr;
    float* B = nullptr;
    float* C = nullptr;

    cudaMallocManaged(&A, vectorLength * sizeof(float));
    cudaMallocManaged(&B, vectorLength * sizeof(float));
    cudaMallocManaged(&C, vectorLength * sizeof(float));

    initArray(A, vectorLength);
    initArray(B, vectorLength);

    int threads = 256;
    int blocks = cuda::ceil_div(vectorLength, threads);
    vecAdd<<<blocks, threads>>>(A, B, C, vectorLength);

    cudaDeviceSynchronize();

    cudaFree(A);
    cudaFree(B);
    cudaFree(C);
}
```

Driver bảo đảm dữ liệu accessible với CPU hoặc GPU tại thời điểm truy cập. Trên một số hệ Linux có HMM/ATS, **toàn bộ system memory** đã là unified memory; không cần `cudaMallocManaged`.

### 5.2. Biến `__managed__`

Có thể khai báo biến toàn cục:

```cpp
__managed__ float coefficients[256];
```

Biến này nằm trong unified memory và được quản lý bởi driver.

> **Lưu ý:** unified memory tiện nhưng không miễn phí. Việc migrate page có thể gây chậm nếu truy cập luân phiên CPU–GPU. Với workload hiệu năng cao, hãy đo và cân nhắc explicit memory hoặc hint `cudaMemAdvise`/`cudaMemPrefetchAsync` (bài 2.6).

---

## 6. Quản lý bộ nhớ tường minh

### 6.1. Cấp phát và copy

Explicit memory cho phép kiểm soát chính xác bộ nhớ nằm ở đâu và copy khi nào:

```cpp
void explicitMemExample(int vectorLength)
{
    float *A, *B, *C;
    float *devA, *devB, *devC;

    // Page-locked host memory (pinned)
    cudaMallocHost(&A, vectorLength * sizeof(float));
    cudaMallocHost(&B, vectorLength * sizeof(float));
    cudaMallocHost(&C, vectorLength * sizeof(float));

    // Device memory
    cudaMalloc(&devA, vectorLength * sizeof(float));
    cudaMalloc(&devB, vectorLength * sizeof(float));
    cudaMalloc(&devC, vectorLength * sizeof(float));

    // Host → Device
    cudaMemcpy(devA, A, vectorLength * sizeof(float), cudaMemcpyDefault);
    cudaMemcpy(devB, B, vectorLength * sizeof(float), cudaMemcpyDefault);
    cudaMemset(devC, 0, vectorLength * sizeof(float));

    int threads = 256;
    int blocks = cuda::ceil_div(vectorLength, threads);
    vecAdd<<<blocks, threads>>>(devA, devB, devC, vectorLength);
    cudaDeviceSynchronize();

    // Device → Host
    cudaMemcpy(C, devC, vectorLength * sizeof(float), cudaMemcpyDefault);

    cudaFree(devA);
    cudaFree(devB);
    cudaFree(devC);
    cudaFreeHost(A);
    cudaFreeHost(B);
    cudaFreeHost(C);
}
```

### 6.2. `cudaMemcpyKind`

Tham số cuối của `cudaMemcpy` xác định hướng copy:

| Giá trị | Ý nghĩa |
|---|---|
| `cudaMemcpyHostToDevice` | CPU → GPU |
| `cudaMemcpyDeviceToHost` | GPU → CPU |
| `cudaMemcpyDeviceToDevice` | GPU → GPU |
| `cudaMemcpyDefault` | Tự suy ra từ pointer (nhờ unified virtual address space) |

`cudaMemcpy` là **đồng bộ**: nó chỉ trả về khi copy xong. Copy bất đồng bộ dùng `cudaMemcpyAsync` (bài 2.5).

### 6.3. Page-locked memory

`cudaMallocHost` cấp phát **pinned/page-locked** memory trên host. Lợi ích:

- Copy CPU↔GPU nhanh hơn.
- Cần thiết cho **asynchronous copy**.
- Có thể map để GPU truy cập trực tiếp.

Nhưng page-lock quá nhiều sẽ làm giảm hiệu năng hệ thống. Chỉ pin những buffer thực sự dùng để trao đổi với GPU.

### 6.4. Chọn cách nào?

| Tiêu chí | Unified Memory | Explicit Memory |
|---|---|---|
| Độ đơn giản | Cao | Thấp hơn |
| Kiểm soát vị trí dữ liệu | Ít | Nhiều |
| Overlap copy/compute | Hạn chế | Chủ động |
| Hiệu năng đỉnh | Có thể thấp hơn | Thường tốt hơn |
| Phù hợp | Prototype, dữ liệu vừa phải | Ứng dụng hiệu năng cao |

---

## 7. Đồng bộ CPU–GPU

Kernel launch bất đồng bộ, nên host có thể tiếp tục chạy trước khi kernel xong. Cách đơn giản nhất để chờ **toàn bộ GPU**:

```cpp
cudaDeviceSynchronize();
```

Trong các ví dụ nhỏ, một lệnh này là đủ. Trong ứng dụng lớn có nhiều stream, `cudaDeviceSynchronize` sẽ chờ **tất cả** công việc trên mọi stream — đôi khi quá thô. Khi đó nên dùng `cudaStreamSynchronize` hoặc CUDA Events (bài 2.5).

> **Cảnh báo:** đừng gọi `cudaDeviceSynchronize` trong vòng lặp nóng chỉ để "cho chắc". Nó phá vỡ khả năng overlap và làm mất lợi ích của lập trình bất đồng bộ.

---

## 8. Runtime initialization và error checking

### 8.1. Runtime khởi tạo khi nào?

CUDA runtime tạo **primary context** cho mỗi device. Context được khởi tạo ở lần gọi runtime API đầu tiên cần context, và được chia sẻ giữa các host thread. Device code được JIT-compile (nếu cần) và nạp vào bộ nhớ GPU trong quá trình này.

Từ CUDA 12.0:

- `cudaInitDevice` và `cudaSetDevice` khởi tạo runtime + primary context.
- Nếu chưa gọi, runtime tự dùng device 0 và tự khởi tạo khi cần.
- `cudaDeviceReset` hủy primary context; lần gọi runtime tiếp theo sẽ tạo context mới.

Điều này quan trọng khi **đo thời gian**: lần gọi đầu tiên có thể bao gồm cả chi phí khởi tạo.

### 8.2. `cudaError_t`

Mọi API CUDA trả về `cudaError_t`; thành công là `cudaSuccess`. Trong production, **luôn kiểm tra**. Một macro tiện dụng:

```cpp
#define CUDA_CHECK(expr_to_check) do {                     \
    cudaError_t result = expr_to_check;                    \
    if (result != cudaSuccess) {                           \
        fprintf(stderr, "CUDA Error: %s:%i:%d = %s\n",     \
                __FILE__, __LINE__, result,                \
                cudaGetErrorString(result));               \
    }                                                      \
} while (0)
```

Dùng:

```cpp
CUDA_CHECK(cudaMalloc(&devA, vectorLength * sizeof(float)));
```

### 8.3. Lỗi bất đồng bộ

Kernel launch bằng triple-chevron **không trả về** `cudaError_t`. Phải kiểm tra error state:

```cpp
vecAdd<<<blocks, threads>>>(devA, devB, devC);
CUDA_CHECK(cudaGetLastError());      // lỗi launch / lỗi async trước đó
CUDA_CHECK(cudaDeviceSynchronize()); // lỗi xảy ra trong lúc kernel chạy
```

- `cudaGetLastError()` trả về lỗi hiện tại và **xóa** error state.
- `cudaPeekAtLastError()` trả về nhưng **không xóa**.
- `cudaErrorNotReady` (từ `cudaStreamQuery`/`cudaEventQuery`) không phải lỗi.

### 8.4. `CUDA_LOG_FILE`

Đặt biến môi trường `CUDA_LOG_FILE` để driver ghi log lỗi chi tiết ra file:

```bash
CUDA_LOG_FILE=cudaLog.txt ./app
```

Log có thể chỉ ra chính xác tham số nào sai, ví dụ block dimension vượt giới hạn. Tính năng này có từ driver **r570** trở lên.

---

## 9. Device/host functions và variable specifiers

### 9.1. Function specifiers

| Specifier | Ý nghĩa |
|---|---|
| `__global__` | Kernel entry point, gọi từ host (hoặc từ kernel khác nếu dynamic parallelism) |
| `__device__` | Hàm chạy trên GPU, gọi từ `__device__`/`__global__` |
| `__host__` | Hàm chạy trên CPU (mặc định) |
| `__host__ __device__` | Sinh cả hai phiên bản |

```cpp
__device__ float square(float x) { return x * x; }

__global__ void kernel(const float* in, float* out, int n)
{
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i < n) out[i] = square(in[i]);
}
```

Với hàm `__host__ __device__`, có thể dùng `#ifdef __CUDA_ARCH__` để viết code riêng cho GPU:

```cpp
__host__ __device__ void hello()
{
#ifdef __CUDA_ARCH__
    printf("GPU code, arch %d\n", __CUDA_ARCH__);
#else
    printf("CPU code\n");
#endif
}
```

### 9.2. Variable specifiers

| Specifier | Vị trí lưu trữ |
|---|---|
| `__device__` | Global memory |
| `__constant__` | Constant memory |
| `__managed__` | Unified memory |
| `__shared__` | Shared memory (trong block) |

Biến khai báo không specifier bên trong `__device__`/`__global__` sẽ nằm ở register nếu có thể, ngược lại ở local memory. Biến toàn cục không specifier nằm ở system memory.

> **Ghi chú:** `__shared__` chỉ có ý nghĩa bên trong kernel/block; mỗi block có bản sao riêng. `__constant__` là read-only với kernel và có phạm vi toàn grid.

---

## 10. Thread block clusters (CC 9.0+)

Từ **Compute Capability 9.0**, CUDA bổ sung một cấp tổ chức tùy chọn: **thread block cluster** — một nhóm các thread block.

- Các block trong cluster được **đồng lập lịch (co-scheduled)** trên cùng một **GPC** (GPU Processing Cluster).
- Cluster có thể 1, 2 hoặc 3 chiều.
- Kích thước cluster portable tối đa là **8 block**; phần cứng nhỏ hơn (hoặc MIG) có thể giảm giới hạn. Có thể query bằng `cudaOccupancyMaxPotentialClusterSize`.
- Các block trong cluster có thể đồng bộ bằng `cluster.sync()` (Cooperative Groups).
- Chúng truy cập được **distributed shared memory** — shared memory của tất cả block trong cluster.

Khai báo cluster bằng attribute compile-time:

```cpp
__global__ void __cluster_dims__(2, 1, 1)
cluster_kernel(float* input, float* output)
{
    // cluster 2 block theo trục x
}

int main()
{
    dim3 block(16, 16);
    dim3 grid(N / block.x, N / block.y);
    // grid phải là bội số của cluster size
    cluster_kernel<<<grid, block>>>(input, output);
}
```

Hoặc launch linh hoạt bằng `cudaLaunchKernelEx` với `cudaLaunchAttributeClusterDimension`.

> **Lưu ý:** trong kernel dùng cluster, `gridDim` vẫn là **tổng số block** (không phải số cluster) để tương thích. Muốn biết rank của block trong cluster, dùng Cooperative Groups API.

---

## 11. Thực hành: vecAdd hoàn chỉnh

### 11.1. Kernel

```cpp
#include <cuda_runtime_api.h>
#include <cuda/cmath>
#include <cstdio>

__global__ void vecAdd(float* A, float* B, float* C, int vectorLength)
{
    int workIndex = threadIdx.x + blockIdx.x * blockDim.x;
    if (workIndex < vectorLength)
    {
        C[workIndex] = A[workIndex] + B[workIndex];
    }
}
```

### 11.2. Host code với unified memory

```cpp
int main()
{
    const int n = 1 << 20; // 1.048.576 phần tử
    float *A, *B, *C;

    cudaMallocManaged(&A, n * sizeof(float));
    cudaMallocManaged(&B, n * sizeof(float));
    cudaMallocManaged(&C, n * sizeof(float));

    for (int i = 0; i < n; ++i) {
        A[i] = 1.0f;
        B[i] = 2.0f;
    }

    int threads = 256;
    int blocks = cuda::ceil_div(n, threads);
    vecAdd<<<blocks, threads>>>(A, B, C, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    for (int i = 0; i < 5; ++i)
        printf("C[%d] = %.1f\n", i, C[i]);

    cudaFree(A);
    cudaFree(B);
    cudaFree(C);
    return 0;
}
```

### 11.3. Build và chạy

```bash
nvcc vecAdd.cu -o vecAdd
./vecAdd
```

### 11.4. Lab thực chiến

Ba lab trong thư mục `labs/`. Mỗi lab là một file `.cu` đã có sẵn dữ liệu, phần kiểm tra đúng/sai và phần đo thời gian; bạn chỉ viết code ở chỗ `// TODO`.

```powershell
cd labs
.\build.ps1 -Lab lab1 -Run                  # bản bài tập (labs/exercises/)
.\build.ps1 -Src solutions -Lab lab1 -Run   # lời giải để so sánh
```

Cách làm: đọc đề của lab ngay bên dưới, **ghi dự đoán**, mở `labs/exercises/labN_*.cu` (hoặc bấm ▶ Làm ngay), viết code vào chỗ TODO, chạy tới khi hết `FAIL`. Dòng nào còn `FAIL` thì số đo của dòng đó vô nghĩa. Hướng dẫn chung và số tham chiếu: [labs/README.md](labs/README.md).

#### Lab 1 — vecAdd từ đầu đến cuối

**Bối cảnh**

Có một niềm tin rất phổ biến: "cứ đưa lên GPU là nhanh". Lab này kiểm tra niềm tin đó bằng phép tính đơn giản nhất có thể: cộng hai vector.

GPU và CPU có **bộ nhớ riêng**. Dữ liệu nằm trong RAM thì GPU không đọc được (ít nhất là không đọc nhanh được), nên mọi chương trình CUDA đều đi theo một khung chung: xin bộ nhớ trên GPU, chở dữ liệu từ RAM lên qua cổng PCIe, chạy kernel, chở kết quả về, rồi trả bộ nhớ. vecAdd là phiên bản nhỏ nhất của khung đó, và bạn sẽ tự viết từng bước.

Điều thú vị là chương trình đo **riêng từng chặng**. Bạn sẽ thấy kernel thì nhanh thật, nhưng cổng PCIe chậm hơn bộ nhớ GPU hàng chục lần. Với phép tính nhẹ như cộng vector, thời gian chở hàng có thể nuốt hết lợi ích.

**Đề bài**

Cho hai mảng `hA`, `hB` gồm `n` số float nằm trên host (CPU). Tính `hC[i] = hA[i] + hB[i]` với mọi `i`, bằng GPU, và đưa kết quả về `hC` trên host.

Bạn viết bốn phần:

- **Subtask 1 — kernel `vecAdd(A, B, C, n)`** (TODO 1a). Mỗi thread tính đúng một phần tử `C[i] = A[i] + B[i]`, với `i` là chỉ số toàn cục của thread. Thread nào có `i ≥ n` thì không làm gì.
- **Subtask 2 — `num_blocks(n, threads)`** (TODO 1b). Trả về số block cần launch để phủ hết `n` phần tử khi mỗi block có `threads` thread, **làm tròn lên**.
- **Subtask 3 — chặng đưa dữ liệu lên** (TODO 1c). Cấp phát `dA`, `dB`, `dC` trên GPU bằng `cudaMalloc`, rồi `cudaMemcpy` `hA`, `hB` lên `dA`, `dB`.
- **Subtask 4 — chặng đưa kết quả về** (TODO 1d). `cudaMemcpy` `dC` về `hC`, rồi `cudaFree` cả ba vùng nhớ.

**Dữ liệu vào**

- `n = 2^24 + 11` (khoảng 16.8 triệu phần tử, cố ý không chia hết cho 256).
- Block 256 thread.

**Kết quả cần có**

`hC[i] == hA[i] + hB[i]` với mọi `i`, khớp với kết quả vòng `for` trên CPU.

**Ràng buộc**

`cudaMemcpy` nhận số **byte**, không phải số phần tử.

**Ví dụ**

Với `n = 1000` và block 256 thread: `num_blocks(1000, 256) = 4` (vì 3 block chỉ phủ 768 phần tử). Grid có `4 × 256 = 1024` thread, nên 24 thread cuối (chỉ số 1000 đến 1023) phải đứng yên, không được đọc hay ghi.

**Cách chấm**

Chương trình so `hC` với kết quả CPU. Khớp thì `OK`. Nếu bạn chưa làm subtask 3 (con trỏ vẫn là `nullptr`), nó in `FAIL` và chỉ rõ TODO nào còn thiếu. Sau đó nó in thời gian của từng chặng.

**Bắt tay làm:** **File:** [labs/exercises/lab1_vecadd.cu](labs/exercises/lab1_vecadd.cu) · **Chạy:** `.\build.ps1 -Lab lab1 -Run`

**Dự đoán trước khi chạy:** với 16M float, chặng nào tốn nhiều thời gian nhất? Tính cả copy thì GPU nhanh hơn hay chậm hơn vòng `for` trên CPU?

| Chặng | Dự đoán (ms) | Đo được (ms) |
|---|---|---|
| Copy lên (A, B) | | |
| Kernel | | |
| Copy về (C) | | |
| CPU `for` | | |

**Bài học:** kernel có thể nhanh hơn CPU hàng chục lần, nhưng PCIe chậm hơn VRAM hàng chục lần. Với phép tính nhẹ như cộng vector, **chi phí copy ăn hết lợi ích**. Đây là lý do framework như PyTorch giữ tensor trên GPU suốt quá trình, và lý do model LLM được nạp lên VRAM **một lần** rồi dùng mãi.

#### Lab 2 — Grid 2D và hình dạng block

**Bối cảnh**

Ảnh, ma trận, bản đồ nhiệt đều là dữ liệu hai chiều. Để đánh chỉ số cho tự nhiên, CUDA cho bạn xếp thread thành block 2D và grid 2D bằng kiểu `dim3`: thread biết mình ở hàng nào, cột nào.

Câu hỏi đặt ra: 256 thread có thể xếp thành 256×1, 32×8, 16×16, 8×32 hay 1×256. Cùng số thread, cùng lượng việc. Vậy tốc độ có như nhau không?

Câu trả lời là **không**, và lý do dẫn thẳng tới khái niệm quan trọng nhất của bài 2.3 (coalescing). Lab này để bạn gặp hiện tượng đó trước khi được giải thích.

**Đề bài**

Cho hai ma trận `A`, `B` kích thước `rows × cols` (float, row-major, đã nằm trên GPU). Tính `C = A + B`, tức `C[r][c] = A[r][c] + B[r][c]`.

Bạn viết hai phần:

- **Subtask 1 — kernel `matAdd(A, B, C, rows, cols)`** (TODO 2a). Mỗi thread lo một phần tử. Tính cột `c` từ chiều **x** (`blockIdx.x`, `blockDim.x`, `threadIdx.x`) và hàng `r` từ chiều **y**. Chỉ số phẳng của phần tử là `r * cols + c`. Thread phải kiểm tra **cả hai** điều kiện `r < rows` và `c < cols`.
- **Subtask 2 — `make_grid(block, rows, cols)`** (TODO 2b). Trả về `dim3` grid đủ phủ `cols` theo chiều x và `rows` theo chiều y, mỗi chiều làm tròn lên riêng.

Sau đó chương trình tự chạy kernel của bạn với 5 hình dạng block, cùng 256 thread: `256×1, 32×8, 16×16, 8×32, 1×256`.

**Dữ liệu vào**

`rows = 3000`, `cols = 5000`, không chia hết cho 32.

**Kết quả cần có**

`C` khớp với kết quả tính trên CPU, cho cả 5 hình dạng block.

**Ví dụ**

Block `16×16`, `cols = 5000`, `rows = 3000`: grid = `(⌈5000/16⌉, ⌈3000/16⌉) = (313, 188)`. Thread `threadIdx = (3, 2)` trong block `blockIdx = (1, 0)` lo phần tử hàng `r = 0·16 + 2 = 2`, cột `c = 1·16 + 3 = 19`, chỉ số phẳng `2 · 5000 + 19 = 10019`.

**Cách chấm**

Với mỗi hình dạng block, chương trình kiểm tra `C` và in `OK`/`FAIL` kèm thời gian.

**Bắt tay làm:** **File:** [labs/exercises/lab2_matadd2d.cu](labs/exercises/lab2_matadd2d.cu) · **Chạy:** `.\build.ps1 -Lab lab2 -Run`

**Dự đoán trước khi chạy:** hình dạng nào chậm hẳn? Vì sao số thread bằng nhau mà tốc độ lại khác?

**Câu hỏi sau khi chạy:** 32 thread đầu tiên của một block (một warp) đọc những ô nào của `A` khi block là `256×1`? Khi block là `1×256` thì sao? Bạn sẽ gặp lại hiện tượng này dưới tên **coalescing** ở bài 2.3.

#### Lab 3 — Săn bug

**Bối cảnh**

Lỗi CUDA có một tính cách khó chịu: chúng **im lặng**. Kernel launch sai cấu hình thì không chạy, nhưng chương trình không dừng lại báo lỗi. Thread đọc ra ngoài mảng có khi vẫn "chạy được", chỉ cho ra số rác. Bạn chỉ thấy kết quả sai mà không biết vì sao.

Vì vậy, kỹ năng quan trọng nhất khi mới học CUDA không phải viết kernel nhanh, mà là **biết dùng công cụ để bắt lỗi**. Lab này là một cuộc săn: file đã có sẵn 3 bug, việc của bạn là tìm ra chúng bằng công cụ, không phải bằng cách đọc code đoán mò.

**Đề bài**

Chương trình nhân mỗi phần tử của mảng `n` số float với 3 bằng kernel `scale(x, n, a)`. File bài tập **build được và chạy được**, nhưng có 3 bug cài sẵn, đánh dấu `BUG 1`, `BUG 2`, `BUG 3` trong code. Không ai báo lỗi cho bạn: chương trình chỉ in `FAIL` hoặc ra số sai.

Làm theo quy trình:

1. **Quan sát:** chạy chương trình, ghi lại triệu chứng.
2. **Bật kiểm tra lỗi:** bọc các lệnh CUDA API bằng `CUDA_CHECK(...)`, và thêm `CUDA_CHECK_KERNEL()` ngay sau lệnh launch. Chạy lại xem lỗi nào lộ ra.
3. **Dùng compute-sanitizer** để bắt truy cập ngoài mảng:

```powershell
& "$env:CUDA_PATH\compute-sanitizer\compute-sanitizer.exe" bin\exercises\lab3_debug.exe
```

4. **Sửa** từng bug. Với mỗi bug, ghi một dòng theo mẫu: **triệu chứng → nguyên nhân → công cụ nào bắt được nó**.

**Dữ liệu vào**

`n = 1000` (không chia hết cho kích thước block).

**Kết quả cần có**

Mọi phần tử đúng bằng giá trị ban đầu nhân 3; compute-sanitizer báo `ERROR SUMMARY: 0 errors`.

**Cách chấm**

Bạn qua lab khi cả ba điều sau đều đúng: chương trình in `OK`, compute-sanitizer báo 0 lỗi, và bạn có 3 dòng ghi chú triệu chứng → nguyên nhân → công cụ.

**Bắt tay làm:** **File:** [labs/exercises/lab3_debug.cu](labs/exercises/lab3_debug.cu) · **Chạy:** `.\build.ps1 -Lab lab3 -Run`

> **Mẹo:** compute-sanitizer chỉ ra *chính xác* dòng code, thread và block gây lỗi, ví dụ: `Invalid __global__ read of size 4 bytes at scale(...) in lab3_debug.cu:21 by thread (232,0,0) in block (3,0,0)`. Build với `-lineinfo` (build.ps1 đã bật sẵn) để thấy số dòng.

#### Thử thêm

1. Trong Lab 1, đổi `cudaMalloc` sang `cudaMallocManaged` rồi đo lại. Chặng nào biến mất, chặng nào chậm đi? (Bài 2.6 sẽ giải thích.)
2. Trong Lab 1, cấp phát host bằng `cudaMallocHost` (pinned) thay cho `std::vector`. Tốc độ copy thay đổi thế nào?

---

## 12. Bẫy thường gặp

| Bẫy | Thực tế |
|---|---|
| Quên bounds check | Khi độ dài không chia hết block size, thread vượt biên ghi đè bộ nhớ khác. |
| Nghĩ kernel launch đồng bộ | Host chạy tiếp ngay; phải synchronize trước khi đọc kết quả. |
| Tính `blocks = n / threads` | Thiếu block cuối; dùng `(n + threads - 1) / threads`. |
| Dùng `cudaMemcpy` với pointer sai | Có thể dùng `cudaMemcpyDefault`, nhưng phải hiểu chiều copy. |
| Page-lock toàn bộ RAM | Giảm hiệu năng hệ thống; chỉ pin buffer trao đổi với GPU. |
| Bỏ qua `cudaGetLastError` | Lỗi launch không được báo; chương trình chạy sai âm thầm. |
| Dùng `__syncthreads` ngoài kernel | Chỉ hợp lệ trong kernel và chỉ đồng bộ trong một block. |
| Nghĩ `gridDim` là số cluster | Với cluster, `gridDim` vẫn là số block. |

---

## 13. Tóm tắt

- **Kernel** = hàm `__global__`, chạy song song trên GPU, launch bằng `<<<grid, block>>>`.
- **Execution configuration** quyết định số block và số thread/block; block tối đa 1024 thread.
- **Global index** = `threadIdx.x + blockIdx.x * blockDim.x`; luôn bounds check nếu kích thước không chia hết.
- **Unified memory** (`cudaMallocManaged`) tiện, driver tự migrate; **explicit memory** kiểm soát tốt hơn, thường nhanh hơn.
- **Page-locked memory** cần cho copy bất đồng bộ và tăng tốc copy.
- Kernel launch **bất đồng bộ**; `cudaDeviceSynchronize` chờ toàn bộ GPU, stream/event chờ mịn hơn.
- **Luôn kiểm tra lỗi**: `cudaError_t`, `CUDA_CHECK`, `cudaGetLastError`, `cudaPeekAtLastError`, `CUDA_LOG_FILE`.
- Specifier kiểm soát nơi hàm/biến sống: `__device__`, `__shared__`, `__constant__`, `__managed__`.
- **Cluster** (CC 9.0+) nhóm các block trên một GPC, hỗ trợ `cluster.sync()` và distributed shared memory.

---

## 14. Câu hỏi ôn tập

1. Kernel là gì? Vì sao kernel phải trả về `void`?
2. `<<<grid, block>>>` có ý nghĩa gì? Số thread tối đa trong một block là bao nhiêu?
3. Viết công thức global index cho grid/block 1 chiều.
4. Vì sao cần bounds check? Cho ví dụ gây lỗi nếu bỏ qua.
5. Phân biệt unified memory và explicit memory. Nêu ưu/nhược điểm.
6. `cudaMallocHost` dùng để làm gì? Vì sao không nên lạm dụng?
7. Kernel launch có đồng bộ không? Nêu ba cách chờ kernel.
8. `cudaGetLastError` khác `cudaPeekAtLastError` ở điểm nào?
9. Kể tên bốn variable specifier và vị trí bộ nhớ tương ứng.
10. Thread block cluster là gì? Nó có từ CC nào và mang lại gì?

<details>
<summary><strong>Đáp án gợi ý</strong></summary>

1. Kernel là hàm chạy trên GPU, được nhiều thread thực thi song song; trả về `void` vì kết quả được ghi ra bộ nhớ (global memory), không qua giá trị trả về.
2. Grid = số block, block = số thread mỗi block. Tối đa 1024 thread/block trên GPU hiện nay.
3. `int idx = threadIdx.x + blockIdx.x * blockDim.x;`
4. Khi `n` không chia hết block size, thread cuối vượt biên sẽ đọc/ghi ngoài mảng, gây sai kết quả hoặc lỗi truy cập.
5. Unified: `cudaMallocManaged`, driver tự migrate, code ngắn nhưng hiệu năng có thể thấp. Explicit: `cudaMalloc` + `cudaMemcpy`, kiểm soát tốt, code dài hơn.
6. Cấp phát page-locked host memory, cần cho async copy và tăng tốc copy; lạm dụng làm giảm hiệu năng hệ thống.
7. Không. Có thể chờ bằng `cudaDeviceSynchronize`, `cudaStreamSynchronize`, `cudaEventSynchronize` (hoặc query).
8. `cudaGetLastError` trả về và xóa error state; `cudaPeekAtLastError` chỉ trả về, không xóa.
9. `__device__` → global memory; `__constant__` → constant memory; `__managed__` → unified memory; `__shared__` → shared memory.
10. Nhóm thread block được co-schedule trên một GPC, từ CC 9.0; cho phép `cluster.sync()` và distributed shared memory.

</details>

---

## 15. Thuật ngữ

| Thuật ngữ | Giải thích |
|---|---|
| **Kernel** | Hàm `__global__` chạy trên GPU, được launch từ host. |
| **Execution configuration** | Cặp `<<<grid, block>>>` quy định số block và thread/block. |
| **Thread block** | Nhóm thread chạy trên cùng một SM, chia sẻ shared memory. |
| **Grid** | Tập hợp các thread block của một kernel launch. |
| **Global index** | Chỉ số duy nhất của thread trong toàn grid. |
| **Unified memory** | Bộ nhớ driver tự quản lý migration giữa CPU và GPU. |
| **Page-locked memory** | Host memory không bị swap, cần cho async copy. |
| **Primary context** | Context CUDA do runtime tạo cho mỗi device. |
| **Cluster** | Nhóm thread block co-scheduled trên một GPC (CC 9.0+). |

---

## 16. Tài liệu tham khảo

1. NVIDIA, *CUDA Programming Guide v13.5*, §2.1 Intro to CUDA C++ — https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/intro-to-cuda-cpp.html
2. NVIDIA, *CUDA Programming Guide*, §1.2 Programming Model — https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html
3. NVIDIA, *CUDA Programming Guide*, §2.5 Asynchronous Execution — https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html
4. NVIDIA, *CUDA Programming Guide*, §2.6 Unified and System Memory — https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/understanding-memory.html
5. NVIDIA, *CUDA Runtime API* — https://docs.nvidia.com/cuda/cuda-runtime-api/index.html
6. NVIDIA, *CUDA C++ Standard Library (CCCL)* — https://docs.nvidia.com/cuda/cccl/
