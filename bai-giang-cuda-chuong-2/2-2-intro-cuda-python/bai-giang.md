# Bài giảng 2.2 — CUDA Python nhập môn

| | |
|---|---|
| **Nguồn** | NVIDIA CUDA Programming Guide v13.5 — §2.2 *Intro to CUDA Python* |
| **URL gốc** | https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/intro-to-cuda-python.html |
| **Hình ảnh** | Không có hình minh hoạ trong mục nguồn |
| **Dữ liệu crawl** | `data/source.html`, `data/source.txt`, `data/metadata.json` |
| **Bản trình bày** | `index.html` |
| **Thời lượng gợi ý** | 75 phút (45 phút lý thuyết + 30 phút thực hành) |
| **Đối tượng** | Người đã biết Python/NumPy, muốn viết kernel GPU mà không cần C++ |
| **Biên soạn** | 22/11/2026 |

---

## 1. Mục tiêu học tập

### 1.1. Mục tiêu

Sau bài giảng này, người học có thể:

1. Phân biệt các thành phần chính của **hệ sinh thái CUDA Python** và biết khi nào dùng thư viện, khi nào viết kernel.
2. Viết kernel SIMT bằng **Numba CUDA** với decorator `@cuda.jit`.
3. Launch kernel bằng cú pháp `kernel[grid, block](args)` và tính chỉ số thread bằng `cuda.grid()`.
4. Quản lý dữ liệu trên GPU bằng **CuPy ndarray**, copy qua lại với NumPy đúng cách.
5. Đồng bộ CPU–GPU bằng `cupy.synchronize()` hoặc `cuda.synchronize()`.
6. Xử lý lỗi CUDA Python bằng exception và `try/except`.
7. Nhận diện các bẫy thường gặp: nhầm host/device array, block quá lớn, giả định kernel đã xong.

### 1.2. Kế hoạch giảng dạy gợi ý (75 phút)

| Thời gian | Nội dung | Hình thức |
|---|---|---|
| 0–10' | Hệ sinh thái CUDA Python | Thuyết giảng |
| 10–25' | Kernel, launch, index | Demo trực tiếp |
| 25–45' | CuPy, bộ nhớ, đồng bộ | Giảng + thực hành |
| 45–60' | Ví dụ vecAdd và xử lý lỗi | Live coding |
| 60–75' | Bài tập, bẫy, tổng kết | Thảo luận |

---

## 2. Hệ sinh thái CUDA Python

CUDA Python không phải một thư viện duy nhất mà là một **hệ sinh thái** công cụ, thư viện cho phép dùng GPU từ Python. Có nhiều cách tiếp cận, từ gọi thư viện có sẵn đến viết kernel trực tiếp.

### 2.1. Các thành phần chính

| Thành phần | Vai trò |
|---|---|
| `cuda.core` | Giao diện Pythonic cho điều khiển CUDA: thiết bị, bộ nhớ, stream — tương đương CUDA Runtime của C++ |
| `cuda.compute` | Các hàm tăng tốc GPU từ CUDA Core Compute Library (CCCL) |
| **CuPy** | Phiên bản GPU của NumPy: `ndarray`, phép toán, random, v.v. |
| `cuda.lang` | DSL Python để viết kernel/device function theo mô hình SIMT |
| `cuda.coop` | Primitive device-callable của CCCL (reduction, scan, ...) |
| `cuda.tile` | DSL Python cho mô hình **Tile** (bài 2.4) |
| `cuda.pathfinder` | Tìm các thành phần CUDA đã cài trong môi trường Python |
| `cuda.bindings` | Binding cấp thấp cho Driver API, Runtime API, NVRTC, NVVM... |

### 2.2. Dùng thư viện trước, viết kernel sau

Trong đa số trường hợp, nên dùng **thư viện tăng tốc GPU** nếu chúng đáp ứng đủ nhu cầu. Các thư viện này đã được các chuyên gia tối ưu cho GPU, thường nhanh hơn code tự viết.

Chỉ khi thư viện không có hoặc không đủ linh hoạt, mới cần viết kernel riêng. Chương này tập trung vào trường hợp đó: **tự viết kernel SIMT bằng Python**.

> **Ghi chú:** bài này dùng **Numba CUDA** (`numba.cuda`) và **CuPy** — bộ đôi phổ biến, ổn định để học kernel Python. Hệ sinh thái còn có `cuda.lang`/`cuda.tile` (DSL mới) với cú pháp khác; các khái niệm thread/grid/bộ nhớ vẫn tương tự.

### 2.3. Cài đặt và chạy

Các gói CUDA Python thường có trên PyPI:

```bash
pip install numba cupy-cuda12x
```

- Cần **NVIDIA Driver** cập nhật.
- Thường **không cần** cài CUDA Toolkit để chạy ứng dụng Python (một số gói có thể kèm runtime).
- Kiểm tra phiên bản CUDA tương ứng với gói CuPy (ví dụ `cupy-cuda12x`).

Chạy ứng dụng như Python thông thường:

```bash
python3 cuda-python-app.py
```

---

## 3. Kernel SIMT trong Python

### 3.1. Khai báo kernel

Import Numba CUDA:

```python
from numba import cuda
```

Đánh dấu hàm là kernel bằng decorator `@cuda.jit`:

```python
from numba import cuda

@cuda.jit
def function(input_array, output_array):
    ...
```

Lần đầu kernel được launch, Numba sẽ **JIT compile** nó cho GPU đang hoạt động. Nếu không chỉ định device, CUDA dùng GPU mặc định.

### 3.2. Launch kernel

Execution configuration được đặt trong **dấu ngoặc vuông** sau tên kernel:

```python
kernel_name[number_of_thread_blocks, threads_per_block](arguments, ...)
```

Ví dụ:

```python
from numba import cuda

@cuda.jit
def my_kernel(input, output):
    ...

my_kernel[num_thread_blocks, threads_per_block](in_array, out_array)
```

Giống C++:

- Mỗi block tối đa **1024 thread**.
- Nhiều block có thể nằm trên một SM nếu đủ tài nguyên.
- Grid/block có thể 1, 2 hoặc 3 chiều.

Với grid/block 2 chiều, truyền tuple:

```python
function[(gridX, gridY), (blockX, blockY)](in_array, out_array)
```

### 3.3. Chỉ số thread

Trong kernel, Numba cung cấp:

| Biến | Ý nghĩa |
|---|---|
| `cuda.threadIdx.[xyz]` | Chỉ số thread trong block |
| `cuda.blockDim.[xyz]` | Kích thước block |
| `cuda.blockIdx.[xyz]` | Chỉ số block trong grid |
| `cuda.gridDim.[xyz]` | Kích thước grid |

Công thức global index giống C++:

```python
idx = cuda.threadIdx.x + cuda.blockIdx.x * cuda.blockDim.x
```

Numba có shorthand `cuda.grid(n)` cho trường hợp 1 chiều:

```python
idx = cuda.grid(1)
```

Ví dụ vector addition:

```python
@cuda.jit
def vecadd(A, B, C):
    idx = cuda.grid(1)
    C[idx] = A[idx] + B[idx]
```

> **Quan trọng:** đoạn trên chỉ an toàn khi grid phủ **đúng** số phần tử. Với kích thước tùy ý, hãy truyền `n` và kiểm tra `idx < n`. Đừng dựa vào việc ndarray "tự kiểm tra biên" — trên Numba CUDA, truy cập ngoài biên là hành vi không xác định trừ khi bạn bật kiểm tra tường minh.

---

## 4. Bộ nhớ với CuPy

### 4.1. Vì sao cần CuPy?

Python thông thường (NumPy) giữ dữ liệu trong **RAM của CPU**. Kernel GPU cần dữ liệu trong **GPU memory**. CuPy cung cấp `ndarray` nằm trên GPU và các hàm copy tương tự NumPy.

### 4.2. Tạo mảng trên GPU

```python
import cupy as cp
import numpy as np

# Ma trận 0 trên GPU, mặc định float32
A_device = cp.zeros((1024, 1024))

# Mảng 2^20 số double ngẫu nhiên trên GPU
B_device = cp.random.rand(2**20, dtype=np.double)

# Mảng 0 cùng shape/dtype với mảng có sẵn
C_device = cp.zeros_like(A_device)
```

### 4.3. Copy giữa host và device

```python
import cupy as cp
import numpy as np

# NumPy → GPU
A_host = np.zeros((1024, 1024))
A_device = cp.array(A_host)

# GPU → NumPy
B_device = cp.random.rand(1024, 1024)
B_host = cp.asnumpy(B_device)
```

### 4.4. Không có copy ngầm

`ndarray` của CuPy nằm **hoặc** ở host **hoặc** ở GPU, không phải cả hai. Hệ quả:

- Truyền NumPy array vào kernel → **lỗi**.
- Truyền CuPy array vào hàm Python thường (không phải kernel) → **lỗi**.
- CuPy **không tự động copy** vì copy rất tốn kém; lập trình viên phải chủ động.

Đây là khác biệt quan trọng so với một số framework "tự động chuyển". Hãy kiểm tra `type()` và vị trí dữ liệu trước khi launch.

### 4.5. Lợi ích của ndarray

Ndarray mang theo **shape** và **dtype**. Nhờ đó:

- Kernel có thể dùng shape để kiểm tra biên.
- Code không cần truyền `length` riêng trong nhiều trường hợp.
- Ít lỗi tràn biên hơn so với con trỏ thô.

---

## 5. Đồng bộ CPU–GPU

Kernel launch trong CUDA Python cũng **bất đồng bộ**. Host tiếp tục chạy sau khi launch, không bảo đảm kernel đã xong.

Cách đơn giản nhất là đồng bộ toàn GPU:

```python
import cupy as cp
from numba import cuda

# Chờ toàn bộ công việc GPU đã phát
cp.synchronize()

# Hoặc dùng giao diện Numba
cuda.synchronize()
```

Đồng bộ theo stream mịn hơn có thể dùng `cuda.core` (bài 2.5). Trong ví dụ nhỏ, đồng bộ toàn GPU là đủ.

> **Cảnh báo:** nếu đọc kết quả bằng `cp.asnumpy()` ngay sau kernel, thao tác copy thường sẽ tự chờ kernel hoàn tất. Nhưng đừng dựa vào may mắn — hãy gọi synchronize tường minh khi cần đo thời gian hoặc phối hợp nhiều stream.

---

## 6. Ví dụ đầy đủ: vector addition

```python
import numpy as np
from numba import cuda
import cupy as cp


@cuda.jit
def vecadd(A, B, C, n):
    work_index = cuda.grid(1)
    if work_index < n:
        C[work_index] = A[work_index] + B[work_index]


# Cố ý chọn kích thước không chia hết cho block size
vector_size = 2**24 + 11
block_size = 256

device = cp.cuda.Device()

# Tạo dữ liệu trên GPU
a = cp.random.uniform(-1, 1, vector_size)
b = cp.random.uniform(-1, 1, vector_size)
c = cp.zeros_like(a)

grid_size = int(np.ceil(vector_size / block_size))
vecadd[grid_size, block_size](a, b, c, vector_size)

# Chờ kernel xong trước khi copy/kiểm tra
device.synchronize()

# Copy về CPU để kiểm chứng
a_np = cp.asnumpy(a)
b_np = cp.asnumpy(b)
c_np = cp.asnumpy(c)

expected = a_np + b_np
np.testing.assert_array_almost_equal(c_np, expected)
print("Test succeeded")
```

### 6.1. Điểm cần chú ý

- `vector_size` không chia hết cho 256; grid size dùng `ceil`.
- Kernel nhận `n` và kiểm tra `work_index < n` trước khi truy cập mảng.
- `device.synchronize()` bảo đảm kernel xong trước khi copy.
- So sánh với kết quả CPU bằng `assert_array_almost_equal` (sai số floating point).

### 6.2. Chạy

```bash
python3 vecadd.py
```

---

## 7. Xử lý lỗi trong CUDA Python

Mọi thao tác ảnh hưởng GPU — cấp phát, copy, launch — đều có thể lỗi. Trong Python, lỗi CUDA **ném exception**; nếu không bắt, chương trình dừng và in traceback.

Ví dụ cố ý launch với block size 2048 (vượt giới hạn 1024):

```python
import numpy as np
from numba import cuda
import cupy as cp


@cuda.jit
def vecadd(A, B, C, n):
    work_index = cuda.grid(1)
    if work_index < n:
        C[work_index] = A[work_index] + B[work_index]


try:
    vector_size = 2**24 + 11
    device = cp.cuda.Device()

    a = cp.random.uniform(-1, 1, vector_size)
    b = cp.random.uniform(-1, 1, vector_size)
    c = cp.zeros_like(a)

    block_size = 2048  # quá lớn!
    grid_size = int(np.ceil(vector_size / block_size))
    vecadd[grid_size, block_size](a, b, c, vector_size)

    device.synchronize()
    print("Test did not encounter any errors")

except Exception as e:
    print(f"Exception occurred: {e}")
```

Kết quả:

```text
Exception occurred: CUDA_ERROR_INVALID_VALUE: This indicates that one or more of the parameters passed to the API call is not within an acceptable range of values.
```

### 7.1. Thực hành tốt

- Bọc các thao tác GPU trong `try/except` ở cấp ứng dụng.
- Kiểm tra `block_size <= 1024` trước khi launch.
- Dùng `assert` cho shape/dtype khi phát triển.
- Ghi log lỗi kèm thông tin kernel, grid, block.

---

## 8. Thực hành và bài tập

Hai lab trong `labs/`, đi đúng thứ tự §2.2: **dùng thư viện trước, tự viết kernel sau**. Lab 2 là kỹ năng dùng ngay được: đưa một kernel CUDA tự viết vào chương trình Python.

> **Ghi chú môi trường:** các lab dùng **PyTorch** (`pip install torch --index-url https://download.pytorch.org/whl/cu124`) và `ctypes` có sẵn trong Python, không cần Numba hay CuPy. Trên máy có CUDA 13, Numba bản cũ thường báo `libNVVM cannot be found`; khi đó cần gói `numba-cuda` mới, hoặc dùng cách của Lab 2.

### 8.1. Lab 1 — Thư viện trước: PyTorch trên GPU, bấm giờ cho đúng

**Bối cảnh**

Trước khi tự viết kernel, người làm nghề luôn hỏi: "thư viện có làm được chưa?". Phần lớn công việc thật (huấn luyện model, chạy suy luận, xử lý dữ liệu) chỉ cần PyTorch, và PyTorch đã gọi những kernel được NVIDIA tối ưu nhiều năm. Biết thư viện làm được tới đâu giúp bạn quyết định khi nào *đáng* tự viết.

Có một cái bẫy ngay từ bước đầu: **bấm giờ**. Lệnh PyTorch trên GPU chạy *bất đồng bộ*: Python gửi lệnh đi rồi chạy tiếp ngay, không chờ GPU làm xong. Nếu đo bằng `time.time()` quanh lệnh đó, bạn chỉ đo được thời gian *gửi lệnh*, có khi nhỏ hơn thời gian thật cả nghìn lần. Rất nhiều benchmark trên mạng mắc lỗi này.

**Đề bài**

Bạn viết ba hàm:

- **Subtask 1 — `time_gpu(fn, reps=10)`** (TODO 1a). Trả về thời gian **trung vị** (ms) của `fn()` chạy trên GPU. Gọi `fn()` 2 lần để làm nóng (warmup). Sau đó, mỗi lần đo: tạo hai `torch.cuda.Event(enable_timing=True)`, ghi `start`, gọi `fn()`, ghi `end`, **chờ `end` xong**, rồi lấy `start.elapsed_time(end)`.
- **Subtask 2 — `to_gpu(a)`** (TODO 1b). Chuyển mảng NumPy `a` thành tensor PyTorch nằm trên GPU.
- **Subtask 3 — `to_cpu(t)`** (TODO 1c). Đưa tensor GPU `t` về thành mảng NumPy.

Chương trình dùng các hàm đó để so sánh ba cách chạy (NumPy trên CPU, PyTorch GPU chỉ tính, PyTorch GPU tính cả copy) cho hai phép toán: **cộng hai vector 16M phần tử** (rất nhẹ) và **nhân hai ma trận 2048×2048** (rất nặng).

**Kết quả cần có**

Bảng thời gian in đủ 3 cột cho cả 2 phép. Thời gian GPU phải là con số thật: nếu cột GPU (chỉ tính) của matmul ra 0.0x ms, gần như chắc chắn bạn đang đo thời gian gửi lệnh chứ không phải thời gian chạy.

**Ví dụ**

Nếu bạn quên bước chờ `end` xong, `elapsed_time` sẽ báo lỗi hoặc trả về con số chưa hoàn tất. Nếu bạn bỏ warmup, lần đo đầu của matmul có thể chậm gấp nhiều lần vì PyTorch đang khởi tạo cuBLAS và cấp phát bộ nhớ.

**Cách chấm**

Lab này không có dòng OK/FAIL. Bạn tự kiểm tra: con số có hợp lý không (GFLOP/s của matmul GPU không thể vượt quá vài nghìn trên GTX 1650), và cột "GPU + copy" luôn lớn hơn cột "GPU (chỉ tính)".

**Bắt tay làm:** **File:** [labs/exercises/lab1_torch_first.py](labs/exercises/lab1_torch_first.py) · **Chạy:** `py -3.11 lab1_torch_first.py`

| Phép toán | NumPy CPU | GPU (chỉ tính) | GPU + copy |
|---|---|---|---|
| Cộng vector 16M | | | |
| Matmul 2048² | | | |

**Câu hỏi sau khi chạy:** vì sao matmul vẫn đáng đưa lên GPU dù phải copy, còn cộng vector thì không? Gợi ý: số phép tính trên mỗi byte phải chuyển (*arithmetic intensity*), sẽ học kỹ ở bài 2.8.

### 8.2. Lab 2 — Gọi kernel CUDA của bạn từ Python

**Bối cảnh**

PyTorch rất mạnh, nhưng có một điểm yếu: mỗi phép toán nhỏ là **một kernel riêng**. Viết `x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w` nghĩa là gọi khoảng 5 kernel, và mỗi kernel lại đọc dữ liệu từ bộ nhớ GPU rồi ghi kết quả trung gian trở lại. Với phép toán memory-bound, đọc/ghi 5 lần nghĩa là chậm gần 5 lần.

Cách chữa là **fusion**: gộp cả chuỗi phép toán vào một kernel, đọc dữ liệu một lần, tính hết trong register, ghi một lần. Đây chính là lý do tồn tại của FlashAttention, Liger Kernel, và các kernel tự viết trong vLLM.

Lab này cho bạn làm đúng việc đó với **RMSNorm**, lớp chuẩn hóa có trong Llama, Qwen, Mistral: viết kernel bằng CUDA C++, build thành thư viện động (DLL), rồi gọi nó từ Python, truyền thẳng con trỏ GPU của tensor PyTorch vào.

**Đề bài**

RMSNorm cho mỗi hàng `x` gồm `d` phần tử, với vector trọng số `w`:

```text
y_j = x_j / sqrt( (x_0² + x_1² + … + x_{d−1}²) / d + eps ) · w_j
```

Bạn viết hai phần:

- **Subtask 1 — kernel trong `rmsnorm.cu`** (TODO 2a). Một block 256 thread lo một hàng. Mỗi thread cộng bình phương các phần tử `j = threadIdx.x, +256, +512, …`; gộp tổng của cả block (warp shuffle trong từng warp, rồi gộp các warp qua shared memory); tính `inv = rsqrtf(tổng / d + eps)`; cuối cùng mỗi thread ghi `y_j = x_j · inv · w_j` cho các `j` của mình.
- **Subtask 2 — phần gọi từ Python trong `run.py`** (TODO 2b). Khai báo chữ ký hàm C `rmsnorm_launch(x, w, y, rows, d, eps)` bằng `ctypes` (`argtypes`, `restype`), rồi gọi nó với `tensor.data_ptr()` của các tensor.

**Dữ liệu vào**

Tensor `x` kích thước `rows × d` = 512 × 2048 (512 token, hidden 2048, cỡ một model ~1B tham số) và `w` kích thước `d`, kiểu float32, nằm trên GPU, liền mạch (contiguous). `eps = 1e-6`.

**Kết quả cần có**

`y` khớp bản PyTorch (`rmsnorm_torch`) với sai số nhỏ.

**Ví dụ**

`x = [3, 4]`, `w = [1, 1]`, `eps ≈ 0`: tổng bình phương = 25, chia `d = 2` được 12.5, căn bậc hai ≈ 3.536. `y ≈ [0.849, 1.131]`.

**Cách chấm**

`run.py` so kết quả của bạn với bản PyTorch (in `OK`/`FAIL`), rồi đo thời gian cả hai.

**Bắt tay làm:** **Thư mục:** [labs/exercises/lab2_own_kernel/](labs/exercises/lab2_own_kernel/run.py) · **Chạy:** nút ▶ Làm ngay tự build DLL rồi chạy `run.py`. Làm tay thì:

```powershell
cd labs\exercises\lab2_own_kernel
nvcc -O3 -arch=native -shared -Xcompiler /utf-8 -o rmsnorm.dll rmsnorm.cu
py -3.11 run.py
```

**Câu hỏi sau khi chạy:** bản PyTorch "ngây thơ" gọi bao nhiêu kernel, đọc/ghi bộ nhớ bao nhiêu lần? Kernel của bạn đọc/ghi mấy lần? Từ đó giải thích chênh lệch tốc độ đo được.

### 8.3. Thử thêm

1. Lab 2: thêm hàm `rmsnorm_backward`, rồi bọc cả hai trong `torch.autograd.Function` để dùng được khi train.
2. Lab 2: đổi sang `float16` (`__half`), đo lại GB/s.
3. Thử `torch.compile(rmsnorm_torch)` và so với kernel của bạn. Compiler tự fuse được tới đâu?

---

## 9. Bẫy thường gặp

| Bẫy | Thực tế |
|---|---|
| Truyền NumPy array vào kernel | Kernel cần device array; dùng `cp.array()` trước. |
| Gọi `np.sum()` trên CuPy array | NumPy không hiểu device array; dùng `cp.sum()` hoặc `cp.asnumpy()`. |
| Nghĩ launch đã xong | Host chạy tiếp; phải `synchronize()` trước khi đọc kết quả. |
| Block size > 1024 | Launch lỗi `CUDA_ERROR_INVALID_VALUE`. |
| Quên `ceil` khi tính grid | Thiếu block cuối, kết quả sai. |
| Dựa vào ndarray tự kiểm tra biên | Không có bảo đảm; truyền `n` và kiểm tra `idx < n`. |
| Dùng `cuda.grid(1)` với grid 2D | Chỉ đúng cho 1 chiều; với 2D phải tự tính index. |
| Copy qua lại quá nhiều | Copy CPU↔GPU tốn kém; giữ dữ liệu trên GPU càng lâu càng tốt. |
| Không kiểm tra phiên bản CuPy | `cupy-cuda12x` không khớp driver/CUDA có thể lỗi cài đặt. |

---

## 10. Tóm tắt

- **CUDA Python** là hệ sinh thái: `cuda.core`, `cuda.compute`, CuPy, `cuda.lang`, `cuda.tile`, `cuda.bindings`...
- Nên dùng **thư viện tăng tốc GPU** trước; chỉ viết kernel khi cần kiểm soát đặc biệt.
- Kernel Python dùng `@cuda.jit`; launch bằng `kernel[grid, block](args)`.
- Chỉ số thread dùng `cuda.threadIdx`, `cuda.blockIdx`, `cuda.blockDim`, `cuda.gridDim`; shorthand `cuda.grid(1)`.
- **CuPy ndarray** nằm trên GPU; không copy ngầm; dùng `cp.array`, `cp.asnumpy`.
- Launch **bất đồng bộ**; đồng bộ bằng `cp.synchronize()` hoặc `cuda.synchronize()`.
- Lỗi CUDA Python là **exception**; bọc `try/except` và kiểm tra tham số launch.
- Block tối đa **1024 thread**; grid size dùng `ceil(n / block)`.

---

## 11. Câu hỏi ôn tập

1. Kể tên 4 thành phần của hệ sinh thái CUDA Python và vai trò của chúng.
2. Vì sao nên dùng thư viện trước khi tự viết kernel?
3. Decorator nào đánh dấu kernel trong Numba CUDA?
4. Viết cú pháp launch kernel với grid 2D, block 2D.
5. `cuda.grid(1)` tương đương biểu thức nào?
6. Vì sao không thể truyền NumPy array trực tiếp vào kernel?
7. Nêu hai cách đồng bộ CPU–GPU trong CUDA Python.
8. Điều gì xảy ra nếu block size = 2048?
9. Khi nào dùng `cp.asnumpy()`? Chi phí của nó là gì?
10. Nêu ba bẫy thường gặp khi làm việc với CuPy.
11. Vì sao nên truyền `n` và kiểm tra `idx < n` thay vì tin rằng ndarray tự kiểm tra biên?

<details>
<summary><strong>Đáp án gợi ý</strong></summary>

1. `cuda.core` (điều khiển CUDA), `cuda.compute` (hàm CCCL), CuPy (ndarray + toán GPU), `cuda.lang`/`cuda.tile` (DSL kernel), `cuda.bindings` (binding cấp thấp).
2. Thư viện đã được tối ưu bởi chuyên gia, nhanh và ít lỗi hơn; chỉ viết kernel khi cần logic đặc thù.
3. `@cuda.jit`.
4. `kernel[(gridX, gridY), (blockX, blockY)](args...)`.
5. `cuda.threadIdx.x + cuda.blockIdx.x * cuda.blockDim.x`.
6. NumPy array nằm trong RAM CPU, kernel cần device memory; phải copy bằng `cp.array`.
7. `cupy.synchronize()` hoặc `cuda.synchronize()`; mịn hơn dùng stream/event.
8. Launch thất bại, ném exception `CUDA_ERROR_INVALID_VALUE` vì vượt giới hạn 1024 thread/block.
9. Khi cần đưa kết quả về CPU để kiểm tra/lưu; chi phí copy device→host, có thể là bottleneck.
10. Nhầm NumPy/CuPy, quên synchronize, block quá lớn, quên ceil grid, copy qua lại quá nhiều.
11. Vì Numba CUDA không bảo đảm kiểm tra biên cho mọi kiểu mảng; truy cập ngoài biên là undefined behavior. Kiểm tra tường minh giúp code đúng và portable.

</details>

---

## 12. Thuật ngữ

| Thuật ngữ | Giải thích |
|---|---|
| **Numba CUDA** | Thư viện JIT biên dịch hàm Python thành kernel GPU. |
| **`@cuda.jit`** | Decorator đánh dấu hàm kernel/device. |
| **CuPy** | Thư viện ndarray và phép toán trên GPU, tương tự NumPy. |
| **`cuda.grid(n)`** | Shorthand tính global index cho grid n chiều. |
| **`cp.asnumpy`** | Copy mảng từ GPU về NumPy host. |
| **`synchronize()`** | Chờ toàn bộ công việc GPU hoàn tất. |
| **`cuda.core`** | Giao diện Pythonic cho điều khiển CUDA. |
| **`cuda.bindings`** | Binding cấp thấp cho các API C của CUDA. |

---

## 13. Tài liệu tham khảo

1. NVIDIA, *CUDA Programming Guide v13.5*, §2.2 Intro to CUDA Python — https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/intro-to-cuda-python.html
2. NVIDIA, *CUDA Python* — https://developer.nvidia.com/cuda-python
3. Numba CUDA documentation — https://numba.readthedocs.io/en/stable/cuda/index.html
4. CuPy documentation — https://docs.cupy.dev/
5. NVIDIA, *CUDA Programming Guide*, §2.1 Intro to CUDA C++ — https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/intro-to-cuda-cpp.html
