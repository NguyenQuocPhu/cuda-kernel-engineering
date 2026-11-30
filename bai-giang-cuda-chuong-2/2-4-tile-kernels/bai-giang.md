# Bài giảng 2.4 — Viết kernel Tile

| | |
|---|---|
| **Nguồn** | NVIDIA CUDA Programming Guide v13.5 — §2.4 *Writing Tile Kernels* |
| **URL gốc** | https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-tile-kernels.html |
| **Hình ảnh** | 1 hình: ánh xạ tile-space của partition view |
| **Dữ liệu crawl** | `data/source.html`, `data/source.txt`, `data/metadata.json` |
| **Bản trình bày** | `index.html` |
| **Thời lượng gợi ý** | 150 phút (90 phút lý thuyết + 60 phút thực hành) |
| **Đối tượng** | Đã nắm SIMT (bài 2.3), muốn lập trình theo mô hình tile của CUDA 13 |
| **Biên soạn** | 22/11/2026 |

---

## 1. Mục tiêu học tập

### 1.1. Mục tiêu

Sau bài giảng này, người học có thể:

1. Giải thích **CUDA Tile** khác gì SIMT và vì sao mô hình này giúp truy cập TMA/tensor core dễ hơn.
2. Viết tile kernel bằng **CuTile Python** (`cuda.tile`) và **CUDA Tile C++** (`cuda::tiles`).
3. Khai báo tile, dùng factory, hiểu **shape/dtype compile-time** và quy tắc lũy thừa của 2.
4. Load/store qua **partition view**, xử lý biên bằng masked load/store và padding.
5. Dùng **gather/scatter** cho truy cập bất quy tắc.
6. Viết **matmul/mma**, reduction, transpose, select bằng tile primitive.
7. Dùng **atomic** và **optimization hint** đúng ngữ cảnh.
8. Áp dụng các mẹo C++: `__restrict__`, `assume_aligned`, `partition_view`, `irange`.

### 1.2. Kế hoạch giảng dạy gợi ý (150 phút)

| Thời gian | Nội dung | Hình thức |
|---|---|---|
| 0–20' | Vì sao có Tile? So sánh SIMT/Tile | Thuyết giảng |
| 20–40' | Kernel, launch, tile, compile-time | Giảng + code |
| 40–70' | Load/store, partition view, biên | Demo + hình |
| 70–95' | Arithmetic, matmul, reduction | Live coding |
| 95–115' | Atomics, hint, perf tips | Giảng |
| 115–150' | Thực hành, quiz | Thực hành |

---

## 2. Vì sao có CUDA Tile?

### 2.1. Giới hạn của SIMT

Trong SIMT, lập trình viên nghĩ ở mức **từng thread**:

```cpp
int idx = threadIdx.x + blockIdx.x * blockDim.x;
float x = a[idx];
float y = b[idx];
c[idx] = x + y;
```

Cách này linh hoạt nhưng phải tự quản lý:

- ánh xạ thread → dữ liệu,
- coalescing,
- shared memory,
- đồng bộ,
- tận dụng TMA/tensor core.

### 2.2. Tư duy tile

Trong CUDA Tile, lập trình viên nghĩ ở mức **cả block**:

- Load một **tile** gồm nhiều phần tử.
- Thực hiện phép toán trên **toàn tile**.
- Store tile trở lại.

Compiler chịu trách nhiệm ánh xạ tile operation xuống các hardware thread trong block. Nhờ đó:

- Code ngắn và dễ đọc hơn.
- Compiler có thể dùng **TMA** (Tensor Memory Accelerator) và **tensor core**.
- Ít phải quan tâm đến index từng thread.

> **Ẩn dụ:** SIMT giống tự viết vòng lặp cho từng phần tử; Tile giống làm việc với `std::vector`/`ndarray` — bạn mô tả phép toán, hệ thống lo phần song song hóa.

### 2.3. Một backend, hai ngôn ngữ

| | Python | C++ |
|---|---|---|
| Package/namespace | `cuda.tile` | `cuda::tiles` |
| Alias thường dùng | `import cuda.tile as ct` | `namespace ct = cuda::tiles;` |
| Header | — | `#include "cuda_tile.h"` |
| Có từ | — | CUDA Toolkit **13.3+** |

Cả hai dùng chung backend **CUDA Tile IR**, nên ngữ nghĩa thực thi tương đương.

---

## 3. Kernel, function và launch

### 3.1. Khai báo

**C++:**

```cpp
#include "cuda_tile.h"
namespace ct = cuda::tiles;

// Tile kernel entry point: không gọi trực tiếp, phải launch
__tile_global__ void my_kernel(float* a, float* b, float* c) {
    ...
}

// Tile function: gọi từ tile kernel/function
__tile__ float helper(float x, float y) {
    return x + y;
}
```

**Python:**

```python
import cuda.tile as ct

@ct.kernel
def my_kernel(a, b, c):
    ...

@ct.function
def helper(x, y):
    return x + y
```

- `__tile_global__` tương tự `__global__`; `__tile__` tương tự `__device__`.
- `@ct.function` là **tùy chọn**: hàm nào được gọi từ tile code sẽ tự động được compile như tile code.

> **Lưu ý:** hiện tại `__tile__` **không thể** gọi `__device__`/`__global__`, và ngược lại. Tile code và SIMT code có thể cùng tồn tại trong một file `.cu` và cùng được launch từ host, nhưng không gọi chéo hàm.

### 3.2. Launch

Tile kernel được launch trên một **grid các tile block**. Mỗi tile block được xem như **một logical thread**; compiler quản lý song song bên trong block.

**C++** dùng lại triple-chevron:

```cpp
my_kernel<<<dim3(num_blocks_x, num_blocks_y), 1>>>(a, b, c);
//                                      ↑ phải là 1
```

Tham số thứ hai (thread/block) phải là **1** vì compiler tự quyết định số thread thật. Có thể dùng `cudaLaunchKernel`/`cudaLaunchKernelEx` với cấu hình `grid, 1`.

**Python** dùng `ct.launch`:

```python
import torch

stream = torch.cuda.current_stream()
grid = (num_blocks_x, num_blocks_y, 1)
ct.launch(stream, grid, my_kernel, (a, b, c))
```

`ct.launch` nhận 4 tham số: stream, grid, kernel, tuple đối số.

### 3.3. Grid sizing

Mẫu quen thuộc: làm tròn lên để phủ hết mảng, block cuối có thể dư.

```cpp
int num_blocks = (N + tile_size - 1) / tile_size;
kernel<<<num_blocks, 1>>>(in, out, N);
```

```python
import math
grid = (math.ceil(N / TILE),)
ct.launch(stream, grid, my_kernel, (arr_in, arr_out, TILE))
```

Phần dư được xử lý bằng masked load/store (mục 6).

---

## 4. Tile: kiểu dữ liệu compile-time

### 4.1. Định nghĩa

**Tile** là mảng đa chiều, kích thước cố định, phần tử cùng kiểu:

- Shape và dtype biết tại **compile time**.
- Mỗi chiều phải là **lũy thừa của 2**.
- Có **value semantics**: copy tile là copy giá trị, hai bản độc lập.
- Compiler quản lý biểu diễn vật lý; lập trình viên **không cấp phát/giải phóng** tile.

C++:

```cpp
using f32x4x4 = ct::tile<float, ct::shape<4, 4>>; // 4×4 float
using i32x8   = ct::tile<int,   ct::shape<8>>;    // 8 int
```

Python:

```python
zeros = ct.zeros((64, 64), dtype=ct.float32)
```

### 4.2. Factory functions

| Mục đích | C++ | Python |
|---|---|---|
| Toàn 0 | `ct::zeros<Tile>()` | `ct.zeros(shape, dtype)` |
| Toàn 1 | `ct::ones<Tile>()` | `ct.ones(shape, dtype)` |
| Giá trị bất kỳ | `ct::full<Tile>(v)` | `ct.full(shape, v, dtype)` |
| Dãy 0..N-1 | `ct::iota<Tile>()` | `ct.arange(N, dtype)` |

```cpp
auto z = ct::zeros<f32x4x4>();
auto o = ct::ones<f32x4x4>();
auto f = ct::full<f32x4x4>(3.14f);
auto s = ct::iota<i32x8>();       // {0,1,...,7}
```

```python
z = ct.zeros((64, 64), dtype=ct.float32)
o = ct.ones((128,), dtype=ct.float16)
f = ct.full((32, 32), 3.14, dtype=ct.float32)
s = ct.arange(8, dtype=ct.int32)
```

### 4.3. Vì sao compile-time?

Compiler sinh **mã chuyên biệt** cho từng tổ hợp shape/dtype. Nếu shape là runtime value, compiler không thể tối ưu (vectorization, TMA, tensor core). Vì vậy:

- Shape/dtype của tile phải biết lúc compile.
- Có thể truyền shape qua kernel dưới dạng **compile-time constant** (mục 5).

---

## 5. Compile-time constants

### 5.1. Python `ct.Constant[T]`

Đánh dấu tham số là hằng được nhúng vào code:

```python
@ct.kernel
def my_kernel(TILE: ct.Constant[int]):
    zeros = ct.zeros((TILE,), dtype=ct.float32)
```

Mỗi lần gọi với `TILE=128`, compiler sinh một phiên bản chuyên biệt. Đây là cách phổ biến để tham số hóa tile shape và loop bound.

### 5.2. C++ `integral_constant` và `_ic`

```cpp
using namespace ct::literals;

auto a = ct::cat<0>(lhs, rhs);     // NTTP
auto b = ct::cat(lhs, rhs, 0_ic);  // literal form
```

- `ct::integral_constant<N>` mã hóa giá trị trong type.
- `0_ic`, `128_ic` là literal tiện dụng.

`ct::extents` có thể trộn compile-time và runtime:

```cpp
auto shape2d = ct::extents{8_ic, length}; // 8 compile-time, length runtime
```

> **Mẹo:** dùng `_ic` cho mọi giá trị ảnh hưởng đến tile shape/loop bound. Nếu compiler báo lỗi "not a constant", kiểm tra xem giá trị đó có thực sự compile-time không.

---

## 6. Load/store: tile-space

### 6.1. Array và tile

- **Array**: mảng trong global memory, mọi block thấy.
- **Tile**: mảng cục bộ trong một block.
- Tile thường là một **vùng con** của array.

Có hai cách load/store:

1. **Tile-space** (partition view): ánh xạ đều đặn, compiler có thể lower sang TMA.
2. **Gather/scatter**: dùng tile chỉ số/pointer, linh hoạt nhưng chậm hơn.

### 6.2. Partition view

**C++:**

```cpp
a = ct::assume_aligned(a, 16_ic);

auto aSpan = ct::tensor_span{a, ct::extents{128_ic}};
auto aView = ct::partition_view{aSpan, ct::shape{8_ic}};

int bx = ct::bid().x;
auto tile = aView.load(bx);   // tile thứ bx
```

**Python:**

```python
@ct.kernel
def vec_add(a, b, c, TILE: ct.Constant[int]):
    a_view = a.tiled_view((TILE,))
    b_view = b.tiled_view((TILE,))
    c_view = c.tiled_view((TILE,))

    bid = ct.bid(0)
    a_tile = a_view.load((bid,))
    b_tile = b_view.load((bid,))
    c_view.store((bid,), a_tile + b_tile)
```

Hoặc dạng một lần gọi:

```python
a_tile = ct.load(a, index=(bid,), shape=(TILE,))
ct.store(c, index=(bid,), tile=a_tile + b_tile)
```

### 6.3. Tile-space là gì?

![Tile-space indexing](images/web/cutile-tile-space-indexing.png)

*Hình: Array shape (10, 16) chia thành tile shape (2, 4), tạo tile grid (5, 4). Tile index (1, 2) ứng với các phần tử (2,8)…(3,11). (Nguồn: CUDA Programming Guide, §2.4)*

- `partition_view` chia array thành các tile **không chồng lấn**, không khoảng trống.
- Mỗi tile có một **tile-space index**.
- Block dùng `ct::bid()` / `ct.bid(axis)` để chọn tile.

Các view khác:

| View | Công dụng |
|---|---|
| `partition_view` | Chia đều, không overlap |
| `strided_view` | Chunk có stride, có thể gap/overlap |
| `gather_scatter_view` | Chọn theo tile chỉ số |

### 6.4. Biên và masked load/store

Nếu kích thước array không chia hết tile size, tile cuối bị thiếu phần tử.

**C++:**

```cpp
auto tile = inView.load_masked(bx);  // OOB mặc định = 0
outView.store_masked(tile, bx);      // OOB writes bị bỏ
```

- `.load()`/`.store()`: giả định tile nằm hoàn toàn trong biên; OOB là **undefined behavior**.
- `.load_masked()`: OOB được thay bằng 0 (hoặc padding mode khác như NaN).
- `.store_masked()`: bỏ qua ghi ngoài biên.

**Python:**

```python
tile = ct.load(arr_in, index=(bid,), shape=(TILE,),
               padding_mode=ct.PaddingMode.ZERO)
ct.store(arr_out, index=(bid,), tile=tile)
```

- `PaddingMode.UNDETERMINED` (mặc định): giá trị OOB không xác định, nhưng vẫn không đọc ngoài mảng.
- `PaddingMode.ZERO`: OOB = 0.
- `check_bounds=True` (mặc định): kiểm tra biên; `False` là undefined behavior.
- Store mặc định bỏ qua ghi OOB.

> **Cảnh báo:** tile nằm **hoàn toàn ngoài** array là undefined; các cơ chế trên chỉ xử lý tile **một phần** ngoài biên.

### 6.5. Gather/scatter

Khi access pattern không đều (lookup table, permutation):

**C++** dùng tile pointer:

```cpp
auto offsets = 8 * bx + ct::iota<i32x8>();
auto aPtrs = a + offsets;         // tile of pointers
auto aTile = ct::load(aPtrs);     // gather
ct::store(out + offsets, aTile);  // scatter
```

**Python** dùng tile chỉ số:

```python
indices = bid * TILE + ct.arange(TILE, dtype=ct.int32)
a_tile = ct.gather(a, indices)
ct.scatter(c, indices, a_tile)
```

- Python: bounds-safe mặc định; OOB đọc trả padding (0), OOB ghi bị bỏ.
- C++: không tự kiểm tra; phải tạo mask và dùng `load_masked`/`store_masked`.

> **Hiệu năng:** ưu tiên `partition_view` cho truy cập có cấu trúc. Trên hardware hỗ trợ, nó có thể lower sang **TMA**, nhanh hơn nhiều so với gather từng phần tử.

---

## 7. Control flow

### 7.1. Một luồng điều khiển mỗi block

Tile kernel có **một control-flow path** cho cả block. Điều kiện và loop bound là **scalar**, không phải per-thread. Do đó:

- Không có warp divergence để lo.
- Compiler phân phối tile operation xuống các thread.

Một số cấu trúc bị hạn chế, ví dụ **return từ trong loop** không được phép. Kiểm tra API reference của từng ngôn ngữ.

### 7.2. Loop

**C++:**

```cpp
auto acc = ct::full<f32x8>(0.0f);
for (auto k : ct::irange(0, num_tiles)) {
    auto tile = inView.load(k);
    acc = acc + tile;
}
outView.store(acc, 0);
```

**Python:**

```python
acc = ct.zeros((TILE,), dtype=ct.float32)
for k in range(N_TILES):
    tile = ct.load(arr, index=(k,), shape=(TILE,))
    acc = acc + tile
ct.store(out, index=(0,), tile=acc)
```

- `ct::irange` cho compiler biết bound có cấu trúc, hỗ trợ pipeline/vectorization.
- Python hỗ trợ `range`, `for`, `while`, nested loop.
- Step phải **dương**; không hỗ trợ range giảm.

### 7.3. Conditionals

`if/else` scalar hoạt động bình thường:

```cpp
if (bx < nb_x - 1) {
    tile = inView.load(bx);
} else {
    tile = ct::full<f32x8>(0.0f);
}
```

Vì cả block đi cùng một nhánh, không cần lo divergence.

---

## 8. Arithmetic và broadcasting

### 8.1. Broadcasting

Theo ngữ nghĩa NumPy:

- Scalar được nhân bản khắp tile.
- Chiều có kích thước 1 được kéo dài.
- Operand rank thấp hơn được align vào các chiều cuối.
- Hai chiều khác nhau và đều khác 1 → lỗi.

```python
x = ct.full((8, 2), 3, dtype=ct.int32)     # 8×2
y = ct.full((4, 1, 2), 5, dtype=ct.int32)  # 4×1×2
z = x + y                                   # x → 1×8×2 → 4×8×2
```

### 8.2. Type promotion

- Tile + tile: kết quả theo kiểu **rộng hơn** (int + float → float; int16 + int32 → int32).
- Scalar + tile:
  - Nếu scalar biểu diễn được chính xác trong dtype của tile → giữ dtype tile.
  - Nếu phải narrow (ví dụ `2.5` + int tile): Python promote, C++ **báo lỗi**.

```cpp
i32x8 x = ct::full<i32x8>(3);
x + 2;    // OK
x + 2.5;  // ill-formed
```

```python
x = ct.full((8,), 3, dtype=ct.int32)
x + 2     # int32
x + 2.5   # float32
```

> **Mẹo:** viết literal đúng kiểu (`2.0f` cho float tile) để tránh bất ngờ.

---

## 9. Tile primitives

### 9.1. Matmul và MMA

- `a @ b`: matmul thuần.
- `a @ b + acc`: **matrix multiply-accumulate** (MMA), dùng accumulator qua các K-tile.

Ví dụ GEMM với accumulator FP32:

```cpp
using f32_acc = ct::tile<float, ct::shape<32, 32>>;
auto acc = ct::full<f32_acc>(0.0f);

for (auto k : ct::irange(0, num_k)) {
    acc = ct::mma(aView.load_masked(bx, k),
                  bView.load_masked(k, by),
                  acc);
}
cView.store_masked(acc, bx, by);
```

```python
acc = ct.full((tm, tn), 0, dtype=ct.float32)
for k in range(num_k):
    a = ct.load(A, index=(bx, k), shape=(tm, tk),
                padding_mode=ct.PaddingMode.ZERO)
    b = ct.load(B, index=(k, by), shape=(tk, tn),
                padding_mode=ct.PaddingMode.ZERO)
    acc = ct.mma(a, b, acc)

ct.store(C, index=(bx, by), tile=acc.astype(C.dtype))
```

Điểm cần nhớ:

- K-loop chạy `ceil(K/tk)` lần.
- K-tile lẻ được zero-pad.
- Cạnh M/N được xử lý bằng store masked.
- Accumulator FP32 giúp ổn định số học.

### 9.2. Reduction và scan

- Reduction: gộp tile thành scalar hoặc một hàng scalar.
- Scan: prefix sum/cumsum.

Khác biệt shape:

- **Python** mặc định **bỏ** chiều được reduce; `keepdims=True` để giữ.
- **C++** luôn **giữ** chiều, bảo toàn rank.

```python
s = ct.sum(x, axis=1)                 # shape (2,)
s_k = ct.sum(x, axis=1, keepdims=True) # shape (2, 1)
```

```cpp
auto row_sums = ct::sum(x, 1_ic);     // shape (2, 1)
```

### 9.3. Transpose và permute

- `transpose`: đổi hai trục đầu.
- `permute`: hoán vị trục tùy ý.

```python
ty = ct.transpose(tx)          # (2,4) → (4,2)
tw = ct.permute(tz, (2, 0, 1))
```

Dùng khi cần đổi layout giữa các bước (matmul operand, attention block, broadcast).

### 9.4. Select/where

Chọn phần tử theo điều kiện boolean tile:

```python
result = ct.where(cond, x_true, x_false)
```

```cpp
auto r = ct::select(cond, t, f);
```

### 9.5. Math functions

Các hàm element-wise: `add`, `sub`, `mul`, `truediv`, `floordiv`, `mod`, `pow`, `exp`, `log`, `sqrt`, `rsqrt`, `sin`, `cos`, `tan`, `tanh`, `min`, `max`, `floor`, `ceil`...

---

## 10. Atomics

### 10.1. Hai tình huống

1. **Cross-block contention**: nhiều block cùng cập nhật một địa chỉ global.
2. **Intra-block contention**: nhiều phần tử của tile cùng ghi một địa chỉ.

Một atomic trên tile thực hiện **một atomic cho mỗi phần tử**; cả lời gọi **không** atomic. Thứ tự các phần tử là không xác định.

### 10.2. Cross-block

```cpp
auto partial = ct::sum(tile, 0_ic);
ct::atomic_add(out, (int)partial,
               ct::memory_order_relaxed_t{},
               ct::thread_scope_device_t{});
```

```python
partial = ct.sum(tile)
out.tiled_view((1,)).atomic_store_add((0,), partial)
```

- `thread_scope_device`: kết quả visible toàn device.
- `memory_order_relaxed`: đủ cho accumulator một địa chỉ.
- Dạng member `atomic_store_add` không trả về giá trị cũ, thường nhanh hơn.

### 10.3. Intra-block

```cpp
auto ptrs = ct::full<ct::tile<int*, ct::shape<16>>>(slot);
ct::atomic_add(ptrs, ct::iota<i32x16>(),
               ct::memory_order_relaxed_t{},
               ct::thread_scope_block_t{});
```

Ví dụ minh hoạ; nếu chỉ cần cộng tile vào scalar trong block, dùng **reduction** (`ct::sum`) thay vì 16 atomic.

### 10.4. Các phép hỗ trợ

`atomic_add`, `atomic_sub` (C++), `atomic_and`, `atomic_or`, `atomic_xor`, `atomic_max`, `atomic_min`, `atomic_xchg`, `atomic_cas`/`atomic_compare_exchange`.

---

## 11. Optimization hints

### 11.1. Hint là gì?

Metadata gắn vào kernel/call site để hướng dẫn compiler. **Không thay đổi ngữ nghĩa**; compiler có thể bỏ qua.

- Per-construct: chỉ áp dụng cho construct được gắn.
- Có thể per-architecture.

### 11.2. C++ `cutile::hint`

```cpp
[[ cutile::hint(900,  num_cta_in_cga=4),
   cutile::hint(1000, num_cta_in_cga=8) ]]
__tile_global__ void kernel(...) { ... }
```

- Tham số đầu là architecture (900 = sm_90, 1000 = sm_100; 0 = mọi arch).
- Gắn trên function hoặc expression-statement (load/store).

### 11.3. Python decorator/call-site

```python
@ct.kernel(num_ctas=ByTarget(sm_90=4, sm_100=8))
def kernel(in_, out, TILE: ct.Constant[int]):
    tile = ct.load(in_, index=(bid,), shape=(TILE,), latency=8)
    ct.store(out, index=(bid,), tile=tile)

tuned = kernel.replace_hints(num_ctas=8)
```

`replace_hints` tạo kernel mới với hint khác, có JIT cache riêng — tiện cho autotuning.

### 11.4. Các hint chính

| Hint | C++ | Python | Giá trị |
|---|---|---|---|
| CTAs/cluster | `num_cta_in_cga` | `num_ctas` | 1,2,4,8,16 |
| Occupancy | `occupancy` | `occupancy` | 1–32 |
| Memory latency | `latency` | `latency` | 1–10 |
| Allow TMA | `allow_tma` | `allow_tma` | true/false |

---

## 12. Mẹo hiệu năng C++

### 12.1. `__restrict__`

Khai báo pointer không alias:

```cpp
__tile_global__ void copy(float* __restrict__ out,
                          const float* __restrict__ in)
```

Nếu compiler biết input/output không overlap, nó có thể song song hóa load/store, interleave đọc/ghi. Nếu có alias, phải bảo đảm thứ tự, sinh code chậm hơn.

> **Cảnh báo:** gắn `__restrict__` khi thực sự không alias; nếu sai là undefined behavior.

### 12.2. `assume_aligned(ptr, 16)`

```cpp
in = ct::assume_aligned(in, 16_ic);
```

Cần cho `partition_view` dùng **TMA**. Pointer từ `cudaMalloc` thường đã 16-byte aligned, nhưng hãy chắc chắn.

### 12.3. Ưu tiên `partition_view`

Có cấu trúc → TMA. Gather/scatter từng phần tử chậm hơn nhiều.

### 12.4. `ct::irange`

Dùng range có cấu trúc thay vì vòng `for` thủ công để compiler pipeline/vectorize.

---

## 13. Thực hành

### 13.1. Bài tập cơ bản

1. Viết `vec_add` bằng cả SIMT và Tile; so sánh số dòng code.
2. Chạy với `N` không chia hết tile size; dùng masked load/store.
3. Đổi tile shape 32, 64, 128; đo thời gian.
4. Viết reduction tổng một mảng bằng `ct.sum` / `ct::sum`.
5. Thử `gather/scatter` với permutation đơn giản.

### 13.2. Bài tập nâng cao

1. Viết GEMM tile 32×32×16 với `mma`; so sánh với SIMT + shared memory.
2. Dùng `ByTarget`/`cutile::hint` để đặt `num_ctas` khác nhau cho sm_90/sm_100.
3. Dùng `replace_hints` để autotune `occupancy`/`latency`.
4. Đo ảnh hưởng của `__restrict__` và `assume_aligned` bằng Nsight Compute.

---

## 14. Bẫy thường gặp

| Bẫy | Thực tế |
|---|---|
| Tile shape không phải lũy thừa 2 | Không hợp lệ; mỗi chiều phải là power of two. |
| Launch tile kernel với thread/block ≠ 1 | Sai; tham số thứ hai phải là 1. |
| Gọi `__device__` từ `__tile__` | Hiện không được hỗ trợ; tách code hoặc dùng SIMT. |
| Quên masked load ở tile cuối | OOB undefined behavior. |
| Nghĩ một atomic call là atomic toàn bộ | Mỗi phần tử atomic riêng; thứ tự không xác định. |
| Dùng gather cho truy cập đều | Chậm hơn partition_view/TMA. |
| Quên `assume_aligned` | Compiler không dùng TMA. |
| Truyền shape runtime vào factory | Shape phải compile-time; dùng `Constant`/`_ic`. |

---

## 15. Tóm tắt

- **CUDA Tile** nâng mức trừu tượng từ thread lên **tile**, compiler lo ánh xạ xuống hardware thread.
- Có trong Python (`cuda.tile`) và C++ (`cuda::tiles`, CUDA 13.3+), chung backend **Tile IR**.
- **Tile** là mảng đa chiều, shape/dtype compile-time, mỗi chiều lũy thừa 2, value semantics.
- **Tile-space load/store** qua `partition_view`/`tiled_view`; xử lý biên bằng masked/padding.
- **Gather/scatter** cho truy cập bất quy tắc; chậm hơn partition view.
- **Control flow** một path mỗi block; loop dùng `irange`/`range`.
- **Primitives**: matmul/mma, reduction, transpose, select, math.
- **Atomic** theo từng phần tử; dùng đúng scope/order.
- **Hint** tinh chỉnh compiler; **`__restrict__` + alignment + partition_view + irange** là bộ mẹo C++ cơ bản.

---

## 16. Câu hỏi ôn tập

1. Tile khác SIMT ở mức trừu tượng nào?
2. Kể tên hai ngôn ngữ/namespace của CUDA Tile và phiên bản C++ tối thiểu.
3. Vì sao tham số thứ hai khi launch tile kernel phải bằng 1?
4. Tile shape có ràng buộc gì? Vì sao?
5. `partition_view` là gì? Nó giúp gì cho TMA?
6. Phân biệt `load` và `load_masked`.
7. Khi nào dùng gather/scatter?
8. `mma` khác `matmul` ở điểm nào?
9. Vì sao atomic trên tile không phải là một atomic duy nhất?
10. Nêu 4 mẹo hiệu năng C++ của Tile.

<details>
<summary><strong>Đáp án gợi ý</strong></summary>

1. SIMT nghĩ theo từng thread; Tile nghĩ theo cả block, compiler tự ánh xạ thread.
2. Python `cuda.tile`; C++ `cuda::tiles`; C++ có từ CUDA 13.3.
3. Vì compiler tự quyết định số thread thật trong block; tham số đó chỉ là placeholder bắt buộc.
4. Mỗi chiều phải là lũy thừa của 2, shape/dtype compile-time; để compiler sinh mã chuyên biệt và tối ưu.
5. Là view chia array thành grid các tile không overlap; cho phép load/store theo tile-space và lower sang TMA.
6. `load` giả định tile nằm trong biên (OOB undefined); `load_masked` xử lý tile mép, OOB được pad (mặc định 0).
7. Khi access pattern không đều: lookup table, permutation, index gián tiếp.
8. `matmul` là `a @ b`; `mma` là `a @ b + acc`, giữ accumulator qua nhiều K-tile.
9. Mỗi phần tử của tile thực hiện một atomic riêng; cả lời gọi không phải giao dịch nguyên tử duy nhất, thứ tự không xác định.
10. `__restrict__`, `assume_aligned(16)`, ưu tiên `partition_view`, dùng `ct::irange`.

</details>

---

## 17. Thuật ngữ

| Thuật ngữ | Giải thích |
|---|---|
| **CUDA Tile** | Mô hình lập trình theo tile, compiler quản lý song song trong block. |
| **Tile** | Mảng đa chiều, shape/dtype compile-time, value semantics. |
| **Tile-space** | Cách ánh xạ array → grid các tile. |
| **Partition view** | View chia array thành tile đều, không overlap. |
| **Masked load/store** | Load/store an toàn cho tile mép. |
| **MMA** | Matrix multiply-accumulate. |
| **TMA** | Tensor Memory Accelerator, tăng tốc copy tile. |
| **Hint** | Metadata hướng dẫn compiler, không đổi ngữ nghĩa. |
| **Tile IR** | Backend trung gian chung của CuTile Python/C++. |

---

## 18. Tài liệu tham khảo

1. NVIDIA, *CUDA Programming Guide v13.5*, §2.4 Writing Tile Kernels — https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-tile-kernels.html
2. NVIDIA, *CUDA Tile C++ API Reference* — https://docs.nvidia.com/cuda/cuda-tile/
3. NVIDIA, *cuTile Python* — https://docs.nvidia.com/cuda/cutile-python/
4. NVIDIA, *CUDA Programming Guide*, §2.3 Writing SIMT Kernels — https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html
