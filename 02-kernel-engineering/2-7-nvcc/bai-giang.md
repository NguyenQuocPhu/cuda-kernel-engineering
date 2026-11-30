# Bài giảng 2.7 — NVCC và công cụ biên dịch

| | |
|---|---|
| **Nguồn** | NVIDIA CUDA Programming Guide v13.5 — §2.7 *NVCC: The NVIDIA CUDA Compiler* |
| **URL gốc** | https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/nvcc.html |
| **Hình ảnh** | 2 hình: workflow NVCC cơ bản và nhiều kiến trúc |
| **Dữ liệu crawl** | `data/source.html`, `data/source.txt`, `data/metadata.json` |
| **Bản trình bày** | `index.html` |
| **Thời lượng gợi ý** | 90 phút (50 phút lý thuyết + 40 phút thực hành) |
| **Đối tượng** | Đã biết kernel, cần build và tối ưu quy trình biên dịch |
| **Biên soạn** | 22/11/2026 |

---

## 1. Mục tiêu học tập

### 1.1. Mục tiêu

Sau bài giảng này, người học có thể:

1. Mô tả **toolchain NVCC** và vai trò của từng công cụ.
2. Phân biệt **offline compilation** của `nvcc` và **JIT/NVRTC**.
3. Đọc **workflow**: host compiler, GPU compiler, PTX, `ptxas`, cubin, fatbin.
4. Dùng `-arch`, `-gencode` để sinh mã cho một hoặc nhiều kiến trúc.
5. Cấu hình **host compiler**, **CUDA runtime linking**, **separate compilation**.
6. Chọn option **debug, optimization, LTO, profiling, fatbin compression, compile speed**.
7. Tránh các lỗi build phổ biến và rút ngắn thời gian biên dịch.

### 1.2. Kế hoạch giảng dạy gợi ý (90 phút)

| Thời gian | Nội dung | Hình thức |
|---|---|---|
| 0–15' | Toolchain và workflow | Thuyết giảng + hình |
| 15–35' | `-arch`, `-gencode`, fatbin | Demo `nvcc -v` |
| 35–50' | Host compiler, separate compilation | Giảng + thực hành |
| 50–70' | Debug/optimization/LTO | Phân tích lệnh |
| 70–85' | Fatbin compression, compile speed | Thực hành |
| 85–90' | Bẫy, quiz, tổng kết | Hỏi đáp |

---

## 2. NVCC trong toolchain

**NVCC** là *compiler driver* của NVIDIA cho CUDA C/C++ và PTX. Nó không tự làm tất cả mà **điều phối** nhiều công cụ:

- front-end tách host/device code,
- **host compiler** (gcc, clang, MSVC...),
- **GPU compiler** (sinh PTX),
- **PTX optimizing assembler** (`ptxas`, sinh cubin),
- **linker**.

```text
example.cu
   │
   ▼
 NVCC (driver)
   ├── Host Compiler  →  CPU binary
   └── GPU Compiler   →  PTX → ptxas → cubin
                                   │
                                   ▼
                              fatbin + CPU code
```

NVCC thực hiện **offline compilation**. Ngược lại, **NVRTC** là thư viện biên dịch **runtime** (online/JIT) cho CUDA C++.

---

## 3. Loại file và workflow

### 3.1. Phần mở rộng file

| Phần mở rộng | Nội dung |
|---|---|
| `.c` | C host-only |
| `.cpp`, `.cc`, `.cxx` | C++ host-only |
| `.h`, `.hpp`, `.hh`, `.hxx` | Header C/C++ (host, device, hoặc cả hai) |
| `.cu` | CUDA source: device, host, hoặc mix |
| `.cuh` | CUDA header: device, host, hoặc mix |

NVCC chấp nhận file host-only, nhưng file có device code phải là `.cu` (hoặc được xử lý tương đương).

### 3.2. Workflow chi tiết

1. NVCC **tách** device code khỏi host code.
2. Host code → **host compiler** → CPU object/binary.
3. Device code → **GPU compiler** → PTX cho từng **virtual architecture** (`compute_XY`).
4. PTX → **`ptxas`** → cubin cho từng **real architecture** (`sm_XY`).
5. Cubin/PTX → **fatbin**.
6. Fatbin + CPU code → executable/library.

Có thể nhúng **nhiều PTX và nhiều cubin** vào một fatbin để một binary hỗ trợ nhiều kiến trúc.

### 3.3. Quan sát workflow

```bash
nvcc -v example.cu -o example     # in toàn bộ lệnh/tool được gọi
nvcc -keep example.cu -o example  # giữ file trung gian
```

`-keep` giữ các file `.ptx`, `.cubin`, `.o`... trong thư mục hiện tại (hoặc `--keep-dir`).

![Workflow NVCC cơ bản](images/web/nvcc-flow.png)

*Hình: Workflow biên dịch cơ bản: host compiler và GPU compiler chạy song song, kết quả gộp vào fatbin. (Nguồn: CUDA Programming Guide, §2.7)*

![Workflow nhiều kiến trúc](images/web/nvcc-flow-multi-archs.png)

*Hình: Một file nguồn sinh nhiều PTX/cubin cho nhiều kiến trúc, tất cả nằm trong fatbin. (Nguồn: CUDA Programming Guide, §2.7)*

---

## 4. Basic usage

### 4.1. Lệnh cơ bản

```bash
nvcc source.cu -o output
```

Các flag quen thuộc:

```bash
nvcc example.cu \
  -I path_to_include/ \
  -L path_to_library/ \
  -lcublas \
  -DMY_MACRO=1 \
  -o output
```

| Flag | Ý nghĩa |
|---|---|
| `-I <path>` | Thêm include directory |
| `-L <path>` | Thêm library directory |
| `-l<lib>` | Link library |
| `-D<macro>=<value>` | Define macro |
| `-o <file>` | Output file |

### 4.2. Ví dụ tối thiểu

```cpp
// hello.cu
#include <cstdio>

__global__ void kernel() {
    printf("Hello from kernel\n");
}

int main() {
    kernel<<<1, 1>>>();
    cudaDeviceSynchronize();
    return 0;
}
```

```bash
nvcc hello.cu -o hello
./hello
```

---

## 5. Điều khiển sinh mã: `-arch` và `-gencode`

### 5.1. Mặc định

Nếu không chỉ định, NVCC sinh PTX + cubin cho **kiến trúc thấp nhất** mà Toolkit hỗ trợ, để tối đa tương thích. Điều này thường **không tối ưu** cho GPU hiện tại.

### 5.2. Liệt kê kiến trúc

```bash
nvcc --list-gpu-code   # real architectures (sm_XX)
nvcc --list-gpu-arch   # virtual architectures (compute_XY)
```

### 5.3. Các dạng `-arch`

```bash
# Chỉ PTX cho compute_80: forward compatible, cần JIT khi chạy
nvcc example.cu -arch=compute_80

# PTX + cubin cho sm_80
nvcc example.cu -arch=sm_80

# Tự phát hiện GPU hiện tại, chỉ cubin, không PTX
nvcc example.cu -arch=native

# Cubin cho mọi kiến trúc hỗ trợ + PTX mới nhất
nvcc example.cu -arch=all

# Cubin cho mọi major + PTX mới nhất
nvcc example.cu -arch=all-major
```

| Flag | PTX | Cubin | Forward compatible |
|---|---|---|---|
| `compute_XY` | Có | Không | Có (JIT) |
| `sm_XY` | Có | Có | Có (PTX dự phòng) |
| `native` | Không | Có | Không |
| `all` | Có | Mọi arch | Có |
| `all-major` | Có | Mọi major | Có |

### 5.4. `-gencode` chi tiết

```bash
# PTX compute_80 + cubin sm_86, giữ PTX
nvcc example.cu -arch=compute_80 -gpu-code=sm_86,compute_80

# PTX compute_80 + cubin sm_86, sm_89, không giữ PTX
nvcc example.cu -arch=compute_80 -gpu-code=sm_86,sm_89
nvcc example.cu -gencode=arch=compute_80,code=sm_86,sm_89

# Nhiều nhóm target
nvcc example.cu \
  -gencode=arch=compute_80,code=sm_86,sm_89 \
  -gencode=arch=compute_90,code=sm_90
```

> **Mẹo:** khi phát hành thư viện, thường nhúng **cubin cho các GPU phổ biến** + **PTX mới nhất** để vừa nhanh vừa tương thích tiến. Xem lại bài 1.3 về fatbin/JIT.

---

## 6. Host code và runtime linking

### 6.1. Host compiler

NVCC cần **host compiler tương thích**:

```bash
nvcc example.cu -ccbin=clang++
# hoặc
export NVCC_CCBIN='gcc'
```

Truyền flag cho host compiler:

```bash
nvcc example.cu -Xcompiler=-O3
```

### 6.2. CUDA runtime linking

- Mặc định NVCC link **static** CUDA runtime (`libcudart_static`).
- Dùng shared runtime:

```bash
nvcc example.cu --cudart=shared -o example
```

- File host-only dùng CUDA runtime API vẫn phải link `cudart`.

### 6.3. Tách host/device object

File host-only có thể build bằng host compiler; object sau đó link chung với object từ NVCC chứa GPU code.

---

## 7. Separate compilation

### 7.1. Mặc định: whole-program

NVCC mặc định biên dịch **toàn chương trình**: mọi device symbol phải nằm trong cùng compilation unit. Nếu device function ở file khác, cần **separate compilation**.

### 7.2. Bật separate compilation

```bash
nvcc -dc definition.cu -o definition.o
nvcc -dc example.cu    -o example.o
nvcc definition.o example.o -o program
```

`-dc` là alias của `-rdc=true` (*relocatable device code*).

### 7.3. Quy tắc `extern`

- Non-const device variable định nghĩa ở unit này, unit khác phải khai báo `extern`.
- **Mọi** const device variable phải định nghĩa và tham chiếu với `extern`.
- Host/device function có external linkage mặc định, không cần `extern`.
- Từ **CUDA 13**, `__global__` function và `__managed__`/`__device__`/`__constant__` variable có **internal linkage** mặc định — cần lưu ý khi link.

Ví dụ:

```cpp
// definition.cu
extern __device__ int device_variable = 5;
__device__ int device_function() { return 10; }
```

```cpp
// example.cu
extern __device__ int device_variable;
__device__ int device_function();

__global__ void kernel(int* ptr) {
    device_variable = 0;
    *ptr = device_function();
}
```

### 7.4. Chi phí

Separate compilation:

- Linh hoạt tổ chức code hơn.
- Có thể giảm thời gian build và kích thước binary.
- Nhưng có thể **giảm hiệu năng** do ít cơ hội tối ưu xuyên file.
- **LTO** giúp lấy lại phần lớn hiệu năng.

---

## 8. Debug và optimization options

### 8.1. Debug

| Flag | Tác dụng |
|---|---|
| `-g` | Debug info cho **host code** (gdb/lldb) |
| `-G` | Debug info cho **device code** (cuda-gdb), define `__CUDACC_DEBUG__` |
| `-lineinfo` | Line-number info cho device code, **không ảnh hưởng hiệu năng** |

- `-G` **chặn một số optimization** → code chậm hơn.
- `-DNDEBUG` tắt `assert` runtime.

### 8.2. Optimization

| Flag | Tác dụng |
|---|---|
| `-Xptxas=-maxrregcount=N` | Giới hạn register/thread |
| `-extra-device-vectorization` | Vectorization mạnh hơn |
| `--apply-controls=<file>` | Advanced Controls File (ACF) cho compiler/ptxas |
| `-res-usage` | In báo cáo register/shared/local memory |
| `-opt-info=inline` | In thông tin inline |
| `-Xptxas=-warn-lmem-usage` | Cảnh báo dùng local memory |
| `-Xptxas=-warn-spills` | Cảnh báo register spill |

> **Cảnh báo:** ACF có thể gây **compile lỗi hoặc sai kết quả**; chỉ dùng khi hiểu rõ và có kiểm thử.

### 8.3. LTO

```bash
nvcc -dc -dlto -arch=sm_100 definition.cu -o definition.o
nvcc -dc -dlto -arch=sm_100 example.cu    -o example.o
nvcc -dlto definition.o example.o -o program
```

Hoặc dùng target `lto_<SM>`:

```bash
nvcc -dc -arch=lto_100 definition.cu -o definition.o
```

LTO tối ưu xuyên file tại link time, đổi lại thời gian build lâu hơn.

---

## 9. Profiling, fatbin và tốc độ build

### 9.1. Profiling

- Nsight Compute/Nsight Systems có thể profile trực tiếp, không cần flag đặc biệt.
- `-lineinfo` giúp correlate source ↔ code.
- `-src-in-ptx` giữ source trong PTX, cần `-lineinfo`.

### 9.2. Fatbin compression

NVCC nén fatbin mặc định:

| Flag | Tác dụng |
|---|---|
| `-no-compress` | Tắt nén |
| `--compress-mode=default` | Cân bằng (mặc định: speed) |
| `--compress-mode=size` | Ưu tiên nhỏ |
| `--compress-mode=speed` | Ưu tiên giải nén nhanh |
| `--compress-mode=balance` | Cân bằng |
| `--compress-mode=none` | Không nén |

### 9.3. Tăng tốc build

| Flag | Tác dụng |
|---|---|
| `-t N` | Song song hóa biên dịch nhiều kiến trúc |
| `-split-compile N` | Song song hóa optimization |
| `-split-compile-extended N` | Mạnh hơn, cần LTO |
| `-Ofc N` | Mức ưu tiên tốc độ compile device code |
| `-time <file>` | Xuất CSV thời gian từng phase |
| `-fdevice-time-trace` | Time trace cho device code |

Ví dụ:

```bash
nvcc -t 8 -split-compile 8 -gencode=arch=compute_90,code=sm_90 app.cu -o app
```

---

## 10. Thực hành

Bài này ít phải viết code, chủ yếu là **gõ lệnh và đọc kết quả**. Hai lab trong `labs/`; hướng dẫn chung và số tham chiếu ở [labs/README.md](labs/README.md).

### 10.1. Lab 1 — Cờ biên dịch đổi tốc độ và độ chính xác

**Bối cảnh**

Cùng một dòng code, chỉ đổi một cờ biên dịch, chương trình có thể nhanh hơn, chậm đi chục lần, hoặc cho ra **kết quả số khác**. Hai cờ hay gặp nhất:

- `-use_fast_math`: thay `expf`, `tanhf`, phép chia… bằng phiên bản xấp xỉ chạy trên phần cứng chuyên dụng. Nhanh hơn, sai số lớn hơn.
- `-G`: tắt toàn bộ tối ưu của device code để debug được từng dòng. Chậm đi rất nhiều.

Biết điều này để không bao giờ benchmark nhầm bản debug, và để biết khi nào fast math chấp nhận được. Lab dùng GELU, hàm kích hoạt trong GPT và BERT, làm ví dụ.

**Đề bài**

GELU dạng xấp xỉ `tanh`:

```text
gelu(x) = 0.5 · x · (1 + tanh( sqrt(2/π) · (x + 0.044715 · x³) ))
```

- **Subtask 1 — hàm `gelu(x)`** (TODO 1a). Viết công thức trên bằng `tanhf`, với `sqrt(2/π) = 0.7978845608f`.
- **Subtask 2 — thí nghiệm cờ** (không sửa code nữa). Build và chạy với từng bộ cờ, ghi lại thời gian kernel và sai số tương đối lớn nhất so với bản tính bằng `double` trên CPU. Chương trình tự in nó đang chạy ở chế độ nào (mặc định / fast math / debug), nên bạn kiểm tra được cờ đã ăn chưa.

```powershell
cd labs
.\build.ps1 -Lab lab1 -Run                                     # mặc định -O3
.\build.ps1 -Lab lab1 -Flags "-use_fast_math" -Out fast -Run   # toán nhanh
.\build.ps1 -Lab lab1 -Flags "-G" -Out debug -Run              # debug device code
.\build.ps1 -Lab lab1 -Flags "--resource-usage" -Out res       # register mỗi kernel
```

Trong lab runner: gõ cờ vào ô "cờ nvcc/cl thêm" rồi bấm ▶ Chạy.

**Dữ liệu vào**

`n = 2^24` float, block 256.

**Kết quả cần có**

Ở chế độ mặc định, sai số tương đối lớn nhất phải đủ nhỏ để chương trình in `OK`.

**Ví dụ**

`gelu(0) = 0`; `gelu(1) ≈ 0.8412`; `gelu(−1) ≈ −0.1588`; với `x` lớn, `gelu(x) ≈ x`.

**Cách chấm**

Chương trình in thời gian kernel, sai số tương đối lớn nhất và `OK`/`FAIL` theo ngưỡng.

**Bắt tay làm:** **File:** [labs/exercises/lab1_flags.cu](labs/exercises/lab1_flags.cu) · **Chạy:** các lệnh ở trên

| Cờ | Thời gian kernel | Sai số tương đối lớn nhất |
|---|---|---|
| mặc định `-O3` | | |
| `-use_fast_math` | | |
| `-G` | | |

**Câu hỏi sau khi chạy:** GELU trên GPU này là memory-bound hay compute-bound? Điều đó giải thích vì sao `-use_fast_math` chỉ giúp *rất ít* về tốc độ, nhưng làm sai số tăng ~60×. Khi nào sai số đó chấp nhận được (inference), khi nào không (tính loss khi train, so sánh kết quả khoa học)?

### 10.2. Lab 2 — Separate compilation và LTO

**Bối cảnh**

Project thật hiếm khi gói gọn trong một file `.cu`. Khi chia nhỏ, bạn sẽ muốn để các hàm `__device__` dùng chung (activation, toán vector) ở một file riêng. Và bạn sẽ gặp ngay lỗi: mặc định, nvcc biên dịch mỗi file `.cu` **độc lập** thành mã máy GPU hoàn chỉnh, nên kernel ở file này không gọi được hàm device định nghĩa ở file khác.

Cách chữa là **separate compilation**: biên dịch mỗi file thành "mã máy còn chỗ trống" (relocatable device code, cờ `-dc`), rồi link chúng lại. Cái giá: hàm nhỏ ở file khác không còn được *inline* nữa, phải gọi theo quy ước gọi hàm, tốn thêm register và lệnh. **Link-Time Optimization** (`-dlto`) lấy lại phần lớn cái giá đó bằng cách tối ưu ở bước link.

**Đề bài**

Thư mục lab có ba file: `act.cuh` khai báo `silu()`, `act.cu` định nghĩa nó, `main.cu` có kernel `apply_silu` gọi `silu()`. Mọi việc bạn làm nằm trong `build.ps1` của thư mục đó.

- **Bước 0** (có sẵn): build kiểu thường `nvcc main.cu act.cu -o whole.exe`. nvcc báo lỗi `Unresolved extern function`. Đọc kỹ thông báo.
- **Subtask 1** (TODO 2a). Build đúng bằng separate compilation:
  1. `nvcc -arch=native -dc main.cu -o main.obj` và tương tự cho `act.cu`.
  2. Link hai object thành `sepcomp.exe`.
  3. Chạy `sepcomp.exe`, phải in `OK`.
- **Subtask 2** (TODO 2b). Làm lại với `-dlto` ở **cả** bước `-dc` lẫn bước link, ra `sepcomp_lto.exe`, chạy. Rồi so số register của kernel `apply_silu` ở hai bản bằng `cuobjdump -res-usage`.

**Kết quả cần có**

Cả `sepcomp.exe` và `sepcomp_lto.exe` đều in `OK`, và bạn có hai con số register để so.

**Cách chấm**

Script in kết quả từng bước; bước 0 phải lỗi, hai bước sau phải `OK`.

**Bắt tay làm:** **Thư mục:** [labs/exercises/lab2_sepcomp/](labs/exercises/lab2_sepcomp/build.ps1) · **Chạy:**

```powershell
cd labs\exercises\lab2_sepcomp
.\build.ps1
```

**Câu hỏi sau khi chạy:** vì sao không có LTO, kernel gọi hàm ở file khác dùng nhiều register hơn hẳn? (Gợi ý: không inline được qua biên file, nên phải theo quy ước gọi hàm ABI.) Trong project lớn có nhiều file `.cu`, đây là lý do nên bật LTO hoặc để hàm nhỏ trong header.

### 10.3. Thử thêm

1. `cuobjdump --list-elf --list-ptx bin\exercises\lab1_flags.exe`: binary chứa cubin cho kiến trúc nào, có PTX không? Build lại với `-Flags "-gencode arch=compute_75,code=[sm_75,compute_75]"` rồi so sánh (§5.4).
2. `nvcc -v` và `nvcc -time build_time.csv` cho Lab 1: phase nào tốn thời gian nhất?
3. Thêm `-Xptxas -warn-spills` và cố ý khai báo mảng cục bộ `float tmp[256]` với chỉ số động trong kernel. Spill có xuất hiện không? (§8.2)

---

## 11. Bẫy thường gặp

| Bẫy | Thực tế |
|---|---|
| Quên `-dc` khi link device code | Lỗi "undefined reference" cho device symbol. |
| Dùng `-G` để benchmark | Debug làm chậm đáng kể; chỉ dùng khi debug. |
| Chỉ build `-arch=native` rồi phát hành | Không chạy trên GPU khác; thiếu PTX. |
| Nhầm `compute_` và `sm_` | `compute_` chỉ sinh PTX; `sm_` sinh cubin. |
| Host compiler không tương thích | Lỗi build hoặc ABI; dùng `-ccbin`. |
| Quá nhiều kiến trúc | Binary phình, build lâu; chọn target hợp lý. |
| Nghĩ `-lineinfo` làm chậm | Không ảnh hưởng hiệu năng; chỉ tăng kích thước/debug info. |
| Sửa binary sau build | Mất bảo đảm tương thích (bài 1.3). |

---

## 12. Tóm tắt

- **NVCC** là compiler driver: tách host/device, gọi host compiler, GPU compiler, `ptxas`, linker.
- **Offline** (`nvcc`) khác **online/JIT** (`NVRTC`).
- File `.cu` cho device/mix; `.cpp` host-only; `.cuh` header device.
- Workflow: C++ → PTX (`compute_XY`) → cubin (`sm_XY`) → fatbin.
- `-arch` chọn kiến trúc; `-gencode` chỉ định PTX/cubin chi tiết; `native/all/all-major` là shorthand.
- Host compiler qua `-ccbin`/`NVCC_CCBIN`; flag host qua `-Xcompiler`.
- **Separate compilation** cần `-dc`/`-rdc=true`; LTO (`-dlto`) giảm chi phí hiệu năng.
- Debug: `-g` (host), `-G` (device), `-lineinfo` (không ảnh hưởng hiệu năng).
- Optimization: `-Xptxas`, `-res-usage`, `-extra-device-vectorization`, ACF (cẩn thận).
- Fatbin nén mặc định; `--compress-mode` điều chỉnh.
- `-t`, `-split-compile`, `-Ofc` tăng tốc build.

---

## 13. Câu hỏi ôn tập

1. NVCC là gì? Nó điều phối những công cụ nào?
2. Phân biệt offline compilation và NVRTC.
3. File `.cu`, `.cpp`, `.cuh` khác nhau thế nào?
4. Mô tả workflow từ `example.cu` đến fatbin.
5. `-arch=compute_80` và `-arch=sm_80` khác nhau ra sao?
6. `-gencode` dùng khi nào?
7. Vì sao cần `-dc`? Nó bật chế độ gì?
8. `-g`, `-G`, `-lineinfo` khác nhau thế nào?
9. LTO giải quyết vấn đề gì?
10. Nêu ba cách tăng tốc quá trình build.

<details>
<summary><strong>Đáp án gợi ý</strong></summary>

1. Compiler driver của NVIDIA; gọi host compiler, GPU compiler, `ptxas`, linker.
2. NVCC biên dịch offline lúc build; NVRTC biên dịch CUDA C++ → PTX tại runtime.
3. `.cu` chứa device/host/mix; `.cpp` host-only; `.cuh` header cho device.
4. Tách host/device → host compiler → CPU binary; GPU compiler → PTX → ptxas → cubin; gộp vào fatbin.
5. `compute_80` chỉ sinh PTX (JIT khi chạy); `sm_80` sinh cả PTX và cubin.
6. Khi cần chỉ định chi tiết nhiều cặp virtual/real architecture, hoặc giữ PTX cho một số target.
7. Để bật relocatable device code, cho phép link device function giữa các compilation unit.
8. `-g` debug host; `-G` debug device (chặn optimization); `-lineinfo` line info device, không ảnh hưởng hiệu năng.
9. Tối ưu xuyên file khi separate compilation, lấy lại hiệu năng gần whole-program.
10. `-t`, `-split-compile`, `-Ofc`, giảm số kiến trúc, `-time` để tìm bottleneck.

</details>

---

## 14. Thuật ngữ

| Thuật ngữ | Giải thích |
|---|---|
| **NVCC** | NVIDIA CUDA Compiler driver. |
| **NVRTC** | Runtime compilation library cho CUDA C++. |
| **PTX** | Virtual ISA, sinh bởi GPU compiler. |
| **`ptxas`** | PTX optimizing assembler → cubin. |
| **Cubin** | Binary cho một SM version. |
| **Fatbin** | Container chứa cubin/PTX. |
| **Separate compilation** | Link device code giữa nhiều compilation unit. |
| **LTO** | Link-Time Optimization. |
| **ACF** | Advanced Controls File cho compiler/ptxas. |

---

## 15. Tài liệu tham khảo

1. NVIDIA, *CUDA Programming Guide v13.5*, §2.7 NVCC — https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/nvcc.html
2. NVIDIA, *NVCC User Manual* — https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/
3. NVIDIA, *CUDA Programming Guide*, §1.3 The CUDA Platform — https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/cuda-platform.html
4. NVIDIA, *NVRTC User Guide* — https://docs.nvidia.com/cuda/nvrtc/
