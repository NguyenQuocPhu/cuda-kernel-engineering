# Bài giảng 2.5 — Thực thi bất đồng bộ

| | |
|---|---|
| **Nguồn** | NVIDIA CUDA Programming Guide v13.5 — §2.5 *Asynchronous Execution* |
| **URL gốc** | https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html |
| **Hình ảnh** | 1 hình: timeline stream, event và CPU work |
| **Dữ liệu crawl** | `data/source.html`, `data/source.txt`, `data/metadata.json` |
| **Bản trình bày** | `index.html` |
| **Thời lượng gợi ý** | 110 phút (65 phút lý thuyết + 45 phút thực hành) |
| **Đối tượng** | Đã biết kernel launch bất đồng bộ (bài 2.1), muốn overlap copy/compute |
| **Biên soạn** | 22/11/2026 |

---

## 1. Mục tiêu học tập

### 1.1. Mục tiêu

Sau bài giảng này, người học có thể:

1. Giải thích **asynchronous concurrent execution** và lợi ích của việc overlap.
2. Tạo, dùng và hủy **CUDA stream**; launch kernel và copy bất đồng bộ vào stream.
3. Chèn **CUDA event**, đo thời gian và xây dựng dependency giữa các stream.
4. Dùng **callback host** đúng cách và biết các hạn chế.
5. Xử lý **lỗi bất đồng bộ** với `cudaGetLastError`, `cudaPeekAtLastError`, `CUDA_LAUNCH_BLOCKING`.
6. Phân biệt **blocking/non-blocking stream**, **legacy default stream** và **per-thread default stream**.
7. Quyết định khi nào cần **đồng bộ tường minh**, khi nào có **đồng bộ ngầm**.
8. Biết **stream priority** và **CUDA Graphs/stream capture** để giảm overhead.

### 1.2. Kế hoạch giảng dạy gợi ý (110 phút)

| Thời gian | Nội dung | Hình thức |
|---|---|---|
| 0–15' | Vì sao cần async? Timeline | Thuyết giảng |
| 15–35' | Streams, launch, copy | Demo |
| 35–55' | Events, timing, dependency | Live coding |
| 55–70' | Default stream, ordering | Giảng + thí nghiệm |
| 70–90' | Lỗi async, callback, graph | Thực hành |
| 90–110' | Bài tập, bẫy, tổng kết | Thảo luận |

---

## 2. Vì sao cần bất đồng bộ?

### 2.1. Các công việc có thể overlap

CUDA cho phép chồng lấn:

- tính toán trên **host**,
- tính toán trên **device**,
- copy **host → device**,
- copy **device → host**,
- copy **trong device**,
- copy **giữa các device**.

Một ví dụ kinh điển: trong khi GPU đang chạy kernel, CPU có thể chuẩn bị dữ liệu cho batch tiếp theo; hoặc copy kết quả của batch trước về host.

### 2.2. Giao diện async

Một API async **trả về ngay**, có thể trước khi operation hoàn tất — thậm chí trước khi nó bắt đầu. Ứng dụng phải **đồng bộ** khi cần kết quả.

Ba cách đồng bộ:

| Cách | Đặc điểm |
|---|---|
| **Blocking** | Hàm chờ đến khi xong (`cudaStreamSynchronize`) |
| **Polling** | Hàm trả về ngay kèm trạng thái (`cudaStreamQuery`) |
| **Callback** | Đăng ký hàm host chạy khi xong (`cudaLaunchHostFunc`) |

![Async timeline](images/web/cuda_streams.png)

*Hình: Timeline minh hoạ stream, event và CPU work chồng lấn. (Nguồn: CUDA Programming Guide, §2.5)*

> **Lưu ý:** khả năng overlap thực tế phụ thuộc **phiên bản CUDA**, **compute capability** và tài nguyên GPU. Không phải cứ tạo nhiều stream là mọi thứ chạy song song.

---

## 3. CUDA Streams

### 3.1. Stream là gì?

**Stream** là một **work queue** tuần tự:

- Lập trình viên đẩy operation (kernel, copy) vào stream.
- Operation được thực thi **theo đúng thứ tự enqueue**.
- Nhiều stream có thể chạy song song; runtime chọn task từ các stream có việc.

```text
Stream A:  [copy H2D] → [kernel 1] → [copy D2H]
Stream B:  [kernel 2] → [kernel 3]
```

Hai stream có thể overlap nếu tài nguyên cho phép.

### 3.2. Tạo và hủy

```cpp
cudaStream_t stream;
cudaStreamCreate(&stream);

// ... dùng stream ...

cudaStreamDestroy(stream);
```

Nếu stream còn việc khi gọi `cudaStreamDestroy`, stream sẽ hoàn tất công việc rồi mới bị hủy.

### 3.3. Launch kernel vào stream

Thêm stream làm tham số thứ tư của triple-chevron:

```cpp
kernel<<<grid, block, sharedMemBytes, stream>>>(...);
```

Ví dụ:

```cpp
kernel<<<grid, block, 0, stream>>>(d_A, d_B, d_C);
```

Lệnh launch trả về ngay; kernel chạy trong stream.

### 3.4. Copy bất đồng bộ

```cpp
cudaMemcpyAsync(dst, src, size, cudaMemcpyHostToDevice, stream);
```

- `cudaMemcpyAsync` trả về ngay.
- Để copy CPU↔GPU thực sự bất đồng bộ, host buffer phải **page-locked** (`cudaMallocHost`).
- Nếu host memory không pinned, API vẫn đúng nhưng có thể **chạy đồng bộ**, mất lợi ích overlap.

Các hàm copy 2D/3D cũng có biến thể async.

### 3.5. Đồng bộ stream

**Blocking:**

```cpp
cudaStreamSynchronize(stream); // chờ stream rỗng
```

**Polling:**

```cpp
cudaError_t status = cudaStreamQuery(stream);
if (status == cudaSuccess) {
    // stream đã xong
} else if (status == cudaErrorNotReady) {
    // còn việc
}
```

`cudaErrorNotReady` **không phải lỗi**.

---

## 4. CUDA Events

### 4.1. Event là gì?

Event là **marker** chèn vào stream:

- Đánh dấu một điểm đã hoàn tất.
- Cho phép stream/CPU khác chờ đúng điểm đó, thay vì chờ cả stream rỗng.
- Lưu timestamp để đo thời gian.

Ví dụ: kernel 1 → event → kernel 2. Một stream khác có thể chờ event để bắt đầu copy kết quả của kernel 1, **trước khi** kernel 2 xong.

### 4.2. Tạo, ghi, hủy

```cpp
cudaEvent_t event;
cudaEventCreate(&event);

cudaEventRecord(event, stream); // chèn vào stream

cudaEventDestroy(event);
```

### 4.3. Đo thời gian

```cpp
cudaEvent_t start, stop;
cudaEventCreate(&start);
cudaEventCreate(&stop);

cudaEventRecord(start, stream);
kernel<<<grid, block, 0, stream>>>(...);
cudaEventRecord(stop, stream);

cudaStreamSynchronize(stream);

float ms = 0.0f;
cudaEventElapsedTime(&ms, start, stop);
printf("Kernel time: %.3f ms\n", ms);

cudaEventDestroy(start);
cudaEventDestroy(stop);
```

> **Cảnh báo:** phải synchronize trước khi đọc `cudaEventElapsedTime`. Nếu không, event stop chưa xảy ra và kết quả không hợp lệ.

### 4.4. Chờ event

```cpp
cudaEventSynchronize(event); // blocking
cudaError_t s = cudaEventQuery(event); // polling
```

### 4.5. Dependency giữa stream

```cpp
cudaEventRecord(event, stream1);
// ...
cudaStreamWaitEvent(stream2, event, 0);
```

Mọi operation enqueue vào `stream2` **sau** lời gọi này sẽ chờ event hoàn tất. Đây là cách xây dựng **DAG** của operation.

---

## 5. Callback host

### 5.1. `cudaLaunchHostFunc`

```cpp
cudaError_t cudaLaunchHostFunc(cudaStream_t stream,
                               void (*func)(void*),
                               void* data);
```

Hàm host:

```cpp
void hostFunction(void* data);
```

- Được gọi khi stream đến điểm chèn.
- Trong lúc chạy, stream được xem là **idle**.
- **Không được gọi CUDA API** bên trong callback.

### 5.2. `cudaStreamAddCallback` (deprecated)

```cpp
cudaError_t cudaStreamAddCallback(cudaStream_t stream,
                                  cudaStreamCallback_t callback,
                                  void* userData,
                                  unsigned int flags);
```

Đã được đánh dấu **deprecated**; code cũ có thể còn dùng, nhưng ứng dụng mới nên dùng `cudaLaunchHostFunc`.

> **Mẹo:** callback phù hợp để tích hợp với hệ thống log/event của ứng dụng, không phù hợp cho tính toán nặng hoặc gọi CUDA.

---

## 6. Lỗi bất đồng bộ

### 6.1. Khi nào lỗi xuất hiện?

Lỗi trong stream (kernel, copy) có thể **không được báo ngay**. Nó chỉ lộ ra khi:

- synchronize stream/event,
- hoặc gọi một API trả về `cudaError_t`.

### 6.2. Hai hàm kiểm tra

```cpp
cudaError_t err = cudaPeekAtLastError(); // không xóa
// ...
cudaError_t err2 = cudaGetLastError();   // trả về và xóa
```

- `cudaGetLastError` trả về lỗi cuối và **reset** error state.
- `cudaPeekAtLastError` giữ nguyên.
- `cudaGetErrorName` / `cudaGetErrorString` in tên và mô tả.

Ví dụ:

```cpp
cudaStreamSynchronize(stream);

cudaError_t err = cudaPeekAtLastError();
if (err != cudaSuccess) {
    printf("Error: %s — %s\n",
           cudaGetErrorName(err),
           cudaGetErrorString(err));
}

cudaGetLastError(); // clear
```

### 6.3. Gỡ lỗi với `CUDA_LAUNCH_BLOCKING`

```bash
CUDA_LAUNCH_BLOCKING=1 ./app
```

Biến môi trường này khiến mỗi kernel launch **đồng bộ ngay**, giúp xác định kernel/copy nào gây lỗi. Ứng dụng sẽ chậm hơn nhiều; chỉ dùng khi debug.

---

## 7. Thứ tự trong stream

### 7.1. In-order stream

CUDA stream là **in-order**:

- Operation chạy đúng thứ tự enqueue.
- Không có chuyện operation sau "vượt" operation trước.
- Memory copy được runtime theo dõi; copy hoàn tất trước operation kế tiếp để kernel sau đọc dữ liệu an toàn.

### 7.2. Ngoại lệ có kiểm soát

Một số cơ chế cho phép overlap có kiểm soát:

- **Programmatic Dependent Launch**: kernel sau bắt đầu trước khi kernel trước kết thúc hoàn toàn, qua attribute đặc biệt.
- **Batched memory copies**: các copy không overlap có thể chạy song song trong một batch.

Đây là các tối ưu nâng cao; mặc định vẫn là in-order.

---

## 8. Default stream và blocking semantics

### 8.1. Legacy default stream

Khi không chỉ định stream, operation đi vào **default stream** (NULL stream, stream 0).

- Default stream là **blocking**.
- Nó **đồng bộ với mọi blocking stream khác**: operation trên default stream chờ các blocking stream hoàn tất, và ngược lại.

```cpp
cudaStream_t s1, s2;
cudaStreamCreate(&s1);
cudaStreamCreate(&s2);

kernel1<<<grid, block, 0, s1>>>();
kernel2<<<grid, block>>>();          // default stream
kernel3<<<grid, block, 0, s2>>>();

cudaDeviceSynchronize();
```

Trong code trên, `kernel2` chờ `kernel1`, `kernel3` chờ `kernel2` — dù về lý thuyết cả ba có thể chạy song song.

### 8.2. Non-blocking stream

```cpp
cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
```

Non-blocking stream **không đồng bộ** với legacy default stream. Ba kernel trên có thể chạy đồng thời (nếu tài nguyên cho phép), nhưng không có thứ tự bảo đảm — phải tự synchronize.

### 8.3. Per-thread default stream

Từ CUDA 7, có thể khiến **mỗi host thread** có default stream riêng:

```bash
nvcc --default-stream per-thread app.cu
```

Hoặc define macro:

```cpp
#define CUDA_API_PER_THREAD_DEFAULT_STREAM
```

Khi đó default stream không còn đồng bộ với các stream khác theo kiểu legacy.

> **Khuyến nghị:** code mới nên chỉ định stream rõ ràng, tránh phụ thuộc vào hành vi default stream. Nếu phải dùng default, hiểu rõ legacy vs per-thread.

---

## 9. Đồng bộ tường minh và ngầm

### 9.1. Tường minh

| API | Tác dụng |
|---|---|
| `cudaDeviceSynchronize` | Chờ mọi việc trên mọi stream của mọi host thread |
| `cudaStreamSynchronize` | Chờ một stream |
| `cudaStreamWaitEvent` | Chờ một event trước khi tiếp tục stream |
| `cudaStreamQuery` | Kiểm tra stream đã xong chưa |
| `cudaEventSynchronize` | Chờ event |
| `cudaEventQuery` | Kiểm tra event |

### 9.2. Ngầm

Hai operation từ các stream khác nhau **không thể chạy đồng thời** nếu có operation trên **NULL stream** chen giữa, trừ khi các stream là non-blocking.

### 9.3. Hướng dẫn

- Enqueue **operation độc lập trước**, operation phụ thuộc sau.
- **Trì hoãn đồng bộ** càng lâu càng tốt.
- Dùng event thay vì `cudaDeviceSynchronize` khi chỉ cần chờ một phần.
- Đo timeline bằng Nsight Systems để thấy overlap thực tế.

---

## 10. Stream priority và CUDA Graphs

### 10.1. Priority

```cpp
int minP, maxP;
cudaDeviceGetStreamPriorityRange(&minP, &maxP);

cudaStream_t low, high;
cudaStreamCreateWithPriority(&low, cudaStreamDefault, minP);
cudaStreamCreateWithPriority(&high, cudaStreamDefault, maxP);
```

- Số **nhỏ hơn** = ưu tiên **cao hơn**.
- Priority chỉ là **hint**, chủ yếu cho kernel launch.
- Không preempt công việc đang chạy, không bảo đảm thứ tự.
- Memory transfer có thể không được ưu tiên theo.

### 10.2. CUDA Graphs

Khi cùng một chuỗi operation lặp lại nhiều lần, overhead CPU cho mỗi lần launch có thể đáng kể. **CUDA Graphs** giải quyết bằng cách:

1. **Capture** chuỗi operation một lần.
2. **Instantiate** graph.
3. **Launch** graph nhiều lần với overhead thấp.

```cpp
cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
for (int i = 0; i < NKERNEL; ++i) {
    shortKernel<<<blocks, threads, 0, stream>>>(out_d, in_d);
}
cudaStreamEndCapture(stream, &graph);
cudaGraphInstantiate(&instance, graph, NULL, NULL, 0);

for (int step = 0; step < NSTEP; ++step) {
    cudaGraphLaunch(instance, stream);
    cudaStreamSynchronize(stream);
}
```

Phù hợp với inference, pipeline xử lý batch, hoặc chuỗi kernel cố định.

---

## 11. Thực hành

Ba lab trong `labs/`. Mỗi lab là một file `.cu` có sẵn dữ liệu, phần kiểm tra và phần đo; bạn viết code ở chỗ `// TODO`. Lab 3 là thứ được dùng trực tiếp khi chạy LLM.

```powershell
cd labs
.\build.ps1 -Lab lab1 -Run                  # bản bài tập
.\build.ps1 -Src solutions -Lab lab1 -Run   # lời giải
```

Hướng dẫn chung và số tham chiếu: [labs/README.md](labs/README.md).

### 11.1. Lab 1 — Launch là bất đồng bộ: đo sai và đo đúng

**Bối cảnh**

Khi bạn viết `kernel<<<grid, block>>>(...)`, CPU không đứng chờ GPU chạy xong. Nó chỉ bỏ lệnh vào một hàng đợi rồi đi tiếp ngay, giống như bạn gửi đơn hàng online rồi đi làm việc khác. Điều này rất tốt cho hiệu năng (CPU và GPU làm song song), nhưng là cái bẫy cho người đo thời gian: bấm đồng hồ quanh lệnh launch chỉ đo được lúc *gửi đơn*, không phải lúc *hàng tới*.

Lab này còn đo một con số quan trọng không kém: **chi phí của một lần launch**. Mỗi lần gửi một kernel tốn vài micro-giây. Nghe nhỏ, nhưng một bước sinh token của LLM gọi hàng trăm kernel nhỏ, và lúc đó chính chi phí launch quyết định tốc độ. Bạn sẽ dùng con số này ở Lab 3 và trong project mini-LLM.

**Đề bài**

Kernel `busy(x, n, iters)` chạy một vòng tính toán dài `iters` lần trên mỗi phần tử, đủ lâu để đo dễ dàng.

Chương trình có ba phần:

- **Phần A** (có sẵn): bấm giờ bằng `std::chrono` quanh lệnh launch, **không** đồng bộ. Đây là cách đo sai.
- **Phần B — `time_with_events(x, n, iters, grid, block)`** (TODO 1a, bạn viết). Trả về thời gian (ms) chạy `busy<<<grid, block>>>(x, n, iters)`, đo bằng CUDA Events: tạo hai event → ghi `start` → launch → ghi `stop` → **chờ `stop` hoàn tất** → đọc khoảng thời gian giữa hai event → hủy hai event.
- **Phần C** (có sẵn): launch 1000 kernel rỗng liên tiếp, chia thời gian cho 1000 để ra chi phí mỗi lần launch.

**Dữ liệu vào**

`n = 2^22`, block 256, `iters = 2000`.

**Kết quả cần có**

Thời gian đo bằng event phải gần với thời gian đo bằng "chrono + `cudaDeviceSynchronize`" (cách đo đúng thứ hai mà chương trình cũng in ra).

**Ví dụ**

Giả sử kernel thật sự chạy 5 ms. Phần A có thể in ra 0.01 ms: đó là thời gian CPU bỏ lệnh vào hàng đợi. Event của bạn phải in ra khoảng 5 ms.

**Cách chấm**

Nếu thời gian event nhỏ hơn một nửa thời gian "chrono + sync", chương trình in `FAIL -> TODO(1a)?`; ngược lại in `OK`.

**Bắt tay làm:** **File:** [labs/exercises/lab1_async_timing.cu](labs/exercises/lab1_async_timing.cu) · **Chạy:** `.\build.ps1 -Lab lab1 -Run`

**Dự đoán trước khi chạy:** cách đầu tiên ra bao nhiêu ms? Một lần launch tốn bao nhiêu µs?

**Câu hỏi mang theo:** nếu một bước sinh token gọi 300 kernel nhỏ, riêng chi phí launch đã tốn bao nhiêu ms/token trên máy bạn? Từ đó, tốc độ tối đa là bao nhiêu token/s?

### 11.2. Lab 2 — Pipeline copy/compute bằng nhiều stream

**Bối cảnh**

Hãy nghĩ tới một tiệm giặt có ba công đoạn: nhận đồ, giặt, trả đồ. Làm tuần tự thì nhận hết đồ của cả ngày, rồi giặt hết, rồi mới trả: máy giặt ngồi chơi cả buổi sáng. Tiệm thông minh làm theo dây chuyền: mẻ 1 đang giặt thì nhận mẻ 2, mẻ 1 xong thì trả mẻ 1 trong lúc mẻ 2 vào máy.

GPU cũng có các "công đoạn" chạy độc lập được: bộ copy dữ liệu lên (H2D), các SM chạy kernel, bộ copy dữ liệu về (D2H). **Stream** là cách nói với GPU "những lệnh này thuộc một dây chuyền, những lệnh kia thuộc dây chuyền khác, cứ chạy chồng lên nhau được". Đây là cách các pipeline suy luận và huấn luyện giấu thời gian truyền dữ liệu.

**Đề bài**

Có `n` số float trên host (pinned memory, `h`) và vùng nhớ cùng kích thước trên GPU (`d`). Mỗi phần tử phải đi qua: copy lên GPU → kernel `process` → copy về host.

Có sẵn `run_sequential`: copy hết lên, chạy kernel cho cả mảng, copy hết về.

Bạn viết:

- **Subtask duy nhất — `run_pipelined(h, d, n, chunks, streams, num_streams)`** (TODO 2a). Chia `n` phần tử thành `chunks` phần bằng nhau (`n` chia hết cho `chunks`). Phần thứ `k` (bắt đầu từ `off = k · n / chunks`, dài `len = n / chunks`) chạy trong stream `streams[k % num_streams]`:
  1. `cudaMemcpyAsync` từ `h + off` lên `d + off`, chiều H2D, trên stream đó.
  2. `process<<<grid, 256, 0, stream>>>(d + off, len)`.
  3. `cudaMemcpyAsync` từ `d + off` về `h + off`, chiều D2H, trên stream đó.

**Dữ liệu vào**

`n = 2^26` float (256 MB). Kernel được chỉnh (`ITERS = 60`) để thời gian chạy xấp xỉ thời gian copy. 4 stream.

**Kết quả cần có**

Dữ liệu trên host sau pipeline giống hệt kết quả của bản tuần tự.

**Ràng buộc**

Không gọi `cudaDeviceSynchronize` (hay bất kỳ lệnh đồng bộ nào) **bên trong** vòng lặp: nó buộc mỗi phần phải chờ phần trước xong, và pipeline sụp về tuần tự. Chương trình tự đồng bộ một lần sau khi hàm của bạn trả về.

**Ví dụ**

Với 3 phần, 3 stream, mỗi chặng mất 1 đơn vị thời gian:

```text
tuần tự :  [H2D 0+1+2][K 0+1+2][D2H 0+1+2]           = 9 đơn vị
stream 0:  [H2D 0][K 0][D2H 0]
stream 1:         [H2D 1][K 1][D2H 1]
stream 2:                [H2D 2][K 2][D2H 2]          = 5 đơn vị
```

**Cách chấm**

Chương trình kiểm tra kết quả từng cấu hình (`OK`/`FAIL`) và in thời gian, speedup so với tuần tự.

**Bắt tay làm:** **File:** [labs/exercises/lab2_streams_overlap.cu](labs/exercises/lab2_streams_overlap.cu) · **Chạy:** `.\build.ps1 -Lab lab2 -Run`

| Cấu hình | Dự đoán speedup | Đo được |
|---|---|---|
| 4 stream, 4 chunk | | |
| 4 stream, 32 chunk | | |

**Câu hỏi sau khi chạy:** speedup tối đa lý thuyết là *tổng ba chặng / chặng dài nhất* (khi GPU có 2 copy engine, như `asyncEngineCount = 2`). Máy bạn đạt bao nhiêu % con số đó? Vì sao chia càng nhỏ càng gần?

**Xem tận mắt:** `nsys profile -o lab2 bin\solutions\lab2_streams_overlap.exe`, rồi mở `lab2.nsys-rep` bằng Nsight Systems. Bạn sẽ thấy các thanh copy và kernel xếp chồng lên nhau.

### 11.3. Lab 3 — CUDA Graphs cho "bước decode"

**Bối cảnh**

Khi một LLM nhỏ sinh một token, nó chạy qua hàng chục layer, mỗi layer gọi vài kernel: RMSNorm, nhân ma trận với vector, cộng, activation... Tổng cộng có thể vài trăm kernel cho **một** token. Mỗi kernel chỉ xử lý vector vài nghìn phần tử, nên chạy xong trong vài micro-giây. Lab 1 đã cho bạn thấy: chi phí *gửi* một kernel cũng vào cỡ đó. Kết quả là GPU phần lớn thời gian ngồi chờ CPU gửi lệnh.

**CUDA Graph** giải bài toán này: ghi lại cả chuỗi kernel **một lần** (capture), sau đó mỗi bước chỉ cần một lệnh `cudaGraphLaunch` để phát lại toàn bộ. Đây đúng là thứ `torch.compile(mode="reduce-overhead")` và vLLM làm khi chạy decode.

**Đề bài**

Hàm có sẵn `one_step(x, s)` mô phỏng một bước decode: gọi `KERNELS_PER_STEP` kernel nhỏ `tiny_op` nối tiếp nhau trên stream `s`, mỗi kernel nhân vector `x` với một hệ số gần bằng 1.

Có sẵn **cách 1**: gọi `one_step` bình thường ở mỗi bước, tức launch từng kernel một.

Bạn viết:

- **Subtask duy nhất — `build_graph(x, s)`** (TODO 3a). Ghi `one_step(x, s)` vào một graph và trả về `cudaGraphExec_t` sẵn sàng chạy:
  1. `cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal)`
  2. `one_step(x, s)` (trong lúc capture, kernel **không chạy thật**, chỉ được ghi lại)
  3. `cudaStreamEndCapture(s, &graph)`
  4. `cudaGraphInstantiate(&exec, graph, 0)`
  5. `cudaGraphDestroy(graph)` (bản `exec` vẫn dùng được), trả về `exec`.

**Dữ liệu vào**

`KERNELS_PER_STEP = 300` kernel mỗi bước, `N = 4096` phần tử (cỡ hidden của một model nhỏ), `STEPS = 100` bước.

**Kết quả cần có**

Sau 100 bước, vector `x` của cách 2 (graph) giống cách 1.

**Cách chấm**

Nếu `build_graph` trả về `nullptr`, chương trình in `FAIL -> TODO(3a)`. Nếu không, nó so kết quả hai cách và in thời gian mỗi bước cùng tỉ lệ nhanh hơn.

**Bắt tay làm:** **File:** [labs/exercises/lab3_cuda_graph.cu](labs/exercises/lab3_cuda_graph.cu) · **Chạy:** `.\build.ps1 -Lab lab3 -Run`

**Dự đoán trước khi chạy:** dựa vào Lab 1 phần C, mỗi bước của cách 1 mất khoảng bao lâu? Graph nhanh hơn bao nhiêu lần?

> **Quy tắc nhớ:** khi kernel nhỏ hơn chi phí launch (~5–10 µs), GPU ngồi chờ CPU. CUDA Graphs, `torch.compile(mode="reduce-overhead")` và CUDA graph trong vLLM đều giải đúng bài toán này. Bạn sẽ dùng lại kỹ thuật này trong project mini-LLM.

### 11.4. Thử thêm

1. Lab 2: đổi `cudaMallocHost` thành `std::vector` (pageable). Pipeline còn overlap không? Kiểm tra bằng nsys.
2. Lab 2: giảm `ITERS` về 5 (kernel rất nhẹ). Speedup thay đổi thế nào? Chặng nào giờ là nút cổ chai?
3. Lab 1: đặt biến môi trường `CUDA_LAUNCH_BLOCKING=1` rồi chạy lại. Phần A thay đổi ra sao? (§6.3)
4. Lab 3: dùng `cudaStreamWaitEvent` để hai nửa của một bước chạy trên hai stream, rồi capture cả hai vào một graph.

---

## 12. Bẫy thường gặp

| Bẫy | Thực tế |
|---|---|
| Dùng host memory không pinned cho `cudaMemcpyAsync` | Copy có thể chạy đồng bộ, mất overlap. |
| Nghĩ kernel launch đã xong | Phải synchronize/event trước khi đọc kết quả. |
| Dùng default stream mà không hiểu | Legacy default đồng bộ với mọi blocking stream, dễ mất song song. |
| Đo thời gian mà không sync | `cudaEventElapsedTime` trả kết quả sai. |
| Gọi CUDA API trong host callback | Không được phép; có thể deadlock/undefined. |
| Nghĩ priority bảo đảm thứ tự | Chỉ là hint, không preempt. |
| Bỏ qua lỗi async | Lỗi chỉ lộ ra khi sync; dùng `cudaGetLastError` đúng lúc. |
| Tạo quá nhiều stream | Overhead và tranh chấp tài nguyên; không tự động nhanh hơn. |

---

## 13. Tóm tắt

- **Async execution** cho phép overlap host/device/copy; API trả về ngay.
- **Stream** là work queue in-order; nhiều stream có thể chạy song song.
- **Kernel launch vào stream**: `<<<grid, block, shared, stream>>>`.
- **`cudaMemcpyAsync`** cần pinned host memory để thực sự async.
- **Event** đánh dấu điểm, đo thời gian, tạo dependency qua `cudaStreamWaitEvent`.
- **Callback** host dùng `cudaLaunchHostFunc`; không gọi CUDA API bên trong.
- **Lỗi async** kiểm tra bằng `cudaGetLastError`/`cudaPeekAtLastError`; debug bằng `CUDA_LAUNCH_BLOCKING`.
- **Legacy default stream** là blocking, đồng bộ với mọi blocking stream; non-blocking/per-thread để tránh.
- **Đồng bộ tường minh** ở mức device/stream/event; hạn chế đồng bộ không cần thiết.
- **Priority** là hint; **CUDA Graphs** giảm overhead cho chuỗi lặp.

---

## 14. Câu hỏi ôn tập

1. Asynchronous execution là gì? Nêu ba cặp công việc có thể overlap.
2. Stream là gì? Vì sao stream bảo đảm thứ tự?
3. Viết cú pháp launch kernel vào stream.
4. Vì sao `cudaMemcpyAsync` cần pinned memory?
5. Phân biệt `cudaStreamSynchronize` và `cudaStreamQuery`.
6. Event dùng để làm gì? Nêu hai ứng dụng.
7. Làm sao để stream B chờ một điểm trong stream A?
8. `cudaGetLastError` khác `cudaPeekAtLastError` thế nào?
9. Legacy default stream ảnh hưởng gì đến song song?
10. CUDA Graphs giải quyết vấn đề gì?

<details>
<summary><strong>Đáp án gợi ý</strong></summary>

1. Là chồng lấn công việc host/device/copy; ví dụ copy H2D với kernel, kernel với copy D2H, nhiều kernel độc lập.
2. Là work queue tuần tự; operation chạy đúng thứ tự enqueue.
3. `kernel<<<grid, block, sharedMemBytes, stream>>>(...)`.
4. Vì DMA cần bộ nhớ không bị swap/relocate; nếu không pinned, driver có thể phải copy qua buffer trung gian và chạy đồng bộ.
5. Synchronize block đến khi stream xong; Query trả về ngay `cudaSuccess`/`cudaErrorNotReady`.
6. Đánh dấu điểm hoàn tất để đo thời gian hoặc tạo dependency giữa stream.
7. `cudaEventRecord(event, streamA); cudaStreamWaitEvent(streamB, event, 0);`
8. Get trả về và xóa error state; Peek trả về nhưng giữ nguyên.
9. Nó đồng bộ với mọi blocking stream, có thể serialize các kernel lẽ ra chạy song song.
10. Giảm overhead CPU khi launch lặp lại cùng một chuỗi operation: capture một lần, instantiate, launch nhiều lần.

</details>

---

## 15. Thuật ngữ

| Thuật ngữ | Giải thích |
|---|---|
| **Stream** | Work queue tuần tự các operation GPU. |
| **Event** | Marker trong stream, dùng để đồng bộ/đo thời gian. |
| **Pinned memory** | Host memory không bị swap, cần cho async copy. |
| **Blocking stream** | Stream đồng bộ với legacy default stream. |
| **Non-blocking stream** | Stream không đồng bộ với legacy default stream. |
| **Legacy default stream** | Stream 0 dùng chung, blocking. |
| **CUDA Graph** | Đồ thị operation được capture/instantiate để launch lặp hiệu quả. |
| **`CUDA_LAUNCH_BLOCKING`** | Biến môi trường ép mỗi launch đồng bộ để debug. |

---

## 16. Tài liệu tham khảo

1. NVIDIA, *CUDA Programming Guide v13.5*, §2.5 Asynchronous Execution — https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html
2. NVIDIA, *CUDA Programming Guide*, §4.1 CUDA Graphs — https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html
3. NVIDIA, *CUDA Runtime API: Streams* — https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__STREAM.html
4. NVIDIA, *CUDA Runtime API: Events* — https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__EVENT.html
5. NVIDIA, *Nsight Systems* — https://developer.nvidia.com/nsight-systems
