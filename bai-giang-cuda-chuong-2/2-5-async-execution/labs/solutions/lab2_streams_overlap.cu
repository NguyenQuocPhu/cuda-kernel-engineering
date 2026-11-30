// Lab 2 · Pipeline copy/compute bằng nhiều stream                       (bài 2.5 §5)
//
// Đề bài đầy đủ (bối cảnh, dữ liệu vào, ví dụ, cách chấm): trang bài giảng,
//   bài 2.5, mục "11.2. Lab 2 — Pipeline copy/compute bằng nhiều stream".
//
// Bạn viết:
//     TODO 2a  chia n phần tử thành chunks phần bằng nhau, phần k dùng
//              streams[k % num_streams]; mỗi phần: memcpyAsync lên, kernel, memcpyAsync về.
//
// Chạy:
//   .\build.ps1 -Lab lab2 -Run
//   Timeline: nsys profile -o lab2 bin\exercises\lab2_streams_overlap.exe
//             rồi mở lab2.nsys-rep bằng Nsight Systems.

#include "common.cuh"
#include <cstring>
#include <functional>

constexpr int ITERS = 60;   // chỉnh để thời gian kernel ~ thời gian copy

__global__ void process(float* x, size_t n)
{
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i];
    for (int k = 0; k < ITERS; ++k) v = __sinf(v) + 0.5f * v;
    x[i] = v;
}

static void run_sequential(float* h, float* d, size_t n)
{
    const size_t bytes = n * sizeof(float);
    CUDA_CHECK(cudaMemcpyAsync(d, h, bytes, cudaMemcpyHostToDevice));
    process<<<div_up(n, 256), 256>>>(d, n);
    CUDA_CHECK(cudaMemcpyAsync(h, d, bytes, cudaMemcpyDeviceToHost));
}

// TODO(2a): chia n phần tử thành `chunks` phần bằng nhau (n chia hết cho chunks).
//   Phần k dùng stream streams[k % num_streams]:
//     cudaMemcpyAsync(d + off, h + off, ..., H2D, s)
//     process<<<grid, 256, 0, s>>>(d + off, len)
//     cudaMemcpyAsync(h + off, d + off, ..., D2H, s)
//   Không gọi cudaDeviceSynchronize trong vòng lặp (sẽ phá pipeline).
static void run_pipelined(float* h, float* d, size_t n, int chunks, cudaStream_t* streams, int num_streams)
{
    //>>>
    const size_t len = n / chunks;
    const size_t bytes = len * sizeof(float);
    for (int k = 0; k < chunks; ++k) {
        cudaStream_t s = streams[k % num_streams];
        const size_t off = size_t(k) * len;
        CUDA_CHECK(cudaMemcpyAsync(d + off, h + off, bytes, cudaMemcpyHostToDevice, s));
        process<<<div_up(len, 256), 256, 0, s>>>(d + off, len);
        CUDA_CHECK(cudaMemcpyAsync(h + off, d + off, bytes, cudaMemcpyDeviceToHost, s));
    }
    //<<<
}

static float time_it(const std::function<void()>& fn)
{
    cudaEvent_t a, b;
    CUDA_CHECK(cudaEventCreate(&a));
    CUDA_CHECK(cudaEventCreate(&b));
    CUDA_CHECK(cudaEventRecord(a));
    fn();
    CUDA_CHECK(cudaEventRecord(b));
    CUDA_CHECK(cudaEventSynchronize(b));
    float ms;
    CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
    CUDA_CHECK(cudaEventDestroy(a));
    CUDA_CHECK(cudaEventDestroy(b));
    return ms;
}

int main()
{
    device_report();
    cudaDeviceProp p{};
    CUDA_CHECK(cudaGetDeviceProperties(&p, 0));
    std::printf("asyncEngineCount = %d (so copy engine chay song song voi kernel)\n\n", p.asyncEngineCount);

    const size_t n = size_t(1) << 26, bytes = n * sizeof(float);
    float *h = nullptr, *d = nullptr, *ref = nullptr;
    CUDA_CHECK(cudaMallocHost(&h, bytes));          // pinned
    CUDA_CHECK(cudaMallocHost(&ref, bytes));
    CUDA_CHECK(cudaMalloc(&d, bytes));

    auto reset = [&] { for (size_t i = 0; i < n; ++i) h[i] = float(i % 1000) * 1e-3f; };

    // Tách riêng từng chặng để biết copy và kernel tốn bao nhiêu
    reset();
    float t_h2d = time_it([&] { CUDA_CHECK(cudaMemcpyAsync(d, h, bytes, cudaMemcpyHostToDevice)); });
    float t_k   = time_it([&] { process<<<div_up(n, 256), 256>>>(d, n); });
    float t_d2h = time_it([&] { CUDA_CHECK(cudaMemcpyAsync(h, d, bytes, cudaMemcpyDeviceToHost)); });
    std::printf("Tung chang: H2D %.1f ms | kernel %.1f ms | D2H %.1f ms\n\n", t_h2d, t_k, t_d2h);

    reset();
    float t_seq = time_it([&] { run_sequential(h, d, n); });
    std::memcpy(ref, h, bytes);

    const int num_streams = 4;
    cudaStream_t streams[num_streams];
    for (auto& s : streams) CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));

    std::printf("%-22s %10s %10s %6s\n", "cach chay", "ms", "speedup", "check");
    std::printf("%-22s %10.1f %10.2f %6s\n", "tuan tu", t_seq, 1.0, "ref");
    for (int chunks : {4, 8, 16, 32}) {
        reset();
        float ms = time_it([&] {
            run_pipelined(h, d, n, chunks, streams, num_streams);
            for (auto& s : streams) CUDA_CHECK(cudaStreamSynchronize(s));
        });
        bool ok = std::memcmp(h, ref, bytes) == 0;
        char name[32];
        std::snprintf(name, sizeof name, "%d stream, %d chunk", num_streams, chunks);
        std::printf("%-22s %10.1f %10.2f %6s\n", name, ms, t_seq / ms, verdict(ok));
    }

    std::printf("\nCau hoi: speedup toi da ly thuyet = tong 3 chang / chang dai nhat. May ban dat bao nhieu %%?\n");
    for (auto& s : streams) CUDA_CHECK(cudaStreamDestroy(s));
    CUDA_CHECK(cudaFreeHost(h));
    CUDA_CHECK(cudaFreeHost(ref));
    CUDA_CHECK(cudaFree(d));
    return 0;
}
