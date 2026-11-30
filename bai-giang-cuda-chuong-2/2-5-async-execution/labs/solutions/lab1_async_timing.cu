// Lab 1 · Launch là bất đồng bộ — đo sai thế nào, đo đúng thế nào      (bài 2.5 §4)
//
// Đề bài đầy đủ (bối cảnh, dữ liệu vào, ví dụ, cách chấm): trang bài giảng,
//   bài 2.5, mục "11.1. Lab 1 — Launch là bất đồng bộ: đo sai và đo đúng".
//
// Bạn viết:
//     TODO 1a  time_with_events(...): đo thời gian busy<<<grid, block>>> bằng CUDA Events.
//
// Chạy:
//   .\build.ps1 -Lab lab1 -Run

#include "common.cuh"

__global__ void busy(float* x, int n, int iters)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i];
    for (int k = 0; k < iters; ++k) v = v * 0.999f + 0.001f;
    x[i] = v;
}

__global__ void empty_kernel() {}

// TODO(1a): trả về thời gian (ms) chạy busy<<<grid, block>>>(x, n, iters) đo bằng event.
//   cudaEventCreate x2 -> cudaEventRecord(start) -> launch -> cudaEventRecord(stop)
//   -> cudaEventSynchronize(stop) -> cudaEventElapsedTime -> cudaEventDestroy x2
static float time_with_events(float* x, int n, int iters, unsigned grid, int block)
{
    //>>> placeholder: return 0.0f;
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    busy<<<grid, block>>>(x, n, iters);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return ms;
    //<<<
}

int main()
{
    device_report();
    const int n = 1 << 22, block = 256, iters = 2000;
    const unsigned grid = div_up(n, block);
    float* x = nullptr;
    CUDA_CHECK(cudaMalloc(&x, n * sizeof(float)));
    CUDA_CHECK(cudaMemset(x, 0, n * sizeof(float)));
    busy<<<grid, block>>>(x, n, iters);   // warmup
    CUDA_CHECK_KERNEL();

    // A — sai: không sync
    HostTimer t;
    busy<<<grid, block>>>(x, n, iters);
    double wrong_ms = t.ms();
    CUDA_CHECK_KERNEL();

    // A' — đúng nhưng thô: sync rồi mới dừng đồng hồ
    t.reset();
    busy<<<grid, block>>>(x, n, iters);
    CUDA_CHECK(cudaDeviceSynchronize());
    double sync_ms = t.ms();

    // B — event
    float ev_ms = time_with_events(x, n, iters, grid, block);

    std::printf("[A ] chrono quanh launch, KHONG sync : %8.3f ms   <- chi la thoi gian xep hang\n", wrong_ms);
    std::printf("[A'] chrono + cudaDeviceSynchronize   : %8.3f ms\n", sync_ms);
    std::printf("[B ] CUDA events                      : %8.3f ms   %s\n", ev_ms,
                ev_ms > 0.5 * sync_ms ? "OK" : "FAIL -> TODO(1a)?");

    // C — chi phí launch
    const int launches = 1000;
    t.reset();
    for (int i = 0; i < launches; ++i) empty_kernel<<<1, 32>>>();
    double enqueue_ms = t.ms();
    CUDA_CHECK(cudaDeviceSynchronize());
    double total_ms = t.ms();
    std::printf("\n[C ] %d kernel rong: xep hang %.2f us/launch, chay xong %.2f us/launch\n", launches,
                1000.0 * enqueue_ms / launches, 1000.0 * total_ms / launches);
    std::printf("\nCau hoi: neu mot buoc decode LLM goi ~300 kernel nho, rieng chi phi launch"
                " ton bao nhieu ms/token tren may ban?\n");

    CUDA_CHECK(cudaFree(x));
    return 0;
}
