// Lab 3 · Zero-copy (mapped memory) — khi nào khỏi cần cudaMemcpy?        (bài 2.6 §4)
//
// Đề bài đầy đủ (bối cảnh, dữ liệu vào, ví dụ, cách chấm): trang bài giảng,
//   bài 2.6, mục "12.3. Lab 3 — Zero-copy: khi nào khỏi cần cudaMemcpy?".
//
// Bạn viết:
//     TODO 3a  cấp phát host bằng cudaHostAlloc với cờ mapped, rồi lấy con trỏ phía device
//              (dev_view) trỏ tới cùng vùng nhớ đó.
//
// Chạy:
//   .\build.ps1 -Lab lab3 -Run

#include "common.cuh"

__global__ void reduce_sum(const float* __restrict__ x, size_t n, float* out)
{
    float s = 0.0f;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x)
        s += x[i];
    for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
    if ((threadIdx.x & 31) == 0) atomicAdd(out, s);
}

int main()
{
    DeviceInfo dev = device_report();
    const size_t n = size_t(16) << 20, bytes = n * sizeof(float);
    const unsigned grid = dev.sm_count * 8;

    // TODO(3a): cấp phát `host` bằng cudaHostAlloc(..., cudaHostAllocMapped),
    //   rồi lấy con trỏ device tương ứng bằng cudaHostGetDevicePointer(&dev_view, host, 0).
    float* host = nullptr;
    float* dev_view = nullptr;
    //>>>
    CUDA_CHECK(cudaHostAlloc(&host, bytes, cudaHostAllocMapped));
    CUDA_CHECK(cudaHostGetDevicePointer(&dev_view, host, 0));
    //<<<
    if (!host || !dev_view) { std::printf("FAIL: chua cap phat mapped memory -> TODO(3a)\n"); return 1; }
    for (size_t i = 0; i < n; ++i) host[i] = 1.0f;

    float *d = nullptr, *out = nullptr;
    CUDA_CHECK(cudaMalloc(&d, bytes));
    CUDA_CHECK(cudaMalloc(&out, sizeof(float)));

    std::printf("%-30s %10s %10s %10s\n", "cach", "doc 1 lan", "doc 10 lan", "tong");
    for (int pass = 0; pass < 2; ++pass) {
        const bool zero_copy = pass == 1;
        float times[2];
        float result = 0;
        int k = 0;
        for (int reads : {1, 10}) {
            times[k++] = bench([&] {
                const float* src = dev_view;
                if (!zero_copy) {
                    CUDA_CHECK(cudaMemcpyAsync(d, host, bytes, cudaMemcpyHostToDevice));
                    src = d;
                }
                for (int r = 0; r < reads; ++r) {
                    cudaMemsetAsync(out, 0, sizeof(float));
                    reduce_sum<<<grid, 256>>>(src, n, out);
                }
            }, 1, 5);
        }
        CUDA_CHECK(cudaMemcpy(&result, out, sizeof(float), cudaMemcpyDeviceToHost));
        std::printf("%-30s %8.2fms %8.2fms %10.0f %s\n", zero_copy ? "B. zero-copy (mapped)" : "A. memcpy + VRAM",
                    times[0], times[1], result, verdict(result == float(n)));
    }

    std::printf("\nCau hoi: tren laptop co iGPU dung chung RAM, ket qua se khac the nao?\n");
    CUDA_CHECK(cudaFreeHost(host));
    CUDA_CHECK(cudaFree(d));
    CUDA_CHECK(cudaFree(out));
    return 0;
}
