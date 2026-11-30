// Lab 6 · Atomics và tranh chấp — histogram 256 bin                     (bài 2.3 §8)
//
// Đề bài đầy đủ (bối cảnh, dữ liệu vào, ví dụ, cách chấm): trang bài giảng,
//   bài 2.3, mục "11.8. Lab 6 — Atomics và tranh chấp: histogram (§8)".
//
// Bạn viết:
//     TODO 6a  hist_shared: histogram riêng trong shared memory cho mỗi block, dùng
//              grid-stride loop, cuối cùng cộng các bin khác 0 vào global.
//
// Chạy:
//   .\build.ps1 -Lab lab6 -Run

#include "common.cuh"
#include <random>

constexpr int BINS  = 256;
constexpr int BLOCK = 256;

// Cho sẵn: mỗi byte một atomicAdd vào global.
__global__ void hist_global(const unsigned char* __restrict__ data, size_t n, unsigned int* hist)
{
    size_t step = size_t(gridDim.x) * blockDim.x;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += step)
        atomicAdd(&hist[data[i]], 1u);
}

// TODO(6a): privatized histogram.
//   1. __shared__ unsigned int local[BINS]; các thread cùng xóa về 0
//   2. __syncthreads()
//   3. grid-stride loop: atomicAdd(&local[data[i]], 1u)   (atomic trên shared, rẻ hơn nhiều)
//   4. __syncthreads()
//   5. mỗi thread cộng một bin của local vào hist global (chỉ khi local[bin] != 0)
__global__ void hist_shared(const unsigned char* __restrict__ data, size_t n, unsigned int* hist)
{
    //>>>
    __shared__ unsigned int local[BINS];
    for (int b = threadIdx.x; b < BINS; b += blockDim.x) local[b] = 0;
    __syncthreads();

    size_t step = size_t(gridDim.x) * blockDim.x;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += step)
        atomicAdd(&local[data[i]], 1u);
    __syncthreads();

    for (int b = threadIdx.x; b < BINS; b += blockDim.x)
        if (local[b]) atomicAdd(&hist[b], local[b]);
    //<<<
}

int main()
{
    DeviceInfo d = device_report();

    const size_t n = size_t(1) << 26;   // 64 MB
    std::vector<unsigned char> uniform(n), skewed(n, 7);
    std::mt19937 rng(42);
    for (size_t i = 0; i < n; ++i) uniform[i] = (unsigned char)(rng() & 0xFF);

    unsigned char* data = nullptr;
    unsigned int*  hist = nullptr;
    CUDA_CHECK(cudaMalloc(&data, n));
    CUDA_CHECK(cudaMalloc(&hist, BINS * sizeof(unsigned int)));

    const unsigned grid = d.sm_count * (d.max_threads_per_sm / BLOCK) * 4;

    struct Variant {
        const char* name;
        void (*kernel)(const unsigned char*, size_t, unsigned int*);
    };
    Variant variants[] = {{"hist_global", hist_global}, {"hist_shared", hist_shared}};

    std::printf("%-9s %-12s %10s %10s %6s\n", "data", "kernel", "time(ms)", "GB/s", "check");
    for (int which = 0; which < 2; ++which) {
        const auto& src = which == 0 ? uniform : skewed;
        const char* label = which == 0 ? "uniform" : "skewed";
        CUDA_CHECK(cudaMemcpy(data, src.data(), n, cudaMemcpyHostToDevice));

        std::vector<unsigned int> expect(BINS, 0);
        for (unsigned char v : src) expect[v]++;

        for (const Variant& v : variants) {
            CUDA_CHECK(cudaMemset(hist, 0, BINS * sizeof(unsigned int)));
            v.kernel<<<grid, BLOCK>>>(data, n, hist);
            CUDA_CHECK_KERNEL();
            std::vector<unsigned int> got(BINS);
            CUDA_CHECK(cudaMemcpy(got.data(), hist, BINS * sizeof(unsigned int), cudaMemcpyDeviceToHost));
            bool ok = (got == expect);

            float ms = bench([&] {
                cudaMemsetAsync(hist, 0, BINS * sizeof(unsigned int));
                v.kernel<<<grid, BLOCK>>>(data, n, hist);
            });
            std::printf("%-9s %-12s %10.3f %10.1f %6s\n", label, v.name, ms, gbps(double(n), ms), verdict(ok));
        }
    }

    std::printf("\nCau hoi: voi skewed, hist_shared van cham hon uniform. Vi sao?"
                " Lam sao giam tiep (goi y: moi warp mot ban sao histogram)?\n");

    CUDA_CHECK(cudaFree(data));
    CUDA_CHECK(cudaFree(hist));
    return 0;
}
