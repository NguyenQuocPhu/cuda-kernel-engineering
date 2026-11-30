// Lab 5 · Occupancy — tính bằng tay, kiểm bằng API, đo bằng đồng hồ      (bài 2.3 §10.3)
//
// Đề bài đầy đủ (bối cảnh, dữ liệu vào, ví dụ, cách chấm): trang bài giảng,
//   bài 2.3, mục "11.7. Lab 5 — Occupancy: tính tay, kiểm bằng API, đo bằng đồng hồ (§10)".
//
// Bạn viết:
//     TODO 5a  theoretical_occupancy(block, smem, max_threads_per_sm): hỏi API
//              cudaOccupancyMaxActiveBlocksPerMultiprocessor xem mỗi SM chứa được bao
//              nhiêu block, rồi đổi ra tỉ lệ 0..1.
//
// Chạy:
//   .\build.ps1 -Lab lab5 -Run
//   Xem register/kernel: nvcc --resource-usage -arch=native lab5_occupancy.cu

#include "common.cuh"

// Copy có "chạm" shared memory động để compiler không bỏ vùng nhớ đó.
__global__ void scale_copy(const float* __restrict__ in, float* __restrict__ out, size_t n)
{
    extern __shared__ float pad[];
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (threadIdx.x == 0 && n == 0) pad[0] = 0.0f;   // không bao giờ chạy, chỉ để giữ biến
    if (i < n) out[i] = in[i] * 2.0f;
}

// TODO(5a): trả về occupancy lý thuyết (0..1) của scale_copy với block size
//   và dynamic shared memory cho trước.
//   1. cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, scale_copy, block, smem)
//   2. occupancy = blocks * block / max_threads_per_sm
static double theoretical_occupancy(int block, size_t smem, int max_threads_per_sm)
{
    //>>> placeholder: return 0.0;
    int blocks = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, scale_copy, block, smem));
    return double(blocks) * block / max_threads_per_sm;
    //<<<
}

int main()
{
    DeviceInfo d = device_report();

    const size_t n     = size_t(1) << 25;
    const size_t bytes = n * sizeof(float);
    float *in = nullptr, *out = nullptr;
    CUDA_CHECK(cudaMalloc(&in, bytes));
    CUDA_CHECK(cudaMalloc(&out, bytes));
    CUDA_CHECK(cudaMemset(in, 0, bytes));

    if (theoretical_occupancy(256, 0, d.max_threads_per_sm) <= 0.0)
        std::printf("FAIL: occupancy = 0 -> TODO(5a) chua lam?\n\n");

    std::printf("[A] Block size sweep (smem = 0)\n");
    std::printf("%8s %12s %10s %10s %8s\n", "block", "occupancy", "time(ms)", "GB/s", "% peak");
    for (int block : {32, 64, 128, 256, 512, 1024}) {
        double occ = theoretical_occupancy(block, 0, d.max_threads_per_sm);
        unsigned grid = div_up(n, block);
        float ms = bench([&] { scale_copy<<<grid, block, 0>>>(in, out, n); });
        double bw = gbps(2.0 * bytes, ms);
        std::printf("%8d %11.0f%% %10.3f %10.1f %7.0f%%\n", block, 100 * occ, ms, bw, 100 * bw / d.peak_gbps);
    }

    std::printf("\n[B] Shared memory sweep (block = 256)\n");
    std::printf("%10s %12s %10s %10s %8s\n", "smem/blk", "occupancy", "time(ms)", "GB/s", "% peak");
    const int block = 256;
    const unsigned grid = div_up(n, block);
    for (int kb : {0, 4, 8, 16, 24, 32, 48}) {
        size_t smem = size_t(kb) * 1024;
        double occ = theoretical_occupancy(block, smem, d.max_threads_per_sm);
        float ms = bench([&] { scale_copy<<<grid, block, smem>>>(in, out, n); });
        double bw = gbps(2.0 * bytes, ms);
        std::printf("%8d KB %11.0f%% %10.3f %10.1f %7.0f%%\n", kb, 100 * occ, ms, bw, 100 * bw / d.peak_gbps);
    }

    std::printf("\nCau hoi: occupancy giam bao nhieu thi GB/s moi bat dau tut?"
                " Dieu do noi gi ve 'occupancy 100%% la bat buoc'?\n");

    CUDA_CHECK(cudaFree(in));
    CUDA_CHECK(cudaFree(out));
    return 0;
}
