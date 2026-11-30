// Lab 0 · Biết máy mình trước khi tối ưu                               (bài 2.3 §10)
//
// Đề bài đầy đủ (bối cảnh, dữ liệu vào, ví dụ, cách chấm): trang bài giảng,
//   bài 2.3, mục "11.2. Lab 0 — Biết máy mình (§10)".
//
// Chạy:
//   .\build.ps1 -Lab lab0 -Run

#include "common.cuh"

int main()
{
    DeviceInfo d = device_report();

    std::printf("Max threads / SM : %d  (= %d warp)\n", d.max_threads_per_sm, d.max_threads_per_sm / 32);
    std::printf("Max blocks  / SM : %d\n", d.max_blocks_per_sm);
    std::printf("Shared mem  / SM : %d KB\n", d.smem_per_sm / 1024);
    std::printf("Registers   / SM : %d\n", d.regs_per_sm);
    std::printf("--------------------------------------------------------------\n");

    const size_t n     = size_t(1) << 26;   // 64M float = 256 MB mỗi buffer
    const size_t bytes = n * sizeof(float);
    float *a = nullptr, *b = nullptr;
    CUDA_CHECK(cudaMalloc(&a, bytes));
    CUDA_CHECK(cudaMalloc(&b, bytes));
    CUDA_CHECK(cudaMemset(a, 0, bytes));

    float ms = bench([&] { CUDA_CHECK(cudaMemcpyAsync(b, a, bytes, cudaMemcpyDeviceToDevice)); });
    // memcpy đọc 1 lần + ghi 1 lần -> 2 * bytes đi qua DRAM
    double bw = gbps(2.0 * bytes, ms);
    std::printf("cudaMemcpy D2D   : %.3f ms  ->  %.1f GB/s  (%.0f%% of theoretical)\n",
                ms, bw, 100.0 * bw / d.peak_gbps);
    std::printf("\nGhi lai 2 so nay: peak ly thuyet va peak memcpy. Moi lab sau so voi chung.\n");

    CUDA_CHECK(cudaFree(a));
    CUDA_CHECK(cudaFree(b));
    return 0;
}
