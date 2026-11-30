// Lab 3 · Săn bug — ba lỗi kinh điển của người mới viết CUDA          (bài 2.1 §9)
//
// Đề bài đầy đủ (bối cảnh, dữ liệu vào, ví dụ, cách chấm): trang bài giảng,
//   bài 2.1, mục "Lab 3 — Săn bug".
//
// Chạy:
//   .\build.ps1 -Lab lab3 -Run
//   & "$env:CUDA_PATH\compute-sanitizer\compute-sanitizer.exe" bin\exercises\lab3_debug.exe

#include "common.cuh"

__global__ void scale(float* x, int n, float a)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    //>>>
    if (i < n) x[i] *= a;
    //---
    //? x[i] *= a;   // BUG 1
    //<<<
}

int main()
{
    device_report();
    const int n = 1000;   // không chia hết cho block
    std::vector<float> h(n, 1.0f);

    float* d = nullptr;
    // ---- Phần A: cấp phát và copy --------------------------------------
    //>>>
    CUDA_CHECK(cudaMalloc(&d, n * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d, h.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    //---
    //? cudaMalloc(&d, n * sizeof(float));
    //? cudaMemcpy(d, h.data(), n, cudaMemcpyHostToDevice);   // BUG 2
    //<<<

    // ---- Phần B: launch ------------------------------------------------
    //>>>
    const int threads = 256;
    scale<<<(n + threads - 1) / threads, threads>>>(d, n, 3.0f);
    CUDA_CHECK_KERNEL();
    //---
    //? const int threads = 2048;                                // BUG 3
    //? scale<<<(n + threads - 1) / threads, threads>>>(d, n, 3.0f);
    //<<<

    CUDA_CHECK(cudaMemcpy(h.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d));

    int wrong = 0;
    for (int i = 0; i < n; ++i) wrong += (h[i] != 3.0f);
    std::printf("phan tu sai: %d / %d  -> %s\n", wrong, n, verdict(wrong == 0));
    if (wrong) std::printf("h[0] = %.3f, h[%d] = %.3f (mong doi 3.000)\n", h[0], n - 1, h[n - 1]);
    return wrong ? 1 : 0;
}
