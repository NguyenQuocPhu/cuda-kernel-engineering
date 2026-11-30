// Lab 2 · Separate compilation — hai file .cu, một hàm device dùng chung    (bài 2.7 §7)
//
// Đề bài đầy đủ (bối cảnh, dữ liệu vào, ví dụ, cách chấm): trang bài giảng,
//   bài 2.7, mục "10.2. Lab 2 — Separate compilation và LTO".
//
// Bạn viết:
//     TODO 2a  build đúng bằng separate compilation: -dc từng file -> link -> chạy (in OK)
//     TODO 2b  build lại với -dlto ở cả bước -dc và bước link, rồi so register/kernel
//              của hai bản bằng cuobjdump -res-usage.
//
// Chạy:
//   (trong thư mục lab2_sepcomp)  .\build.ps1      — hoặc chọn target lab2_sepcomp trong lab runner

#include <cstdio>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>
#include "act.cuh"

__global__ void apply_silu(const float* in, float* out, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = silu(in[i]);
}

int main()
{
    const int n = 1 << 20;
    std::vector<float> h(n), o(n);
    for (int i = 0; i < n; ++i) h[i] = -6.0f + 12.0f * i / n;
    float *a, *b;
    cudaMalloc(&a, n * sizeof(float));
    cudaMalloc(&b, n * sizeof(float));
    cudaMemcpy(a, h.data(), n * sizeof(float), cudaMemcpyHostToDevice);
    apply_silu<<<(n + 255) / 256, 256>>>(a, b, n);
    cudaError_t err = cudaDeviceSynchronize();
    cudaMemcpy(o.data(), b, n * sizeof(float), cudaMemcpyDeviceToHost);

    double e = 0;
    for (int i = 0; i < n; ++i) e = std::fmax(e, std::fabs(o[i] - h[i] / (1.0 + std::exp(-h[i]))));
    std::printf("%s  max|err| = %.2e  -> %s\n", cudaGetErrorString(err), e, (err == cudaSuccess && e < 1e-4) ? "OK" : "FAIL");
    cudaFree(a);
    cudaFree(b);
    return 0;
}
