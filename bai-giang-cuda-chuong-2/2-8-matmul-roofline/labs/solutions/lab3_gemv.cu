// Lab 3 · GEMV — phép toán chiếm gần hết thời gian khi LLM sinh token       (bài 2.8 §7)
//
// Đề bài đầy đủ (bối cảnh, dữ liệu vào, ví dụ, cách chấm): trang bài giảng,
//   bài 2.8, mục "11.3. Lab 3 — GEMV cho decode".
//
// Bạn viết:
//     TODO 3a  g2 warp per row: một warp một hàng (block 256 = 8 hàng); 32 lane đọc 32 phần
//              tử liên tiếp của hàng, cuối cùng gộp bằng warp shuffle
//     TODO 3b  g3: như g2 nhưng mỗi lane đọc float4 (16 byte/lần)
//
// nvcc-flags: -lcublas
// Chạy:
//   .\build.ps1 -Lab lab3 -Run

#include "common.cuh"
#include <cublas_v2.h>
#include <cmath>
#include <functional>
#include <random>

__global__ void g1_thread_per_row(const float* __restrict__ W, const float* __restrict__ x, float* __restrict__ y,
                                  int N, int K)
{
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= N) return;
    const float* w = W + size_t(r) * K;
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) acc += w[k] * x[k];
    y[r] = acc;
}

__device__ __forceinline__ float warp_sum(float v)
{
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

// TODO(3a): một WARP một hàng. Block 256 thread = 8 warp = 8 hàng.
//   row = blockIdx.x * 8 + warp_id; lane = threadIdx.x % 32
//   for (k = lane; k < K; k += 32) acc += w[k] * x[k];
//   acc = warp_sum(acc); lane 0 ghi y[row].
__global__ void g2_warp_per_row(const float* __restrict__ W, const float* __restrict__ x, float* __restrict__ y,
                                int N, int K)
{
    //>>>
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    if (row >= N) return;
    const float* w = W + size_t(row) * K;
    float acc = 0.0f;
    for (int k = lane; k < K; k += 32) acc += w[k] * x[k];
    acc = warp_sum(acc);
    if (lane == 0) y[row] = acc;
    //<<<
}

// TODO(3b): như g2 nhưng đọc float4 (K chia hết cho 4, con trỏ căn 16 byte).
//   const float4* w4 = reinterpret_cast<const float4*>(W + row*K); tương tự x4
//   for (k = lane; k < K/4; k += 32) { float4 a = w4[k], b = x4[k]; acc += a.x*b.x + ...; }
__global__ void g3_warp_float4(const float* __restrict__ W, const float* __restrict__ x, float* __restrict__ y,
                               int N, int K)
{
    //>>>
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    if (row >= N) return;
    const float4* w4 = reinterpret_cast<const float4*>(W + size_t(row) * K);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float acc = 0.0f;
    for (int k = lane; k < K / 4; k += 32) {
        float4 a = w4[k], b = x4[k];
        acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    acc = warp_sum(acc);
    if (lane == 0) y[row] = acc;
    //<<<
}

int main()
{
    DeviceInfo d = device_report();
    const int N = 8192, K = 4096;                       // 128 MB weight
    const size_t sw = size_t(N) * K;
    std::vector<float> hW(sw), hx(K), ref(N), got(N);
    std::mt19937 rng(0);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    for (auto& v : hW) v = u(rng);
    for (auto& v : hx) v = u(rng);

    float *W, *x, *y;
    CUDA_CHECK(cudaMalloc(&W, sw * 4));
    CUDA_CHECK(cudaMalloc(&x, K * 4));
    CUDA_CHECK(cudaMalloc(&y, N * 4));
    CUDA_CHECK(cudaMemcpy(W, hW.data(), sw * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(x, hx.data(), K * 4, cudaMemcpyHostToDevice));

    cublasHandle_t h;
    cublasCreate(&h);
    const float one = 1.0f, zero = 0.0f;
    // Row-major W [N x K] = column-major W^T [K x N] -> y = (W^T)^T x: dùng OP_T
    auto run_cublas = [&] { cublasSgemv(h, CUBLAS_OP_T, K, N, &one, W, K, x, 1, &zero, y, 1); };
    run_cublas();
    CUDA_CHECK_KERNEL();
    CUDA_CHECK(cudaMemcpy(ref.data(), y, N * 4, cudaMemcpyDeviceToHost));
    float t_cublas = bench(run_cublas);

    const double bytes = sw * 4.0 + K * 4.0 + N * 4.0;
    struct V { const char* name; std::function<void()> launch; };
    std::vector<V> vs = {
        {"g1_thread_row", [&] { g1_thread_per_row<<<div_up(N, 256), 256>>>(W, x, y, N, K); }},
        {"g2_warp_row",   [&] { g2_warp_per_row<<<div_up(N, 8), 256>>>(W, x, y, N, K); }},
        {"g3_warp_f4",    [&] { g3_warp_float4<<<div_up(N, 8), 256>>>(W, x, y, N, K); }},
        {"cuBLAS",        run_cublas},
    };

    std::printf("GEMV y = W x, W %d x %d (%.0f MB)\n\n%-14s %9s %9s %8s %12s %6s\n", N, K, sw * 4 / 1e6, "kernel", "ms",
                "GB/s", "% peak", "max|err|", "check");
    for (auto& v : vs) {
        CUDA_CHECK(cudaMemset(y, 0, N * 4));
        v.launch();
        CUDA_CHECK_KERNEL();
        CUDA_CHECK(cudaMemcpy(got.data(), y, N * 4, cudaMemcpyDeviceToHost));
        double err = 0;
        for (int i = 0; i < N; ++i) err = std::max(err, double(std::fabs(got[i] - ref[i])));
        float ms = bench(v.launch);
        double bw = gbps(bytes, ms);
        std::printf("%-14s %9.3f %9.1f %7.0f%% %12.2e %6s\n", v.name, ms, bw, 100 * bw / d.peak_gbps, err,
                    verdict(err < 1e-3));
    }
    std::printf("\nUoc luong decode: model 1 GB weight fp32 -> toi da ~%.0f token/s o %.0f GB/s.\n",
                d.peak_gbps * 0.85 / 1.0, d.peak_gbps * 0.85);
    std::printf("Cau hoi: neu weight luu int8 (1/4 so byte) thi token/s thay doi the nao? (bai 3.2)\n");
    cublasDestroy(h);
    CUDA_CHECK(cudaFree(W));
    CUDA_CHECK(cudaFree(x));
    CUDA_CHECK(cudaFree(y));
    return 0;
}
