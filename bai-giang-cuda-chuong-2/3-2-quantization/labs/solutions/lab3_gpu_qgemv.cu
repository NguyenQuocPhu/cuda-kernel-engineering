// Lab 3 · Quantized GEMV trên GPU — Q8, Q4 và lệnh __dp4a                    (bài 3.2 §6)
//
// Đề bài đầy đủ (bối cảnh, dữ liệu vào, ví dụ, cách chấm): trang bài giảng,
//   bài 3.2, mục "7.3. Lab 3 — GEMV quantized trên GPU với __dp4a".
//
// Bạn viết:
//     TODO 3a  q8_f32: Q8 x fp32, giải nén int8 -> float trong register. Cả warp cùng
//              đọc MỘT khối (32 lane = 32 phần tử), không chia mỗi lane một khối.
//     TODO 3b  q8_dp4a: Q8 x Q8; mỗi lane lo các khối b = lane, lane+32, ...;
//              __dp4a(a, b, c) = c + Σ (4 int8 của a) * (4 int8 của b)
//     TODO 3c  q4_dp4a: Q4 x Q8; tách nibble bằng phép bit trên int32 rồi __dp4a
//
// Chạy:
//   .\build.ps1 -Lab lab3 -Run

#include "common.cuh"
#include "quant.h"
#include <cmath>
#include <functional>
#include <random>

__device__ __forceinline__ float warp_sum(float v)
{
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

__global__ void k_f32(const float* __restrict__ W, const float* __restrict__ x, float* __restrict__ y, int N, int K)
{
    const int lane = threadIdx.x & 31, row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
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
}

// TODO(3a): Q8 x fp32. Ở đây KHÔNG chia "mỗi lane một khối" như 3b/3c: nếu vậy lane b
//   đọc x[b*32 + j], 32 lane cách nhau 128 byte -> mỗi lệnh đọc x không coalesced
//   (thử đi: chỉ còn ~10 GB/s). Thay vào đó cả warp cùng làm MỘT khối:
//   for b = 0; b < nb; ++b:   acc += w[b].d * w[b].qs[lane] * x[b*32 + lane]
//   -> lane liên tiếp đọc byte qs liên tiếp và float x liên tiếp. Cuối cùng warp_sum.
__global__ void k_q8_f32(const BlockQ8* __restrict__ W, const float* __restrict__ x, float* __restrict__ y, int N,
                         int K)
{
    const int lane = threadIdx.x & 31, row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    if (row >= N) return;
    const int nb = K / QK;
    const BlockQ8* w = W + size_t(row) * nb;
    float acc = 0.0f;
    //>>>
    for (int b = 0; b < nb; ++b) acc += w[b].d * float(w[b].qs[lane]) * x[b * QK + lane];
    //<<<
    acc = warp_sum(acc);
    if (lane == 0) y[row] = acc;
}

// TODO(3b): Q8 x Q8 bằng __dp4a(a, b, c) = c + Σ (int8 của a) * (int8 của b).
//   for b: qw = (const int*)w[b].qs; qx = (const int*)xq[b].qs
//          int s = 0; for i < 8: s = __dp4a(qw[i], qx[i], s);
//          acc += w[b].d * xq[b].d * (float)s;
__global__ void k_q8_dp4a(const BlockQ8* __restrict__ W, const BlockQ8* __restrict__ xq, float* __restrict__ y, int N,
                          int K)
{
    const int lane = threadIdx.x & 31, row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    if (row >= N) return;
    const int nb = K / QK;
    const BlockQ8* w = W + size_t(row) * nb;
    float acc = 0.0f;
    //>>>
    for (int b = lane; b < nb; b += 32) {
        const int* qw = reinterpret_cast<const int*>(w[b].qs);
        const int* qx = reinterpret_cast<const int*>(xq[b].qs);
        int s = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) s = __dp4a(qw[i], qx[i], s);
        acc += w[b].d * xq[b].d * float(s);
    }
    //<<<
    acc = warp_sum(acc);
    if (lane == 0) y[row] = acc;
}

// TODO(3c): Q4 x Q8. qs[16 byte] = 4 int. Với int v = qw4[i] (i = 0..3):
//   lo = v & 0x0F0F0F0F         -> 4 giá trị q[4i .. 4i+3]       (trong [0,15])
//   hi = (v >> 4) & 0x0F0F0F0F  -> 4 giá trị q[16+4i .. 16+4i+3]
//   trừ 8 cho từng byte: __vsub4(lo, 0x08080808)  (kết quả là int8 có dấu)
//   s = __dp4a(lo - 8, qx[i], s);  s = __dp4a(hi - 8, qx[i + 4], s);
__global__ void k_q4_dp4a(const BlockQ4* __restrict__ W, const BlockQ8* __restrict__ xq, float* __restrict__ y, int N,
                          int K)
{
    const int lane = threadIdx.x & 31, row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    if (row >= N) return;
    const int nb = K / QK;
    const BlockQ4* w = W + size_t(row) * nb;
    float acc = 0.0f;
    //>>>
    for (int b = lane; b < nb; b += 32) {
        const int* qw = reinterpret_cast<const int*>(w[b].qs);
        const int* qx = reinterpret_cast<const int*>(xq[b].qs);
        int s = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int v = qw[i];
            const int lo = __vsub4(v & 0x0F0F0F0F, 0x08080808);
            const int hi = __vsub4((v >> 4) & 0x0F0F0F0F, 0x08080808);
            s = __dp4a(lo, qx[i], s);
            s = __dp4a(hi, qx[i + 4], s);
        }
        acc += w[b].d * xq[b].d * float(s);
    }
    //<<<
    acc = warp_sum(acc);
    if (lane == 0) y[row] = acc;
}

int main()
{
    DeviceInfo dev = device_report();
    const int N = 8192, K = 4096, nb = K / QK;
    const size_t sw = size_t(N) * K;

    std::vector<float> W(sw), x(K);
    std::mt19937 rng(1);
    std::normal_distribution<float> g(0.0f, 0.02f);
    for (auto& v : W) v = g(rng);
    for (auto& v : x) v = g(rng) * 50.0f;

    std::vector<BlockQ8> W8(size_t(N) * nb), xq(nb);
    std::vector<BlockQ4> W4(size_t(N) * nb);
    for (int r = 0; r < N; ++r) {
        quantize_row_q8(&W[size_t(r) * K], &W8[size_t(r) * nb], K);
        quantize_row_q4(&W[size_t(r) * K], &W4[size_t(r) * nb], K);
    }
    quantize_row_q8(x.data(), xq.data(), K);

    std::vector<double> ref(N);
    for (int r = 0; r < N; ++r) {
        double a = 0;
        for (int k = 0; k < K; ++k) a += double(W[size_t(r) * K + k]) * x[k];
        ref[r] = a;
    }

    float *dW, *dx, *dy;
    BlockQ8 *dW8, *dxq;
    BlockQ4* dW4;
    CUDA_CHECK(cudaMalloc(&dW, sw * 4));
    CUDA_CHECK(cudaMalloc(&dx, K * 4));
    CUDA_CHECK(cudaMalloc(&dy, N * 4));
    CUDA_CHECK(cudaMalloc(&dW8, W8.size() * sizeof(BlockQ8)));
    CUDA_CHECK(cudaMalloc(&dW4, W4.size() * sizeof(BlockQ4)));
    CUDA_CHECK(cudaMalloc(&dxq, xq.size() * sizeof(BlockQ8)));
    CUDA_CHECK(cudaMemcpy(dW, W.data(), sw * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dx, x.data(), K * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dW8, W8.data(), W8.size() * sizeof(BlockQ8), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dW4, W4.data(), W4.size() * sizeof(BlockQ4), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dxq, xq.data(), xq.size() * sizeof(BlockQ8), cudaMemcpyHostToDevice));

    const unsigned grid = div_up(N, 8);
    struct V { const char* name; double mb; double tol; std::function<void()> run; };
    std::vector<V> vs = {
        {"f32",     sw * 4.0 / 1e6,                    1e-4, [&] { k_f32<<<grid, 256>>>(dW, dx, dy, N, K); }},
        {"q8_f32",  W8.size() * sizeof(BlockQ8) / 1e6, 0.02, [&] { k_q8_f32<<<grid, 256>>>(dW8, dx, dy, N, K); }},
        {"q8_dp4a", W8.size() * sizeof(BlockQ8) / 1e6, 0.03, [&] { k_q8_dp4a<<<grid, 256>>>(dW8, dxq, dy, N, K); }},
        {"q4_dp4a", W4.size() * sizeof(BlockQ4) / 1e6, 0.2,  [&] { k_q4_dp4a<<<grid, 256>>>(dW4, dxq, dy, N, K); }},
    };

    std::printf("GEMV %d x %d tren GPU\n\n%-9s %10s %9s %9s %12s %8s %10s %6s\n", N, K, "kernel", "weight MB", "ms",
                "x so f32", "GB/s (nen)", "% peak", "sai so", "check");
    std::vector<float> y(N);
    float t_f32 = 0;
    for (auto& v : vs) {
        CUDA_CHECK(cudaMemset(dy, 0, N * 4));
        v.run();
        CUDA_CHECK_KERNEL();
        CUDA_CHECK(cudaMemcpy(y.data(), dy, N * 4, cudaMemcpyDeviceToHost));
        double e = 0, s = 0;
        for (int i = 0; i < N; ++i) { e += (y[i] - ref[i]) * (y[i] - ref[i]); s += ref[i] * ref[i]; }
        const double err = std::sqrt(e / s);
        float ms = bench(v.run);
        if (t_f32 == 0) t_f32 = ms;
        const double bw = v.mb / 1e3 / (ms * 1e-3);
        std::printf("%-9s %10.1f %9.3f %8.2fx %12.1f %7.0f%% %9.2f%% %6s\n", v.name, v.mb, ms, t_f32 / ms, bw,
                    100 * bw / dev.peak_gbps, 100 * err, verdict(err < v.tol));
    }
    std::printf("\nCau hoi: kernel nao con memory-bound, kernel nao bat dau bi gioi han boi tinh toan (giai nen)?"
                "\nGoi y: so GB/s (nen) voi peak.\n");

    for (void* p : {(void*)dW, (void*)dx, (void*)dy, (void*)dW8, (void*)dW4, (void*)dxq}) CUDA_CHECK(cudaFree(p));
    return 0;
}
