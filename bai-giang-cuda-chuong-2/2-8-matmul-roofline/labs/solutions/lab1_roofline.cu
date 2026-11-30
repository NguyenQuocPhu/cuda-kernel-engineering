// Lab 1 · Vẽ roofline cho GPU của bạn                                    (bài 2.8 §2)
//
// Đề bài đầy đủ (bối cảnh, dữ liệu vào, ví dụ, cách chấm): trang bài giảng,
//   bài 2.8, mục "11.1. Lab 1 — Vẽ roofline cho GPU của bạn".
//
// Bạn viết:
//     TODO 1a  arithmetic_intensity(k): AI = FLOP / byte của mỗi phần tử
//     TODO 1b  roofline_ceiling(ai, peak_gflops, peak_gbps): trần theo roofline (GFLOP/s)
//
// Chạy:
//   .\build.ps1 -Lab lab1 -Run

#include "common.cuh"

constexpr int FMA_ITERS = 4096;

// 8 chuỗi FMA độc lập mỗi thread để pipeline luôn đầy (ILP).
__global__ void fma_peak(float* out, float seed)
{
    float a0 = seed + threadIdx.x, a1 = a0 + 1, a2 = a0 + 2, a3 = a0 + 3;
    float a4 = a0 + 4, a5 = a0 + 5, a6 = a0 + 6, a7 = a0 + 7;
    const float b = 0.9999f, c = 0.0001f;
#pragma unroll 64
    for (int k = 0; k < FMA_ITERS; ++k) {
        a0 = fmaf(a0, b, c); a1 = fmaf(a1, b, c); a2 = fmaf(a2, b, c); a3 = fmaf(a3, b, c);
        a4 = fmaf(a4, b, c); a5 = fmaf(a5, b, c); a6 = fmaf(a6, b, c); a7 = fmaf(a7, b, c);
    }
    float s = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
    if (s == 12345.678f) out[0] = s;   // gần như không bao giờ đúng; giữ cho compiler không xóa vòng lặp
}

__global__ void copy_kernel(const float4* __restrict__ in, float4* __restrict__ out, size_t n4)
{
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n4) out[i] = in[i];
}

__global__ void saxpy(float a, const float* __restrict__ x, float* __restrict__ y, size_t n)
{
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a * x[i] + y[i];
}

// Mỗi phần tử: 64 FMA trên giá trị đọc vào -> AI cao hơn hẳn saxpy.
__global__ void poly64(const float* __restrict__ x, float* __restrict__ y, size_t n)
{
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i], acc = 0.0f;
#pragma unroll
    for (int k = 0; k < 64; ++k) acc = fmaf(acc, v, 1.0f / (k + 1));
    y[i] = acc;
}

struct KernelAI {
    const char* name;
    double flops_per_elem;
    double bytes_per_elem;
};

// TODO(1a): trả về AI = flops / bytes.
static double arithmetic_intensity(const KernelAI& k)
{
    //>>> placeholder: return 0.0;
    return k.flops_per_elem / k.bytes_per_elem;
    //<<<
}

// TODO(1b): trần hiệu năng theo roofline (GFLOP/s) = min(peak_gflops, AI * peak_gbps).
static double roofline_ceiling(double ai, double peak_gflops, double peak_gbps)
{
    //>>> placeholder: return 0.0;
    return std::min(peak_gflops, ai * peak_gbps);
    //<<<
}

int main()
{
    DeviceInfo d = device_report();

    // ---- Bước 1: peak FLOP/s ------------------------------------------
    float* sink;
    CUDA_CHECK(cudaMalloc(&sink, sizeof(float)));
    const int fgrid = d.sm_count * 32, fblock = 256;
    float t_fma = bench([&] { fma_peak<<<fgrid, fblock>>>(sink, 1.0f); });
    double flops = 2.0 * 8 * FMA_ITERS * double(fgrid) * fblock;   // FMA = 2 FLOP
    double peak_gflops = gflops(flops, t_fma);

    // ---- Bước 2: peak bandwidth ----------------------------------------
    const size_t n = size_t(1) << 26, bytes = n * sizeof(float);
    float *x, *y;
    CUDA_CHECK(cudaMalloc(&x, bytes));
    CUDA_CHECK(cudaMalloc(&y, bytes));
    CUDA_CHECK(cudaMemset(x, 0, bytes));
    CUDA_CHECK(cudaMemset(y, 0, bytes));
    float t_copy = bench([&] { copy_kernel<<<div_up(n / 4, 256), 256>>>((float4*)x, (float4*)y, n / 4); });
    double peak_gbps = gbps(2.0 * bytes, t_copy);

    std::printf("Peak FP32 do duoc : %8.0f GFLOP/s\n", peak_gflops);
    std::printf("Peak BW do duoc   : %8.1f GB/s   (ly thuyet %.0f)\n", peak_gbps, d.peak_gbps);
    std::printf("Ridge point       : %8.1f FLOP/byte\n\n", peak_gflops / peak_gbps);

    // ---- Bước 3: đặt vài kernel lên roofline ----------------------------
    float t_saxpy = bench([&] { saxpy<<<div_up(n, 256), 256>>>(2.0f, x, y, n); });
    float t_poly  = bench([&] { poly64<<<div_up(n, 256), 256>>>(x, y, n); });

    KernelAI ks[] = {
        {"vecAdd  c=a+b", 1, 12},
        {"saxpy   y=a*x+y", 2, 12},
        {"poly64  (64 FMA)", 128, 8},
        {"GEMV 4096x4096 (moi phan tu W)", 2, 4},
        {"GEMM 2048^3 (ly tuong, doc 1 lan)", 2.0 * 2048, 3.0 * 4},   // 2N^3 / (3N^2 * 4B) per "element" of C
    };
    double measured[] = {-1, gflops(2.0 * n, t_saxpy), gflops(128.0 * n, t_poly), -1, -1};

    std::printf("%-36s %10s %12s %12s %8s\n", "kernel", "AI", "tran GF/s", "do GF/s", "bound");
    bool ok = true;
    for (int i = 0; i < 5; ++i) {
        double ai = arithmetic_intensity(ks[i]);
        double ceil = roofline_ceiling(ai, peak_gflops, peak_gbps);
        ok = ok && ai > 0 && ceil > 0;
        const char* bound = ai < peak_gflops / peak_gbps ? "memory" : "compute";
        if (measured[i] > 0)
            std::printf("%-36s %10.2f %12.0f %12.0f %8s\n", ks[i].name, ai, ceil, measured[i], bound);
        else
            std::printf("%-36s %10.2f %12.0f %12s %8s\n", ks[i].name, ai, ceil, "-", bound);
    }
    if (!ok) std::printf("\nFAIL: AI hoac tran = 0 -> TODO(1a)/(1b)\n");

    std::printf("\nCau hoi: (1) GEMV va GEMM, cai nao gioi han boi bang thong? (2) Mot LLM 1B tham so"
                " fp16 (2 GB) luc decode doc het weight moi token -> toi da bao nhieu token/s tren may nay?\n");
    CUDA_CHECK(cudaFree(sink));
    CUDA_CHECK(cudaFree(x));
    CUDA_CHECK(cudaFree(y));
    return 0;
}
