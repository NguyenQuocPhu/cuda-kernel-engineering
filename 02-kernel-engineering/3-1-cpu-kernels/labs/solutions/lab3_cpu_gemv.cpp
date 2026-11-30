// Lab 3 · GEMV trên CPU — tốc độ decode LLM trên laptop của bạn            (bài 3.1 §6)
//
// Đề bài đầy đủ (bối cảnh, dữ liệu vào, ví dụ, cách chấm): trang bài giảng,
//   bài 3.1, mục "7.3. Lab 3 — GEMV CPU và ước lượng decode".
//
// Bạn viết:
//     TODO 3a  v1: tích vô hướng w . x bằng AVX2, 8 float/lệnh, 4 accumulator, 1 thread
//     TODO 3b  v2: như v1 nhưng song song vòng hàng r bằng OpenMP
//
// Chạy:
//   .\build.ps1 -Lab lab3 -Run

#include "cpu_common.h"
#include <cmath>
#include <immintrin.h>
#include <random>

static void v0_scalar(const float* W, const float* x, float* y, int N, int K)
{
    for (int r = 0; r < N; ++r) {
        const float* w = W + size_t(r) * K;
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) acc += w[k] * x[k];
        y[r] = acc;
    }
}

// Cộng 8 phần tử của một thanh ghi ymm (horizontal sum) — tương đương warp_sum trên GPU.
static inline float hsum256(__m256 v)
{
    __m128 lo = _mm256_castps256_ps128(v), hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(lo);
    __m128 s = _mm_add_ps(lo, sh);
    sh = _mm_movehl_ps(sh, s);
    s = _mm_add_ss(s, sh);
    return _mm_cvtss_f32(s);
}

// TODO(3a): tích vô hướng w . x độ dài K (K chia hết cho 32) bằng AVX2.
//   4 accumulator a0..a3 (để che độ trễ FMA), mỗi vòng xử lý 32 float:
//     a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + k),      _mm256_loadu_ps(x + k),      a0); ... (k+8, k+16, k+24)
//   rồi trả về hsum256(a0 + a1 + a2 + a3).
static inline float dot_avx2(const float* w, const float* x, int K)
{
    //>>> placeholder: return 0.0f;
    __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
    for (int k = 0; k < K; k += 32) {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + k), _mm256_loadu_ps(x + k), a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w + k + 8), _mm256_loadu_ps(x + k + 8), a1);
        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(w + k + 16), _mm256_loadu_ps(x + k + 16), a2);
        a3 = _mm256_fmadd_ps(_mm256_loadu_ps(w + k + 24), _mm256_loadu_ps(x + k + 24), a3);
    }
    return hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
    //<<<
}

static void v1_avx2(const float* W, const float* x, float* y, int N, int K)
{
    for (int r = 0; r < N; ++r) y[r] = dot_avx2(W + size_t(r) * K, x, K);
}

// TODO(3b): như v1 nhưng song song hóa vòng r bằng OpenMP.
static void v2_omp(const float* W, const float* x, float* y, int N, int K)
{
    //>>>
#pragma omp parallel for schedule(static)
    for (int r = 0; r < N; ++r) y[r] = dot_avx2(W + size_t(r) * K, x, K);
    //<<<
}

int main()
{
    cpu_report();
    const int N = 8192, K = 4096;   // 128 MB weight: lớn hơn L3 nhiều lần
    const size_t sw = size_t(N) * K;
    aligned_vec<float> W(sw), x(K), y(N);
    std::vector<double> ref(N);
    std::mt19937 rng(0);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    for (size_t i = 0; i < sw; ++i) W[i] = u(rng);
    for (int k = 0; k < K; ++k) x[k] = u(rng);
    for (int r = 0; r < N; ++r) {
        double a = 0;
        for (int k = 0; k < K; ++k) a += double(W[size_t(r) * K + k]) * x[k];
        ref[r] = a;
    }

    struct V { const char* name; void (*fn)(const float*, const float*, float*, int, int); };
    V vs[] = {{"v0_scalar", v0_scalar}, {"v1_avx2", v1_avx2}, {"v2_avx2_omp", v2_omp}};
    const double bytes = double(sw) * 4;

    std::printf("GEMV W %d x %d (%.0f MB)\n%-12s %9s %9s %12s %6s\n", N, K, bytes / 1e6, "ham", "ms", "GB/s", "max|err|", "check");
    double best_gbps = 0;
    for (const V& v : vs) {
        std::fill(y.data(), y.data() + N, 0.0f);
        double ms = bench_cpu([&] { v.fn(W.data(), x.data(), y.data(), N, K); }, 1, 7);
        double err = 0;
        for (int r = 0; r < N; ++r) err = std::max(err, std::fabs(y[r] - ref[r]));
        double bw = gbps(bytes, ms);
        best_gbps = std::max(best_gbps, err < 1e-2 ? bw : 0.0);
        std::printf("%-12s %9.2f %9.1f %12.2e %6s\n", v.name, ms, bw, err, verdict(err < 1e-2));
    }

    std::printf("\nUoc luong decode tren CPU nay (bang thong %.1f GB/s):\n", best_gbps);
    const struct { const char* name; double gb; } models[] = {
        {"0.5B fp32 (2 GB)", 2.0}, {"0.5B fp16 (1 GB)", 1.0}, {"1.5B Q8 (~1.6 GB)", 1.6}, {"1.5B Q4 (~0.9 GB)", 0.9},
        {"7B Q4 (~3.9 GB)", 3.9}};
    for (auto& m : models) std::printf("  %-20s ~%5.1f token/s\n", m.name, best_gbps / m.gb);
    std::printf("\nCau hoi: vi sao giam so bit cua weight la cach DUY NHAT de decode nhanh hon o day? (bai 3.2)\n");
    return 0;
}
