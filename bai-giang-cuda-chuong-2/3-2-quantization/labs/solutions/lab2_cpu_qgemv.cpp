// Lab 2 · Vì sao model quantize chạy CHẬM trên CPU, và cách làm nó NHANH    (bài 3.2 §4–§5)
//
// Đề bài đầy đủ (bối cảnh, dữ liệu vào, ví dụ, cách chấm): trang bài giảng,
//   bài 3.2, mục "7.2. Lab 2 — GEMV quantized trên CPU: cái bẫy và lối ra".
//
// Bạn viết:
//     TODO 2a   q8_f32: tích vô hướng hàng Q8 với x fp32, giải nén NGAY TRONG THANH GHI
//     TODO 2b   q8_q8: quantize x một lần sang Q8, tích vô hướng số nguyên
//               (_mm256_maddubs_epi16), nhân scale của hai khối
//     TODO 2c   q4_q8: tách 16 byte Q4 thành 32 int8 trong thanh ghi, rồi làm như q8_q8
//
// Chạy:
//   .\build.ps1 -Lab lab2 -Run

#include "cpu_common.h"
#include "quant.h"
#include <cmath>
#include <functional>
#include <immintrin.h>
#include <random>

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

// ---------------------------------------------------------------- f32 (cho sẵn)
static inline float dot_f32(const float* w, const float* x, int K)
{
    __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
    for (int k = 0; k < K; k += 32) {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + k), _mm256_loadu_ps(x + k), a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w + k + 8), _mm256_loadu_ps(x + k + 8), a1);
        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(w + k + 16), _mm256_loadu_ps(x + k + 16), a2);
        a3 = _mm256_fmadd_ps(_mm256_loadu_ps(w + k + 24), _mm256_loadu_ps(x + k + 24), a3);
    }
    return hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
}

static void gemv_f32(const float* W, const float* x, float* y, int N, int K)
{
#pragma omp parallel for schedule(static)
    for (int r = 0; r < N; ++r) y[r] = dot_f32(W + size_t(r) * K, x, K);
}

// ---------------------------------------------------------------- q4_trap (cho sẵn)
static void gemv_q4_trap(const BlockQ4* Wq, const float* x, float* y, int N, int K, float* tmp)
{
    const int nb = K / QK;
#pragma omp parallel for schedule(static)
    for (int r = 0; r < N; ++r) dequantize_row_q4(Wq + size_t(r) * nb, tmp + size_t(r) * K, K);
    gemv_f32(tmp, x, y, N, K);
}

// ---------------------------------------------------------------- q8_f32
// TODO(2a): tích vô hướng một hàng Q8 với x fp32, giải nén trong thanh ghi.
//   acc = 0
//   for mỗi khối b:
//       s = 0
//       for j = 0, 8, 16, 24:
//           __m128i q = _mm_loadl_epi64((const __m128i*)(w[b].qs + j));   // 8 byte int8
//           __m256  f = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q));       // -> 8 float
//           s = _mm256_fmadd_ps(f, _mm256_loadu_ps(x + b*QK + j), s)
//       acc = _mm256_fmadd_ps(_mm256_set1_ps(w[b].d), s, acc)            // nhân scale MỘT lần/khối
//   return hsum256(acc)
static inline float dot_q8_f32(const BlockQ8* w, const float* x, int nb)
{
    //>>> placeholder: return 0.0f;
    __m256 acc = _mm256_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        __m256 s = _mm256_setzero_ps();
        const float* xb = x + b * QK;
        for (int j = 0; j < QK; j += 8) {
            const __m128i q = _mm_loadl_epi64((const __m128i*)(w[b].qs + j));
            const __m256 f = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q));
            s = _mm256_fmadd_ps(f, _mm256_loadu_ps(xb + j), s);
        }
        acc = _mm256_fmadd_ps(_mm256_set1_ps(w[b].d), s, acc);
    }
    return hsum256(acc);
    //<<<
}

static void gemv_q8_f32(const BlockQ8* Wq, const float* x, float* y, int N, int K)
{
    const int nb = K / QK;
#pragma omp parallel for schedule(static)
    for (int r = 0; r < N; ++r) y[r] = dot_q8_f32(Wq + size_t(r) * nb, x, nb);
}

// ---------------------------------------------------------------- int8 x int8
// Tích 32 cặp int8 -> 8 tổng int32 -> 8 float. AVX2 chỉ có maddubs(u8 x s8), nên
// dùng mẹo của ggml: |a| * (b * sign(a)) = a * b.
static inline __m256 mul_sum_i8(__m256i a, __m256i b)
{
    const __m256i ax = _mm256_sign_epi8(a, a);                       // |a|  (u8)
    const __m256i sb = _mm256_sign_epi8(b, a);                       // b * sign(a)
    const __m256i p16 = _mm256_maddubs_epi16(ax, sb);                // 16 tổng cặp, int16
    const __m256i p32 = _mm256_madd_epi16(p16, _mm256_set1_epi16(1)); // 8 tổng, int32
    return _mm256_cvtepi32_ps(p32);
}

// TODO(2b): tích vô hướng hàng Q8 với x đã quantize Q8:
//   for b: qw = _mm256_loadu_si256((const __m256i*)w[b].qs); qx = ... xq[b].qs
//          acc = _mm256_fmadd_ps(_mm256_set1_ps(w[b].d * xq[b].d), mul_sum_i8(qw, qx), acc)
//   return hsum256(acc)
static inline float dot_q8_q8(const BlockQ8* w, const BlockQ8* xq, int nb)
{
    //>>> placeholder: return 0.0f;
    __m256 acc = _mm256_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        const __m256i qw = _mm256_loadu_si256((const __m256i*)w[b].qs);
        const __m256i qx = _mm256_loadu_si256((const __m256i*)xq[b].qs);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(w[b].d * xq[b].d), mul_sum_i8(qw, qx), acc);
    }
    return hsum256(acc);
    //<<<
}

static void gemv_q8_q8(const BlockQ8* Wq, const float* x, float* y, int N, int K, BlockQ8* xq)
{
    const int nb = K / QK;
    quantize_row_q8(x, xq, K);   // quantize activation một lần cho cả lớp
#pragma omp parallel for schedule(static)
    for (int r = 0; r < N; ++r) y[r] = dot_q8_q8(Wq + size_t(r) * nb, xq, nb);
}

// ---------------------------------------------------------------- q4 x q8
// TODO(2c): tách 16 byte Q4 thành 32 int8 trong [-8, 7], đúng thứ tự q[0..31]:
//   raw = _mm_loadu_si128((const __m128i*)qs)
//   lo  = raw & 0x0F                      -> q[0..15]
//   hi  = (raw >> 4) & 0x0F               (_mm_srli_epi16 rồi AND với 0x0F) -> q[16..31]
//   q   = _mm256_set_m128i(hi, lo) - 8    (_mm256_sub_epi8)
static inline __m256i unpack_q4(const uint8_t* qs)
{
    //>>> placeholder: return _mm256_setzero_si256();
    const __m128i raw = _mm_loadu_si128((const __m128i*)qs);
    const __m128i mask = _mm_set1_epi8(0x0F);
    const __m128i lo = _mm_and_si128(raw, mask);
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask);
    return _mm256_sub_epi8(_mm256_set_m128i(hi, lo), _mm256_set1_epi8(8));
    //<<<
}

static inline float dot_q4_q8(const BlockQ4* w, const BlockQ8* xq, int nb)
{
    __m256 acc = _mm256_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        const __m256i qw = unpack_q4(w[b].qs);
        const __m256i qx = _mm256_loadu_si256((const __m256i*)xq[b].qs);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(w[b].d * xq[b].d), mul_sum_i8(qw, qx), acc);
    }
    return hsum256(acc);
}

static void gemv_q4_q8(const BlockQ4* Wq, const float* x, float* y, int N, int K, BlockQ8* xq)
{
    const int nb = K / QK;
    quantize_row_q8(x, xq, K);
#pragma omp parallel for schedule(static)
    for (int r = 0; r < N; ++r) y[r] = dot_q4_q8(Wq + size_t(r) * nb, xq, nb);
}

// ---------------------------------------------------------------- main
static double rel_err(const float* a, const std::vector<double>& ref, int n)
{
    double e = 0, s = 0;
    for (int i = 0; i < n; ++i) { e += (a[i] - ref[i]) * (a[i] - ref[i]); s += ref[i] * ref[i]; }
    return std::sqrt(e / s);
}

int main()
{
    cpu_report();
    const int N = 8192, K = 4096, nb = K / QK;
    const size_t sw = size_t(N) * K;

    aligned_vec<float> W(sw), x(K), y(N), tmp(sw);
    std::mt19937 rng(1);
    std::normal_distribution<float> g(0.0f, 0.02f);
    for (size_t i = 0; i < sw; ++i) W[i] = g(rng);
    for (int k = 0; k < K; ++k) x[k] = g(rng) * 50.0f;

    std::vector<BlockQ8> W8(size_t(N) * nb), xq(nb);
    std::vector<BlockQ4> W4(size_t(N) * nb);
    for (int r = 0; r < N; ++r) {
        quantize_row_q8(&W[size_t(r) * K], &W8[size_t(r) * nb], K);
        quantize_row_q4(&W[size_t(r) * K], &W4[size_t(r) * nb], K);
    }

    std::vector<double> ref(N);
    for (int r = 0; r < N; ++r) {
        double a = 0;
        for (int k = 0; k < K; ++k) a += double(W[size_t(r) * K + k]) * x[k];
        ref[r] = a;
    }

    struct V {
        const char* name;
        double weight_mb;
        double tol;
        std::function<void()> run;
    };
    std::vector<V> vs = {
        {"f32",     sw * 4.0 / 1e6,                     1e-4, [&] { gemv_f32(W.data(), x.data(), y.data(), N, K); }},
        {"q4_trap", W4.size() * sizeof(BlockQ4) / 1e6,  0.2,  [&] { gemv_q4_trap(W4.data(), x.data(), y.data(), N, K, tmp.data()); }},
        {"q8_f32",  W8.size() * sizeof(BlockQ8) / 1e6,  0.02, [&] { gemv_q8_f32(W8.data(), x.data(), y.data(), N, K); }},
        {"q8_q8",   W8.size() * sizeof(BlockQ8) / 1e6,  0.03, [&] { gemv_q8_q8(W8.data(), x.data(), y.data(), N, K, xq.data()); }},
        {"q4_q8",   W4.size() * sizeof(BlockQ4) / 1e6,  0.2,  [&] { gemv_q4_q8(W4.data(), x.data(), y.data(), N, K, xq.data()); }},
    };

    std::printf("GEMV %d x %d, %d thread\n\n%-9s %10s %9s %10s %12s %10s %6s\n", N, K, omp_get_max_threads(), "cach",
                "weight MB", "ms", "x so f32", "GB/s (nen)", "sai so", "check");
    double t_f32 = 0;
    for (auto& v : vs) {
        std::fill(y.data(), y.data() + N, 0.0f);
        double ms = bench_cpu(v.run, 1, 7);
        if (t_f32 == 0) t_f32 = ms;
        double err = rel_err(y.data(), ref, N);
        std::printf("%-9s %10.1f %9.2f %9.2fx %12.1f %9.2f%% %6s\n", v.name, v.weight_mb, ms, t_f32 / ms,
                    v.weight_mb / 1e3 / (ms * 1e-3), 100 * err, verdict(err < v.tol));
    }

    std::printf("\nCau hoi: (1) vi sao q4_trap cham hon ca f32 du weight nho hon 6 lan?"
                "\n(2) q4_q8 nhanh hon f32 bao nhieu lan, co dung bang ti le so byte khong? Neu khong, gioi han moi la gi?\n");
    return 0;
}
