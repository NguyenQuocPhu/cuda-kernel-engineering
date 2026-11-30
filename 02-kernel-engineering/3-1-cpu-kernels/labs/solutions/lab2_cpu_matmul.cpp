// Lab 2 · Matmul trên CPU — cùng bậc thang như bài 2.8, đổi "tầng bộ nhớ"   (bài 3.1 §3–§5)
//
// Đề bài đầy đủ (bối cảnh, dữ liệu vào, ví dụ, cách chấm): trang bài giảng,
//   bài 3.1, mục "7.2. Lab 2 — Matmul CPU: 5 bậc".
//
// Bạn viết:
//     TODO 2a  m1 ikj: đổi thứ tự vòng, vòng trong cùng chạy theo j (compiler tự vector hóa)
//     TODO 2b  m2 ikj + blocking: duyệt theo khối để dữ liệu của khối nằm gọn trong L1/L2
//     TODO 2c  m3 micro-kernel AVX2: mỗi lần tính khối 4x16 của C trong 8 thanh ghi ymm
//     TODO 2d  m4 = m3 + OpenMP: chia các khối hàng cho các core
//
// Chạy:
//   .\build.ps1 -Lab lab2 -Run

#include "cpu_common.h"
#include <cmath>
#include <immintrin.h>
#include <random>

// ---- đo peak FMA: 10 chuỗi FMA độc lập (Zen 2: 2 cổng FMA, độ trễ 5 chu kỳ) ----
static double peak_fma_gflops(int threads)
{
    const long long iters = 20'000'000;
    double ms = bench_cpu([&] {
#pragma omp parallel num_threads(threads)
        {
            __m256 a[10];
            for (int k = 0; k < 10; ++k) a[k] = _mm256_set1_ps(1.0f + k);
            const __m256 b = _mm256_set1_ps(0.9999f), c = _mm256_set1_ps(1e-4f);
            for (long long i = 0; i < iters; ++i)
                for (int k = 0; k < 10; ++k) a[k] = _mm256_fmadd_ps(a[k], b, c);
            __m256 s = a[0];
            for (int k = 1; k < 10; ++k) s = _mm256_add_ps(s, a[k]);
            volatile float sink = _mm256_cvtss_f32(s);
            (void)sink;
        }
    }, 1, 3);
    return gflops(double(iters) * 10 * 8 * 2 * threads, ms);
}

// ---------------------------------------------------------------- m0 (cho sẵn)
static void m0_ijk(int N, const float* A, const float* B, float* C)
{
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) {
            float acc = 0.0f;
            for (int k = 0; k < N; ++k) acc += A[i * N + k] * B[k * N + j];
            C[i * N + j] = acc;
        }
}

// ---------------------------------------------------------------- m1
// TODO(2a): thứ tự i -> k -> j. C phải được xóa về 0 trước.
//   for i: for k: { float a = A[i][k]; for j: C[i][j] += a * B[k][j]; }
static void m1_ikj(int N, const float* A, const float* B, float* C)
{
    //>>>
    std::memset(C, 0, sizeof(float) * size_t(N) * N);
    for (int i = 0; i < N; ++i)
        for (int k = 0; k < N; ++k) {
            const float a = A[i * N + k];
            const float* b = B + size_t(k) * N;
            float* c = C + size_t(i) * N;
            for (int j = 0; j < N; ++j) c[j] += a * b[j];
        }
    //<<<
}

// ---------------------------------------------------------------- m2
constexpr int BI = 64, BK = 256, BJ = 256;
// TODO(2b): như m1 nhưng duyệt theo khối BI x BK x BJ:
//   for ii (bước BI): for kk (bước BK): for jj (bước BJ):
//       for i in [ii, ii+BI): for k in [kk, kk+BK): a = A[i][k]; for j in [jj, jj+BJ): C[i][j] += a*B[k][j]
//   Khối B (BK x BJ = 256 KB) nằm gọn trong L2 (512 KB/core trên Zen 2).
//   BẪY 1: đừng viết `j < std::min(jj + BJ, N)` ngay trong điều kiện vòng lặp trong
//   cùng. Tính cận ra biến trước.
//   BẪY 2 (aliasing): compiler không biết c và b có trỏ trùng nhau không, nên có thể
//   từ chối vector hóa ("reason 1204"). Cam kết là không bằng `__restrict` — MSVC chỉ
//   tôn trọng nó trên THAM SỐ HÀM, nên dùng hàm row_axpy bên dưới cho vòng trong cùng.
//   Kiểm tra bằng:  .\build.ps1 -Lab lab2 -Flags "/Qvec-report:2" -Out vec
static void row_axpy(int len, float a, const float* __restrict b, float* __restrict c)
{
    for (int j = 0; j < len; ++j) c[j] += a * b[j];
}

static void m2_blocked(int N, const float* A, const float* B, float* C)
{
    //>>>
    std::memset(C, 0, sizeof(float) * size_t(N) * N);
    for (int ii = 0; ii < N; ii += BI) {
        const int i_end = std::min(ii + BI, N);
        for (int kk = 0; kk < N; kk += BK) {
            const int k_end = std::min(kk + BK, N);
            for (int jj = 0; jj < N; jj += BJ) {
                const int len = std::min(BJ, N - jj);
                for (int i = ii; i < i_end; ++i)
                    for (int k = kk; k < k_end; ++k)
                        row_axpy(len, A[i * N + k], B + size_t(k) * N + jj, C + size_t(i) * N + jj);
            }
        }
    }
    //<<<
}

// ---------------------------------------------------------------- m3
// Micro-kernel: tính khối C[i..i+3][j..j+15] cộng dồn trên k trong [k0, k1).
// 4 hàng x 2 vector (16 float) = 8 thanh ghi accumulator ymm.
// Mỗi bước k: nạp 2 vector B (16 float liên tiếp), broadcast 4 giá trị A, làm 8 FMA.
//   -> 6 lần nạp cho 8 FMA (= 128 FLOP), giống outer product 8x8 ở k5 bài 2.8.
// TODO(2c): viết micro-kernel bằng intrinsics AVX2:
//   __m256 c00 = _mm256_loadu_ps(&C[(i+0)*N + j]), c01 = ...(j+8), ... c31
//   for k: b0 = _mm256_loadu_ps(&B[k*N + j]); b1 = ...(j+8);
//          a = _mm256_set1_ps(A[(i+r)*N + k]);  c_r0 = _mm256_fmadd_ps(a, b0, c_r0); c_r1 = ...
//   cuối cùng _mm256_storeu_ps các c_rX trở lại C.
static inline void micro_4x16(int N, const float* A, const float* B, float* C, int i, int j, int k0, int k1)
{
    //>>>
    float* c0 = C + size_t(i) * N + j;
    __m256 c00 = _mm256_loadu_ps(c0),         c01 = _mm256_loadu_ps(c0 + 8);
    __m256 c10 = _mm256_loadu_ps(c0 + N),     c11 = _mm256_loadu_ps(c0 + N + 8);
    __m256 c20 = _mm256_loadu_ps(c0 + 2 * N), c21 = _mm256_loadu_ps(c0 + 2 * N + 8);
    __m256 c30 = _mm256_loadu_ps(c0 + 3 * N), c31 = _mm256_loadu_ps(c0 + 3 * N + 8);
    const float* a0 = A + size_t(i) * N;
    for (int k = k0; k < k1; ++k) {
        const float* b = B + size_t(k) * N + j;
        const __m256 b0 = _mm256_loadu_ps(b), b1 = _mm256_loadu_ps(b + 8);
        __m256 a;
        a = _mm256_set1_ps(a0[k]);         c00 = _mm256_fmadd_ps(a, b0, c00); c01 = _mm256_fmadd_ps(a, b1, c01);
        a = _mm256_set1_ps(a0[k + N]);     c10 = _mm256_fmadd_ps(a, b0, c10); c11 = _mm256_fmadd_ps(a, b1, c11);
        a = _mm256_set1_ps(a0[k + 2 * N]); c20 = _mm256_fmadd_ps(a, b0, c20); c21 = _mm256_fmadd_ps(a, b1, c21);
        a = _mm256_set1_ps(a0[k + 3 * N]); c30 = _mm256_fmadd_ps(a, b0, c30); c31 = _mm256_fmadd_ps(a, b1, c31);
    }
    _mm256_storeu_ps(c0, c00);         _mm256_storeu_ps(c0 + 8, c01);
    _mm256_storeu_ps(c0 + N, c10);     _mm256_storeu_ps(c0 + N + 8, c11);
    _mm256_storeu_ps(c0 + 2 * N, c20); _mm256_storeu_ps(c0 + 2 * N + 8, c21);
    _mm256_storeu_ps(c0 + 3 * N, c30); _mm256_storeu_ps(c0 + 3 * N + 8, c31);
    //<<<
}

// Duyệt khối như m2, bên trong gọi micro-kernel. Cho sẵn; N chia hết cho 64.
static void m3_avx2(int N, const float* A, const float* B, float* C, int i_begin, int i_end)
{
    for (int kk = 0; kk < N; kk += BK)
        for (int jj = 0; jj < N; jj += BJ)
            for (int i = i_begin; i < i_end; i += 4)
                for (int j = jj; j < jj + BJ; j += 16) micro_4x16(N, A, B, C, i, j, kk, kk + BK);
}

static void m3_single(int N, const float* A, const float* B, float* C)
{
    std::memset(C, 0, sizeof(float) * size_t(N) * N);
    for (int ii = 0; ii < N; ii += BI) m3_avx2(N, A, B, C, ii, ii + BI);
}

// ---------------------------------------------------------------- m4
// TODO(2d): song song hóa m3 bằng OpenMP: mỗi thread xử lý các khối hàng
//   [ii, ii+BI) khác nhau. Khối hàng khác nhau ghi vào các hàng C khác nhau
//   -> không cần atomic, không race.
//     #pragma omp parallel for schedule(static)
//     for (int ii = 0; ii < N; ii += BI) m3_avx2(N, A, B, C, ii, ii + BI);
static void m4_omp(int N, const float* A, const float* B, float* C)
{
    std::memset(C, 0, sizeof(float) * size_t(N) * N);
    //>>>
#pragma omp parallel for schedule(static)
    for (int ii = 0; ii < N; ii += BI) m3_avx2(N, A, B, C, ii, ii + BI);
    //<<<
}

int main()
{
    cpu_report();
    const double p1 = peak_fma_gflops(1), pall = peak_fma_gflops(omp_get_max_threads());
    std::printf("Peak FMA do duoc: %.0f GFLOP/s (1 thread), %.0f GFLOP/s (%d thread)\n\n", p1, pall,
                omp_get_max_threads());

    const int N = 1024;
    const size_t nn = size_t(N) * N;
    aligned_vec<float> A(nn), B(nn), C(nn), ref(nn);
    std::mt19937 rng(0);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    for (size_t i = 0; i < nn; ++i) { A[i] = u(rng); B[i] = u(rng); }

    // Tham chiếu bằng double cho chắc
    {
        std::vector<double> acc(N);
        for (int i = 0; i < N; ++i) {
            std::fill(acc.begin(), acc.end(), 0.0);
            for (int k = 0; k < N; ++k) {
                const double a = A[i * N + k];
                for (int j = 0; j < N; ++j) acc[j] += a * B[k * N + j];
            }
            for (int j = 0; j < N; ++j) ref[i * N + j] = float(acc[j]);
        }
    }

    struct V { const char* name; void (*fn)(int, const float*, const float*, float*); double peak; };
    V vs[] = {
        {"m0_ijk",     m0_ijk,     p1},
        {"m1_ikj",     m1_ikj,     p1},
        {"m2_blocked", m2_blocked, p1},
        {"m3_avx2",    m3_single,  p1},
        {"m4_omp",     m4_omp,     pall},
    };
    const double flops = 2.0 * N * N * N;
    std::printf("Matmul %d^3\n%-12s %10s %10s %9s %12s %6s\n", N, "ham", "ms", "GFLOP/s", "% peak", "max|err|", "check");
    for (const V& v : vs) {
        std::fill(C.data(), C.data() + nn, 0.0f);
        double ms = bench_cpu([&] { v.fn(N, A.data(), B.data(), C.data()); }, 0, v.fn == m0_ijk ? 1 : 3);
        double err = 0;
        for (size_t i = 0; i < nn; ++i) err = std::max(err, double(std::fabs(C[i] - ref[i])));
        std::printf("%-12s %10.1f %10.1f %8.0f%% %12.2e %6s\n", v.name, ms, gflops(flops, ms),
                    100 * gflops(flops, ms) / v.peak, err, verdict(err < 1e-2));
    }
    std::printf("\nCau hoi: so voi GPU (bai 2.8 Lab 2) CPU cham hon bao nhieu lan? Ty le do co gan ty le peak FLOP khong?\n");
    return 0;
}
