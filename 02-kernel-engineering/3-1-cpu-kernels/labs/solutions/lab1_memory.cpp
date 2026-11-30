// Lab 1 · Hệ thống bộ nhớ của CPU — thấy tận mắt L1, L2, L3 và RAM         (bài 3.1 §2)
//
// Đề bài đầy đủ (bối cảnh, dữ liệu vào, ví dụ, cách chấm): trang bài giảng,
//   bài 3.1, mục "7.1. Lab 1 — Thấy tận mắt L1, L2, L3 và RAM".
//
// Bạn viết:
//     TODO 1a  triad(a, b, c, s, n, threads): a[i] = b[i] + s * c[i] (STREAM triad), song
//              song bằng OpenMP với đúng số thread cho trước.
//
// Chạy:
//   .\build.ps1 -Lab lab1 -Run

#include "cpu_common.h"
#include <immintrin.h>

// Đọc mảng bằng AVX2, 4 accumulator để không bị giới hạn bởi độ trễ phép cộng.
static float sum_avx2(const float* x, size_t n)
{
    __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
    for (size_t i = 0; i + 32 <= n; i += 32) {
        a0 = _mm256_add_ps(a0, _mm256_load_ps(x + i));
        a1 = _mm256_add_ps(a1, _mm256_load_ps(x + i + 8));
        a2 = _mm256_add_ps(a2, _mm256_load_ps(x + i + 16));
        a3 = _mm256_add_ps(a3, _mm256_load_ps(x + i + 24));
    }
    __m256 s = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
    alignas(32) float t[8];
    _mm256_store_ps(t, s);
    return t[0] + t[1] + t[2] + t[3] + t[4] + t[5] + t[6] + t[7];
}

// TODO(1a): STREAM triad song song bằng OpenMP với `threads` thread:
//     a[i] = b[i] + s * c[i]   cho i = 0..n-1
//   Gợi ý (MSVC chỉ hỗ trợ OpenMP 2.0, biến lặp phải là kiểu có dấu):
//     #pragma omp parallel for num_threads(threads) schedule(static)
//     for (long long i = 0; i < (long long)n; ++i) ...
static void triad(float* a, const float* b, const float* c, float s, size_t n, int threads)
{
    //>>>
#pragma omp parallel for num_threads(threads) schedule(static)
    for (long long i = 0; i < (long long)n; ++i) a[i] = b[i] + s * c[i];
    //<<<
}

int main()
{
    cpu_report();

    // ---- Phần A: working set sweep ------------------------------------
    std::printf("[A] Doc lap lai mot mang (1 thread, AVX2)\n%10s %10s\n", "size", "GB/s");
    const size_t max_n = (size_t(256) << 20) / sizeof(float);
    aligned_vec<float> buf(max_n);
    for (size_t i = 0; i < max_n; ++i) buf[i] = 1.0f;
    volatile float sink = 0;
    for (size_t kb = 16; kb <= (size_t(256) << 10); kb *= 2) {
        const size_t n = kb * 1024 / sizeof(float);
        const size_t reps = std::max<size_t>(1, (size_t(512) << 20) / (kb * 1024));   // đọc ~512 MB
        double ms = bench_cpu([&] {
            float s = 0;
            for (size_t r = 0; r < reps; ++r) s += sum_avx2(buf.data(), n);
            sink = s;
        }, 1, 3);
        char label[32];
        if (kb < 1024) std::snprintf(label, sizeof label, "%zu KB", kb);
        else std::snprintf(label, sizeof label, "%zu MB", kb / 1024);
        std::printf("%10s %10.1f\n", label, gbps(double(n) * sizeof(float) * reps, ms));
    }

    // ---- Phần B: băng thông RAM nhiều thread -----------------------------
    const size_t n = size_t(32) << 20;   // 32M float = 128 MB mỗi mảng, vượt xa L3
    aligned_vec<float> a(n), b(n), c(n);
    for (size_t i = 0; i < n; ++i) { b[i] = 1.0f; c[i] = 2.0f; }

    std::printf("\n[B] STREAM triad a = b + s*c (3 x 128 MB)\n%8s %10s %10s %6s\n", "threads", "ms", "GB/s", "check");
    const int maxt = omp_get_max_threads();
    std::vector<int> counts = {1, 2, 3, 4, 6, 8, 12, 16};
    counts.erase(std::remove_if(counts.begin(), counts.end(), [&](int t) { return t > maxt; }), counts.end());
    if (counts.back() != maxt) counts.push_back(maxt);
    for (int t : counts) {
        std::fill(a.data(), a.data() + n, 0.0f);
        double ms = bench_cpu([&] { triad(a.data(), b.data(), c.data(), 3.0f, n, t); }, 1, 5);
        bool ok = a[0] == 7.0f && a[n / 2] == 7.0f && a[n - 1] == 7.0f;
        // triad: đọc b, c + ghi a. Ghi thường kéo theo đọc dòng cache (write-allocate) -> ~4 x n x 4 byte thực tế
        std::printf("%8d %10.2f %10.1f %6s\n", t, ms, gbps(3.0 * n * sizeof(float), ms), verdict(ok));
    }

    // ---- Phần C: chỉ đọc, nhiều thread (giống mẫu truy cập của GEMV khi decode) ----
    std::printf("\n[C] Chi doc 128 MB, nhieu thread (= mau truy cap cua GEMV)\n%8s %10s\n", "threads", "GB/s");
    for (int t : counts) {
        double ms = bench_cpu([&] {
            float total = 0;
#pragma omp parallel num_threads(t) reduction(+ : total)
            {
                const int id = omp_get_thread_num(), nt = omp_get_num_threads();
                const size_t chunk = (n / nt) & ~size_t(31);
                total += sum_avx2(b.data() + id * chunk, chunk);
            }
            sink = total;
        }, 1, 5);
        std::printf("%8d %10.1f\n", t, gbps(double(n) * sizeof(float), ms));
    }

    std::printf("\nCau hoi: (1) bang thong L1 gap bao nhieu lan RAM? (2) can bao nhieu thread de bao hoa RAM?"
                "\n(3) DDR4-3200 hai kenh co tran ly thuyet 51.2 GB/s (mot kenh: 25.6) — ban dat bao nhieu %%?"
                "\n    Vi sao triad (co ghi) thap hon chi doc?\n");
    (void)sink;
    return 0;
}
