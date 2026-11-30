// Lab 1 · Quantize theo khối — đổi bao nhiêu byte lấy bao nhiêu sai số       (bài 3.2 §2–§3)
//
// Đề bài đầy đủ (bối cảnh, dữ liệu vào, ví dụ, cách chấm): trang bài giảng,
//   bài 3.2, mục "7.1. Lab 1 — Quantize Q8 và Q4".
//
// Chạy:
//   .\build.ps1 -Lab lab1 -Run

#include "cpu_common.h"
#include "quant.h"
#include <cmath>
#include <random>

static double rel_rmse(const float* a, const float* b, size_t n)
{
    double e = 0, s = 0;
    for (size_t i = 0; i < n; ++i) { e += double(a[i] - b[i]) * (a[i] - b[i]); s += double(a[i]) * a[i]; }
    return std::sqrt(e / std::max(s, 1e-30));
}

int main()
{
    cpu_report();
    const int K = 4096, rows = 1024;
    const size_t n = size_t(K) * rows;
    std::vector<float> w(n), back(n);
    std::mt19937 rng(42);
    std::normal_distribution<float> g(0.0f, 0.02f);
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    for (auto& v : w) v = g(rng) * (u(rng) < 0.001f ? 10.0f : 1.0f);

    const int nb = K / QK;
    std::vector<BlockQ8> q8(size_t(rows) * nb);
    std::vector<BlockQ4> q4(size_t(rows) * nb);

    // ---- A ----------------------------------------------------------------
    Timer t;
    for (int r = 0; r < rows; ++r) quantize_row_q8(&w[size_t(r) * K], &q8[size_t(r) * nb], K);
    double t_q8 = t.ms();
    for (int r = 0; r < rows; ++r) dequantize_row_q8(&q8[size_t(r) * nb], &back[size_t(r) * K], K);
    double e8 = rel_rmse(w.data(), back.data(), n);

    t = Timer();
    for (int r = 0; r < rows; ++r) quantize_row_q4(&w[size_t(r) * K], &q4[size_t(r) * nb], K);
    double t_q4 = t.ms();
    for (int r = 0; r < rows; ++r) dequantize_row_q4(&q4[size_t(r) * nb], &back[size_t(r) * K], K);
    double e4 = rel_rmse(w.data(), back.data(), n);

    std::printf("[A] %d x %d weight (%.0f MB fp32)\n", rows, K, n * 4 / 1e6);
    std::printf("%-8s %10s %12s %14s %12s %6s\n", "kieu", "bit/phan tu", "MB", "sai so tuong doi", "quantize ms", "check");
    std::printf("%-8s %10.1f %12.1f %14s %12s %6s\n", "fp32", 32.0, n * 4 / 1e6, "0", "-", "");
    std::printf("%-8s %10.1f %12.1f %13.3f%% %12.1f %6s\n", "Q8", 8.0 * sizeof(BlockQ8) / QK,
                q8.size() * sizeof(BlockQ8) / 1e6, 100 * e8, t_q8, verdict(e8 < 0.01));
    std::printf("%-8s %10.1f %12.1f %13.3f%% %12.1f %6s\n", "Q4", 8.0 * sizeof(BlockQ4) / QK,
                q4.size() * sizeof(BlockQ4) / 1e6, 100 * e4, t_q4, verdict(e4 < 0.2));

    // ---- B: per-row Q4 (một scale cho cả 4096 phần tử) ------------------------
    {
        std::vector<float> row_back(n);
        for (int r = 0; r < rows; ++r) {
            const float* x = &w[size_t(r) * K];
            float amax = 0, vmax = 0;
            for (int j = 0; j < K; ++j) if (std::fabs(x[j]) > amax) { amax = std::fabs(x[j]); vmax = x[j]; }
            const float d = vmax / -8.0f, id = d ? 1.0f / d : 0.0f;
            for (int j = 0; j < K; ++j) {
                int q = std::min(15, std::max(0, (int)(x[j] * id + 8.5f)));
                row_back[size_t(r) * K + j] = (q - 8) * d;
            }
        }
        std::printf("\n[B] Q4 mot scale/hang: sai so %.2f%%  (theo khoi 32: %.2f%%)\n",
                    100 * rel_rmse(w.data(), row_back.data(), n), 100 * e4);
    }

    // ---- C: một khối có outlier -------------------------------------------------
    int show = 0;
    for (int b = 0; b < nb; ++b) {
        bool has = false;
        for (int j = 0; j < QK; ++j) has |= std::fabs(w[b * QK + j]) > 0.1f;
        if (has) { show = b; break; }
    }
    std::printf("\n[C] Khoi %d (co outlier), 8 phan tu dau:\n%10s %10s %10s\n", show, "goc", "Q8", "Q4");
    dequantize_row_q8(&q8[0], back.data(), K);
    std::vector<float> b4(K);
    dequantize_row_q4(&q4[0], b4.data(), K);
    for (int j = 0; j < 8; ++j)
        std::printf("%10.4f %10.4f %10.4f\n", w[show * QK + j], back[show * QK + j], b4[show * QK + j]);

    std::printf("\nCau hoi: (1) vi sao chia khoi giup Q4 chiu duoc outlier? (2) khoi nho hon (16) thi"
                " sai so va so bit thay doi the nao? (3) Q4 mat bao nhieu %% thong tin ma van dung duoc?\n");
    return (e8 < 0.01 && e4 < 0.2) ? 0 : 1;
}
