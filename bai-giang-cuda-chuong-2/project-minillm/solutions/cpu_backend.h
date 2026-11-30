// cpu_backend.h — forward pass trên CPU
//
//   ref     : vòng for vô hướng, 1 thread, không tối ưu gì. Đây là "chuẩn vàng" để
//             kiểm tra mọi backend khác (giống cuBLAS/CPU reference trong các lab).
//   cpu     : matvec AVX2 + OpenMP (bài 3.1)                     [TODO M2]
//   cpu-q8  : weight Q8, activation Q8, int8 dot (bài 3.2)       [TODO M3]
//
// Cả ba dùng CHUNG hàm forward_cpu(); chỉ khác ở phép matvec.
#pragma once

#include "model.h"
#include <immintrin.h>
#include <omp.h>

constexpr int QK = 32;
struct BlockQ8 {
    float  d;
    int8_t qs[QK];
};

// Cho sẵn (bài 3.2 Lab 1).
inline void quantize_row_q8(const float* x, BlockQ8* y, int k)
{
    for (int b = 0; b < k / QK; ++b) {
        const float* xb = x + b * QK;
        float amax = 0.0f;
        for (int j = 0; j < QK; ++j) amax = std::max(amax, std::fabs(xb[j]));
        const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
        y[b].d = d;
        for (int j = 0; j < QK; ++j) y[b].qs[j] = (int8_t)lrintf(xb[j] * id);
    }
}

enum class CpuMode { Ref, Fast, Q8 };

// Một ma trận weight [rows][cols], ở dạng fp32 hoặc Q8.
struct CpuMat {
    const float* f = nullptr;
    std::vector<BlockQ8> q;
    int rows = 0, cols = 0;
};

// ---------------------------------------------------------------- matvec ref (cho sẵn)
static void matvec_ref(float* out, const float* W, const float* x, int rows, int cols)
{
    for (int r = 0; r < rows; ++r) {
        float acc = 0.0f;
        for (int k = 0; k < cols; ++k) acc += W[size_t(r) * cols + k] * x[k];
        out[r] = acc;
    }
}

static inline float hsum256(__m256 v)
{
    __m128 lo = _mm256_castps256_ps128(v), hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(lo);
    __m128 s = _mm_add_ps(lo, sh);
    sh = _mm_movehl_ps(sh, s);
    return _mm_cvtss_f32(_mm_add_ss(s, sh));
}

// ---------------------------------------------------------------- M2: matvec AVX2 + OpenMP
// TODO(M2): out[r] = W[r] . x cho mọi hàng r, song song bằng OpenMP, dot bằng AVX2
//   với 4 accumulator (bài 3.1 Lab 3). cols luôn chia hết cho 32.
static void matvec_fast(float* out, const float* W, const float* x, int rows, int cols)
{
    //>>>
#pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; ++r) {
        const float* w = W + size_t(r) * cols;
        __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
        for (int k = 0; k < cols; k += 32) {
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + k), _mm256_loadu_ps(x + k), a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w + k + 8), _mm256_loadu_ps(x + k + 8), a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(w + k + 16), _mm256_loadu_ps(x + k + 16), a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(w + k + 24), _mm256_loadu_ps(x + k + 24), a3);
        }
        out[r] = hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
    }
    //<<<
}

// ---------------------------------------------------------------- M3: matvec Q8 x Q8
static inline __m256 mul_sum_i8(__m256i a, __m256i b)
{
    const __m256i ax = _mm256_sign_epi8(a, a), sb = _mm256_sign_epi8(b, a);
    const __m256i p16 = _mm256_maddubs_epi16(ax, sb);
    return _mm256_cvtepi32_ps(_mm256_madd_epi16(p16, _mm256_set1_epi16(1)));
}

// TODO(M3): out[r] = Σ_b W[r][b].d * xq[b].d * (int8 dot của khối b), song song theo r.
//   (bài 3.2 Lab 2, dot_q8_q8). W là mảng BlockQ8 [rows][cols/32].
static void matvec_q8(float* out, const BlockQ8* W, const BlockQ8* xq, int rows, int cols)
{
    const int nb = cols / QK;
    //>>>
#pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; ++r) {
        const BlockQ8* w = W + size_t(r) * nb;
        __m256 acc = _mm256_setzero_ps();
        for (int b = 0; b < nb; ++b) {
            const __m256i qw = _mm256_loadu_si256((const __m256i*)w[b].qs);
            const __m256i qx = _mm256_loadu_si256((const __m256i*)xq[b].qs);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(w[b].d * xq[b].d), mul_sum_i8(qw, qx), acc);
        }
        out[r] = hsum256(acc);
    }
    //<<<
}

// ---------------------------------------------------------------- engine
struct CpuEngine {
    const Model* m = nullptr;
    CpuMode mode = CpuMode::Ref;
    // weight theo lớp
    std::vector<CpuMat> wq, wk, wv, wo, w1, w2, w3;
    CpuMat wcls;
    // trạng thái chạy
    std::vector<float> x, xb, xb2, hb, hb2, q, att, logits, key_cache, value_cache;
    std::vector<BlockQ8> xq;

    CpuMat make_mat(const float* p, int rows, int cols)
    {
        CpuMat mt;
        mt.f = p;
        mt.rows = rows;
        mt.cols = cols;
        if (mode == CpuMode::Q8) {
            mt.q.resize(size_t(rows) * cols / QK);
#pragma omp parallel for schedule(static)
            for (int r = 0; r < rows; ++r) quantize_row_q8(p + size_t(r) * cols, &mt.q[size_t(r) * cols / QK], cols);
        }
        return mt;
    }

    void init(const Model& model, CpuMode md)
    {
        m = &model;
        mode = md;
        const Config& c = model.c;
        const int d = c.dim, h = c.hidden_dim, kv = c.kv_dim();
        const Weights& w = model.w;
        for (int l = 0; l < c.n_layers; ++l) {
            wq.push_back(make_mat(w.wq + size_t(l) * d * d, d, d));
            wk.push_back(make_mat(w.wk + size_t(l) * kv * d, kv, d));
            wv.push_back(make_mat(w.wv + size_t(l) * kv * d, kv, d));
            wo.push_back(make_mat(w.wo + size_t(l) * d * d, d, d));
            w1.push_back(make_mat(w.w1 + size_t(l) * h * d, h, d));
            w2.push_back(make_mat(w.w2 + size_t(l) * d * h, d, h));
            w3.push_back(make_mat(w.w3 + size_t(l) * h * d, h, d));
        }
        wcls = make_mat(w.wcls, c.vocab_size, d);
        x.resize(d); xb.resize(d); xb2.resize(d); q.resize(d);
        hb.resize(h); hb2.resize(h);
        att.resize(size_t(c.n_heads) * c.seq_len);
        logits.resize(c.vocab_size);
        key_cache.assign(size_t(c.n_layers) * c.seq_len * kv, 0.0f);
        value_cache.assign(size_t(c.n_layers) * c.seq_len * kv, 0.0f);
        xq.resize(std::max(d, h) / QK);
    }

    double weight_bytes() const
    {
        double b = 0;
        auto add = [&](const CpuMat& mt) {
            b += mode == CpuMode::Q8 ? double(mt.q.size()) * sizeof(BlockQ8) : 4.0 * mt.rows * mt.cols;
        };
        for (size_t l = 0; l < wq.size(); ++l) { add(wq[l]); add(wk[l]); add(wv[l]); add(wo[l]); add(w1[l]); add(w2[l]); add(w3[l]); }
        add(wcls);
        return b;
    }

    void matvec(float* out, const CpuMat& W, const float* in)
    {
        if (mode == CpuMode::Ref) matvec_ref(out, W.f, in, W.rows, W.cols);
        else if (mode == CpuMode::Fast) matvec_fast(out, W.f, in, W.rows, W.cols);
        else {
            quantize_row_q8(in, xq.data(), W.cols);
            matvec_q8(out, W.q.data(), xq.data(), W.rows, W.cols);
        }
    }

    // Phần không phải matvec: chi phí nhỏ, viết vô hướng cho rõ ràng.
    static void rmsnorm(float* o, const float* x, const float* w, int n)
    {
        float ss = 0;
        for (int i = 0; i < n; ++i) ss += x[i] * x[i];
        ss = 1.0f / std::sqrt(ss / n + 1e-5f);
        for (int i = 0; i < n; ++i) o[i] = w[i] * (ss * x[i]);
    }

    static void rope(float* v, int n, int head_size, int pos)
    {
        for (int i = 0; i < n; i += 2) {
            const int hd = i % head_size;
            const float freq = 1.0f / std::pow(10000.0f, float(hd) / head_size);
            const float a = pos * freq, cr = std::cos(a), ci = std::sin(a);
            const float v0 = v[i], v1 = v[i + 1];
            v[i] = v0 * cr - v1 * ci;
            v[i + 1] = v0 * ci + v1 * cr;
        }
    }

    // Chạy một token ở vị trí pos, trả về logits.
    float* forward(int token, int pos)
    {
        const Config& c = m->c;
        const Weights& w = m->w;
        const int d = c.dim, h = c.hidden_dim, kv = c.kv_dim(), hs = c.head_size();
        const int group = c.n_heads / c.n_kv_heads;
        std::memcpy(x.data(), w.tok_emb + size_t(token) * d, d * sizeof(float));

        for (int l = 0; l < c.n_layers; ++l) {
            const size_t loff = size_t(l) * c.seq_len * kv;
            float* kc = key_cache.data() + loff + size_t(pos) * kv;
            float* vc = value_cache.data() + loff + size_t(pos) * kv;

            // ---- attention ----
            rmsnorm(xb.data(), x.data(), w.rms_att + size_t(l) * d, d);
            matvec(q.data(), wq[l], xb.data());
            matvec(kc, wk[l], xb.data());
            matvec(vc, wv[l], xb.data());
            rope(q.data(), d, hs, pos);
            rope(kc, kv, hs, pos);

#pragma omp parallel for schedule(static) if (mode != CpuMode::Ref)
            for (int hh = 0; hh < c.n_heads; ++hh) {
                const float* qh = q.data() + hh * hs;
                float* a = att.data() + size_t(hh) * c.seq_len;
                const int kvh = hh / group;
                float mx = -1e30f;
                for (int t = 0; t <= pos; ++t) {
                    const float* k = key_cache.data() + loff + size_t(t) * kv + kvh * hs;
                    float s = 0;
                    for (int i = 0; i < hs; ++i) s += qh[i] * k[i];
                    a[t] = s / std::sqrt(float(hs));
                    mx = std::max(mx, a[t]);
                }
                float sum = 0;
                for (int t = 0; t <= pos; ++t) { a[t] = std::exp(a[t] - mx); sum += a[t]; }
                float* o = xb.data() + hh * hs;
                for (int i = 0; i < hs; ++i) o[i] = 0;
                for (int t = 0; t <= pos; ++t) {
                    const float* v = value_cache.data() + loff + size_t(t) * kv + kvh * hs;
                    const float p = a[t] / sum;
                    for (int i = 0; i < hs; ++i) o[i] += p * v[i];
                }
            }
            matvec(xb2.data(), wo[l], xb.data());
            for (int i = 0; i < d; ++i) x[i] += xb2[i];

            // ---- FFN (SwiGLU) ----
            rmsnorm(xb.data(), x.data(), w.rms_ffn + size_t(l) * d, d);
            matvec(hb.data(), w1[l], xb.data());
            matvec(hb2.data(), w3[l], xb.data());
            for (int i = 0; i < h; ++i) {
                const float g = hb[i];
                hb[i] = g / (1.0f + std::exp(-g)) * hb2[i];   // silu(gate) * up
            }
            matvec(xb.data(), w2[l], hb.data());
            for (int i = 0; i < d; ++i) x[i] += xb[i];
        }
        rmsnorm(x.data(), x.data(), w.rms_final, d);
        matvec(logits.data(), wcls, x.data());
        return logits.data();
    }
};
