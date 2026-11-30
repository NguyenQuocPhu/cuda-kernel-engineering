// gpu_backend.cuh — forward pass trên GPU
//
//   gpu     : weight fp32, matvec warp-per-row (bài 2.8 Lab 3)
//   gpu-q8  : weight Q8, activation quantize bằng kernel, __dp4a (bài 3.2 Lab 3)
//
// Mỗi kernel dưới đây là một mốc (milestone) của project. Chạy
//   minillm --mode test --backend gpu
// để kiểm tra TỪNG kernel so với bản CPU trước khi chạy cả model.
#pragma once

#include "common.cuh"
#include "cpu_backend.h"

// ================================================================ helpers (cho sẵn)
__device__ __forceinline__ float warp_sum(float v)
{
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}
__device__ __forceinline__ float warp_max(float v)
{
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
    return v;
}
// Reduce trên cả block (blockDim.x là bội của 32, ≤ 1024); mọi thread nhận kết quả.
__device__ float block_reduce(float v, bool is_max)
{
    __shared__ float sh[32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    __syncthreads();
    v = is_max ? warp_max(v) : warp_sum(v);
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    if (warp == 0) {
        v = lane < nw ? sh[lane] : (is_max ? -1e30f : 0.0f);
        v = is_max ? warp_max(v) : warp_sum(v);
        if (lane == 0) sh[0] = v;
    }
    __syncthreads();
    return sh[0];
}

// ================================================================ M4: RMSNorm
// TODO(M4): một block (256 thread) chuẩn hóa vector n phần tử:
//   ss = Σ x² (grid-stride theo threadIdx.x, rồi block_reduce(ss, false))
//   inv = rsqrtf(ss / n + 1e-5f);   o[i] = w[i] * x[i] * inv
//   (o có thể trùng x.)
__global__ void k_rmsnorm(float* o, const float* x, const float* w, int n)
{
    //>>>
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += x[i] * x[i];
    ss = block_reduce(ss, false);
    const float inv = rsqrtf(ss / n + 1e-5f);
    for (int i = threadIdx.x; i < n; i += blockDim.x) o[i] = w[i] * (x[i] * inv);
    //<<<
}

// ================================================================ M5: matvec fp32
// TODO(M5): một warp một hàng (block 256 = 8 hàng). out[row] = W[row] . x
//   cols chia hết cho 32. (bài 2.8 Lab 3, g2_warp_per_row)
__global__ void k_matvec_f32(float* out, const float* __restrict__ W, const float* __restrict__ x, int rows, int cols)
{
    //>>>
    const int lane = threadIdx.x & 31, row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= rows) return;
    const float* w = W + size_t(row) * cols;
    float acc = 0.0f;
    for (int k = lane; k < cols; k += 32) acc += w[k] * x[k];
    acc = warp_sum(acc);
    if (lane == 0) out[row] = acc;
    //<<<
}

// ================================================================ M6: quantize activation + matvec Q8
// TODO(M6a): quantize x (n phần tử) sang Q8. Mỗi warp lo một khối 32 phần tử,
//   lane j <-> phần tử j:  amax = warp_max(|v|) (warp_max trả kết quả cho lane 0,
//   dùng __shfl_sync(0xffffffff, amax, 0) để phát cho cả warp);
//   d = amax/127;  q = rintf(v / d) (nếu d = 0 thì q = 0);  lane 0 ghi y[b].d.
__global__ void k_quantize_q8(BlockQ8* y, const float* x, int n)
{
    const int lane = threadIdx.x & 31, b = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (b >= n / QK) return;
    //>>>
    const float v = x[b * QK + lane];
    float amax = warp_max(fabsf(v));
    amax = __shfl_sync(0xffffffffu, amax, 0);
    const float d = amax / 127.0f;
    y[b].qs[lane] = (int8_t)(d != 0.0f ? rintf(v / d) : 0.0f);
    if (lane == 0) y[b].d = d;
    //<<<
}

// TODO(M6b): warp một hàng; lane xử lý các khối b = lane, lane+32, ...; mỗi khối 8 lệnh
//   __dp4a; acc += W.d * xq.d * s. (bài 3.2 Lab 3, k_q8_dp4a)
__global__ void k_matvec_q8(float* out, const BlockQ8* __restrict__ W, const BlockQ8* __restrict__ xq, int rows, int cols)
{
    const int lane = threadIdx.x & 31, row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= rows) return;
    const int nb = cols / QK;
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
    if (lane == 0) out[row] = acc;
}

// ================================================================ M7: RoPE
// TODO(M7): xoay từng cặp (v[i], v[i+1]) với i chẵn, i < n. Mỗi thread một cặp:
//   hd = i % head_size;  freq = 1 / 10000^(hd / head_size)  (dùng powf)
//   a = pos * freq;  (v0, v1) -> (v0 cos a - v1 sin a,  v0 sin a + v1 cos a)
//   Dùng sincosf / powf thường (KHÔNG dùng __sinf: sai số lớn khi pos lớn).
//   pos được đọc từ bộ nhớ GPU (*ppos) chứ không truyền theo giá trị: nhờ vậy cả bước
//   decode capture được vào MỘT CUDA graph rồi phát lại cho mọi token (mốc M10).
__global__ void k_rope(float* v, int n, int head_size, const int* ppos)
{
    const int i = 2 * (blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    const int pos = *ppos;
    //>>>
    const int hd = i % head_size;
    const float freq = 1.0f / powf(10000.0f, float(hd) / head_size);
    float s, c;
    sincosf(pos * freq, &s, &c);
    const float v0 = v[i], v1 = v[i + 1];
    v[i] = v0 * c - v1 * s;
    v[i + 1] = v0 * s + v1 * c;
    //<<<
}

// ================================================================ M8: attention (decode, 1 token)
// Một block một head. Shared memory động: seq_len float cho điểm attention.
// pos đọc từ *ppos (xem M7).
// TODO(M8):
//   1. for t = tid; t <= pos; t += blockDim: score[t] = q_h . k_t / sqrt(hs)
//      (k_t = kcache + t*kv_dim + kvh*hs, kvh = h / group)
//   2. mx = block_reduce(max cục bộ, true); score[t] = expf(score[t] - mx); sum = block_reduce(tổng, false)
//   3. for i = tid; i < hs; i += blockDim: out_h[i] = Σ_t score[t] * v_t[i] / sum
__global__ void k_attention(float* out, const float* q, const float* kcache, const float* vcache, const int* ppos,
                            int hs, int kv_dim, int group)
{
    extern __shared__ float score[];
    const int pos = *ppos;
    const int h = blockIdx.x, kvh = h / group;
    const float* qh = q + h * hs;
    //>>>
    const float scale = rsqrtf(float(hs));
    float mx = -1e30f;
    for (int t = threadIdx.x; t <= pos; t += blockDim.x) {
        const float* k = kcache + size_t(t) * kv_dim + kvh * hs;
        float s = 0.0f;
        for (int i = 0; i < hs; ++i) s += qh[i] * k[i];
        s *= scale;
        score[t] = s;
        mx = fmaxf(mx, s);
    }
    mx = block_reduce(mx, true);
    float sum = 0.0f;
    for (int t = threadIdx.x; t <= pos; t += blockDim.x) {
        const float e = expf(score[t] - mx);
        score[t] = e;
        sum += e;
    }
    sum = block_reduce(sum, false);   // có __syncthreads bên trong: score[] đã ghi xong
    const float inv = 1.0f / sum;
    for (int i = threadIdx.x; i < hs; i += blockDim.x) {
        float acc = 0.0f;
        for (int t = 0; t <= pos; ++t) acc += score[t] * vcache[size_t(t) * kv_dim + kvh * hs + i];
        out[h * hs + i] = acc * inv;
    }
    //<<<
}

// ================================================================ M9: SwiGLU + residual
// TODO(M9a): a[i] = silu(a[i]) * b[i],  silu(g) = g / (1 + expf(-g))
__global__ void k_swiglu(float* a, const float* b, int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    //>>>
    if (i < n) {
        const float g = a[i];
        a[i] = g / (1.0f + expf(-g)) * b[i];
    }
    //<<<
}

// TODO(M9b): x[i] += y[i]
__global__ void k_add(float* x, const float* y, int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    //>>>
    if (i < n) x[i] += y[i];
    //<<<
}

// ================================================================ kernel phụ (cho sẵn)
// tp = {token, pos} nằm trên GPU.
__global__ void k_embed(float* x, const float* tok_emb, int d, const int* tp)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < d) x[i] = tok_emb[size_t(tp[0]) * d + i];
}
// Ghi k, v của token hiện tại vào KV cache tại vị trí pos.
__global__ void k_store_kv(float* kc, float* vc, const float* k, const float* v, int kv, const int* tp)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < kv) {
        kc[size_t(tp[1]) * kv + i] = k[i];
        vc[size_t(tp[1]) * kv + i] = v[i];
    }
}

// ================================================================ engine (cho sẵn)
struct GpuMat {
    float* f = nullptr;
    BlockQ8* q = nullptr;
    int rows = 0, cols = 0;
};

struct GpuEngine {
    Config c{};
    bool q8 = false;
    float *tok_emb = nullptr, *rms_att = nullptr, *rms_ffn = nullptr, *rms_final = nullptr;
    std::vector<GpuMat> wq, wk, wv, wo, w1, w2, w3;
    GpuMat wcls;
    float *x, *xb, *xb2, *hb, *hb2, *q, *ktmp, *vtmp, *logits, *kcache, *vcache;
    BlockQ8* xq;
    float* h_logits = nullptr;   // pinned: để memcpy logits nằm được trong graph
    int* h_tp = nullptr;         // pinned {token, pos}
    int* d_tp = nullptr;         // bản trên GPU mà kernel đọc
    double bytes = 0;
    cudaStream_t s = nullptr;
    bool use_graph = false;      // M10
    cudaGraphExec_t graph = nullptr;

    template <class T>
    static T* upload(const T* src, size_t n)
    {
        T* p = nullptr;
        CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
        CUDA_CHECK(cudaMemcpy(p, src, n * sizeof(T), cudaMemcpyHostToDevice));
        return p;
    }

    GpuMat make_mat(const float* p, int rows, int cols)
    {
        GpuMat m;
        m.rows = rows;
        m.cols = cols;
        if (q8) {
            std::vector<BlockQ8> tmp(size_t(rows) * cols / QK);
#pragma omp parallel for schedule(static)
            for (int r = 0; r < rows; ++r) quantize_row_q8(p + size_t(r) * cols, &tmp[size_t(r) * cols / QK], cols);
            m.q = upload(tmp.data(), tmp.size());
            bytes += double(tmp.size()) * sizeof(BlockQ8);
        } else {
            m.f = upload(p, size_t(rows) * cols);
            bytes += 4.0 * rows * cols;
        }
        return m;
    }

    void init(const Model& model, bool use_q8)
    {
        c = model.c;
        q8 = use_q8;
        const int d = c.dim, h = c.hidden_dim, kv = c.kv_dim(), L = c.n_layers;
        const Weights& w = model.w;
        tok_emb = upload(w.tok_emb, size_t(c.vocab_size) * d);
        rms_att = upload(w.rms_att, size_t(L) * d);
        rms_ffn = upload(w.rms_ffn, size_t(L) * d);
        rms_final = upload(w.rms_final, size_t(d));
        for (int l = 0; l < L; ++l) {
            wq.push_back(make_mat(w.wq + size_t(l) * d * d, d, d));
            wk.push_back(make_mat(w.wk + size_t(l) * kv * d, kv, d));
            wv.push_back(make_mat(w.wv + size_t(l) * kv * d, kv, d));
            wo.push_back(make_mat(w.wo + size_t(l) * d * d, d, d));
            w1.push_back(make_mat(w.w1 + size_t(l) * h * d, h, d));
            w2.push_back(make_mat(w.w2 + size_t(l) * d * h, d, h));
            w3.push_back(make_mat(w.w3 + size_t(l) * h * d, h, d));
        }
        wcls = make_mat(w.wcls, c.vocab_size, d);
        for (float** p : {&x, &xb, &xb2, &q}) CUDA_CHECK(cudaMalloc(p, d * sizeof(float)));
        for (float** p : {&ktmp, &vtmp}) CUDA_CHECK(cudaMalloc(p, kv * sizeof(float)));
        for (float** p : {&hb, &hb2}) CUDA_CHECK(cudaMalloc(p, h * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_tp, 2 * sizeof(int)));
        CUDA_CHECK(cudaMallocHost(&h_tp, 2 * sizeof(int)));
        CUDA_CHECK(cudaMallocHost(&h_logits, c.vocab_size * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&logits, c.vocab_size * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&kcache, size_t(L) * c.seq_len * kv * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&vcache, size_t(L) * c.seq_len * kv * sizeof(float)));
        CUDA_CHECK(cudaMemset(kcache, 0, size_t(L) * c.seq_len * kv * sizeof(float)));
        CUDA_CHECK(cudaMemset(vcache, 0, size_t(L) * c.seq_len * kv * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&xq, std::max(d, h) / QK * sizeof(BlockQ8)));
        CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    }

    void matvec(float* out, const GpuMat& W, const float* in)
    {
        const unsigned grid = div_up(W.rows, 8);
        if (!q8) {
            k_matvec_f32<<<grid, 256, 0, s>>>(out, W.f, in, W.rows, W.cols);
        } else {
            const int nb = W.cols / QK;
            k_quantize_q8<<<div_up(nb, 8), 256, 0, s>>>(xq, in, W.cols);
            k_matvec_q8<<<grid, 256, 0, s>>>(out, W.q, xq, W.rows, W.cols);
        }
    }

    // Xếp toàn bộ một bước decode vào stream. Không có tham số nào phụ thuộc token/pos
    // ở phía host -> chuỗi lệnh này giống hệt nhau mọi token -> capture được thành graph.
    void enqueue_step()
    {
        const int d = c.dim, h = c.hidden_dim, kv = c.kv_dim(), hs = c.head_size();
        const int* pos = d_tp + 1;
        CUDA_CHECK(cudaMemcpyAsync(d_tp, h_tp, 2 * sizeof(int), cudaMemcpyHostToDevice, s));
        k_embed<<<div_up(d, 256), 256, 0, s>>>(x, tok_emb, d, d_tp);
        for (int l = 0; l < c.n_layers; ++l) {
            float* kc = kcache + size_t(l) * c.seq_len * kv;
            float* vc = vcache + size_t(l) * c.seq_len * kv;
            k_rmsnorm<<<1, 256, 0, s>>>(xb, x, rms_att + size_t(l) * d, d);
            matvec(q, wq[l], xb);
            matvec(ktmp, wk[l], xb);
            matvec(vtmp, wv[l], xb);
            k_rope<<<div_up(d / 2, 128), 128, 0, s>>>(q, d, hs, pos);
            k_rope<<<div_up(kv / 2, 128), 128, 0, s>>>(ktmp, kv, hs, pos);
            k_store_kv<<<div_up(kv, 256), 256, 0, s>>>(kc, vc, ktmp, vtmp, kv, d_tp);
            k_attention<<<c.n_heads, 128, c.seq_len * sizeof(float), s>>>(xb, q, kc, vc, pos, hs, kv,
                                                                          c.n_heads / c.n_kv_heads);
            matvec(xb2, wo[l], xb);
            k_add<<<div_up(d, 256), 256, 0, s>>>(x, xb2, d);
            k_rmsnorm<<<1, 256, 0, s>>>(xb, x, rms_ffn + size_t(l) * d, d);
            matvec(hb, w1[l], xb);
            matvec(hb2, w3[l], xb);
            k_swiglu<<<div_up(h, 256), 256, 0, s>>>(hb, hb2, h);
            matvec(xb, w2[l], hb);
            k_add<<<div_up(d, 256), 256, 0, s>>>(x, xb, d);
        }
        k_rmsnorm<<<1, 256, 0, s>>>(x, x, rms_final, d);
        matvec(logits, wcls, x);
        CUDA_CHECK(cudaMemcpyAsync(h_logits, logits, c.vocab_size * sizeof(float), cudaMemcpyDeviceToHost, s));
    }

    float* forward(int token, int pos)
    {
        h_tp[0] = token;
        h_tp[1] = pos;
        if (!use_graph) {
            enqueue_step();
        } else {
            // M10: lần đầu capture cả bước thành graph; các lần sau chỉ một lệnh launch.
            if (!graph) {
                cudaGraph_t g;
                CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
                enqueue_step();
                CUDA_CHECK(cudaStreamEndCapture(s, &g));
                CUDA_CHECK(cudaGraphInstantiate(&graph, g, 0));
                CUDA_CHECK(cudaGraphDestroy(g));
            }
            CUDA_CHECK(cudaGraphLaunch(graph, s));
        }
        CUDA_CHECK(cudaStreamSynchronize(s));
        CUDA_CHECK(cudaGetLastError());
        return h_logits;
    }

    // Số lệnh (kernel + memcpy) mỗi token, để so với bài 2.5 Lab 3.
    //   mỗi layer: 7 matvec (x2 nếu q8 vì có kernel quantize) + 2 rmsnorm + 2 rope + store_kv
    //              + attention + 2 add + swiglu = 9 lệnh không phải matvec
    //   cộng: copy {token,pos}, embed, rmsnorm cuối, matvec classifier, copy logits.
    int launches_per_token() const { return c.n_layers * ((q8 ? 14 : 7) + 9) + 2 + 1 + (q8 ? 2 : 1) + 1; }
};
