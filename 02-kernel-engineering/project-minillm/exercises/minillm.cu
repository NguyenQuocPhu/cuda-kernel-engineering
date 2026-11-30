// minillm.cu — mini LLM inference engine: CPU (ref / AVX2 / Q8) và GPU (fp32 / Q8)  ★ PROJECT
//
// ■ BỐI CẢNH
//   Gom mọi thứ của chương 2–3 vào một engine chạy được model thật (stories15M, kiến trúc
//   Llama: RMSNorm, RoPE, attention có KV cache, SwiGLU). Mỗi kernel bạn đã luyện ở các
//   lab trở thành một "mốc" (milestone) của engine.
//
// ■ ĐỀ BÀI — các mốc, làm theo thứ tự
//   CPU (cpu_backend.h)      M2  matvec_fast (AVX2 + OpenMP, bài 3.1 Lab 3)
//                            M3  matvec_q8   (Q8 x Q8, bài 3.2 Lab 2)
//   GPU (gpu_backend.cuh)    M4  k_rmsnorm        M5  k_matvec_f32 (bài 2.8 Lab 3)
//                            M6a k_quantize_q8    M6b k_matvec_q8 (bài 3.2 Lab 3)
//                            M7  k_rope           M8  k_attention
//                            M9a k_swiglu         M9b k_add
//                            M10 CUDA graph cho mỗi bước decode (--graph 1, bài 2.5 Lab 3)
//   File này không có TODO.
//
// ■ XONG KHI
//   - test: mọi kernel OK.   check: mọi backend khớp ref.   generate: ra văn bản đọc được.
//   - bench: bạn ghi được token/s của từng backend và GB/s hiệu dụng.
//
// ■ CHẠY (target trong lab runner hoặc build.ps1)
//   test     : kiểm tra TỪNG kernel so với bản tham chiếu — chạy đầu tiên!
//   check    : chạy cả model trên backend đã chọn VÀ trên ref, so logits từng bước
//   bench    : đo token/s, ms/token, GB/s hiệu dụng của bước decode
//   generate : sinh văn bản (cần model thật + tokenizer, xem get_model.ps1)
//   minillm <model.bin | random:tiny|small|medium> [tùy chọn]
//     --backend ref|cpu|cpu-q8|gpu|gpu-q8   --mode generate|bench|check|test
//     -z tokenizer.bin  -p "prompt"  -n số token  -t temperature  --topp 0.9  --seed 42
//     --graph 1   (backend GPU: capture mỗi bước decode thành CUDA graph — mốc M10)

#include "gpu_backend.cuh"
#include <memory>
#include <random>
#include <string>

// ---------------------------------------------------------------- backend chung
struct Backend {
    std::string name;
    std::unique_ptr<CpuEngine> cpu;
    std::unique_ptr<GpuEngine> gpu;
    float* forward(int tok, int pos) { return cpu ? cpu->forward(tok, pos) : gpu->forward(tok, pos); }
    double weight_bytes() const { return cpu ? cpu->weight_bytes() : gpu->bytes; }
};

static Backend make_backend(const std::string& name, const Model& m, bool graph = false)
{
    Backend b;
    b.name = name;
    if (name == "ref" || name == "cpu" || name == "cpu-q8") {
        b.cpu = std::make_unique<CpuEngine>();
        b.cpu->init(m, name == "ref" ? CpuMode::Ref : name == "cpu" ? CpuMode::Fast : CpuMode::Q8);
    } else if (name == "gpu" || name == "gpu-q8") {
        b.gpu = std::make_unique<GpuEngine>();
        b.gpu->init(m, name == "gpu-q8");
        b.gpu->use_graph = graph;
    } else {
        std::fprintf(stderr, "backend khong hop le: %s\n", name.c_str());
        std::exit(1);
    }
    return b;
}

// ---------------------------------------------------------------- test từng kernel
static std::mt19937 g_rng(7);
static std::vector<float> rnd(size_t n, float scale = 1.0f)
{
    std::normal_distribution<float> g(0.0f, scale);
    std::vector<float> v(n);
    for (auto& x : v) x = g(g_rng);
    return v;
}
static double max_rel(const std::vector<float>& a, const std::vector<float>& b)
{
    double e = 0, m = 1e-12;
    for (size_t i = 0; i < a.size(); ++i) { e = std::max(e, double(std::fabs(a[i] - b[i]))); m = std::max(m, double(std::fabs(b[i]))); }
    return e / m;
}
template <class T> static T* dev(const std::vector<T>& h)
{
    T* p;
    CUDA_CHECK(cudaMalloc(&p, h.size() * sizeof(T)));
    CUDA_CHECK(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}
template <class T> static std::vector<T> host(const T* d, size_t n)
{
    std::vector<T> h(n);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}
static int report(const char* name, double err, double tol)
{
    std::printf("  %-28s rel err %9.2e   %s\n", name, err, err <= tol ? "OK" : "FAIL");
    return err <= tol ? 0 : 1;
}

static int run_tests()
{
    int fails = 0;
    const int rows = 1000, cols = 768, hs = 64, nh = 8, kvh = 4, pos = 37, seq = 64;
    const int kv = kvh * hs, d = nh * hs;
    std::printf("[CPU]\n");
    {
        auto W = rnd(size_t(rows) * cols), x = rnd(cols);
        std::vector<float> ref(rows), got(rows);
        matvec_ref(ref.data(), W.data(), x.data(), rows, cols);
        matvec_fast(got.data(), W.data(), x.data(), rows, cols);
        fails += report("M2 matvec_fast (AVX2+OMP)", max_rel(got, ref), 1e-4);
        std::vector<BlockQ8> Wq(size_t(rows) * cols / QK), xq(cols / QK);
        for (int r = 0; r < rows; ++r) quantize_row_q8(&W[size_t(r) * cols], &Wq[size_t(r) * cols / QK], cols);
        quantize_row_q8(x.data(), xq.data(), cols);
        std::fill(got.begin(), got.end(), 0.0f);
        matvec_q8(got.data(), Wq.data(), xq.data(), rows, cols);
        fails += report("M3 matvec_q8 (int8 dot)", max_rel(got, ref), 3e-2);
    }
    std::printf("[GPU]\n");
    {   // M4 rmsnorm
        auto x = rnd(d), w = rnd(d);
        std::vector<float> ref(d);
        CpuEngine::rmsnorm(ref.data(), x.data(), w.data(), d);
        float *dx = dev(x), *dw = dev(w);
        k_rmsnorm<<<1, 256>>>(dx, dx, dw, d);
        fails += report("M4 k_rmsnorm", max_rel(host(dx, d), ref), 1e-5);
        cudaFree(dx); cudaFree(dw);
    }
    {   // M5, M6
        auto W = rnd(size_t(rows) * cols), x = rnd(cols);
        std::vector<float> ref(rows);
        matvec_ref(ref.data(), W.data(), x.data(), rows, cols);
        float *dW = dev(W), *dx = dev(x), *dy;
        CUDA_CHECK(cudaMalloc(&dy, rows * 4));
        CUDA_CHECK(cudaMemset(dy, 0, rows * 4));
        k_matvec_f32<<<div_up(rows, 8), 256>>>(dy, dW, dx, rows, cols);
        fails += report("M5 k_matvec_f32", max_rel(host(dy, rows), ref), 1e-4);

        std::vector<BlockQ8> xq_ref(cols / QK), Wq(size_t(rows) * cols / QK);
        quantize_row_q8(x.data(), xq_ref.data(), cols);
        BlockQ8* dxq;
        CUDA_CHECK(cudaMalloc(&dxq, xq_ref.size() * sizeof(BlockQ8)));
        CUDA_CHECK(cudaMemset(dxq, 0, xq_ref.size() * sizeof(BlockQ8)));
        k_quantize_q8<<<div_up(cols / QK, 8), 256>>>(dxq, dx, cols);
        auto xq_got = host(dxq, xq_ref.size());
        std::vector<float> a(cols), b(cols);
        for (int i = 0; i < cols; ++i) {
            a[i] = xq_got[i / QK].d * xq_got[i / QK].qs[i % QK];
            b[i] = xq_ref[i / QK].d * xq_ref[i / QK].qs[i % QK];
        }
        fails += report("M6a k_quantize_q8", max_rel(a, b), 1e-5);

        for (int r = 0; r < rows; ++r) quantize_row_q8(&W[size_t(r) * cols], &Wq[size_t(r) * cols / QK], cols);
        BlockQ8* dWq = dev(Wq);
        CUDA_CHECK(cudaMemcpy(dxq, xq_ref.data(), xq_ref.size() * sizeof(BlockQ8), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(dy, 0, rows * 4));
        k_matvec_q8<<<div_up(rows, 8), 256>>>(dy, dWq, dxq, rows, cols);
        fails += report("M6b k_matvec_q8 (dp4a)", max_rel(host(dy, rows), ref), 3e-2);
        for (void* p : {(void*)dW, (void*)dx, (void*)dy, (void*)dxq, (void*)dWq}) cudaFree(p);
    }
    {   // M7 rope
        auto v = rnd(d);
        auto ref = v;
        CpuEngine::rope(ref.data(), d, hs, 200);
        float* dv = dev(v);
        int* dpos = dev(std::vector<int>{200});
        k_rope<<<div_up(d / 2, 128), 128>>>(dv, d, hs, dpos);
        fails += report("M7 k_rope (pos 200)", max_rel(host(dv, d), ref), 1e-4);
        cudaFree(dv);
        cudaFree(dpos);
    }
    {   // M8 attention
        auto q = rnd(d), kc = rnd(size_t(seq) * kv), vc = rnd(size_t(seq) * kv);
        std::vector<float> ref(d, 0.0f), sc(pos + 1);
        const int group = nh / kvh;
        for (int h = 0; h < nh; ++h) {
            float mx = -1e30f, sum = 0;
            for (int t = 0; t <= pos; ++t) {
                float s = 0;
                for (int i = 0; i < hs; ++i) s += q[h * hs + i] * kc[size_t(t) * kv + (h / group) * hs + i];
                sc[t] = s / std::sqrt(float(hs));
                mx = std::max(mx, sc[t]);
            }
            for (int t = 0; t <= pos; ++t) { sc[t] = std::exp(sc[t] - mx); sum += sc[t]; }
            for (int t = 0; t <= pos; ++t)
                for (int i = 0; i < hs; ++i) ref[h * hs + i] += sc[t] / sum * vc[size_t(t) * kv + (h / group) * hs + i];
        }
        float *dq = dev(q), *dk = dev(kc), *dvv = dev(vc), *dout;
        int* dpos = dev(std::vector<int>{pos});
        CUDA_CHECK(cudaMalloc(&dout, d * 4));
        CUDA_CHECK(cudaMemset(dout, 0, d * 4));
        k_attention<<<nh, 128, seq * sizeof(float)>>>(dout, dq, dk, dvv, dpos, hs, kv, group);
        fails += report("M8 k_attention (GQA)", max_rel(host(dout, d), ref), 1e-4);
        for (void* p : {(void*)dq, (void*)dk, (void*)dvv, (void*)dout, (void*)dpos}) cudaFree(p);
    }
    {   // M9
        const int n = 3000;
        auto a = rnd(n), b = rnd(n);
        std::vector<float> ref(n), ref2(n);
        for (int i = 0; i < n; ++i) { ref[i] = a[i] / (1 + std::exp(-a[i])) * b[i]; ref2[i] = a[i] + b[i]; }
        float *da = dev(a), *db = dev(b);
        k_swiglu<<<div_up(n, 256), 256>>>(da, db, n);
        fails += report("M9a k_swiglu", max_rel(host(da, n), ref), 1e-5);
        CUDA_CHECK(cudaMemcpy(da, a.data(), n * 4, cudaMemcpyHostToDevice));
        k_add<<<div_up(n, 256), 256>>>(da, db, n);
        fails += report("M9b k_add", max_rel(host(da, n), ref2), 1e-6);
        cudaFree(da); cudaFree(db);
    }
    std::printf("\n%s (%d FAIL)\n", fails ? "Con kernel chua dung." : "Tat ca kernel deu dung.", fails);
    return fails;
}

// ---------------------------------------------------------------- main
int main(int argc, char** argv)
{
    if (argc < 2) {
        std::printf("Dung: minillm <model.bin|random:tiny|random:small|random:medium> [--backend gpu] [--mode generate]\n"
                    "      minillm test   (kiem tra tung kernel)\n");
        return 1;
    }
    std::string model_path = argv[1], backend = "gpu", mode = "generate", tok_path = "tokenizer.bin";
    std::string prompt = "Once upon a time";
    int steps = 128;
    bool graph = false;
    float temp = 0.8f, topp = 0.9f;
    uint64_t seed = 42;
    for (int i = 2; i + 1 < argc; i += 2) {
        std::string k = argv[i], v = argv[i + 1];
        if (k == "--backend") backend = v;
        else if (k == "--mode") mode = v;
        else if (k == "-z") tok_path = v;
        else if (k == "-p") prompt = v;
        else if (k == "-n") steps = std::atoi(v.c_str());
        else if (k == "-t") temp = float(std::atof(v.c_str()));
        else if (k == "--topp") topp = float(std::atof(v.c_str()));
        else if (k == "--seed") seed = std::strtoull(v.c_str(), nullptr, 10);
        else if (k == "--graph") graph = v == "1";
        else { std::fprintf(stderr, "tuy chon la: %s\n", k.c_str()); return 1; }
    }
    if (model_path == "test" || mode == "test") return run_tests();

    Model model;
    const bool random = model_path.rfind("random:", 0) == 0;
    if (random ? !random_model(model_path.substr(7), model) : !load_checkpoint(model_path.c_str(), model)) {
        std::fprintf(stderr, "Khong tai duoc model %s\n", model_path.c_str());
        return 1;
    }
    const Config& c = model.c;
    steps = std::min(steps, c.seq_len);
    std::printf("model   : %s  (dim %d, hidden %d, %d layer, %d head, %d kv head, vocab %d, ctx %d, ~%.0fM tham so)\n",
                model.name.c_str(), c.dim, c.hidden_dim, c.n_layers, c.n_heads, c.n_kv_heads, c.vocab_size, c.seq_len,
                model.params() / 1e6);

    Backend be = make_backend(backend, model, graph);
    std::printf("backend : %s%s  (weight doc moi token: %.1f MB)\n", backend.c_str(), graph ? " + CUDA graph" : "",
                be.weight_bytes() / 1e6);

    if (mode == "check") {
        // Chạy backend đã chọn và ref trên CÙNG chuỗi token, so logits từng bước.
        Backend ref = make_backend("ref", model);
        const bool q = backend.find("q8") != std::string::npos;
        const int n = std::min(16, c.seq_len);
        int agree = 0, tok = 1;
        double worst = 0;
        std::printf("\n%5s %8s %8s %12s\n", "pos", "top1 ref", "top1 be", "rel err");
        for (int pos = 0; pos < n; ++pos) {
            const float* pr = ref.forward(tok, pos);
            std::vector<float> lr(pr, pr + c.vocab_size);
            const float* pb = be.forward(tok, pos);
            std::vector<float> lb(pb, pb + c.vocab_size);
            const int tr = int(std::max_element(lr.begin(), lr.end()) - lr.begin());
            const int tb = int(std::max_element(lb.begin(), lb.end()) - lb.begin());
            const double e = max_rel(lb, lr);
            worst = std::max(worst, e);
            agree += tr == tb;
            std::printf("%5d %8d %8d %12.2e\n", pos, tr, tb, e);
            tok = tr;   // cả hai đi theo token của ref để không lệch nhau
        }
        const bool ok = q ? (agree >= n * 3 / 4 && worst < 0.15) : (agree == n && worst < 1e-3);
        std::printf("\ntop-1 trung %d/%d, rel err lon nhat %.2e -> %s\n", agree, n, worst, ok ? "OK" : "FAIL");
        return ok ? 0 : 1;
    }

    Sampler sampler;
    sampler.temperature = temp;
    sampler.topp = topp;
    sampler.state = seed;

    if (mode == "bench") {
        const int warm = 4, n = std::min(steps, c.seq_len - warm);
        int tok = 1;
        std::vector<float> lg(c.vocab_size);
        for (int pos = 0; pos < warm; ++pos) be.forward(tok, pos);
        HostTimer t;
        for (int pos = warm; pos < warm + n; ++pos) {
            const float* l = be.forward(tok, pos);
            tok = int(std::max_element(l, l + c.vocab_size) - l);
        }
        const double ms = t.ms() / n;
        std::printf("\ndecode  : %d token, %.2f ms/token, %.1f token/s\n", n, ms, 1000.0 / ms);
        std::printf("bang thong hieu dung (weight/ms): %.1f GB/s\n", be.weight_bytes() / (ms * 1e-3) / 1e9);
        if (be.gpu)
            std::printf("kernel launch / token: ~%d (bai 2.5 Lab 3: moi launch ~7 us -> ~%.2f ms/token chi cho launch)\n",
                        be.gpu->launches_per_token(), be.gpu->launches_per_token() * 0.0073);
        return 0;
    }

    // ---- generate ----
    Tokenizer tk;
    if (random || !tk.load(tok_path.c_str(), c.vocab_size)) {
        std::fprintf(stderr, "Can model that va tokenizer (-z %s) de sinh van ban. Dung --mode bench/check voi random:*\n",
                     tok_path.c_str());
        return 1;
    }
    std::vector<int> ptoks = tk.encode(prompt, true);
    std::printf("prompt  : %zu token\n\n", ptoks.size());
    int tok = ptoks[0];
    HostTimer t;
    double t_first = 0;
    int generated = 0;
    for (int pos = 0; pos < steps; ++pos) {
        float* l = be.forward(tok, pos);
        int next;
        if (pos + 1 < int(ptoks.size())) next = ptoks[pos + 1];
        else {
            std::vector<float> lg(l, l + c.vocab_size);
            next = sampler.sample(lg);
            ++generated;
        }
        if (next == 1) break;   // BOS = kết thúc câu chuyện
        std::string piece = tk.decode(tok, next);
        std::printf("%s", piece.c_str());
        std::fflush(stdout);
        if (pos == 0) t_first = t.ms();
        tok = next;
    }
    const double total = t.ms();
    std::printf("\n\n[%d token sinh ra, %.1f token/s, token dau sau %.1f ms]\n", generated,
                generated / std::max(1e-9, (total - t_first) / 1000.0), t_first);
    return 0;
}
