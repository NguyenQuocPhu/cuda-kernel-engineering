// model.h — cấu hình, weight, tokenizer và sampler của mini-LLM
//
// Định dạng checkpoint: file .bin kiểu llama2.c
//   header: 7 int32  {dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len}
//           vocab_size < 0 nghĩa là lớp classifier KHÔNG dùng chung với embedding
//   sau đó: các mảng float32 theo thứ tự trong load_checkpoint() bên dưới.
// Tokenizer: file tokenizer.bin kiểu llama2.c (vocab 32000 của Llama 2).
//
// File này chạy trên CPU và không có TODO.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

struct Config {
    int dim;         // kích thước hidden (d_model)
    int hidden_dim;  // kích thước FFN
    int n_layers;
    int n_heads;
    int n_kv_heads;  // < n_heads nghĩa là grouped-query attention
    int vocab_size;
    int seq_len;     // độ dài ngữ cảnh tối đa
    int head_size() const { return dim / n_heads; }
    int kv_dim() const { return dim * n_kv_heads / n_heads; }
};

// Mọi con trỏ trỏ vào Model::data (fp32, row-major [out][in]).
struct Weights {
    float* tok_emb;    // [vocab][dim]
    float* rms_att;    // [L][dim]
    float* wq;         // [L][dim][dim]
    float* wk;         // [L][kv_dim][dim]
    float* wv;         // [L][kv_dim][dim]
    float* wo;         // [L][dim][dim]
    float* rms_ffn;    // [L][dim]
    float* w1;         // [L][hidden][dim]   gate
    float* w2;         // [L][dim][hidden]   down
    float* w3;         // [L][hidden][dim]   up
    float* rms_final;  // [dim]
    float* wcls;       // [vocab][dim]
};

struct Model {
    Config c{};
    std::vector<float> data;
    Weights w{};
    std::string name;

    // Tổng số byte weight phải đọc cho MỘT token (fp32), không tính embedding.
    double bytes_per_token_f32() const
    {
        const double d = c.dim, h = c.hidden_dim, kv = c.kv_dim(), L = c.n_layers;
        return 4.0 * (L * (2 * d * d + 2 * d * kv + 3 * d * h) + double(c.vocab_size) * d);
    }
    double params() const { return bytes_per_token_f32() / 4.0 + double(c.vocab_size) * c.dim; }
};

static void map_weights(Model& m, bool shared_cls)
{
    const Config& c = m.c;
    const size_t d = c.dim, h = c.hidden_dim, kv = c.kv_dim(), L = c.n_layers, hs = c.head_size();
    float* p = m.data.data();
    Weights& w = m.w;
    w.tok_emb = p;   p += size_t(c.vocab_size) * d;
    w.rms_att = p;   p += L * d;
    w.wq = p;        p += L * d * d;
    w.wk = p;        p += L * kv * d;
    w.wv = p;        p += L * kv * d;
    w.wo = p;        p += L * d * d;
    w.rms_ffn = p;   p += L * d;
    w.w1 = p;        p += L * h * d;
    w.w2 = p;        p += L * d * h;
    w.w3 = p;        p += L * h * d;
    w.rms_final = p; p += d;
    p += size_t(c.seq_len) * hs / 2;   // freq_cis_real (không dùng: RoPE tính trực tiếp)
    p += size_t(c.seq_len) * hs / 2;   // freq_cis_imag
    w.wcls = shared_cls ? w.tok_emb : p;
}

static size_t floats_needed(const Config& c, bool shared_cls)
{
    const size_t d = c.dim, h = c.hidden_dim, kv = c.kv_dim(), L = c.n_layers, hs = c.head_size();
    size_t n = size_t(c.vocab_size) * d + L * d + L * d * d + 2 * L * kv * d + L * d * d + L * d + 3 * L * h * d + d +
               size_t(c.seq_len) * hs;
    if (!shared_cls) n += size_t(c.vocab_size) * d;
    return n;
}

static bool load_checkpoint(const char* path, Model& m)
{
    FILE* f = std::fopen(path, "rb");
    if (!f) { std::fprintf(stderr, "Khong mo duoc %s\n", path); return false; }
    if (std::fread(&m.c, sizeof(Config), 1, f) != 1) { std::fclose(f); return false; }
    const bool shared = m.c.vocab_size > 0;
    m.c.vocab_size = std::abs(m.c.vocab_size);
    const size_t n = floats_needed(m.c, shared);
    m.data.resize(n);
    const size_t got = std::fread(m.data.data(), sizeof(float), n, f);
    std::fclose(f);
    if (got != n) { std::fprintf(stderr, "File thieu du lieu: %zu / %zu float\n", got, n); return false; }
    map_weights(m, shared);
    m.name = path;
    return true;
}

// Weight ngẫu nhiên để benchmark/kiểm tra mà không cần tải model.
static bool random_model(const std::string& preset, Model& m, uint64_t seed = 1234)
{
    //               dim  hidden L  heads kv  vocab  seq
    if (preset == "tiny")        m.c = {288, 768, 6, 6, 6, 32000, 256};          // ~ stories15M
    else if (preset == "small")  m.c = {768, 2048, 12, 12, 12, 32000, 512};      // ~ 110M
    else if (preset == "medium") m.c = {1536, 4096, 12, 12, 4, 32000, 512};      // ~ 330M, GQA
    else return false;
    m.data.resize(floats_needed(m.c, true));
    uint64_t s = seed;
    auto next = [&] {   // xorshift64* -> [-1, 1)
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        return float((s * 2685821657736338717ULL) >> 40) / float(1 << 23) - 1.0f;
    };
    const float scale = 1.7f / std::sqrt(float(m.c.dim));
    for (float& v : m.data) v = next() * scale;
    map_weights(m, true);
    for (int i = 0; i < m.c.n_layers * m.c.dim; ++i) m.w.rms_att[i] = m.w.rms_ffn[i] = 1.0f;
    for (int i = 0; i < m.c.dim; ++i) m.w.rms_final[i] = 1.0f;
    m.name = "random:" + preset;
    return true;
}

// ---------------------------------------------------------------- tokenizer (BPE, kiểu Llama 2)
struct Tokenizer {
    std::vector<std::string> vocab;
    std::vector<float> scores;
    std::unordered_map<std::string, int> lookup;
    bool loaded = false;

    bool load(const char* path, int vocab_size)
    {
        FILE* f = std::fopen(path, "rb");
        if (!f) return false;
        int max_len = 0;
        if (std::fread(&max_len, sizeof(int), 1, f) != 1) { std::fclose(f); return false; }
        vocab.resize(vocab_size);
        scores.resize(vocab_size);
        for (int i = 0; i < vocab_size; ++i) {
            int len = 0;
            if (std::fread(&scores[i], sizeof(float), 1, f) != 1 || std::fread(&len, sizeof(int), 1, f) != 1) {
                std::fclose(f);
                return false;
            }
            vocab[i].resize(len);
            if (len && std::fread(&vocab[i][0], 1, len, f) != size_t(len)) { std::fclose(f); return false; }
            lookup.emplace(vocab[i], i);
        }
        std::fclose(f);
        loaded = true;
        return true;
    }

    int find(const std::string& s) const
    {
        auto it = lookup.find(s);
        return it == lookup.end() ? -1 : it->second;
    }

    // BPE: bắt đầu từ từng ký tự UTF-8 (hoặc byte <0xXX>), lặp lại việc gộp cặp kề nhau
    // có điểm cao nhất còn nằm trong vocab.
    std::vector<int> encode(const std::string& text, bool bos) const
    {
        std::vector<int> t;
        if (bos) t.push_back(1);
        if (!text.empty()) t.push_back(find(" "));   // tiền tố khoảng trắng của SentencePiece
        for (size_t i = 0; i < text.size();) {
            size_t len = 1;
            const unsigned char c = (unsigned char)text[i];
            if (c >= 0xF0) len = 4; else if (c >= 0xE0) len = 3; else if (c >= 0xC0) len = 2;
            len = std::min(len, text.size() - i);
            const int id = find(text.substr(i, len));
            if (id >= 0) t.push_back(id);
            else for (size_t k = 0; k < len; ++k) t.push_back((unsigned char)text[i + k] + 3);   // byte fallback
            i += len;
        }
        for (;;) {
            float best = -1e10f;
            int best_id = -1, best_i = -1;
            for (size_t i = (bos ? 1 : 0); i + 1 < t.size(); ++i) {
                const int id = find(vocab[t[i]] + vocab[t[i + 1]]);
                if (id >= 0 && scores[id] > best) { best = scores[id]; best_id = id; best_i = int(i); }
            }
            if (best_i < 0) break;
            t[best_i] = best_id;
            t.erase(t.begin() + best_i + 1);
        }
        return t;
    }

    std::string decode(int prev, int tok) const
    {
        std::string p = vocab[tok];
        if (prev == 1 && !p.empty() && p[0] == ' ') p.erase(0, 1);
        unsigned int byte;
        if (p.size() == 6 && std::sscanf(p.c_str(), "<0x%02X>", &byte) == 1) p = std::string(1, char(byte));
        return p;
    }
};

// ---------------------------------------------------------------- sampler
struct Sampler {
    float temperature = 0.0f;   // 0 = greedy
    float topp = 0.9f;
    uint64_t state = 42;

    float rand01()
    {
        state ^= state >> 12; state ^= state << 25; state ^= state >> 27;
        return float((state * 2685821657736338717ULL) >> 40) / float(1 << 24);
    }

    int sample(std::vector<float>& logits)
    {
        const int n = int(logits.size());
        if (temperature <= 0.0f) return int(std::max_element(logits.begin(), logits.end()) - logits.begin());
        float mx = *std::max_element(logits.begin(), logits.end()), sum = 0;
        for (float& v : logits) { v = std::exp((v - mx) / temperature); sum += v; }
        std::vector<std::pair<float, int>> c;
        c.reserve(n);
        const float cutoff = (1.0f - topp) / (n - 1);
        for (int i = 0; i < n; ++i) if (logits[i] / sum >= cutoff) c.push_back({logits[i] / sum, i});
        std::sort(c.begin(), c.end(), [](auto& a, auto& b) { return a.first > b.first; });
        float cum = 0;
        size_t last = c.size() - 1;
        for (size_t i = 0; i < c.size(); ++i) { cum += c[i].first; if (cum > topp) { last = i; break; } }
        const float r = rand01() * cum;
        float acc = 0;
        for (size_t i = 0; i <= last; ++i) { acc += c[i].first; if (r < acc) return c[i].second; }
        return c[last].second;
    }
};
